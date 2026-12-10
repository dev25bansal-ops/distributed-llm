"""CLI command: distllm cache inspect <token_hash>.

Looks up a token_hash in the running server's KV cache (and, as a fallback,
in any cache reachable from this process) and reports its metadata.

A token_hash is the prefix-hash stored by the KVCacheManager.  Operators
use this to debug cache hit rates, evict polluted entries, or verify
that a specific prompt-prefix is being cached across the cluster.

Lookup order:

1. ``GET /v1/cache/inspect/{token_hash}`` on the live server (the only
   strategy that can see a *separate, running* server's caches — the old
   implementation only consulted in-process state, which is always empty
   in a CLI process).
2. The active ``g.coordinator`` when running in-process.
3. The process-wide ``_MANAGER_REGISTRY`` of ``KVCacheManager`` instances
   registered via :func:`register_cache_manager` (single-process usage).
"""

from __future__ import annotations

import sys
from typing import Any
from urllib.parse import quote

import httpx

from distllm.cli.http_client import client_for, format_http_error

# Short probe timeout: the server lookup is advisory. If nothing answers
# within this many seconds we fall back to the in-process strategies
# instead of stalling the command.
_SERVER_TIMEOUT_S = 2.0

# Status of the most recent server probe: "found", "missing" (server
# answered 404), "unavailable" (connect/transport error), or
# "error:<code>" (server rejected the request, e.g. 401/503).
_last_server_status: str = ""

# Human-readable detail for the most recent failed probe — the transport
# error text or the server's HTTP error body — for the caller to surface.
_last_server_detail: str = ""


class CacheServerError(RuntimeError):
    """The cache server answered the inspect probe with an error status.

    A rejection (401 bad key, 503 coordinator not initialized, ...) is not
    a cache miss; callers must let it fail the command instead of falling
    back to the in-process strategies.
    """


def last_server_status() -> str:
    """Outcome of the last :func:`run_cache_inspect` server probe."""
    return _last_server_status


def _server_inspect(
    token_hash: str,
    host: str,
    port: int,
    timeout: float = _SERVER_TIMEOUT_S,
) -> dict[str, Any] | None:
    """Ask the live server for *token_hash*; record the probe outcome.

    Returns the entry dict when the server knows the hash, else ``None``.
    Transport errors and 404s degrade to ``None`` (with
    ``_last_server_status`` set) so callers can fall back to in-process
    strategies.  A rejection (HTTP >= 400 other than 404) is recorded as
    ``error:<code>`` for the caller to surface — it is not the documented
    "no such entry or is not running" fallback and must not masquerade as
    an ordinary cache miss.
    """
    global _last_server_status, _last_server_detail
    url = f"/v1/cache/inspect/{quote(token_hash, safe='')}"
    try:
        with client_for(host, port, timeout=timeout) as client:
            resp = client.get(url)
    except (httpx.RequestError, OSError) as exc:
        _last_server_status = "unavailable"
        _last_server_detail = str(exc).strip() or type(exc).__name__
        return None

    if resp.status_code == 404:
        _last_server_status = "missing"
        _last_server_detail = ""
        return None
    if resp.status_code >= 400:
        _last_server_status = f"error:{resp.status_code}"
        _last_server_detail = format_http_error(
            httpx.HTTPStatusError(
                f"HTTP {resp.status_code}", request=resp.request, response=resp
            )
        )
        return None
    try:
        data = resp.json()
    except ValueError:
        _last_server_status = "unavailable"
        _last_server_detail = "response body was not JSON"
        return None
    entry = data.get("entry") if isinstance(data, dict) else None
    if not isinstance(entry, dict):
        _last_server_status = "unavailable"
        _last_server_detail = "response did not contain a cache entry"
        return None
    _last_server_status = "found"
    _last_server_detail = ""
    # `token_hash`/`found` are envelope fields; the entry itself carries
    # source, model_id, block_count, timestamps, etc.
    return {k: v for k, v in entry.items() if k not in ("token_hash", "found")}


def run_cache_inspect(
    token_hash: str,
    host: str = "localhost",
    port: int = 8000,
    *,
    use_server: bool = True,
) -> dict[str, Any] | None:
    """Inspect a token_hash in the running server's cache, then locally.

    Returns a dict with the requested metadata, or ``None`` if no entry
    is found on the server or in any of the locally registered KV caches.

    The CLI subcommand discovers KV caches by:
      1. Querying ``GET /v1/cache/inspect/{token_hash}`` on the server at
         *host*:*port* (authenticated with the standard CLI key).
      2. Asking the active ``g.coordinator`` (when the CLI is run
         in-process against the API server's coordinator).
      3. Falling back to scanning a process-wide registry of
         ``KVCacheManager`` instances (useful in CLI mode that runs
         standalone and creates its own manager).

    Args:
        token_hash: The prefix hash to look up.  Treated case-insensitively.
        host: API server host for the server lookup.
        port: API server port for the server lookup.
        use_server: Skip the server probe (tests / offline use).

    Returns:
        ``None`` if no matching entry exists; otherwise a dict containing:
        ``model_id``, ``layer_index``, ``sequence_id``, ``block_count``,
        ``last_access_ts`` and a few debugging fields like
        ``created_at`` and ``prefix_hash`` for completeness.  Entries that
        came from the server also carry ``source``.

    Raises:
        CacheServerError: the server at *host*:*port* answered the probe
            with an HTTP error other than 404 (e.g. 401 bad key, 503
            coordinator not initialized).  That is a rejection, not the
            documented "no such entry or is not running" fallback, so it
            must fail the command rather than read as an ordinary miss.
    """
    norm = (token_hash or "").strip().lower()
    if not norm:
        raise ValueError("token_hash must be a non-empty string")

    # Strategy 1: the live server — the only view of a separate process.
    if use_server:
        entry = _server_inspect(norm, host, port)
        if entry is not None:
            return entry
        status = _last_server_status
        if status.startswith("error:"):
            detail = _last_server_detail or "server rejected the request"
            raise CacheServerError(
                f"Server at {host}:{port} rejected the cache probe: {detail}\n"
                "Check --host/--port and the API key (API_KEY / "
                "DISTLLM_API_KEY / the server's key file), or run with "
                "--verbose for details."
            )
        if status == "unavailable":
            # The documented fallback applies (help: "when the server has
            # no such entry or is not running"), but staying silent made
            # `--json` output indistinguishable from a completed miss.
            # Say the server was never consulted; keep exit 0.
            detail = _last_server_detail or "connection failed"
            print(
                f"warning: no response from the cache server at "
                f"{host}:{port} ({detail}); checked in-process caches only",
                file=sys.stderr,
            )

    entry = _inprocess_inspect(norm)
    if entry is not None:
        entry = dict(entry)
        entry.setdefault("source", "in-process")
    return entry


def _inprocess_inspect(norm: str) -> dict[str, Any] | None:
    """Search the in-process coordinator and the manager registry."""
    # Strategy 2: ask the running coordinator (in-process API server).
    # Only meaningful when we are ALREADY inside that process. Importing
    # distllm.api.api_state drags in the whole FastAPI server (torch, every
    # route), which costs ~30s cold and made a plain `distllm cache inspect`
    # look like it hung. Skip the import in a standalone CLI process.
    if "distllm.api.api_state" in sys.modules:
        try:
            from distllm.api.api_state import g

            coord = getattr(g, "coordinator", None)
            if coord is not None:
                for manager_attr in (
                    "_prefix_cache_manager",
                    "prefix_cache_manager",
                    "_kv_cache_manager",
                    "kv_cache_manager",
                ):
                    manager = getattr(coord, manager_attr, None)
                    if manager is not None:
                        entry = _inspect_manager(manager, norm)
                        if entry is not None:
                            return entry
        except ImportError:
            pass

    # Strategy 3: walk every KVCacheManager we've seen.  The CLI process
    # builds its own manager when it instantiates a local partitioner, so
    # we look it up via a module-level registry.
    registry = _MANAGER_REGISTRY
    for manager in list(registry):
        entry = _inspect_manager(manager, norm)
        if entry is not None:
            return entry

    # No entry found anywhere.
    return None


def register_cache_manager(manager: Any) -> None:
    """Register a KVCacheManager with the CLI's in-process registry.

    Standalone CLI workflows (e.g. ``distllm cache inspect`` invoked from
    a worker startup script) call this once after constructing a manager
    so subsequent ``run_cache_inspect`` calls can find the entry.
    """
    if manager not in _MANAGER_REGISTRY:
        _MANAGER_REGISTRY.append(manager)


def _inspect_manager(manager: Any, token_hash: str) -> dict[str, Any] | None:
    """Search one KVCacheManager for *token_hash*.

    The manager exposes:
      * ``caches: dict[request_id, KVCache]`` — keyed by request id.
      * ``_metadata: dict[request_id, dict]`` — per-entry metadata
        including ``last_accessed`` (monotonic-style float seconds).
      * ``_request_prefix: dict[request_id, str]`` — request -> prefix_hash.

    The CLI matches the caller-supplied hash against the prefix map and
    reports the first match.
    """
    request_prefix = getattr(manager, "_request_prefix", {}) or {}
    metadata = getattr(manager, "_metadata", {}) or {}
    caches = getattr(manager, "caches", {}) or {}

    # Build the inverse index: prefix_hash -> request_id(s).
    for request_id, prefix_hash in request_prefix.items():
        if not prefix_hash:
            continue
        if prefix_hash.lower() == token_hash:
            meta = metadata.get(request_id, {}) or {}
            cache = caches.get(request_id)
            return {
                "model_id": _guess_model_id(manager, meta),
                "layer_index": 0,
                "sequence_id": str(request_id),
                "block_count": _count_blocks(cache),
                "last_access_ts": float(meta.get("last_accessed", 0.0)),
                "created_at": float(meta.get("created_at", 0.0)),
                "prefix_hash": prefix_hash,
                "request_id": str(request_id),
            }
    return None


def _guess_model_id(manager: Any, meta: dict[str, Any]) -> str:
    """Best-effort model id from manager state or metadata."""
    for attr in ("model_id", "model_name"):
        if hasattr(manager, attr):
            return str(getattr(manager, attr))
    return str(meta.get("model_id", "unknown"))


def _count_blocks(cache: Any) -> int:
    """Count blocks in a KVCache.  Returns 0 if the cache is missing."""
    if cache is None:
        return 0
    layers = getattr(cache, "cache", None)
    if layers is None:
        return 0
    if isinstance(layers, dict):
        return len(layers)
    return len(layers)


# Module-level registry of KVCacheManagers that opted-in via
# register_cache_manager().  Process-local; resets on restart.
_MANAGER_REGISTRY: list[Any] = []


def print_cache_inspect(
    token_hash: str,
    entry: dict[str, Any] | None,
    console,
) -> None:
    """Pretty-print the result of ``run_cache_inspect`` on *console*."""
    from rich.table import Table

    console.print(f"[bold]Cache entry for token_hash=[/bold] [cyan]{token_hash}[/cyan]")
    if entry is None:
        console.print("  [yellow](not found in any local KV cache)[/yellow]")
        return

    table = Table(title="KV Cache Entry")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("model_id", str(entry.get("model_id", "?")))
    table.add_row("layer_index", str(entry.get("layer_index", 0)))
    table.add_row("sequence_id", str(entry.get("sequence_id", "?")))
    table.add_row("block_count", str(entry.get("block_count", 0)))
    last_access = entry.get("last_access_ts", 0.0)
    if last_access > 0:
        import datetime as _dt

        ts = _dt.datetime.fromtimestamp(last_access).isoformat(timespec="seconds")
        table.add_row("last_access_ts", ts)
    else:
        table.add_row("last_access_ts", "n/a")
    source = entry.get("source")
    if source:
        table.add_row("source", str(source))
    console.print(table)
