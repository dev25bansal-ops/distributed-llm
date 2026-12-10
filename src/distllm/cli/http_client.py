"""Shared HTTP client construction for CLI commands.

Every CLI module used to build its own ``httpx.Client`` with no auth header, so
any command that talks to the API returned 401 against a cluster the user had
just started with ``distllm cluster start``. The server mints an API key on
first boot and persists it (``core.api_key_store`` writes it to
``$DISTLLM_KEY_FILE`` or ``.distllm/api_key``); this module is the single place
that reads it back.

The key-precedence rule itself now lives in
:func:`distllm.core.api_key_store.resolve_api_key` (``API_KEY`` >
``DISTLLM_API_KEY`` > key file) and is re-exported here for the CLI; the
distributed worker and framework adapters resolve through the same function so
every client of one server sends the same credential.

Use :func:`client_for` instead of constructing ``httpx.Client`` directly, and
:func:`auth_headers` for the rare call site that needs a bare ``httpx.get``.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

from distllm.core.api_key_store import resolve_api_key

# Back-compat alias; the canonical location lives in core.api_key_store.
DEFAULT_KEY_FILE = os.path.join(".distllm", "api_key")


def auth_headers() -> dict[str, str]:
    """Authorization header for the local server, or an empty dict."""
    key = resolve_api_key()
    return {"Authorization": f"Bearer {key}"} if key else {}


def admin_headers() -> dict[str, str]:
    """Authorization headers for admin-only endpoints.

    The shared resolver is used here as well as in :func:`auth_headers` so an
    admin call cannot accidentally send a different credential from ordinary
    API calls made by the same CLI invocation.
    """
    return auth_headers()


def async_client_for(
    host: str,
    port: int,
    *,
    timeout: float = 30.0,
    base_url: str | None = None,
    connect_timeout: float | None = None,
) -> httpx.AsyncClient:
    """An ``httpx.AsyncClient`` equivalent to :func:`client_for`."""
    if connect_timeout is not None:
        tm: httpx.Timeout | float = httpx.Timeout(timeout, connect=connect_timeout)
    else:
        tm = timeout
    return httpx.AsyncClient(
        base_url=base_url or f"http://{host}:{port}",
        timeout=tm,
        headers=auth_headers(),
    )


def format_bytes(n: float) -> str:
    """Format a byte count as GiB/MiB/KiB for weight and device-memory displays."""
    try:
        value = float(n)
    except (TypeError, ValueError):
        return "n/a"
    if value <= 0:
        return "n/a"
    if value >= 1024**3:
        return f"{value / (1024**3):.2f} GiB"
    if value >= 1024**2:
        return f"{value / (1024**2):.1f} MiB"
    return f"{value / 1024:.1f} KiB"


def registered_model_ids_from_payload(payload: Any) -> list[str] | None:
    """Extract advertised model IDs from a ``/v1/models`` payload.

    ``None`` means the payload could not be interpreted as the expected
    registry shape. Callers that use this as a precheck must only fail when
    the returned list is non-empty and does not contain the requested model;
    an unreadable registry should fall through to the real request so its own
    error surfaces.
    """
    if not isinstance(payload, dict):
        return None
    data = payload.get("data")
    if not isinstance(data, list):
        return None
    return [
        str(item.get("id"))
        for item in data
        if isinstance(item, dict) and item.get("id")
    ]


def require_registered_model(
    available: list[str] | None,
    model: str,
    *,
    aliases: tuple[str, ...] = ("distributed-llm",),
) -> bool:
    """Whether a requested model is acceptable under a registry precheck.

    This is the single rule shared by benchmark, eval, and tune paths: a
    readable, non-empty registry that does not contain the requested model
    (and is not a documented alias) is a hard failure; an unreadable or empty
    registry delegates the decision to the actual inference request.
    """
    if not available or not model or model in aliases:
        return True
    return model in available


def make_console(*, quiet: bool | None = None):
    """A Rich ``Console`` that honours ``--quiet`` / ``DISTLLM_CLI_QUIET``.

    Twenty CLI modules each built their own ``Console()`` at import time, and
    the root callback recorded ``DISTLLM_CLI_QUIET`` in the environment — which
    nothing ever read, so `--quiet` was a documented no-op. This is the one
    constructor they should all use; ``quiet=None`` reads the env var.
    """
    from rich.console import Console

    if quiet is None:
        quiet = bool(os.environ.get("DISTLLM_CLI_QUIET"))
    return Console(quiet=quiet)


def client_for(
    host: str,
    port: int,
    *,
    timeout: float = 30.0,
    base_url: str | None = None,
    connect_timeout: float | None = None,
) -> httpx.Client:
    """An ``httpx.Client`` pointed at the API, carrying the local key.

    ``connect_timeout`` caps only the TCP connect phase. Probing a refused
    ``localhost`` on Windows can otherwise take seconds: httpx tries each
    resolved address family in turn, so a dead :8000 costs one full timeout per
    family. A short connect budget makes liveness checks fail fast, which is
    what commands like ``distllm status`` promise.
    """
    if connect_timeout is not None:
        tm: httpx.Timeout | float = httpx.Timeout(timeout, connect=connect_timeout)
    else:
        tm = timeout
    return httpx.Client(
        base_url=base_url or f"http://{host}:{port}",
        timeout=tm,
        headers=auth_headers(),
    )


def format_http_error(exc: httpx.HTTPStatusError, *, max_len: int = 200) -> str:
    """Render an HTTP error as one readable line.

    Commands used to print ``{status} {response.text}``, which dumped a whole
    HTML error page into the terminal when the address was not a distllm
    server (a plain 404 from any other service listening on that port). This
    keeps the JSON error message the API returns, collapses whitespace, and
    replaces HTML with an explanation.
    """
    response = exc.response
    status = response.status_code
    body = ""

    try:
        payload = response.json()
    except (ValueError, UnicodeDecodeError):
        payload = None

    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            body = str(err.get("message") or err.get("code") or "")
        elif err:
            body = str(err)
        body = body or str(payload.get("detail") or payload.get("message") or "")

    if not body:
        text = " ".join((response.text or "").split())
        if text.startswith("<"):
            body = (
                "the server returned an HTML page, not a distllm response "
                "(is something else listening on this port?)"
            )
        else:
            body = text[:max_len]

    return f"HTTP {status}: {body}" if body else f"HTTP {status}"
