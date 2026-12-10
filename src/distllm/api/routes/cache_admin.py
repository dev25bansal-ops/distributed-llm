"""Cache inspection API — operator view of the live coordinator's caches.

Provides ``GET /v1/cache/inspect/{token_hash}`` so ``distllm cache inspect``
can see the KV/prefix/semantic caches of a *running* server.  Previously the
CLI only consulted in-process state (``g.coordinator``, a process-local
manager registry) which is always empty in a separate CLI process, and the
server exposed no cache routes at all — a running cluster's cache contents
were uninspectable.

Lookup order (first hit wins):

1. ``KVCacheManager``-shaped managers attached to the coordinator
   (``_prefix_cache_manager`` / ``prefix_cache_manager`` /
   ``_kv_cache_manager`` / ``kv_cache_manager``) — request_id → prefix hash.
2. The ``CacheManager`` multi-tier cache (``coord._cache_mgr._tiers``), whose
   entries are keyed by the same ``h<sha256-32>`` prefix hashes the gossip
   ``CacheIndex`` produces.
3. The in-memory ``PrefixCache`` behind ``coord._cache_mgr.prefix_cache``,
   keyed by an integer rolling hash — matched when the caller passes the
   integer hash as a string.
4. The semantic cache (``coord._semantic_cache``) — entries keyed by
   ``"{scope}:{sha256(prompt)[:16]}"``.

A miss returns 404 with the API's standard error envelope; the CLI treats
that as "not on the server" and falls back to its in-process strategies.
"""

from __future__ import annotations

import contextlib
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from ..api_state import g
from ..auth_deps import require_role
from ..errors import error_openapi_entry

ERR_ENTRY = error_openapi_entry

router = APIRouter(
    prefix="/v1/cache",
    tags=["cache"],
    dependencies=[Depends(require_role("admin", "model-admin", "auditor"))],
)


class CacheEntryInfo(BaseModel):
    """One cache entry as reported by ``GET /v1/cache/inspect/{token_hash}``."""

    token_hash: str = Field(description="The prefix hash that was looked up")
    source: str = Field(description="Where the entry lives (manager/tier/cache name)")
    model_id: str = "unknown"
    layer_index: int = 0
    sequence_id: str | None = None
    block_count: int = 0
    last_access_ts: float = 0.0
    created_at: float = 0.0
    prefix_hash: str | None = None
    request_id: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class CacheInspectResponse(BaseModel):
    found: bool = True
    entry: CacheEntryInfo


def _lock_ctx(obj: Any):
    """Context manager for *obj*'s lock when it has one, else a no-op.

    Cache internals are guarded by per-object locks; the route must take
    them while iterating to avoid 'dictionary changed size during iteration'
    on a busy server.
    """
    lock = getattr(obj, "_lock", None)
    return lock if lock is not None else contextlib.nullcontext()


def _inspect_kv_manager(manager: Any, token_hash: str, source: str) -> dict | None:
    """Search a request-id-keyed KV cache manager for *token_hash*.

    Mirrors ``distllm.cli.cache._inspect_manager`` against the live server
    objects: matches the caller's hash against
    ``_request_prefix[request_id]`` and reports per-request metadata.
    """
    with _lock_ctx(manager):
        request_prefix = getattr(manager, "_request_prefix", {}) or {}
        metadata = getattr(manager, "_metadata", {}) or {}
        caches = getattr(manager, "caches", {}) or {}
        for request_id, prefix_hash in list(request_prefix.items()):
            if not prefix_hash:
                continue
            if str(prefix_hash).lower() != token_hash:
                continue
            meta = metadata.get(request_id, {}) or {}
            cache = caches.get(request_id)
            layers = getattr(cache, "cache", None) if cache is not None else None
            block_count = len(layers) if layers is not None else 0
            model_id = "unknown"
            for attr in ("model_id", "model_name"):
                if hasattr(manager, attr):
                    model_id = str(getattr(manager, attr))
                    break
            else:
                model_id = str(meta.get("model_id", "unknown"))
            return {
                "source": source,
                "model_id": model_id,
                "layer_index": 0,
                "sequence_id": str(request_id),
                "block_count": block_count,
                "last_access_ts": _as_float(meta.get("last_accessed", 0.0)),
                "created_at": _as_float(meta.get("created_at", 0.0)),
                "prefix_hash": str(prefix_hash),
                "request_id": str(request_id),
                "extra": {"access_count": meta.get("access_count", 0)},
            }
    return None


def _inspect_tiers(cache_mgr: Any, token_hash: str) -> dict | None:
    """Search the multi-tier cache (GPU/CPU/SSD) for *token_hash*."""
    tiers = getattr(cache_mgr, "_tiers", None)
    if not isinstance(tiers, dict):
        return None
    with _lock_ctx(cache_mgr):
        for tier_name in ("gpu", "cpu", "ssd"):
            tier = tiers.get(tier_name) or {}
            entries = tier.get("entries") or {}
            entry = entries.get(token_hash)
            if entry is None:
                continue
            blob, last_access, size = entry
            matched_len = None
            if isinstance(blob, tuple) and len(blob) == 2:
                matched_len = blob[0]
            return {
                "source": f"tier:{tier_name}",
                "model_id": "unknown",
                "layer_index": 0,
                "sequence_id": None,
                "block_count": 0,
                "last_access_ts": _as_float(last_access),
                "created_at": 0.0,
                "prefix_hash": token_hash,
                "request_id": None,
                "extra": {"tier": tier_name, "size_bytes": size, "matched_len": matched_len},
            }
    return None


def _inspect_prefix_cache(cache_mgr: Any, token_hash: str) -> dict | None:
    """Search ``prefix_cache`` — entries keyed by an integer rolling hash."""
    prefix_cache = getattr(cache_mgr, "prefix_cache", None)
    if prefix_cache is None:
        return None
    try:
        hash_int = int(token_hash)
    except (TypeError, ValueError):
        return None
    cache = getattr(prefix_cache, "_cache", None)
    if not isinstance(cache, dict):
        return None
    with _lock_ctx(prefix_cache):
        for (key_hash, tenant_id), entry in list(cache.items()):
            if key_hash != hash_int:
                continue
            tokens = entry.get("tokens") or []
            return {
                "source": "prefix_cache",
                "model_id": "unknown",
                "layer_index": 0,
                "sequence_id": None,
                "block_count": len(tokens),
                "last_access_ts": _as_float(entry.get("stored_at", 0.0)),
                "created_at": _as_float(entry.get("stored_at", 0.0)),
                "prefix_hash": str(key_hash),
                "request_id": None,
                "extra": {
                    "tenant_id": tenant_id,
                    "access_count": entry.get("access_count", 0),
                    "matched_len": len(tokens),
                },
            }
    return None


def _inspect_semantic_cache(semantic_cache: Any, token_hash: str) -> dict | None:
    """Search ``SemanticCache._entries`` for a matching prompt hash."""
    entries = getattr(semantic_cache, "_entries", None)
    if not isinstance(entries, dict):
        return None
    suffix = f":{token_hash}"
    with _lock_ctx(semantic_cache):
        for scoped_key, entry in list(entries.items()):
            prompt_hash = str(getattr(entry, "prompt_hash", "")).lower()
            if prompt_hash != token_hash and not str(scoped_key).lower().endswith(suffix):
                continue
            created_at = _as_float(getattr(entry, "created_at", 0.0))
            ttl = _as_float(getattr(entry, "ttl_seconds", 0.0))
            return {
                "source": "semantic_cache",
                "model_id": "unknown",
                "layer_index": 0,
                "sequence_id": None,
                "block_count": 0,
                "last_access_ts": _as_float(getattr(entry, "last_accessed", 0.0)),
                "created_at": created_at,
                "prefix_hash": prompt_hash or None,
                "request_id": None,
                # Never include the cached response or prompt text: an entry
                # belongs to one tenant, and inspection only needs metadata.
                "extra": {
                    "scope": getattr(entry, "scope", ""),
                    "access_count": getattr(entry, "access_count", 0),
                    "ttl_seconds": ttl,
                    "expired": bool(created_at and (created_at + ttl) < time.time()),
                },
            }
    return None


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def find_cache_entry(coord: Any, token_hash: str) -> dict | None:
    """Look up *token_hash* across every cache the coordinator owns.

    Returns the entry dict (see :class:`CacheEntryInfo`) or ``None``.
    Never raises: cache internals vary by build and a diagnostic endpoint
    must not 500 on an unexpected shape.
    """
    norm = (token_hash or "").strip().lower()
    if not norm:
        return None

    try:
        for attr in (
            "_prefix_cache_manager",
            "prefix_cache_manager",
            "_kv_cache_manager",
            "kv_cache_manager",
        ):
            manager = getattr(coord, attr, None)
            if manager is not None:
                hit = _inspect_kv_manager(manager, norm, attr.lstrip("_"))
                if hit is not None:
                    return hit
    except Exception:
        pass  # CQ-08: best-effort diagnostic — fall through to the next source.

    cache_mgr = getattr(coord, "_cache_mgr", None)
    if cache_mgr is not None:
        for probe in (_inspect_tiers, _inspect_prefix_cache):
            try:
                hit = probe(cache_mgr, norm)
            except Exception:
                hit = None
            if hit is not None:
                return hit

    try:
        semantic_cache = getattr(coord, "_semantic_cache", None)
        if semantic_cache is not None:
            return _inspect_semantic_cache(semantic_cache, norm)
    except Exception:
        pass

    return None


_MAX_HASH_LEN = 512


@router.get(
    "/inspect/{token_hash}",
    response_model=CacheInspectResponse,
    summary="Inspect a cache entry by prefix (token) hash",
    responses={
        401: ERR_ENTRY("Missing or invalid API key (`Authorization: Bearer <key>`)", type_="auth_error", code="authentication_error"),
        403: ERR_ENTRY("Authenticated but not permitted (requires admin, model-admin, or auditor)", type_="auth_error", code="forbidden"),
        404: ERR_ENTRY("No cache entry exists for this token hash", type_="invalid_request_error", code="404"),
        503: ERR_ENTRY("Coordinator not initialized — model not loaded", type_="service_unavailable", code="503"),
    },
)
async def inspect_cache_entry(request: Request, token_hash: str) -> CacheInspectResponse:
    """Return the cache entry for *token_hash*, or 404 when absent.

    *token_hash* is the prefix hash used by the KV cache (``h<sha256-32>``
    from ``CacheIndex.index_tokens``), the integer rolling hash used by the
    in-memory prefix cache, or the ``sha256(prompt)[:16]`` hash used by the
    semantic cache.  Matching is case-insensitive.
    """
    if len(token_hash) > _MAX_HASH_LEN:
        raise HTTPException(
            status_code=422,
            detail=f"token_hash exceeds {_MAX_HASH_LEN} characters",
        )

    coord = g.coordinator
    if coord is None:
        raise HTTPException(
            status_code=503,
            detail="Coordinator not initialized — model not loaded",
        )

    entry = find_cache_entry(coord, token_hash)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail=f"No cache entry found for token_hash '{token_hash}'",
        )
    return CacheInspectResponse(found=True, entry=CacheEntryInfo(token_hash=token_hash, **entry))
