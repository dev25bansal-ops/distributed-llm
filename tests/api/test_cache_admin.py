"""Tests for ``GET /v1/cache/inspect/{token_hash}`` (routes/cache_admin.py).

The route exists so ``distllm cache inspect`` can see a *running* server's
caches: before it, the server's OpenAPI carried no cache routes at all and
the CLI only consulted in-process state that is always empty in a CLI
process.  Tests pin:
  * a well-formed 404 envelope for an unknown hash,
  * 503 when no coordinator is loaded,
  * 401/403 role enforcement,
  * hits against each cache source the route understands.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from starlette.middleware.base import BaseHTTPMiddleware

from distllm.api.routes import cache_admin as cache_admin_mod
from distllm.core.api_key_store import get_api_key_store, reset_api_key_store

_TEST_ADMIN_KEY = "test-cache-admin-key-999"
_TEST_READ_KEY = "test-cache-read-key-999"


# ── Plain mock classes (no MagicMock) ─────────────────────────────────────


class _Lock:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class _LayerCache:
    """Minimal stand-in for KVCache: ``cache`` holds per-layer tensors."""

    def __init__(self, layers: int):
        self.cache = [None] * layers


class _KVManagerMock:
    """KVCacheManager-shaped object (request_id -> prefix hash)."""

    def __init__(self):
        self._lock = _Lock()
        self.caches = {"req-1": _LayerCache(layers=4)}
        self._metadata = {
            "req-1": {
                "created_at": 1699999000.0,
                "last_accessed": 1700000000.0,
                "access_count": 7,
            },
        }
        self._request_prefix = {"req-1": "hABC123"}
        self.model_name = "llama-test"


class _TierCacheManagerMock:
    """CacheManager-shaped object exposing ``_tiers``."""

    def __init__(self):
        self._lock = _Lock()
        self.prefix_cache = None
        self._tiers = {
            "gpu": {"entries": {}, "used_bytes": 0, "max_bytes": 1},
            "cpu": {
                "entries": {"hdeadbeef": ((128, {"kv": "blob"}), 1700000001.0, 4096)},
                "used_bytes": 4096,
                "max_bytes": 10,
            },
            "ssd": {"entries": {}, "used_bytes": 0, "max_bytes": 10},
        }


class _SemanticEntry:
    def __init__(self):
        self.prompt_hash = "abc123abc123abcd"
        self.prompt_text = "SECRET PROMPT TEXT"
        self.response = "SECRET RESPONSE"
        self.created_at = 1700000000.0
        self.access_count = 3
        self.last_accessed = 1700000100.0
        self.ttl_seconds = 3600.0
        self.scope = "tenant-a"


class _SemanticCacheMock:
    def __init__(self):
        self._lock = _Lock()
        self._entries = {
            "tenant-a:abc123abc123abcd": _SemanticEntry(),
        }


class _CoordinatorMock:
    def __init__(self, **attrs):
        for name, value in attrs.items():
            setattr(self, name, value)


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _reset_store(monkeypatch):
    monkeypatch.setenv(
        "API_KEYS",
        '{"keys": ['
        '{"key": "' + _TEST_ADMIN_KEY + '", "role": "admin", "label": "test-cache-admin"},'
        '{"key": "' + _TEST_READ_KEY + '", "role": "read-only", "label": "test-cache-read"}'
        "]}",
    )
    reset_api_key_store()
    yield
    reset_api_key_store()


@pytest.fixture(autouse=True)
def _reset_coordinator():
    from distllm.api.api_state import _state

    _state.coordinator = None
    yield
    _state.coordinator = None


@pytest.fixture
def auth_header():
    return {"Authorization": f"Bearer {_TEST_ADMIN_KEY}"}


@pytest.fixture
def client():
    """TestClient with the cache_admin router and simulated auth."""
    app = FastAPI()

    class _TestAuthMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            auth = request.headers.get("Authorization", "")
            if auth.startswith("Bearer "):
                result = get_api_key_store().authenticate(auth[7:])
                if result:
                    request.state.api_key_role = result[1]
                    request.state.api_key_id = result[0]
            return await call_next(request)

    app.add_middleware(_TestAuthMiddleware)
    app.include_router(cache_admin_mod.router)
    return TestClient(app)


# ── 404 / 503 shapes ──────────────────────────────────────────────────────


class TestCacheInspectNotFound:
    def test_unknown_hash_returns_well_formed_404(self, client, auth_header):
        from distllm.api.api_state import _state

        _state.coordinator = _CoordinatorMock(
            _prefix_cache_manager=_KVManagerMock(),
            _cache_mgr=None,
            _semantic_cache=None,
        )
        resp = client.get("/v1/cache/inspect/no-such-hash", headers=auth_header)
        assert resp.status_code == 404
        body = resp.json()
        # FastAPI's HTTPException envelope on a bare app: {"detail": ...}.
        assert "detail" in body
        assert "no-such-hash" in body["detail"]
        assert "No cache entry" in body["detail"]

    def test_no_coordinator_returns_503(self, client, auth_header):
        resp = client.get("/v1/cache/inspect/whatever", headers=auth_header)
        assert resp.status_code == 503
        assert "coordinator" in resp.json()["detail"].lower()

    def test_oversized_hash_rejected(self, client, auth_header):
        from distllm.api.api_state import _state

        _state.coordinator = _CoordinatorMock()
        resp = client.get(
            "/v1/cache/inspect/" + "a" * (cache_admin_mod._MAX_HASH_LEN + 1),
            headers=auth_header,
        )
        assert resp.status_code == 422


class TestCacheInspectAuth:
    def test_no_auth_returns_401(self, client):
        resp = client.get("/v1/cache/inspect/abc")
        assert resp.status_code == 401

    def test_insufficient_role_returns_403(self, client):
        resp = client.get(
            "/v1/cache/inspect/abc",
            headers={"Authorization": f"Bearer {_TEST_READ_KEY}"},
        )
        assert resp.status_code == 403


# ── Hit paths ─────────────────────────────────────────────────────────────


class TestCacheInspectHits:
    def test_kv_manager_hit_is_case_insensitive(self, client, auth_header):
        from distllm.api.api_state import _state

        _state.coordinator = _CoordinatorMock(
            _prefix_cache_manager=_KVManagerMock(),
            _cache_mgr=None,
            _semantic_cache=None,
        )
        resp = client.get("/v1/cache/inspect/habc123", headers=auth_header)
        assert resp.status_code == 200
        body = resp.json()
        assert body["found"] is True
        entry = body["entry"]
        assert entry["token_hash"] == "habc123"
        assert entry["source"] == "prefix_cache_manager"
        assert entry["model_id"] == "llama-test"
        assert entry["sequence_id"] == "req-1"
        assert entry["block_count"] == 4
        assert entry["last_access_ts"] == 1700000000.0
        assert entry["request_id"] == "req-1"

    def test_tier_cache_hit(self, client, auth_header):
        from distllm.api.api_state import _state

        mgr = _TierCacheManagerMock()
        _state.coordinator = _CoordinatorMock(
            _cache_mgr=mgr,
            _semantic_cache=None,
        )
        resp = client.get("/v1/cache/inspect/hdeadbeef", headers=auth_header)
        assert resp.status_code == 200
        entry = resp.json()["entry"]
        assert entry["source"] == "tier:cpu"
        assert entry["extra"]["tier"] == "cpu"
        assert entry["extra"]["size_bytes"] == 4096
        assert entry["extra"]["matched_len"] == 128
        assert entry["last_access_ts"] == 1700000001.0

    def test_semantic_cache_hit_never_leaks_payload(self, client, auth_header):
        from distllm.api.api_state import _state

        _state.coordinator = _CoordinatorMock(
            _cache_mgr=None,
            _semantic_cache=_SemanticCacheMock(),
        )
        resp = client.get("/v1/cache/inspect/abc123abc123abcd", headers=auth_header)
        assert resp.status_code == 200
        raw = resp.text
        assert "SECRET PROMPT TEXT" not in raw
        assert "SECRET RESPONSE" not in raw
        entry = resp.json()["entry"]
        assert entry["source"] == "semantic_cache"
        assert entry["extra"]["scope"] == "tenant-a"
        assert entry["extra"]["access_count"] == 3

    def test_prefix_cache_integer_hash_hit(self, client, auth_header):
        from distllm.api.api_state import _state

        mgr = _TierCacheManagerMock()

        class _PrefixCache:
            _lock = _Lock()
            _cache = {
                (123456789, ""): {
                    "tokens": [1, 2, 3, 4, 5],
                    "kv_data": {},
                    "stored_at": 1700000002.0,
                    "access_count": 2,
                },
            }

        mgr.prefix_cache = _PrefixCache()
        _state.coordinator = _CoordinatorMock(_cache_mgr=mgr, _semantic_cache=None)
        resp = client.get("/v1/cache/inspect/123456789", headers=auth_header)
        assert resp.status_code == 200
        entry = resp.json()["entry"]
        assert entry["source"] == "prefix_cache"
        assert entry["block_count"] == 5
        assert entry["extra"]["matched_len"] == 5

    def test_broken_cache_objects_do_not_500(self, client, auth_header):
        """A cache whose internals raise must degrade to 404, not 500."""
        from distllm.api.api_state import _state

        class _Exploding:
            def __getattr__(self, name):
                raise RuntimeError("boom")

        _state.coordinator = _CoordinatorMock(
            _cache_mgr=_Exploding(),
            _semantic_cache=_Exploding(),
        )
        resp = client.get("/v1/cache/inspect/whatever", headers=auth_header)
        assert resp.status_code == 404


# ── OpenAPI surface ───────────────────────────────────────────────────────


class TestCacheRouterContract:
    def test_route_is_documented(self):
        routes = cache_admin_mod.router.routes
        assert len(routes) == 1
        route = routes[0]
        assert route.path == "/v1/cache/inspect/{token_hash}"
        assert route.summary and route.summary.strip()
        codes = {str(c) for c in (route.responses or {})}
        assert {"401", "403", "404", "503"} <= codes

    def test_entry_model_is_well_formed(self):
        info = cache_admin_mod.CacheEntryInfo(token_hash="abc", source="tier:gpu")
        dumped = info.model_dump()
        for field in (
            "token_hash", "source", "model_id", "layer_index", "sequence_id",
            "block_count", "last_access_ts", "created_at", "prefix_hash",
            "request_id", "extra",
        ):
            assert field in dumped


class TestCacheAdminOnApp:
    """The router must actually be mounted on the real app (like server.py)."""

    def test_mounted_route_present_in_openapi(self):
        import unittest.mock as mock

        with mock.patch.dict(
            "sys.modules",
            {"torch": mock.MagicMock(), "torch.cuda": mock.MagicMock()},
        ):
            from distllm.api.server import app as real_app

        paths = real_app.openapi()["paths"]
        assert "/v1/cache/inspect/{token_hash}" in paths
