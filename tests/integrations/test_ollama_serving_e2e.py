"""Offline end-to-end tests for the NEW-3 ollama serving path.

Reuses the stdlib stub Ollama server from
``tests/integrations/test_ollama_backend_smoke.py``: a real
``OllamaBackendAdapter`` talks HTTP to the stub, the coordinator is built via
``api/server_coordinator.create_coordinator(settings=...)`` with
``hardware.preferred_backend: ollama``, and requests flow through the real
FastAPI routes (``/v1/completions``, ``/v1/chat/completions``) and the
readiness probes (``/ready``, ``/health``, ``/readyz``).
"""

from __future__ import annotations

import json
import os
import secrets
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from distllm.api.api_state import g
from distllm.api.server import app
from distllm.api.server_coordinator import _build_remote_backend, create_coordinator
from distllm.api.streaming import _generate_tokens, ensure_streaming_available
from distllm.backends.ollama_backend import OllamaBackendAdapter
from distllm.config._backends import OllamaSettings
from distllm.config.settings import DistLLMSettings, HardwareSettings
from distllm.core.api_key_store import reset_api_key_store
from distllm.core.coordinator import Coordinator
from distllm.errors import ConfigError
from tests.integrations.test_ollama_backend_smoke import (
    _StubOllamaHandler,
    _StubState,
)

# ── Fixtures ───────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _ensure_builtin_registrations():
    from distllm.backends.registry import BackendRegistry

    if BackendRegistry.get("ollama") is None:
        import distllm.backends as backends_pkg

        backends_pkg._register_builtins()
    yield


@pytest.fixture
def ollama_stub():
    state = _StubState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubOllamaHandler)
    server.state = state  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield SimpleNamespace(base_url=f"http://{host}:{port}", port=port, state=state)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture(autouse=True)
def _isolated_quota_meter():
    import distllm.api.quota_middleware as qm
    from distllm.core.usage_meter import UsageMeter

    original = qm._meter
    qm._meter = UsageMeter(storage_path=":memory:")
    yield
    qm._meter.close()
    qm._meter = original


def _make_client() -> TestClient:
    test_api_key = secrets.token_urlsafe(32)
    os.environ.pop("API_KEY_WAS_SET", None)
    os.environ.pop("API_KEYS", None)
    os.environ["API_KEY"] = test_api_key
    reset_api_key_store()
    client = TestClient(app, raise_server_exceptions=False)
    client.headers["Authorization"] = f"Bearer {test_api_key}"
    return client


def _cleanup_auth() -> None:
    os.environ.pop("API_KEY", None)
    os.environ.pop("API_KEY_WAS_SET", None)
    reset_api_key_store()


@pytest.fixture
def api_client():
    client = _make_client()
    yield client
    _cleanup_auth()


def _ollama_settings(base_url: str, model: str = "llama3.2") -> DistLLMSettings:
    return DistLLMSettings(
        model={"name": model},
        hardware=HardwareSettings(preferred_backend="ollama"),
        ollama=OllamaSettings(base_url=base_url, timeout_s=2.0),
    )


def _make_remote_coordinator(base_url: str, model: str = "llama3.2") -> Coordinator:
    from distllm.backends.ollama_backend import OllamaBackendConfig

    adapter = OllamaBackendAdapter(
        OllamaBackendConfig(base_url=base_url, timeout_s=2.0)
    )
    return Coordinator(model_name=model, dtype="float16", remote_backend=adapter)


@pytest.fixture
def remote_coordinator(ollama_stub):
    coord = _make_remote_coordinator(ollama_stub.base_url)
    original = g.coordinator
    g.coordinator = coord
    yield coord
    g.coordinator = original


# ── Adapter construction from settings ─────────────────────────────────


class TestBuildRemoteBackend:
    def test_ollama_preferred_builds_adapter_from_settings(self, ollama_stub):
        settings = _ollama_settings(ollama_stub.base_url, model="mistral")
        adapter = _build_remote_backend(settings)
        assert isinstance(adapter, OllamaBackendAdapter)
        assert adapter.config.base_url == ollama_stub.base_url
        assert adapter.config.timeout_s == 2.0

    def test_auto_preferred_returns_none(self):
        settings = DistLLMSettings(model={"name": "m"})
        assert settings.hardware.preferred_backend == "auto"
        assert _build_remote_backend(settings) is None

    def test_forward_capable_preferred_returns_none(self):
        """vllm/pytorch keep the existing in-process/pipeline paths."""
        settings = DistLLMSettings(
            model={"name": "m"},
            hardware=HardwareSettings(preferred_backend="pytorch"),
        )
        assert _build_remote_backend(settings) is None

    def test_unregistered_preferred_returns_none(self, monkeypatch):
        import distllm.backends as backends_pkg

        settings = _ollama_settings("http://127.0.0.1:1")
        # Simulate a backend name that is not registered at all.
        from distllm.backends import registry

        monkeypatch.delitem(registry._registry, "ollama", raising=False)
        monkeypatch.setattr(backends_pkg, "_register_builtins", lambda: None)
        assert _build_remote_backend(settings) is None


# ── create_coordinator wiring ──────────────────────────────────────────


class TestCreateCoordinatorRemote:
    def test_create_coordinator_wires_remote_backend(self, ollama_stub, monkeypatch):
        """create_coordinator(settings=...) builds the adapter + probes it.

        The gRPC listener and background subsystems are stubbed out — this
        test is about the remote-backend wiring, not server lifecycle.
        """
        import distllm.dist.node_service as node_service

        class _NoopNodeServer:
            def __init__(self, *args, **kwargs):
                pass

            def start(self, *args, **kwargs):
                pass

            def stop(self, *args, **kwargs):
                pass

        monkeypatch.setattr(node_service, "NodeServer", _NoopNodeServer)
        monkeypatch.setattr(Coordinator, "start", lambda self, **kw: None)
        monkeypatch.setattr(Coordinator, "stop", lambda self, **kw: None)

        settings = _ollama_settings(ollama_stub.base_url, model="llama3.2")
        coord = create_coordinator(
            model_name=settings.model.name,
            dtype=settings.model.dtype,
            local=False,
            settings=settings,
        )
        try:
            assert isinstance(coord.remote_backend, OllamaBackendAdapter)
            assert coord._inference_engine._remote_backend is coord.remote_backend
            # The startup probe hit GET /api/tags.
            assert ollama_stub.state.requests[0][:2] == ("GET", "/api/tags")
            # No local model load was attempted on the remote path.
            assert coord.local_partitioner is None
            # The coordinator generates through the stub.
            assert coord.generate("hi", max_new_tokens=4, temperature=0.0) == "ok"
        finally:
            # Restore module-level state create_coordinator mutates.
            g.coordinator = None

    def test_start_skips_tokenizer_download_for_remote_backend(self, ollama_stub):
        """start() must not try HF from_pretrained on an Ollama model tag."""
        from unittest.mock import patch

        coord = _make_remote_coordinator(ollama_stub.base_url)
        with patch("distllm.core.coordinator.AutoTokenizer") as mock_tok:
            mock_tok.from_pretrained.side_effect = AssertionError(
                "tokenizer download attempted on remote path"
            )
            coord.start(blocking=False)
            try:
                mock_tok.from_pretrained.assert_not_called()
                assert coord.tokenizer is None
            finally:
                coord.stop()
                coord._stopped.set()


# ── Coordinator.generate / generate_async ──────────────────────────────


class TestCoordinatorRemoteGenerate:
    def test_generate_reaches_stub(self, remote_coordinator, ollama_stub):
        out = remote_coordinator.generate("hi", max_new_tokens=6, temperature=0.0)
        assert out == "ok"
        assert remote_coordinator._inference_engine.tokenizer is None
        _, target, payload = ollama_stub.state.requests[-1]
        assert target == "/api/generate"
        assert payload["model"] == "llama3.2"
        assert payload["options"] == {"num_predict": 6, "temperature": 0.0}

    def test_generate_async_uses_remote_thread_path(self, remote_coordinator):
        rid = remote_coordinator.generate_async("hi", max_new_tokens=4)
        result = remote_coordinator.wait_for_result(rid, timeout=5.0)
        assert result == "ok"

    def test_generate_surfaces_network_error_for_unreachable_backend(self, ollama_stub):
        from distllm.errors import NetworkError

        coord = _make_remote_coordinator("http://127.0.0.1:1")
        with pytest.raises(NetworkError, match="Remote backend request failed"):
            coord.generate("hi", max_new_tokens=2, temperature=0.0)

    def test_http_error_status_from_stub_is_network_error(self, ollama_stub):
        from distllm.errors import NetworkError

        ollama_stub.state.generate_status = 404
        coord = _make_remote_coordinator(ollama_stub.base_url)
        with pytest.raises(NetworkError):
            coord.generate("hi", max_new_tokens=2, temperature=0.0)


# ── /v1/completions (non-stream + stream) ──────────────────────────────


class TestCompletionsRemote:
    def test_non_streaming_completion_returns_stub_text(
        self, api_client, remote_coordinator, ollama_stub
    ):
        resp = api_client.post(
            "/v1/completions",
            json={"model": "llama3.2", "prompt": "hi", "max_tokens": 4},
        )
        assert resp.status_code == 200, resp.text[:400]
        body = resp.json()
        assert body["choices"][0]["text"] == "ok"
        assert body["choices"][0]["finish_reason"] == "stop"
        _, target, payload = ollama_stub.state.requests[-1]
        assert target == "/api/generate"
        assert payload["prompt"] == "hi"

    def test_streaming_completion_yields_stub_tokens_then_done(
        self, api_client, remote_coordinator
    ):
        resp = api_client.post(
            "/v1/completions",
            json={
                "model": "llama3.2",
                "prompt": "hi",
                "max_tokens": 4,
                "stream": True,
            },
        )
        assert resp.status_code == 200, resp.text[:400]
        assert "text/event-stream" in resp.headers.get("content-type", "")
        payloads = [
            json.loads(line[len("data: "):])
            for line in resp.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert "[DONE]" in resp.text
        text = "".join(
            c.get("text", "")
            for p in payloads
            for c in p.get("choices", [])
        )
        assert text == "ok"
        assert any(
            c.get("finish_reason") == "stop"
            for p in payloads
            for c in p.get("choices", [])
        )


# ── /v1/chat/completions ───────────────────────────────────────────────


class TestChatCompletionsRemote:
    def test_non_streaming_chat_returns_stub_text_and_estimated_usage(
        self, api_client, remote_coordinator
    ):
        resp = api_client.post(
            "/v1/chat/completions",
            json={
                "model": "llama3.2",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
            },
        )
        assert resp.status_code == 200, resp.text[:400]
        body = resp.json()
        assert body["choices"][0]["message"]["content"] == "ok"
        # No local tokenizer on the remote path: usage is estimated, not 503.
        usage = body["usage"]
        assert usage["prompt_tokens"] >= 1
        assert usage["completion_tokens"] >= 1

    def test_streaming_chat_yields_stub_tokens(
        self, api_client, remote_coordinator
    ):
        resp = api_client.post(
            "/v1/chat/completions",
            json={
                "model": "llama3.2",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "stream": True,
            },
        )
        assert resp.status_code == 200, resp.text[:400]
        assert "[DONE]" in resp.text
        content = "".join(
            c.get("delta", {}).get("content", "")
            for line in resp.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
            for c in json.loads(line[len("data: "):]).get("choices", [])
        )
        assert content == "ok"


# ── Streaming helper branches ──────────────────────────────────────────


class TestStreamingHelperRemote:
    def test_ensure_streaming_available_accepts_remote_backend(
        self, remote_coordinator
    ):
        ensure_streaming_available(remote_coordinator)  # must not raise

    def test_generate_tokens_remote_branch(self, remote_coordinator):
        import asyncio

        async def _collect():
            return [
                t async for t in _generate_tokens(
                    "hi", "req-1", max_tokens=4, temperature=0.0, top_p=0.9, top_k=0
                )
            ]

        rows = asyncio.run(_collect())
        assert [t for t, _lp, _ttft in rows] == ["o", "k"]
        assert rows[0][2] is not None  # ttft on first token
        assert all(lp is None for _t, lp, _ttft in rows)

    def test_ensure_streaming_available_rejects_empty_coordinator(self):
        coord = Coordinator(model_name="stub-model", dtype="float16")
        with pytest.raises(ConfigError, match="No nodes registered"):
            ensure_streaming_available(coord)


# ── Readiness / health probes ──────────────────────────────────────────


class TestReadinessRemote:
    def test_ready_when_stub_reachable(self, api_client, remote_coordinator):
        resp = api_client.get("/ready")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ready"

    def test_not_ready_when_stub_unreachable(self, api_client, ollama_stub):
        coord = _make_remote_coordinator("http://127.0.0.1:1")
        original = g.coordinator
        g.coordinator = coord
        try:
            resp = api_client.get("/ready")
            assert resp.status_code == 503
            body = resp.json()
            assert "not reachable" in body["error"]["message"]
        finally:
            g.coordinator = original

    def test_not_ready_when_stub_returns_non_200_tags(self, api_client, ollama_stub):
        ollama_stub.state.tags_status = 500
        coord = _make_remote_coordinator(ollama_stub.base_url)
        original = g.coordinator
        g.coordinator = coord
        try:
            resp = api_client.get("/ready")
            assert resp.status_code == 503
        finally:
            g.coordinator = original

    def test_health_reports_remote_backend_reachability(
        self, api_client, remote_coordinator, ollama_stub
    ):
        resp = api_client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["remote_backend"] == {
            "type": "OllamaBackendAdapter",
            "reachable": True,
        }
        assert body["status"] == "healthy"

    def test_health_degraded_when_remote_unreachable(self, api_client, ollama_stub):
        coord = _make_remote_coordinator("http://127.0.0.1:1")
        original = g.coordinator
        g.coordinator = coord
        try:
            resp = api_client.get("/health")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "degraded"
            assert body["remote_backend"]["reachable"] is False
        finally:
            g.coordinator = original

    def test_health_without_remote_backend_has_no_remote_key(self, api_client):
        coord = Coordinator(model_name="stub-model", dtype="float16")
        original = g.coordinator
        g.coordinator = coord
        try:
            resp = api_client.get("/health")
            assert resp.status_code == 200
            assert "remote_backend" not in resp.json()
        finally:
            g.coordinator = original

    def test_readyz_fallback_not_ready_when_remote_unreachable(self, api_client):
        coord = _make_remote_coordinator("http://127.0.0.1:1")
        original = g.coordinator
        g.coordinator = coord
        try:
            resp = api_client.get("/readyz")
            assert resp.status_code == 503
            body = resp.json()
            assert body["status"] == "not_ready"
            assert any(
                r.startswith("remote_backend_unreachable") for r in body["reasons"]
            )
        finally:
            g.coordinator = original


# ── Batch scheduler path ───────────────────────────────────────────────


class TestBatchPathRemote:
    def test_request_pipeline_batch_refuses_remote_backend(self, remote_coordinator):
        from distllm.core.request_pipeline import RequestPipeline
        from distllm.errors.types import BatchError

        pipeline = RequestPipeline(remote_coordinator)
        with pytest.raises(BatchError, match="not supported with a remote backend"):
            pipeline.generate_async("hi", max_new_tokens=4)
        with pytest.raises(BatchError, match="not supported with a remote backend"):
            pipeline.generate_batch()

    def test_request_pipeline_sync_generate_refuses_remote_backend(
        self, remote_coordinator
    ):
        """RequestPipeline.generate is not a serving entry point for remote."""
        from distllm.core.request_pipeline import RequestPipeline
        from distllm.errors.types import NodeError

        pipeline = RequestPipeline(remote_coordinator)
        with pytest.raises(NodeError, match="No nodes registered and no local model"):
            pipeline.generate("hi")
