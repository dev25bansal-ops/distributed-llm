"""Unit tests for the RemoteHttpStrategy seam (NEW-3 / §1 O-3).

``RemoteHttpStrategy`` bridges an async generate-only ``BackendAdapter``
(Ollama/TGI style) to the synchronous ``GenerationStrategy`` protocol the
``InferenceEngine`` dispatches through.  Everything here is offline: a fake
adapter for the pure strategy/selection tests, and the stdlib stub Ollama
server (reused from ``tests/integrations/test_ollama_backend_smoke.py``) for
the end-to-end engine tests.
"""

from __future__ import annotations

import asyncio
import threading
import time
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from distllm.core.inference_engine import InferenceEngine
from distllm.core.strategies import RemoteHttpStrategy, _RemoteHttpStrategy
from distllm.core.strategies.remote_http import (
    get_remote_backend,
    resolve_remote_backend,
)
from distllm.errors import ConfigError, NetworkError
from tests.integrations.test_ollama_backend_smoke import (
    _StubOllamaHandler,
    _StubState,
)

# ── Fakes ──────────────────────────────────────────────────────────────


class _FakeRemoteAdapter:
    """Minimal async generate-only adapter (no network)."""

    supports_forward = classmethod(lambda cls: False)

    def __init__(self, *, text="fake-out", chunks=("he", "llo"), health=True,
                 fail_with=None):
        self.text = text
        self.chunks = list(chunks)
        self.health = health
        self.fail_with = fail_with
        self.calls: list[dict] = []
        self.stream_calls: list[dict] = []
        self.load_model_calls = 0

    async def generate(self, prompt, max_new_tokens=256, temperature=0.7, **kwargs):
        self.calls.append(
            {"prompt": prompt, "max_new_tokens": max_new_tokens,
             "temperature": temperature, **kwargs}
        )
        await asyncio.sleep(0.001)
        if self.fail_with is not None:
            raise self.fail_with
        return {"text": self.text, "tokens": 1}

    async def generate_stream(self, prompt, max_new_tokens=256, temperature=0.7,
                              **kwargs):
        self.stream_calls.append(
            {"prompt": prompt, "max_new_tokens": max_new_tokens,
             "temperature": temperature, **kwargs}
        )
        for chunk in self.chunks:
            await asyncio.sleep(0.001)
            if self.fail_with is not None:
                raise self.fail_with
            yield chunk

    def load_model(self, model_name=None):
        self.load_model_calls += 1
        return self.health

    def shutdown(self):
        pass


# ── Strategy protocol ──────────────────────────────────────────────────


class TestStrategyDispatch:
    def test_selected_when_remote_backend_set(self):
        adapter = _FakeRemoteAdapter()
        engine = InferenceEngine(model_name="llama3.2", remote_backend=adapter)
        strategy = engine._select_strategy()
        assert isinstance(strategy, RemoteHttpStrategy)
        assert strategy is engine._remote_strategy

    def test_no_remote_backend_keeps_in_process_default(self):
        engine = InferenceEngine(model_name="m")
        strategy = engine._select_strategy()
        assert type(strategy).__module__.startswith("distllm.core.strategies.")
        assert not isinstance(strategy, RemoteHttpStrategy)

    def test_remote_wins_over_local_partitioner_and_spec_method(self):
        adapter = _FakeRemoteAdapter()
        engine = InferenceEngine(model_name="llama3.2", remote_backend=adapter)
        # Even with a local partitioner present, remote wins (documented
        # precedence), and a per-request spec_method override is ignored.
        engine.local_partitioner = object()
        for method in (None, "greedy", "ngram", "medusa", "tree", "multi_draft"):
            assert engine._select_strategy(spec_method=method) is engine._remote_strategy

    def test_generate_forwards_sampling_and_model_name(self):
        adapter = _FakeRemoteAdapter(text="hello world")
        engine = InferenceEngine(model_name="llama3.2", remote_backend=adapter)
        out = engine.generate("hi", max_new_tokens=7, temperature=0.25)
        assert out == "hello world"
        assert adapter.calls == [
            {"prompt": "hi", "max_new_tokens": 7, "temperature": 0.25,
             "model": "llama3.2"}
        ]

    def test_generate_stream_yields_adapter_chunks_in_order(self):
        adapter = _FakeRemoteAdapter(chunks=("a", "b", "c"))
        engine = InferenceEngine(model_name="llama3.2", remote_backend=adapter)
        assert list(engine.generate_stream("hi", 3, 0.0)) == ["a", "b", "c"]
        assert adapter.stream_calls[0]["max_new_tokens"] == 3
        assert adapter.stream_calls[0]["model"] == "llama3.2"

    def test_generate_works_inside_a_running_event_loop(self):
        """Sync generate() called from async code must not re-enter the loop."""
        adapter = _FakeRemoteAdapter(text="from-loop")
        engine = InferenceEngine(model_name="llama3.2", remote_backend=adapter)

        async def _call():
            return engine.generate("hi", 2, 0.0)

        assert asyncio.run(_call()) == "from-loop"

    def test_stream_inside_running_loop_context(self):
        """generate_stream called on a thread that has a loop is still safe."""
        adapter = _FakeRemoteAdapter(chunks=("x", "y"))
        engine = InferenceEngine(model_name="llama3.2", remote_backend=adapter)
        result: list[str] = []

        async def _call():
            # Calling the sync stream from within a loop still works because
            # chunks are produced on a private thread.
            result.extend(engine.generate_stream("hi", 2, 0.0))

        asyncio.run(_call())
        assert result == ["x", "y"]

    def test_stream_early_close_does_not_hang(self):
        adapter = _FakeRemoteAdapter(chunks=tuple(str(i) for i in range(50)))
        engine = InferenceEngine(model_name="llama3.2", remote_backend=adapter)
        gen = engine.generate_stream("hi", 50, 0.0)
        first = next(gen)
        assert first == "0"
        # Closing early must return promptly (producer is drained + joined).
        start = time.monotonic()
        gen.close()
        assert time.monotonic() - start < 5.0

    def test_generate_accepts_plain_string_adapter_result(self):
        class _StrAdapter(_FakeRemoteAdapter):
            async def generate(self, prompt, max_new_tokens=256, temperature=0.7, **kw):
                return "plain-text"

        engine = InferenceEngine(model_name="m", remote_backend=_StrAdapter())
        assert engine.generate("hi") == "plain-text"

    def test_missing_adapter_raises_config_error(self):
        engine = InferenceEngine(model_name="m")
        with pytest.raises(ConfigError, match="No remote backend configured"):
            engine._remote_strategy.generate("hi", 2, 0.0, 0.9, 0)

    def test_http_error_is_wrapped_as_network_error(self):
        import httpx

        request = httpx.Request("POST", "http://127.0.0.1:1/api/generate")
        err = httpx.ConnectError("connection refused", request=request)
        adapter = _FakeRemoteAdapter(fail_with=err)
        engine = InferenceEngine(model_name="m", remote_backend=adapter)
        with pytest.raises(NetworkError, match="Remote backend request failed"):
            engine.generate("hi", 2, 0.0)

    def test_stream_error_is_wrapped_as_network_error(self):
        import httpx

        request = httpx.Request("POST", "http://127.0.0.1:1/api/generate")
        err = httpx.ConnectError("connection refused", request=request)
        adapter = _FakeRemoteAdapter(fail_with=err)
        engine = InferenceEngine(model_name="m", remote_backend=adapter)
        with pytest.raises(NetworkError):
            list(engine.generate_stream("hi", 2, 0.0))

    def test_health_probe_delegates_to_load_model(self):
        adapter = _FakeRemoteAdapter(health=True)
        engine = InferenceEngine(model_name="m", remote_backend=adapter)
        assert engine._remote_strategy.probe_health() is True
        assert adapter.load_model_calls == 1

        adapter.health = False
        assert engine._remote_strategy.probe_health() is False
        assert adapter.load_model_calls == 2

    def test_health_probe_swallows_exceptions(self):
        adapter = _FakeRemoteAdapter()

        def boom(model_name=None):
            raise RuntimeError("down")

        adapter.load_model = boom
        engine = InferenceEngine(model_name="m", remote_backend=adapter)
        assert engine._remote_strategy.probe_health() is False

    def test_async_health_wrapper_runs_in_thread(self):
        adapter = _FakeRemoteAdapter(health=True)
        engine = InferenceEngine(model_name="m", remote_backend=adapter)
        assert asyncio.run(engine._remote_strategy.health()) is True

    def test_async_stream_nowait_yields_chunks(self):
        adapter = _FakeRemoteAdapter(chunks=("p", "q"))
        engine = InferenceEngine(model_name="m", remote_backend=adapter)

        async def _collect():
            return [c async for c in engine._remote_strategy.generate_stream_nowait(
                "hi", 2, 0.0, 0.9, 0)]

        assert asyncio.run(_collect()) == ["p", "q"]

    def test_remote_http_strategy_exports(self):
        assert _RemoteHttpStrategy is RemoteHttpStrategy


# ── Seam helpers ───────────────────────────────────────────────────────


class TestBackendLookupHelpers:
    def test_get_remote_backend_reads_engine_and_mock_safe(self):
        from unittest.mock import MagicMock

        adapter = _FakeRemoteAdapter()
        engine = InferenceEngine(model_name="m", remote_backend=adapter)
        assert get_remote_backend(engine) is adapter
        assert get_remote_backend(None) is None
        # A MagicMock fabricates attributes on getattr; the helper must not
        # mistake that for a configured remote backend.
        assert get_remote_backend(MagicMock()) is None

    def test_resolve_remote_backend_through_strategy(self):
        adapter = _FakeRemoteAdapter()
        engine = InferenceEngine(model_name="m", remote_backend=adapter)
        assert resolve_remote_backend(engine) is adapter
        assert resolve_remote_backend(object()) is None


# ── End-to-end against the stdlib stub Ollama server ───────────────────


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


@pytest.fixture
def ensure_builtins():
    from distllm.backends.registry import BackendRegistry

    if BackendRegistry.get("ollama") is None:
        import distllm.backends as backends_pkg

        backends_pkg._register_builtins()
    yield


def _ollama_engine(stub, model_name="llama3.2"):
    from distllm.backends.ollama_backend import OllamaBackendAdapter, OllamaBackendConfig

    adapter = OllamaBackendAdapter(
        OllamaBackendConfig(base_url=stub.base_url, timeout_s=2.0)
    )
    return InferenceEngine(model_name=model_name, remote_backend=adapter)


class TestEngineWithStubOllama:
    def test_generate_reaches_stub_and_uses_configured_model_name(self, ollama_stub):
        engine = _ollama_engine(ollama_stub)
        out = engine.generate("hi", max_new_tokens=5, temperature=0.0)
        assert out == "ok"
        method, target, payload = ollama_stub.state.requests[-1]
        assert (method, target) == ("POST", "/api/generate")
        assert payload == {
            "model": "llama3.2",
            "prompt": "hi",
            "stream": False,
            "options": {"num_predict": 5, "temperature": 0.0},
            "keep_alive": "5m",
        }

    def test_stream_reaches_stub(self, ollama_stub):
        engine = _ollama_engine(ollama_stub)
        assert list(engine.generate_stream("hi", 5, 0.0)) == ["o", "k"]
        _, _, payload = ollama_stub.state.requests[-1]
        assert payload["stream"] is True

    def test_health_probe_uses_api_tags(self, ollama_stub, ensure_builtins):
        engine = _ollama_engine(ollama_stub)
        assert engine._remote_strategy.probe_health() is True
        assert ollama_stub.state.requests[-1][:2] == ("GET", "/api/tags")

    def test_unreachable_stub_health_is_false_and_generate_fails_cleanly(self):
        from distllm.backends.ollama_backend import (
            OllamaBackendAdapter,
            OllamaBackendConfig,
        )

        adapter = OllamaBackendAdapter(
            OllamaBackendConfig(base_url="http://127.0.0.1:1", timeout_s=0.5)
        )
        engine = InferenceEngine(model_name="llama3.2", remote_backend=adapter)
        assert engine._remote_strategy.probe_health() is False
        with pytest.raises(NetworkError):
            engine.generate("hi", 2, 0.0)
