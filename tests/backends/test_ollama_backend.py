"""Tests for Ollama backend adapter."""
import httpx
import pytest
from distllm.backends.ollama_backend import OllamaBackendAdapter


class _StubAsyncPost:
    """Stub response with .json() and .raise_for_status().

    ``json()`` is synchronous to match real ``httpx.Response.json()``
    semantics (same convention as the TGI backend test stub).
    """
    def __init__(self, json_data=None):
        self._json = json_data or {"response": "Hello from Ollama"}

    def json(self):
        return self._json

    def raise_for_status(self):
        pass


class _StubAsyncClient:
    """Stub for httpx.AsyncClient used as async context manager."""
    def __init__(self, **kwargs):
        self._timeout = kwargs.get("timeout")

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def post(self, url, **kwargs):
        return _StubAsyncPost()

    async def stream(self, method, url, **kwargs):
        return _StubAsyncResponseStream()


class _StubAsyncResponseStream:
    """Stub for streaming response."""
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    async def aiter_lines(self):
        return
        yield  # pragma: no cover


class TestOllamaBackendAdapter:
    def test_config_defaults(self):
        adapter = OllamaBackendAdapter()
        assert adapter.config.base_url == "http://localhost:11434"

    @pytest.mark.asyncio
    async def test_generate(self, monkeypatch):
        monkeypatch.setattr(httpx, "AsyncClient", _StubAsyncClient)
        adapter = OllamaBackendAdapter()
        result = await adapter.generate("Hi")
        assert "Ollama" in result["text"]


class _RecordingAsyncClient:
    """httpx.AsyncClient stub that records the JSON payload of each request."""

    calls = []

    def __init__(self, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def post(self, url, **kwargs):
        _RecordingAsyncClient.calls.append(("post", url, kwargs.get("json")))
        return _StubAsyncPost()

    def stream(self, method, url, **kwargs):
        # Real httpx ``AsyncClient.stream()`` is a sync method returning an
        # async context manager (not a coroutine).
        _RecordingAsyncClient.calls.append(("stream", url, kwargs.get("json")))
        return _StubLinesStream()


class _StubLinesStream:
    """Streaming response stub yielding two Ollama JSON lines."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    async def aiter_lines(self):
        yield '{"response": "Hel"}'
        yield '{"response": "lo"}'


class TestOllamaMaxTokensAlias:
    @pytest.fixture(autouse=True)
    def _stub_and_reset(self, monkeypatch):
        _RecordingAsyncClient.calls = []
        monkeypatch.setattr(httpx, "AsyncClient", _RecordingAsyncClient)

    @pytest.mark.asyncio
    async def test_generate_accepts_protocol_max_tokens(self):
        adapter = OllamaBackendAdapter()
        result = await adapter.generate("Hi", max_tokens=7, temperature=0.1)
        assert result["text"] == "Hello from Ollama"
        kind, url, payload = _RecordingAsyncClient.calls[-1]
        assert kind == "post" and url.endswith("/api/generate")
        assert payload["options"]["num_predict"] == 7
        assert payload["options"]["temperature"] == 0.1

    @pytest.mark.asyncio
    async def test_generate_max_tokens_overrides_positional_max_new_tokens(self):
        adapter = OllamaBackendAdapter()
        await adapter.generate("Hi", 100, 0.2, max_tokens=3)
        payload = _RecordingAsyncClient.calls[-1][2]
        assert payload["options"]["num_predict"] == 3

    @pytest.mark.asyncio
    async def test_generate_positional_max_new_tokens_still_works(self):
        adapter = OllamaBackendAdapter()
        await adapter.generate("Hi", 42, 0.3)
        payload = _RecordingAsyncClient.calls[-1][2]
        assert payload["options"]["num_predict"] == 42
        assert payload["options"]["temperature"] == 0.3

    @pytest.mark.asyncio
    async def test_generate_stream_accepts_protocol_max_tokens(self):
        adapter = OllamaBackendAdapter()
        chunks = [c async for c in adapter.generate_stream("Hi", max_tokens=5)]
        assert chunks == ["Hel", "lo"]
        payload = _RecordingAsyncClient.calls[-1][2]
        assert payload["stream"] is True
        assert payload["options"]["num_predict"] == 5

    @pytest.mark.asyncio
    async def test_generate_stream_max_tokens_overrides_max_new_tokens(self):
        adapter = OllamaBackendAdapter()
        _ = [c async for c in adapter.generate_stream("Hi", 99, max_tokens=4)]
        payload = _RecordingAsyncClient.calls[-1][2]
        assert payload["options"]["num_predict"] == 4
