"""Tests for TGI backend adapter."""
import httpx
import pytest
from distllm.backends.tgi_backend import TGIBackendAdapter, TGIBackendConfig


class _StubPostResponse:
    """Stub for httpx response with .json(), .raise_for_status()."""
    def __init__(self, json_data=None):
        self._json = json_data or {"generated_text": "Hello"}

    def json(self):
        return self._json

    def raise_for_status(self):
        pass


class _StubAsyncClient:
    """Stub for httpx.AsyncClient used as async context manager."""
    def __init__(self, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def post(self, url, **kwargs):
        return _StubPostResponse()

    async def stream(self, method, url, **kwargs):
        return _StubStreamResponse()


class _StubStreamResponse:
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


class TestTGIBackendAdapter:
    def test_config_defaults(self):
        adapter = TGIBackendAdapter()
        assert adapter.config.base_url == "http://localhost:8080"

    @pytest.mark.asyncio
    async def test_generate(self, monkeypatch):
        monkeypatch.setattr(httpx, "AsyncClient", _StubAsyncClient)
        adapter = TGIBackendAdapter()
        result = await adapter.generate("Hi")
        assert result["text"] == "Hello"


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
        return _StubPostResponse()

    def stream(self, method, url, **kwargs):
        # Real httpx ``AsyncClient.stream()`` is a sync method returning an
        # async context manager (not a coroutine).
        _RecordingAsyncClient.calls.append(("stream", url, kwargs.get("json")))
        return _StubLinesStream()


class _StubLinesStream:
    """Streaming response stub yielding two TGI SSE lines."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    async def aiter_lines(self):
        yield 'data: {"token": {"text": "Hel"}}'
        yield 'data: {"token": {"text": "lo"}}'


class TestTGIMaxTokensAlias:
    @pytest.fixture(autouse=True)
    def _stub_and_reset(self, monkeypatch):
        _RecordingAsyncClient.calls = []
        monkeypatch.setattr(httpx, "AsyncClient", _RecordingAsyncClient)

    @pytest.mark.asyncio
    async def test_generate_accepts_protocol_max_tokens(self):
        adapter = TGIBackendAdapter()
        result = await adapter.generate("Hi", max_tokens=7, temperature=0.1)
        assert result["text"] == "Hello"
        kind, url, payload = _RecordingAsyncClient.calls[-1]
        assert kind == "post" and url.endswith("/generate")
        assert payload["parameters"]["max_new_tokens"] == 7
        assert payload["parameters"]["temperature"] == 0.1

    @pytest.mark.asyncio
    async def test_generate_max_tokens_overrides_max_new_tokens(self):
        adapter = TGIBackendAdapter()
        await adapter.generate("Hi", 100, max_tokens=3)
        payload = _RecordingAsyncClient.calls[-1][2]
        assert payload["parameters"]["max_new_tokens"] == 3

    @pytest.mark.asyncio
    async def test_generate_positional_max_new_tokens_still_works(self):
        adapter = TGIBackendAdapter()
        await adapter.generate("Hi", 42, 0.3)
        payload = _RecordingAsyncClient.calls[-1][2]
        assert payload["parameters"]["max_new_tokens"] == 42
        assert payload["parameters"]["temperature"] == 0.3

    @pytest.mark.asyncio
    async def test_generate_stream_accepts_protocol_max_tokens(self):
        adapter = TGIBackendAdapter()
        chunks = [c async for c in adapter.generate_stream("Hi", max_tokens=5)]
        assert chunks == ["Hel", "lo"]
        payload = _RecordingAsyncClient.calls[-1][2]
        assert payload["parameters"]["max_new_tokens"] == 5

    @pytest.mark.asyncio
    async def test_generate_stream_max_tokens_overrides_max_new_tokens(self):
        adapter = TGIBackendAdapter()
        _ = [c async for c in adapter.generate_stream("Hi", 99, max_tokens=4)]
        payload = _RecordingAsyncClient.calls[-1][2]
        assert payload["parameters"]["max_new_tokens"] == 4
