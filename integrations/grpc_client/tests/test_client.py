"""Tests for distllm_grpc.client — explicit JSON-over-gRPC contract.

These tests run WITHOUT a live gRPC server: the channel is replaced with a
fake that records the full method path, serializer and deserializer and
round-trips JSON payloads.  They pin the contract documented in the module
docstring (paths, payload keys, streaming flag, JSON encoding) and the
explicit failure modes (UNIMPLEMENTED, non-JSON body, not connected).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from distllm_grpc.client import (
    CHAT_COMPLETION_PATH,
    CHAT_COMPLETION_STREAM_PATH,
    EMBEDDINGS_PATH,
    DistLLMGrpcClient,
    GrpcServerContractError,
)

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


# ---------------------------------------------------------------------------
# Fake grpc.aio channel
# ---------------------------------------------------------------------------


class FakeUnaryCall:
    def __init__(self, path, serializer, deserializer, handler):
        self.path = path
        self.serializer = serializer
        self.deserializer = deserializer
        self.handler = handler
        self.calls: list[tuple[object, dict]] = []

    async def __call__(self, payload, timeout=None):
        # Round-trip through the serializer so the test exercises the real
        # JSON encoding the client sends on the wire.
        raw_request = self.serializer(payload)
        self.calls.append((raw_request, {"timeout": timeout}))
        raw_response = self.handler(raw_request)
        return self.deserializer(raw_response)


class FakeStreamCall:
    def __init__(self, path, serializer, deserializer, handler):
        self.path = path
        self.serializer = serializer
        self.deserializer = deserializer
        self.handler = handler
        self.calls: list[tuple[object, dict]] = []

    def __call__(self, payload, timeout=None):
        raw_request = self.serializer(payload)
        self.calls.append((raw_request, {"timeout": timeout}))
        outer = self

        async def _gen():
            for raw_response in outer.handler(raw_request):
                yield outer.deserializer(raw_response)

        return _gen()


class FakeAioChannel:
    """Minimal stand-in for ``grpc.aio.Channel`` used by the client."""

    def __init__(self, unary_handler=None, stream_handler=None):
        self.unary_handler = unary_handler or (lambda req: b"{}")
        self.stream_handler = stream_handler or (lambda req: [])
        self.unary_calls: list[FakeUnaryCall] = []
        self.stream_calls: list[FakeStreamCall] = []
        self.closed = False

    def unary_unary(self, path, request_serializer, response_deserializer):
        call = FakeUnaryCall(path, request_serializer, response_deserializer, self.unary_handler)
        self.unary_calls.append(call)
        return call

    def unary_stream(self, path, request_serializer, response_deserializer):
        call = FakeStreamCall(path, request_serializer, response_deserializer, self.stream_handler)
        self.stream_calls.append(call)
        return call

    async def close(self):
        self.closed = True


def _connected_client(channel: FakeAioChannel) -> DistLLMGrpcClient:
    client = DistLLMGrpcClient(host="test-host", port=50051, timeout=5.0)
    client._channel = channel
    return client


# ---------------------------------------------------------------------------
# Import / contract surface
# ---------------------------------------------------------------------------


def test_import_has_no_proto_module_or_silent_fallback():
    """The client module must not reference a generated proto package."""
    import distllm_grpc.client as client_mod

    source = Path(client_mod.__file__).read_text(encoding="utf-8")
    assert "distllm_grpc.proto" not in source
    assert "inference_pb2" not in source
    assert "Falling back" not in source
    # No stub is ever constructed by the client.
    assert not hasattr(DistLLMGrpcClient(), "_stub")


def test_fresh_interpreter_import_works_without_proto(tmp_path):
    """Importing distllm_grpc.client works in a fresh interpreter, no fallback."""
    code = (
        "import sys; import distllm_grpc; from distllm_grpc.client import DistLLMGrpcClient; "
        "assert 'distllm_grpc.proto' not in sys.modules; "
        "print('OK')"
    )
    env = {"PYTHONPATH": str(SRC_DIR), **os.environ}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        cwd=str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "OK"


def test_connect_creates_channel_without_fallback_warning(caplog):
    """connect() builds the aio channel and logs no fallback warning."""

    async def _run():
        client = DistLLMGrpcClient(host="127.0.0.1", port=1)
        with caplog.at_level(logging.WARNING, logger="distllm_grpc"):
            await client.connect()
        try:
            assert client._channel is not None
            assert getattr(client._channel, "_stub", None) is None
            assert "falling back" not in caplog.text.lower()
            assert "stubs not found" not in caplog.text.lower()
        finally:
            await client.close()
        assert client._channel is None

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Chat completion
# ---------------------------------------------------------------------------


def test_chat_completion_uses_documented_path_and_payload():
    received = {}

    def handle(raw_request):
        received["body"] = json.loads(raw_request)
        return json.dumps(
            {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}
        ).encode("utf-8")

    channel = FakeAioChannel(unary_handler=handle)
    client = _connected_client(channel)

    messages = [{"role": "user", "content": "Hello!"}]
    response = asyncio.run(
        client.chat_completion(
            messages=messages, model="m", temperature=0.1, top_p=0.5, max_tokens=7
        )
    )

    assert channel.unary_calls[0].path == CHAT_COMPLETION_PATH
    assert CHAT_COMPLETION_PATH == "/distllm.InferenceService/ChatCompletion"
    assert received["body"] == {
        "model": "m",
        "messages": messages,
        "temperature": 0.1,
        "top_p": 0.5,
        "max_tokens": 7,
    }
    assert channel.unary_calls[0].calls[0][1]["timeout"] == 5.0
    assert response["choices"][0]["message"]["content"] == "hi"


def test_chat_completion_stream_uses_documented_path_and_stream_flag():
    received = {}

    def handle(raw_request):
        received["body"] = json.loads(raw_request)
        return [json.dumps({"delta": "a"}).encode(), json.dumps({"delta": "b"}).encode()]

    channel = FakeAioChannel(stream_handler=handle)
    client = _connected_client(channel)

    async def _collect():
        chunks = []
        async for chunk in client.chat_completion_stream(
            messages=[{"role": "user", "content": "x"}]
        ):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(_collect())

    assert channel.stream_calls[0].path == CHAT_COMPLETION_STREAM_PATH
    assert CHAT_COMPLETION_STREAM_PATH == "/distllm.InferenceService/ChatCompletionStream"
    assert received["body"]["stream"] is True
    assert [c["delta"] for c in chunks] == ["a", "b"]


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


def test_embeddings_uses_documented_path_and_payload():
    received = {}

    def handle(raw_request):
        received["body"] = json.loads(raw_request)
        return json.dumps([[0.1, 0.2], [0.3, 0.4]]).encode("utf-8")

    channel = FakeAioChannel(unary_handler=handle)
    client = _connected_client(channel)

    result = asyncio.run(client.embeddings(input=["a", "b"], model="emb"))

    assert channel.unary_calls[0].path == EMBEDDINGS_PATH
    assert EMBEDDINGS_PATH == "/distllm.InferenceService/Embeddings"
    assert received["body"] == {"model": "emb", "input": ["a", "b"]}
    assert result == [[0.1, 0.2], [0.3, 0.4]]


# ---------------------------------------------------------------------------
# Explicit failures (no silent fallback)
# ---------------------------------------------------------------------------


def _make_unimplemented_error():
    import grpc

    return grpc.aio.AioRpcError(
        grpc.StatusCode.UNIMPLEMENTED,
        grpc.aio.Metadata(),
        grpc.aio.Metadata(),
        "Method not found",
    )


def test_unimplemented_raises_contract_error_not_fallback():
    def handle(raw_request):
        raise _make_unimplemented_error()

    channel = FakeAioChannel(unary_handler=handle)
    client = _connected_client(channel)

    with pytest.raises(GrpcServerContractError) as excinfo:
        asyncio.run(client.chat_completion(messages=[{"role": "user", "content": "x"}]))

    msg = str(excinfo.value)
    assert "UNIMPLEMENTED" in msg
    assert "NodeService" in msg


def test_stream_unimplemented_raises_contract_error():
    def handle(raw_request):
        raise _make_unimplemented_error()

    channel = FakeAioChannel(stream_handler=handle)
    client = _connected_client(channel)

    async def _consume():
        async for _ in client.chat_completion_stream(messages=[{"role": "user", "content": "x"}]):
            pass

    with pytest.raises(GrpcServerContractError):
        asyncio.run(_consume())


def test_non_json_response_raises_contract_error():
    channel = FakeAioChannel(unary_handler=lambda raw: b"not-json\xff")
    client = _connected_client(channel)

    with pytest.raises(GrpcServerContractError) as excinfo:
        asyncio.run(client.embeddings(input=["x"]))
    assert "UTF-8 JSON" in str(excinfo.value)


def test_unconnected_client_raises_clear_error():
    client = DistLLMGrpcClient()
    with pytest.raises(RuntimeError, match="not connected"):
        asyncio.run(client.chat_completion(messages=[{"role": "user", "content": "x"}]))


def test_other_rpc_errors_propagate_unchanged():
    """Only UNIMPLEMENTED is translated; other gRPC errors keep their type."""
    import grpc

    err = grpc.aio.AioRpcError(
        grpc.StatusCode.UNAVAILABLE,
        grpc.aio.Metadata(),
        grpc.aio.Metadata(),
        "connection refused",
    )

    def handle(raw_request):
        raise err

    client = _connected_client(FakeAioChannel(unary_handler=handle))
    with pytest.raises(grpc.aio.AioRpcError) as excinfo:
        asyncio.run(client.embeddings(input=["x"]))
    assert excinfo.value is err


# ---------------------------------------------------------------------------
# Live wire check against a real in-process grpc.aio server (plaintext bytes)
# ---------------------------------------------------------------------------


def test_real_aio_server_roundtrip_with_json_contract():
    """The documented paths, serializer and deserializer work over real gRPC."""
    import grpc

    seen = {}

    async def chat_handler(request_bytes, context):
        seen["chat"] = json.loads(request_bytes.decode("utf-8"))
        return json.dumps({"ok": True}).encode("utf-8")

    async def embed_handler(request_bytes, context):
        seen["embed"] = json.loads(request_bytes.decode("utf-8"))
        return json.dumps([[1.0, 2.0]]).encode("utf-8")

    rpc_handlers = {
        "ChatCompletion": grpc.unary_unary_rpc_method_handler(
            chat_handler,
            request_deserializer=bytes,
            response_serializer=bytes,
        ),
        "Embeddings": grpc.unary_unary_rpc_method_handler(
            embed_handler,
            request_deserializer=bytes,
            response_serializer=bytes,
        ),
    }
    generic_handler = grpc.method_handlers_generic_handler("distllm.InferenceService", rpc_handlers)

    async def _run():
        server = grpc.aio.server()
        server.add_generic_rpc_handlers((generic_handler,))
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        try:
            async with DistLLMGrpcClient(host="127.0.0.1", port=port, timeout=5.0) as client:
                chat = await client.chat_completion(
                    messages=[{"role": "user", "content": "ping"}], model="m", max_tokens=3
                )
                emb = await client.embeddings(input=["x"], model="e")
            return chat, emb
        finally:
            await server.stop(0)

    chat, emb = asyncio.run(_run())
    assert chat == {"ok": True}
    assert emb == [[1.0, 2.0]]
    assert seen["chat"]["messages"] == [{"role": "user", "content": "ping"}]
    assert seen["chat"]["model"] == "m"
    assert seen["chat"]["max_tokens"] == 3
    assert seen["embed"] == {"model": "e", "input": ["x"]}


def test_real_aio_server_without_service_raises_contract_error():
    """A server that does not implement InferenceService yields the clear error."""
    import grpc

    async def _run():
        server = grpc.aio.server()
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        try:
            async with DistLLMGrpcClient(host="127.0.0.1", port=port, timeout=5.0) as client:
                with pytest.raises(GrpcServerContractError):
                    await client.chat_completion(messages=[{"role": "user", "content": "ping"}])
        finally:
            await server.stop(0)

    asyncio.run(_run())
