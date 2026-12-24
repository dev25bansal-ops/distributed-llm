"""gRPC client for DistLLM inference.

This package speaks an **explicit JSON-over-gRPC contract**.  There is no
protobuf definition for it: ``proto/node.proto`` (mirrored as
``src/distllm/dist/node.proto``) defines ``NodeService``, ``CoordinatorService``
and ``DraftModelService`` — low-level tensor/forward-pass/layer-weight RPCs
that take token ids or serialized tensors and return logits or hidden states.
The DistLLM server does not expose a chat-completion or embeddings RPC, and
``distllm.InferenceService`` does not exist on the server side.

Because no server-side protobuf defines chat/embeddings messages, this client
carries UTF-8 JSON bodies inside gRPC frames and does NOT ship or import
generated protobuf stubs.  The wire contract is:

Service name: ``distllm.InferenceService``

Unary / server-streaming methods are invoked through generic channel calls:

* ``/distllm.InferenceService/ChatCompletion`` — unary-unary
* ``/distllm.InferenceService/ChatCompletionStream`` — unary-stream
* ``/distllm.InferenceService/Embeddings`` — unary-unary

Request bodies (serialized with ``json.dumps(...).encode("utf-8")``):

``ChatCompletion``:
    ``{"model": str, "messages": [{"role": str, "content": str}, ...],
    "temperature": float, "top_p": float, "max_tokens": int}``

``ChatCompletionStream``:
    same as ``ChatCompletion`` plus ``"stream": true``; the server streams
    one JSON object per message on the gRPC stream.

``Embeddings``:
    ``{"model": str, "input": [str, ...]}``

Response bodies are UTF-8 JSON (``json.loads(...)``):
``ChatCompletion`` returns one JSON object; ``ChatCompletionStream`` yields one
JSON object per streamed message; ``Embeddings`` returns one JSON value
(typically a list of embedding vectors).

If the server does not implement these paths (gRPC ``UNIMPLEMENTED``) or
answers with bytes that are not UTF-8 JSON, the client raises
:class:`GrpcServerContractError` — it never silently switches to another
transport or protocol.

Usage::

    from distllm_grpc import DistLLMGrpcClient

    async with DistLLMGrpcClient(host="localhost", port=50051) as client:
        # Chat completion
        response = await client.chat_completion(
            messages=[{"role": "user", "content": "Hello!"}],
            model="distributed-llm",
        )
        print(response["choices"][0]["message"]["content"])

        # Streaming
        async for chunk in client.chat_completion_stream(
            messages=[{"role": "user", "content": "Tell me a story."}],
        ):
            print(chunk["delta"], end="", flush=True)

        # Embeddings
        embeddings = await client.embeddings(
            input=["Hello world", "Goodbye"],
            model="bge-large",
        )
        print(len(embeddings[0]))
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

logger = logging.getLogger("distllm_grpc")

SERVICE_NAME = "distllm.InferenceService"
CHAT_COMPLETION_PATH = f"/{SERVICE_NAME}/ChatCompletion"
CHAT_COMPLETION_STREAM_PATH = f"/{SERVICE_NAME}/ChatCompletionStream"
EMBEDDINGS_PATH = f"/{SERVICE_NAME}/Embeddings"


class GrpcServerContractError(RuntimeError):
    """The server does not speak the DistLLM JSON-over-gRPC contract.

    Raised when an ``/distllm.InferenceService/*`` call returns gRPC
    ``UNIMPLEMENTED`` or a response body is not valid UTF-8 JSON.  It is an
    explicit failure, not a fallback trigger.
    """


def _encode_json(payload: dict[str, Any]) -> bytes:
    """Serialize a request payload as UTF-8 JSON (gRPC request serializer)."""
    return json.dumps(payload).encode("utf-8")


def _decode_json(data: bytes) -> Any:
    """Deserialize a response body as UTF-8 JSON (gRPC response deserializer)."""
    try:
        return json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GrpcServerContractError(
            "Server answered with a body that is not UTF-8 JSON; the "
            f"{SERVICE_NAME} contract requires JSON response bodies "
            "(see distllm_grpc.client module docstring)."
        ) from exc


def _raise_if_unimplemented(path: str, exc: Exception) -> None:
    """Translate a gRPC UNIMPLEMENTED error into a clear contract error."""
    try:
        import grpc
    except ImportError:  # pragma: no cover - grpc is an install dependency
        return
    code = getattr(exc, "code", None)
    if not callable(code):
        return
    try:
        status = code()
    except Exception:  # pragma: no cover - defensive for non-gRPC errors
        return
    if status == grpc.StatusCode.UNIMPLEMENTED:
        raise GrpcServerContractError(
            f"{path} is not implemented by the server (gRPC UNIMPLEMENTED). "
            "This client speaks the JSON-over-gRPC contract documented in "
            "distllm_grpc.client. Note that DistLLM node servers expose "
            "distllm.NodeService (proto/node.proto), which has no chat or "
            "embeddings RPC; serving this client requires a gateway that "
            f"implements the {SERVICE_NAME} JSON methods."
        ) from exc


class DistLLMGrpcClient:
    """Async gRPC client for DistLLM.

    Uses ``grpcio`` for transport and the explicit JSON-over-gRPC contract
    documented in the module docstring.

    Parameters
    ----------
    host : str
        DistLLM gRPC host.
    port : int
        DistLLM gRPC port (default: 50051).
    timeout : float
        Request timeout in seconds.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 50051,
        timeout: float = 120.0,
    ):
        self.host = host
        self.port = port
        self.timeout = timeout
        self._channel: Any = None

    async def __aenter__(self) -> DistLLMGrpcClient:
        await self.connect()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def connect(self) -> None:
        """Establish the gRPC channel."""
        try:
            import grpc
        except ImportError as exc:
            raise ImportError(
                "grpcio is required for the gRPC client. Install with: pip install grpcio"
            ) from exc

        self._channel = grpc.aio.insecure_channel(
            f"{self.host}:{self.port}",
            options=[
                ("grpc.keepalive_time_ms", 30000),
                ("grpc.keepalive_timeout_ms", 10000),
                ("grpc.max_receive_message_length", 64 * 1024 * 1024),
            ],
        )

    async def close(self) -> None:
        if self._channel is not None:
            await self._channel.close()
            self._channel = None

    def _require_channel(self) -> Any:
        if self._channel is None:
            raise RuntimeError(
                "DistLLMGrpcClient is not connected. Call await client.connect() "
                "or use 'async with DistLLMGrpcClient(...) as client:'."
            )
        return self._channel

    async def _unary(self, path: str, payload: dict[str, Any]) -> Any:
        """Invoke a unary-unary JSON method and return the decoded response."""
        channel = self._require_channel()
        call = channel.unary_unary(
            path,
            request_serializer=_encode_json,
            response_deserializer=_decode_json,
        )
        try:
            return await call(payload, timeout=self.timeout)
        except Exception as exc:
            _raise_if_unimplemented(path, exc)
            raise

    async def _server_stream(self, path: str, payload: dict[str, Any]) -> AsyncIterator[Any]:
        """Invoke a unary-stream JSON method and yield decoded responses."""
        channel = self._require_channel()
        call = channel.unary_stream(
            path,
            request_serializer=_encode_json,
            response_deserializer=_decode_json,
        )
        try:
            async for chunk in call(payload, timeout=self.timeout):
                yield chunk
        except Exception as exc:
            _raise_if_unimplemented(path, exc)
            raise

    # ------------------------------------------------------------------
    # Chat completion
    # ------------------------------------------------------------------

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        model: str = "distributed-llm",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 256,
        **kwargs: Any,
    ) -> Any:
        """Chat completion via the JSON-over-gRPC contract."""
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        return await self._unary(CHAT_COMPLETION_PATH, payload)

    async def chat_completion_stream(
        self,
        messages: list[dict[str, str]],
        model: str = "distributed-llm",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 256,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        """Streaming chat completion via the JSON-over-gRPC contract."""
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": True,
        }
        async for chunk in self._server_stream(CHAT_COMPLETION_STREAM_PATH, payload):
            yield chunk

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    async def embeddings(
        self,
        input: list[str],
        model: str = "distributed-llm",
        **kwargs: Any,
    ) -> list[list[float]]:
        """Generate embeddings via the JSON-over-gRPC contract."""
        payload = {"model": model, "input": input}
        return await self._unary(EMBEDDINGS_PATH, payload)
