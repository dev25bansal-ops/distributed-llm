"""DistLLM SDK client for Distributed LLM API.

Fully rewritten with:
- Native sync and async clients (no wrapping)
- Embeddings, batch, audio, image, moderation, files, fine-tuning methods
- Sync streaming via yield from httpx.stream()
- Automatic retry with configurable exponential backoff
- Connection pool config (max connections, keepalive)
- Per-call timeout override
- Typed dataclass responses
- Usage tracking (tokens/sec, cost estimation)
"""

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from distllm.constants import DEFAULT_HTTP_TIMEOUT
from distllm.sdk.circuit_breaker import CircuitBreaker, CircuitBreakerConfig, CircuitBreakerError
from distllm.sdk.streaming import parse_sse_stream_async, parse_sse_stream_sync
from distllm.sdk.transport import (
    RetryConfig,
    _compute_delay,
    _enum_value,
    _map_http_error,
    _parse_cost_headers,
)
from distllm.sdk.types import (
    BatchCancelResult,
    BatchItemResult,
    BatchJob,
    BatchList,
    CallStats,
    ChatChoice,
    ChatCompletionResponse,
    ClientStats,
    CompletionChoice,
    CompletionResponse,
    EmbeddingObject,
    EmbeddingResponse,
    FileInfo,
    FineTuningJob,
    ImageGenerationResponse,
    ImageObject,
    ModelInfo,
    ModelList,
    ModerationResponse,
    ModerationResult,
    SpeechResponse,
    TranscriptionResponse,
    UnsupportedEndpointError,
    UsageInfo,
)
from distllm.sdk.types import (
    ChatMessage as DataChatMessage,
)


@dataclass
class PoolConfig:
    """Connection pool configuration."""
    max_connections: int = 100
    max_keepalive_connections: int = 20
    keepalive_expiry: float = 5.0


def _parse_usage(data: dict) -> UsageInfo | None:
    """Parse usage dict from API response into UsageInfo."""
    raw = data.get("usage")
    if not raw:
        return None
    gen_time = data.get("generation_time")
    completion_tokens = raw.get("completion_tokens", raw.get("total_tokens", 0))
    tps = (completion_tokens / gen_time) if gen_time and gen_time > 0 else 0.0
    return UsageInfo(
        prompt_tokens=raw.get("prompt_tokens", 0),
        completion_tokens=completion_tokens,
        total_tokens=raw.get("total_tokens", 0),
        tokens_per_second=tps,
        cost_usd=raw.get("cost_usd", 0.0),
        gpu_time_seconds=raw.get("gpu_time_seconds", 0.0),
        savings_vs_cloud_usd=raw.get("savings_vs_cloud_usd", 0.0),
        ttft_ms=raw.get("ttft_ms", 0.0),
    )


class _BaseClient:
    """Shared implementation of the Distributed LLM API client."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT,
        retry: RetryConfig | None = None,
        pool: PoolConfig | None = None,
        circuit_breaker: CircuitBreakerConfig | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout
        self._retry = retry or RetryConfig()
        self._pool = pool or PoolConfig()
        self._stats = ClientStats()
        self._max_call_log_size = int(os.environ.get("DISTLLM_SDK_MAX_CALL_LOG", "1000"))
        self._circuit_breaker = CircuitBreaker(circuit_breaker) if circuit_breaker is not None else None

    @property
    def stats(self) -> ClientStats:
        """Return aggregate usage statistics."""
        return self._stats

    def reset_stats(self):
        """Reset usage statistics."""
        self._stats = ClientStats()

    @property
    def circuit_breaker(self) -> CircuitBreaker | None:
        """Return the circuit breaker instance, if configured."""
        return self._circuit_breaker

    def _build_headers(self, api_key: str | None = None) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        key = api_key or self._api_key
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    @staticmethod
    def _build_chat_payload(
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
        stream: bool,
        response_format: dict | None = None,
        adapter: str | None = None,
        logprobs: dict | None = None,
        include_usage: bool = False,
        tools: list[dict] | None = None,
        federation_strategy: str | None = None,
        preferred_regions: list[str] | None = None,
        spillover_enabled: bool | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if response_format:
            payload["response_format"] = response_format
        if adapter:
            payload["adapter"] = adapter
        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = logprobs.get("top_n", 1)
        if include_usage:
            payload["stream_options"] = {"include_usage": True}
        if tools:
            payload["tools"] = tools
        if federation_strategy:
            payload["federation_strategy"] = federation_strategy
        if preferred_regions:
            payload["preferred_regions"] = preferred_regions
        if spillover_enabled is not None:
            payload["spillover_enabled"] = spillover_enabled
        return payload

    # ---- Public API methods (common to sync and async) ----

    async def _embeddings_async(self, input: str | list[str], model: str = "distributed-llm", **kwargs) -> EmbeddingResponse:
        payload = {"model": model, "input": input, **kwargs}
        data = await self._request("POST", "/v1/embeddings", json=payload)
        objects = [EmbeddingObject(index=e["index"], embedding=e["embedding"]) for e in data.get("data", [])]
        return EmbeddingResponse(model=data.get("model", model), data=objects, usage=_parse_usage(data))

    def _embeddings_sync(self, input: str | list[str], model: str = "distributed-llm", **kwargs) -> EmbeddingResponse:
        payload = {"model": model, "input": input, **kwargs}
        data = self._request("POST", "/v1/embeddings", json=payload)
        objects = [EmbeddingObject(index=e["index"], embedding=e["embedding"]) for e in data.get("data", [])]
        return EmbeddingResponse(model=data.get("model", model), data=objects, usage=_parse_usage(data))

    async def _batch_submit_async(
        self,
        items: list[dict],
        *,
        webhook_url: str | None = None,
        webhook_token: str | None = None,
        item_timeout: float | None = None,
    ) -> BatchJob:
        payload: dict[str, Any] = {"items": [self._batch_item(it) for it in items]}
        if webhook_url:
            payload["webhook_url"] = webhook_url
        if webhook_token:
            payload["webhook_token"] = webhook_token
        if item_timeout is not None:
            payload["item_timeout"] = item_timeout
        # /v1/batch is the synchronous legacy route; /v1/batch/submit returns
        # a batch_id immediately and processes in the background, which is the
        # behaviour this method promises.
        data = await self._request("POST", "/v1/batch/submit", json=payload)
        return self._parse_batch(data)

    def _batch_submit_sync(
        self,
        items: list[dict],
        *,
        webhook_url: str | None = None,
        webhook_token: str | None = None,
        item_timeout: float | None = None,
    ) -> BatchJob:
        payload: dict[str, Any] = {"items": [self._batch_item(it) for it in items]}
        if webhook_url:
            payload["webhook_url"] = webhook_url
        if webhook_token:
            payload["webhook_token"] = webhook_token
        if item_timeout is not None:
            payload["item_timeout"] = item_timeout
        data = self._request("POST", "/v1/batch/submit", json=payload)
        return self._parse_batch(data)

    async def _batch_get_async(
        self,
        batch_id: str | None = None,
    ) -> BatchJob:
        if batch_id:
            data = await self._request("GET", f"/v1/batch/{batch_id}/status")
            return self._parse_batch(data)
        # /v1/batch has no GET: the router mounts a legacy sync POST, a
        # /submit, and /{id}/{status,stream,cancel}. There is no list route.
        raise UnsupportedEndpointError(
            "get_batch", "/v1/batch",
            "there is no batch-list endpoint; batches are tracked in memory "
            "and addressed only by the id returned from submit_batch()",
        )

    def _batch_get_sync(
        self,
        batch_id: str | None = None,
    ) -> BatchJob:
        if batch_id:
            data = self._request("GET", f"/v1/batch/{batch_id}/status")
            return self._parse_batch(data)
        raise UnsupportedEndpointError(
            "get_batch", "/v1/batch",
            "there is no batch-list endpoint; batches are tracked in memory "
            "and addressed only by the id returned from submit_batch()",
        )

    async def _batch_cancel_async(self, batch_id: str) -> BatchCancelResult:
        data = await self._request("POST", f"/v1/batch/{batch_id}/cancel")
        return self._parse_batch_cancel(data)

    def _batch_cancel_sync(self, batch_id: str) -> BatchCancelResult:
        data = self._request("POST", f"/v1/batch/{batch_id}/cancel")
        return self._parse_batch_cancel(data)

    async def _moderations_async(self, input: str | list[str], model: str = "distributed-llm") -> ModerationResponse:
        # The server deliberately does not mount routes/moderation.py: content
        # moderation runs inline in ContentModerationMiddleware. Sending this
        # request would 404, so say why instead.
        raise UnsupportedEndpointError(
            "moderations", "/v1/moderations",
            "moderation is enforced inline by ContentModerationMiddleware "
            "(set DISTLLM_MODERATION=1), not at this route",
        )

    def _moderations_sync(self, input: str | list[str], model: str = "distributed-llm") -> ModerationResponse:
        raise UnsupportedEndpointError(
            "moderations", "/v1/moderations",
            "moderation is enforced inline by ContentModerationMiddleware "
            "(set DISTLLM_MODERATION=1), not at this route",
        )

    async def _transcribe_async(
        self,
        file_path: str,
        model: str = "whisper-1",
        response_format: str = "json",
        language: str | None = None,
        temperature: float = 0.0,
    ) -> TranscriptionResponse:
        raise UnsupportedEndpointError(
            "transcribe", "/v1/audio/transcriptions",
            "this server has no audio subsystem",
        )

    def _transcribe_sync(
        self,
        file_path: str,
        model: str = "whisper-1",
        response_format: str = "json",
        language: str | None = None,
        temperature: float = 0.0,
    ) -> TranscriptionResponse:
        raise UnsupportedEndpointError(
            "transcribe", "/v1/audio/transcriptions",
            "this server has no audio subsystem",
        )

    async def _speech_async(
        self,
        input: str,
        model: str = "tts-1",
        voice: str = "alloy",
        response_format: str = "mp3",
        speed: float = 1.0,
    ) -> SpeechResponse:
        raise UnsupportedEndpointError(
            "speech", "/v1/audio/speech",
            "this server has no speech-synthesis subsystem",
        )

    def _speech_sync(
        self,
        input: str,
        model: str = "tts-1",
        voice: str = "alloy",
        response_format: str = "mp3",
        speed: float = 1.0,
    ) -> SpeechResponse:
        raise UnsupportedEndpointError(
            "speech", "/v1/audio/speech",
            "this server has no speech-synthesis subsystem",
        )

    async def _images_generate_async(
        self,
        prompt: str,
        model: str = "distributed-llm",
        n: int = 1,
        size: str = "1024x1024",
        response_format: str = "url",
        quality: str = "standard",
        style: str | None = None,
    ) -> ImageGenerationResponse:
        raise UnsupportedEndpointError(
            "images", "/v1/images/generations",
            "this server has no image-generation subsystem",
        )

    def _images_generate_sync(
        self,
        prompt: str,
        model: str = "distributed-llm",
        n: int = 1,
        size: str = "1024x1024",
        response_format: str = "url",
        quality: str = "standard",
        style: str | None = None,
    ) -> ImageGenerationResponse:
        raise UnsupportedEndpointError(
            "images", "/v1/images/generations",
            "this server has no image-generation subsystem",
        )

    async def _files_upload_async(self, file_path: str, purpose: str = "fine-tune") -> FileInfo:
        path = Path(file_path)
        with open(path, "rb") as f:
            files = {"file": (path.name, f)}
            data = await self._request("POST", "/v1/files", data={"purpose": purpose}, files=files)
        return FileInfo(id=data["id"], filename=data["filename"], purpose=data["purpose"], bytes=data["bytes"], created_at=data["created_at"])

    def _files_upload_sync(self, file_path: str, purpose: str = "fine-tune") -> FileInfo:
        path = Path(file_path)
        with open(path, "rb") as f:
            files = {"file": (path.name, f)}
            data = self._request("POST", "/v1/files", data={"purpose": purpose}, files=files)
        return FileInfo(id=data["id"], filename=data["filename"], purpose=data["purpose"], bytes=data["bytes"], created_at=data["created_at"])

    async def _files_list_async(self) -> list[FileInfo]:
        data = await self._request("GET", "/v1/files")
        return [FileInfo(id=f["id"], filename=f["filename"], purpose=f["purpose"], bytes=f["bytes"], created_at=f["created_at"]) for f in data.get("data", [])]

    def _files_list_sync(self) -> list[FileInfo]:
        data = self._request("GET", "/v1/files")
        return [FileInfo(id=f["id"], filename=f["filename"], purpose=f["purpose"], bytes=f["bytes"], created_at=f["created_at"]) for f in data.get("data", [])]

    async def _files_delete_async(self, file_id: str) -> bool:
        data = await self._request("DELETE", f"/v1/files/{file_id}")
        return data.get("deleted", False)

    def _files_delete_sync(self, file_id: str) -> bool:
        data = self._request("DELETE", f"/v1/files/{file_id}")
        return data.get("deleted", False)

    async def _fine_tuning_create_async(
        self,
        training_file: str,
        model: str = "distributed-llm",
        validation_file: str | None = None,
        hyperparameters: dict | None = None,
        suffix: str | None = None,
    ) -> FineTuningJob:
        payload = {"training_file": training_file, "model": model}
        if validation_file:
            payload["validation_file"] = validation_file
        if hyperparameters:
            payload["hyperparameters"] = hyperparameters
        if suffix:
            payload["suffix"] = suffix
        data = await self._request("POST", "/v1/fine_tuning/jobs", json=payload)
        return self._parse_fine_tuning(data)

    def _fine_tuning_create_sync(
        self,
        training_file: str,
        model: str = "distributed-llm",
        validation_file: str | None = None,
        hyperparameters: dict | None = None,
        suffix: str | None = None,
    ) -> FineTuningJob:
        payload = {"training_file": training_file, "model": model}
        if validation_file:
            payload["validation_file"] = validation_file
        if hyperparameters:
            payload["hyperparameters"] = hyperparameters
        if suffix:
            payload["suffix"] = suffix
        data = self._request("POST", "/v1/fine_tuning/jobs", json=payload)
        return self._parse_fine_tuning(data)

    async def _fine_tuning_list_async(self) -> list[FineTuningJob]:
        data = await self._request("GET", "/v1/fine_tuning/jobs")
        return [self._parse_fine_tuning(j) for j in data.get("data", [])]

    def _fine_tuning_list_sync(self) -> list[FineTuningJob]:
        data = self._request("GET", "/v1/fine_tuning/jobs")
        return [self._parse_fine_tuning(j) for j in data.get("data", [])]

    async def _fine_tuning_cancel_async(self, job_id: str) -> FineTuningJob:
        data = await self._request("POST", f"/v1/fine_tuning/jobs/{job_id}/cancel")
        return self._parse_fine_tuning(data)

    def _fine_tuning_cancel_sync(self, job_id: str) -> FineTuningJob:
        data = self._request("POST", f"/v1/fine_tuning/jobs/{job_id}/cancel")
        return self._parse_fine_tuning(data)

    @staticmethod
    def _batch_item(item: dict | Any) -> dict:
        """Normalise a batch item (dict or BatchItem-like object) for the wire."""
        if isinstance(item, dict):
            out = {"prompt": item["prompt"]}
            if item.get("request_id"):
                out["request_id"] = item["request_id"]
            if "max_tokens" in item:
                out["max_tokens"] = item["max_tokens"]
            if "temperature" in item:
                out["temperature"] = item["temperature"]
            return out
        out = {"prompt": item.prompt}
        if getattr(item, "request_id", ""):
            out["request_id"] = item.request_id
        if hasattr(item, "max_tokens"):
            out["max_tokens"] = item.max_tokens
        if hasattr(item, "temperature"):
            out["temperature"] = item.temperature
        return out

    @staticmethod
    def _parse_batch(data: dict) -> BatchJob:
        """Parse the batch shape `/v1/batch*` actually returns.

        The routes predate the OpenAI batch API and use `batch_id`, with no
        input/output file ids (items are submitted inline in the request body,
        not by file). Reading OpenAI's field names turned every response into
        a KeyError on `id`.

        Also parses the OpenAI-shaped fields when present so responses from
        either shape are accepted, and per-item results when the status route
        returns them.
        """
        batch_id = data.get("id") or data.get("batch_id")
        if batch_id is None:
            raise ValueError(f"batch response has neither 'id' nor 'batch_id': {data!r}")
        items = [
            BatchItemResult(
                request_id=i.get("request_id", ""),
                prompt=i.get("prompt", ""),
                max_tokens=i.get("max_tokens", 0),
                temperature=i.get("temperature", 0.0),
                status=_enum_value(i.get("status", "")),
                result=i.get("result"),
                error=i.get("error"),
                cost=i.get("cost", 0.0),
                started_at=i.get("started_at"),
                completed_at=i.get("completed_at"),
            )
            for i in data.get("items", [])
        ]
        created_at = data.get("created_at", 0)
        if isinstance(created_at, float) and created_at.is_integer():
            created_at = int(created_at)
        return BatchJob(
            id=batch_id,
            status=_enum_value(data.get("status", "")),
            input_file_id=data.get("input_file_id", ""),
            created_at=created_at,
            completed_at=data.get("completed_at"),
            output_file_id=data.get("output_file_id"),
            error_file_id=data.get("error_file_id"),
            request_counts=data.get("request_counts"),
            total_items=data.get("total_items", 0),
            message=data.get("message", ""),
            pending=data.get("pending", 0),
            running=data.get("running", 0),
            completed=data.get("completed", 0),
            failed=data.get("failed", 0),
            timed_out=data.get("timed_out", 0),
            cancelled=data.get("cancelled", 0),
            total_cost=data.get("total_cost", 0.0),
            items=items,
        )

    @staticmethod
    def _parse_batch_cancel(data: dict) -> BatchCancelResult:
        return BatchCancelResult(
            batch_id=data.get("batch_id", ""),
            status=_enum_value(data.get("status", "")),
            cancelled_items=data.get("cancelled_items", 0),
            message=data.get("message", ""),
        )

    @staticmethod
    def _parse_fine_tuning(data: dict) -> FineTuningJob:
        return FineTuningJob(
            id=data["id"],
            status=data["status"],
            model=data.get("model", ""),
            training_file=data.get("training_file", ""),
            created_at=data.get("created_at", 0),
            finished_at=data.get("finished_at"),
            result_file=data.get("result_file"),
            error=data.get("error"),
        )


class DistLLMClient(_BaseClient):
    """Async client for the Distributed LLM API.

    Usage:
        async with DistLLMClient() as client:
            response = await client.chat_completions(
                messages=[{"role": "user", "content": "Hello"}]
            )

    Features:
        - Automatic retry with exponential backoff
        - Connection pool config
        - Per-call timeout override
        - Typed dataclass responses
        - Usage tracking
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT,
        retry: RetryConfig | None = None,
        pool: PoolConfig | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        super().__init__(base_url, api_key, timeout, retry, pool)
        limits = httpx.Limits(
            max_connections=self._pool.max_connections,
            max_keepalive_connections=self._pool.max_keepalive_connections,
            keepalive_expiry=self._pool.keepalive_expiry,
        )
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._build_headers(self._api_key),
            timeout=httpx.Timeout(self._timeout),
            limits=limits,
            transport=transport,
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()

    async def close(self):
        await self._client.aclose()

    # ---- Chat ----

    async def chat_completions(
        self,
        messages: list[dict[str, str]],
        model: str = "distributed-llm",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 256,
        stream: bool = False,
        response_format: dict | None = None,
        adapter: str | None = None,
        logprobs: dict | None = None,
        include_usage: bool = False,
        timeout: float | None = None,
        tools: list[dict] | None = None,
        federation_strategy: str | None = None,
        preferred_regions: list[str] | None = None,
        spillover_enabled: bool | None = None,
    ) -> ChatCompletionResponse:
        """Generate a chat completion."""
        payload = self._build_chat_payload(
            messages, model, temperature, top_p, max_tokens, stream, response_format, adapter, logprobs, include_usage,
            tools=tools, federation_strategy=federation_strategy,
            preferred_regions=preferred_regions, spillover_enabled=spillover_enabled,
        )
        start = time.time()
        data = await self._request("POST", "/v1/chat/completions", json=payload, timeout=timeout)
        choices = [
            ChatChoice(
                index=c.get("index", 0),
                message=DataChatMessage(role=c["message"]["role"], content=c["message"]["content"]) if c.get("message") else None,
                finish_reason=c.get("finish_reason"),
            )
            for c in data.get("choices", [])
        ]
        elapsed = time.time() - start
        resp = ChatCompletionResponse(
            id=data["id"], model=data.get("model", model), choices=choices,
            created=data.get("created", 0), usage=_parse_usage(data), generation_time=elapsed,
        )
        self._record_call("chat_completions", elapsed, resp.usage)
        return resp

    async def chat_completions_stream(
        self,
        messages: list[dict[str, str]],
        model: str = "distributed-llm",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 256,
        response_format: dict | None = None,
        adapter: str | None = None,
        logprobs: dict | None = None,
        include_usage: bool = False,
        timeout: float | None = None,
        tools: list[dict] | None = None,
        federation_strategy: str | None = None,
        preferred_regions: list[str] | None = None,
        spillover_enabled: bool | None = None,
    ) -> AsyncIterator[str]:
        """Stream chat completions as an async generator."""
        payload = self._build_chat_payload(
            messages, model, temperature, top_p, max_tokens, True, response_format, adapter, logprobs, include_usage,
            tools=tools, federation_strategy=federation_strategy,
            preferred_regions=preferred_regions, spillover_enabled=spillover_enabled,
        )
        kw = {}
        if timeout:
            kw["timeout"] = timeout
        async with self._client.stream("POST", "/v1/chat/completions", json=payload, **kw) as response:
            response.raise_for_status()
            async for event in parse_sse_stream_async(response):
                if "choices" in event and event["choices"]:
                    delta = event["choices"][0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        yield content

    # ---- Completions ----

    async def completions(
        self,
        prompt: str,
        model: str = "distributed-llm",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 256,
        timeout: float | None = None,
    ) -> CompletionResponse:
        """Generate a text completion."""
        payload = {
            "model": model, "prompt": prompt,
            "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens,
        }
        start = time.time()
        data = await self._request("POST", "/v1/completions", json=payload, timeout=timeout)
        choices = [CompletionChoice(index=c.get("index", 0), text=c.get("text", ""), finish_reason=c.get("finish_reason")) for c in data.get("choices", [])]
        elapsed = time.time() - start
        resp = CompletionResponse(
            id=data["id"], model=data.get("model", model), choices=choices,
            created=data.get("created", 0), usage=_parse_usage(data), generation_time=elapsed,
        )
        self._record_call("completions", elapsed, resp.usage)
        return resp

    async def completions_stream(
        self,
        prompt: str,
        model: str = "distributed-llm",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 256,
        stop: list[str] | None = None,
        timeout: float | None = None,
        tools: list[dict] | None = None,
        federation_strategy: str | None = None,
        preferred_regions: list[str] | None = None,
        spillover_enabled: bool | None = None,
    ) -> AsyncIterator[str]:
        """Stream text-completion deltas from ``/v1/completions`` (async).

        F-005: framework adapters called ``completions_stream`` which did not
        exist on the SDK. Streaming is implicit — no ``stream`` argument.
        """
        payload: dict[str, Any] = {
            "model": model, "prompt": prompt,
            "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens,
            "stream": True,
        }
        if stop:
            payload["stop"] = stop
        if tools:
            payload["tools"] = tools
        if federation_strategy:
            payload["federation_strategy"] = federation_strategy
        if preferred_regions:
            payload["preferred_regions"] = preferred_regions
        if spillover_enabled is not None:
            payload["spillover_enabled"] = spillover_enabled
        kw = {}
        if timeout:
            kw["timeout"] = timeout
        async with self._client.stream("POST", "/v1/completions", json=payload, **kw) as response:
            response.raise_for_status()
            async for event in parse_sse_stream_async(response):
                if "choices" in event and event["choices"]:
                    choice = event["choices"][0]
                    text = choice.get("text")
                    if not text:
                        text = choice.get("delta", {}).get("text")
                    if text:
                        yield text

    # ---- Models ----

    async def list_models(self) -> ModelList:
        """List available models."""
        data = await self._request("GET", "/v1/models")
        return ModelList(data=[ModelInfo(id=m["id"], owned_by=m.get("owned_by", "distributed-llm")) for m in data.get("data", [])])

    async def health_check(self) -> dict:
        """Check API server health."""
        return await self._request("GET", "/health")

    # ---- Embeddings ----

    async def embeddings(
        self,
        input: str | list[str],
        model: str = "distributed-llm",
        encoding_format: str = "float",
        timeout: float | None = None,
    ) -> EmbeddingResponse:
        """Create embeddings for input text."""
        return await self._embeddings_async(input, model, encoding_format=encoding_format)

    # ---- Batch ----

    async def submit_batch(
        self,
        items: list[dict],
        *,
        webhook_url: str | None = None,
        webhook_token: str | None = None,
        item_timeout: float | None = None,
    ) -> BatchJob:
        """Submit a background batch of prompts.

        Each item is ``{"prompt": str, "request_id": str = "",
        "max_tokens": int = 128, "temperature": float = 0.7}``. Returns a job
        whose ``id`` can be polled with :meth:`get_batch`.

        This is not OpenAI's file-based batch API: DistLLM takes the prompts
        inline and does not use uploaded input/output files.
        """
        return await self._batch_submit_async(
            items, webhook_url=webhook_url, webhook_token=webhook_token,
            item_timeout=item_timeout,
        )

    async def get_batch(self, batch_id: str | None = None) -> BatchJob:
        """Get a batch job by ID.

        There is no batch-list endpoint; calling without an id raises
        :class:`UnsupportedEndpointError`.
        """
        return await self._batch_get_async(batch_id)

    async def cancel_batch(self, batch_id: str) -> BatchCancelResult:
        """Cancel a batch job."""
        return await self._batch_cancel_async(batch_id)

    # ---- Moderations ----

    async def moderations(
        self,
        input: str | list[str],
        model: str = "distributed-llm",
    ) -> ModerationResponse:
        """Moderate input text."""
        return await self._moderations_async(input, model)

    # ---- Audio ----

    async def transcribe(
        self,
        file_path: str,
        model: str = "whisper-1",
        response_format: str = "json",
        language: str | None = None,
        temperature: float = 0.0,
    ) -> TranscriptionResponse:
        """Transcribe audio file."""
        return await self._transcribe_async(file_path, model, response_format, language, temperature)

    async def speech(
        self,
        input: str,
        model: str = "tts-1",
        voice: str = "alloy",
        response_format: str = "mp3",
        speed: float = 1.0,
    ) -> SpeechResponse:
        """Generate speech from text."""
        return await self._speech_async(input, model, voice, response_format, speed)

    # ---- Images ----

    async def generate_images(
        self,
        prompt: str,
        model: str = "distributed-llm",
        n: int = 1,
        size: str = "1024x1024",
        response_format: str = "url",
        quality: str = "standard",
        style: str | None = None,
    ) -> ImageGenerationResponse:
        """Generate images from prompt."""
        return await self._images_generate_async(prompt, model, n, size, response_format, quality, style)

    # ---- Files ----

    async def upload_file(self, file_path: str, purpose: str = "fine-tune") -> FileInfo:
        """Upload a file."""
        return await self._files_upload_async(file_path, purpose)

    async def list_files(self) -> list[FileInfo]:
        """List uploaded files."""
        return await self._files_list_async()

    async def delete_file(self, file_id: str) -> bool:
        """Delete a file."""
        return await self._files_delete_async(file_id)

    # ---- Fine-tuning ----

    async def create_fine_tuning(
        self,
        training_file: str,
        model: str = "distributed-llm",
        validation_file: str | None = None,
        hyperparameters: dict | None = None,
        suffix: str | None = None,
    ) -> FineTuningJob:
        """Create a fine-tuning job."""
        return await self._fine_tuning_create_async(training_file, model, validation_file, hyperparameters, suffix)

    async def list_fine_tuning(self) -> list[FineTuningJob]:
        """List fine-tuning jobs."""
        return await self._fine_tuning_list_async()

    async def cancel_fine_tuning(self, job_id: str) -> FineTuningJob:
        """Cancel a fine-tuning job."""
        return await self._fine_tuning_cancel_async(job_id)

    # ---- Internal ----

    def _record_call(self, endpoint: str, latency: float, usage: UsageInfo | None):
        self._stats.total_calls += 1
        self._stats.total_latency += latency
        if usage:
            self._stats.total_prompt_tokens += usage.prompt_tokens
            self._stats.total_completion_tokens += usage.completion_tokens
        self._stats.call_log.append(CallStats(
            endpoint=endpoint, latency=latency,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            status_code=200,
        ))
        if len(self._stats.call_log) > self._max_call_log_size:
            del self._stats.call_log[: len(self._stats.call_log) - self._max_call_log_size]

    async def _request(self, method: str, path: str, **kwargs) -> dict:
        """Make an HTTP request with automatic retry and circuit breaker."""
        from distllm.sdk.transport import _async_request_with_retry
        return await _async_request_with_retry(
            self._client, method, path,
            self._circuit_breaker, self._retry, self._sleep, **kwargs,
        )

    async def _request_raw(self, method: str, path: str, **kwargs) -> httpx.Response:
        """Make a raw HTTP request (for binary responses) with circuit breaker."""
        from distllm.sdk.transport import _async_request_raw_with_retry
        return await _async_request_raw_with_retry(
            self._client, method, path,
            self._circuit_breaker, self._retry, self._sleep, **kwargs,
        )

    @staticmethod
    async def _sleep(delay: float):
        await asyncio.sleep(delay)


class DistLLMClientSync(_BaseClient):
    """Synchronous client for the Distributed LLM API.

    Usage:
        with DistLLMClientSync() as client:
            response = client.chat_completions(
                messages=[{"role": "user", "content": "Hello"}]
            )

    Features:
        - Native sync HTTP (no asyncio.run wrapper)
        - Sync streaming via yield from httpx.stream()
        - Automatic retry with exponential backoff
        - Connection pool config
        - Per-call timeout override
        - Typed dataclass responses
        - Usage tracking
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT,
        retry: RetryConfig | None = None,
        pool: PoolConfig | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        super().__init__(base_url, api_key, timeout, retry, pool)
        limits = httpx.Limits(
            max_connections=self._pool.max_connections,
            max_keepalive_connections=self._pool.max_keepalive_connections,
            keepalive_expiry=self._pool.keepalive_expiry,
        )
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=self._build_headers(self._api_key),
            timeout=httpx.Timeout(self._timeout),
            limits=limits,
            transport=transport,
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._client.close()

    # ---- Chat ----

    def chat_completions(
        self,
        messages: list[dict[str, str]],
        model: str = "distributed-llm",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 256,
        stream: bool = False,
        response_format: dict | None = None,
        adapter: str | None = None,
        logprobs: dict | None = None,
        include_usage: bool = False,
        timeout: float | None = None,
        tools: list[dict] | None = None,
        federation_strategy: str | None = None,
        preferred_regions: list[str] | None = None,
        spillover_enabled: bool | None = None,
    ) -> ChatCompletionResponse:
        """Generate a chat completion."""
        payload = self._build_chat_payload(
            messages, model, temperature, top_p, max_tokens, stream, response_format, adapter, logprobs, include_usage,
            tools=tools, federation_strategy=federation_strategy,
            preferred_regions=preferred_regions, spillover_enabled=spillover_enabled,
        )
        start = time.time()
        data = self._request("POST", "/v1/chat/completions", json=payload, timeout=timeout)
        choices = [
            ChatChoice(
                index=c.get("index", 0),
                message=DataChatMessage(role=c["message"]["role"], content=c["message"]["content"]) if c.get("message") else None,
                finish_reason=c.get("finish_reason"),
            )
            for c in data.get("choices", [])
        ]
        elapsed = time.time() - start
        resp = ChatCompletionResponse(
            id=data["id"], model=data.get("model", model), choices=choices,
            created=data.get("created", 0), usage=_parse_usage(data), generation_time=elapsed,
        )
        self._record_call("chat_completions", elapsed, resp.usage)
        return resp

    def chat_completions_stream(
        self,
        messages: list[dict[str, str]],
        model: str = "distributed-llm",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 256,
        response_format: dict | None = None,
        adapter: str | None = None,
        logprobs: dict | None = None,
        include_usage: bool = False,
        timeout: float | None = None,
        tools: list[dict] | None = None,
        federation_strategy: str | None = None,
        preferred_regions: list[str] | None = None,
        spillover_enabled: bool | None = None,
    ) -> Iterator[str]:
        """Stream chat completions as a sync generator (yield from httpx.stream())."""
        payload = self._build_chat_payload(
            messages, model, temperature, top_p, max_tokens, True, response_format, adapter, logprobs, include_usage,
            tools=tools, federation_strategy=federation_strategy,
            preferred_regions=preferred_regions, spillover_enabled=spillover_enabled,
        )
        kw = {}
        if timeout:
            kw["timeout"] = timeout
        with self._client.stream("POST", "/v1/chat/completions", json=payload, **kw) as response:
            response.raise_for_status()
            # Yield content STRINGS matching the async stream (F-036): the
            # parser emits full SSE event dicts, but callers expect the same
            # item type from both sync and async chat_completions_stream.
            for event in parse_sse_stream_sync(response):
                if "choices" in event and event["choices"]:
                    delta = event["choices"][0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        yield content

    # ---- Completions ----

    def completions(
        self,
        prompt: str,
        model: str = "distributed-llm",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 256,
        timeout: float | None = None,
    ) -> CompletionResponse:
        """Generate a text completion."""
        payload = {
            "model": model, "prompt": prompt,
            "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens,
        }
        start = time.time()
        data = self._request("POST", "/v1/completions", json=payload, timeout=timeout)
        choices = [CompletionChoice(index=c.get("index", 0), text=c.get("text", ""), finish_reason=c.get("finish_reason")) for c in data.get("choices", [])]
        elapsed = time.time() - start
        resp = CompletionResponse(
            id=data["id"], model=data.get("model", model), choices=choices,
            created=data.get("created", 0), usage=_parse_usage(data), generation_time=elapsed,
        )
        self._record_call("completions", elapsed, resp.usage)
        return resp

    def completions_stream(
        self,
        prompt: str,
        model: str = "distributed-llm",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 256,
        stop: list[str] | None = None,
        timeout: float | None = None,
        tools: list[dict] | None = None,
        federation_strategy: str | None = None,
        preferred_regions: list[str] | None = None,
        spillover_enabled: bool | None = None,
    ) -> Iterator[str]:
        """Stream text-completion deltas from ``/v1/completions`` (sync).

        F-005: framework adapters called ``completions_stream`` which did not
        exist on the SDK. Streaming is implicit — no ``stream`` argument.
        """
        payload: dict[str, Any] = {
            "model": model, "prompt": prompt,
            "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens,
            "stream": True,
        }
        if stop:
            payload["stop"] = stop
        if tools:
            payload["tools"] = tools
        if federation_strategy:
            payload["federation_strategy"] = federation_strategy
        if preferred_regions:
            payload["preferred_regions"] = preferred_regions
        if spillover_enabled is not None:
            payload["spillover_enabled"] = spillover_enabled
        kw = {}
        if timeout:
            kw["timeout"] = timeout
        with self._client.stream("POST", "/v1/completions", json=payload, **kw) as response:
            response.raise_for_status()
            for event in parse_sse_stream_sync(response):
                if "choices" in event and event["choices"]:
                    choice = event["choices"][0]
                    text = choice.get("text")
                    if not text:
                        text = choice.get("delta", {}).get("text")
                    if text:
                        yield text

    # ---- Models ----

    def list_models(self) -> ModelList:
        """List available models."""
        data = self._request("GET", "/v1/models")
        return ModelList(data=[ModelInfo(id=m["id"], owned_by=m.get("owned_by", "distributed-llm")) for m in data.get("data", [])])

    def health_check(self) -> dict:
        """Check API server health."""
        return self._request("GET", "/health")

    # ---- Embeddings ----

    def embeddings(
        self,
        input: str | list[str],
        model: str = "distributed-llm",
        encoding_format: str = "float",
        timeout: float | None = None,
    ) -> EmbeddingResponse:
        """Create embeddings for input text."""
        return self._embeddings_sync(input, model, encoding_format=encoding_format)

    # ---- Batch ----

    def submit_batch(
        self,
        items: list[dict],
        *,
        webhook_url: str | None = None,
        webhook_token: str | None = None,
        item_timeout: float | None = None,
    ) -> BatchJob:
        """Submit a background batch of prompts. See the async client."""
        return self._batch_submit_sync(
            items, webhook_url=webhook_url, webhook_token=webhook_token,
            item_timeout=item_timeout,
        )

    def get_batch(self, batch_id: str | None = None) -> BatchJob:
        """Get a batch job by ID.

        There is no batch-list endpoint; calling without an id raises
        :class:`UnsupportedEndpointError`.
        """
        return self._batch_get_sync(batch_id)

    def cancel_batch(self, batch_id: str) -> BatchCancelResult:
        """Cancel a batch job."""
        return self._batch_cancel_sync(batch_id)

    # ---- Moderations ----

    def moderations(
        self,
        input: str | list[str],
        model: str = "distributed-llm",
    ) -> ModerationResponse:
        """Moderate input text."""
        return self._moderations_sync(input, model)

    # ---- Audio ----

    def transcribe(
        self,
        file_path: str,
        model: str = "whisper-1",
        response_format: str = "json",
        language: str | None = None,
        temperature: float = 0.0,
    ) -> TranscriptionResponse:
        """Transcribe audio file."""
        return self._transcribe_sync(file_path, model, response_format, language, temperature)

    def speech(
        self,
        input: str,
        model: str = "tts-1",
        voice: str = "alloy",
        response_format: str = "mp3",
        speed: float = 1.0,
    ) -> SpeechResponse:
        """Generate speech from text."""
        return self._speech_sync(input, model, voice, response_format, speed)

    # ---- Images ----

    def generate_images(
        self,
        prompt: str,
        model: str = "distributed-llm",
        n: int = 1,
        size: str = "1024x1024",
        response_format: str = "url",
        quality: str = "standard",
        style: str | None = None,
    ) -> ImageGenerationResponse:
        """Generate images from prompt."""
        return self._images_generate_sync(prompt, model, n, size, response_format, quality, style)

    # ---- Files ----

    def upload_file(self, file_path: str, purpose: str = "fine-tune") -> FileInfo:
        """Upload a file."""
        return self._files_upload_sync(file_path, purpose)

    def list_files(self) -> list[FileInfo]:
        """List uploaded files."""
        return self._files_list_sync()

    def delete_file(self, file_id: str) -> bool:
        """Delete a file."""
        return self._files_delete_sync(file_id)

    # ---- Fine-tuning ----

    def create_fine_tuning(
        self,
        training_file: str,
        model: str = "distributed-llm",
        validation_file: str | None = None,
        hyperparameters: dict | None = None,
        suffix: str | None = None,
    ) -> FineTuningJob:
        """Create a fine-tuning job."""
        return self._fine_tuning_create_sync(training_file, model, validation_file, hyperparameters, suffix)

    def list_fine_tuning(self) -> list[FineTuningJob]:
        """List fine-tuning jobs."""
        return self._fine_tuning_list_sync()

    def cancel_fine_tuning(self, job_id: str) -> FineTuningJob:
        """Cancel a fine-tuning job."""
        return self._fine_tuning_cancel_sync(job_id)

    def marketplace_ads(self) -> list[dict]:
        """List active KV cache advertisements."""
        return self._request("GET", "/v1/marketplace/listings")

    def federated_peers(self) -> list[dict]:
        """List federated peer clusters."""
        return self._request("GET", "/v1/federated/nodes")

    def webrtc_status(self) -> dict:
        """Get WebRTC signaling server status."""
        return self._request("GET", "/v1/webrtc/status")

    def defrag_status(self) -> dict:
        """Get defragmentation status."""
        return self._request("GET", "/v1/defrag/status")

    # ---- Internal ----

    def _record_call(self, endpoint: str, latency: float, usage: UsageInfo | None):
        self._stats.total_calls += 1
        self._stats.total_latency += latency
        if usage:
            self._stats.total_prompt_tokens += usage.prompt_tokens
            self._stats.total_completion_tokens += usage.completion_tokens
        self._stats.call_log.append(CallStats(
            endpoint=endpoint, latency=latency,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            status_code=200,
        ))
        if len(self._stats.call_log) > self._max_call_log_size:
            del self._stats.call_log[: len(self._stats.call_log) - self._max_call_log_size]

    def _request(self, method: str, path: str, **kwargs) -> dict:
        """Make an HTTP request with automatic retry and circuit breaker."""
        from distllm.sdk.transport import _sync_request_with_retry
        return _sync_request_with_retry(
            self._client, method, path,
            self._circuit_breaker, self._retry, time.sleep, **kwargs,
        )

    def _request_raw(self, method: str, path: str, **kwargs) -> httpx.Response:
        """Make a raw HTTP request (for binary responses) with circuit breaker."""
        from distllm.sdk.transport import _sync_request_raw_with_retry
        return _sync_request_raw_with_retry(
            self._client, method, path,
            self._circuit_breaker, self._retry, time.sleep, **kwargs,
        )

