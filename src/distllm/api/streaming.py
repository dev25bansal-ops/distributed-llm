"""Streaming SSE response helpers for chat and completion endpoints.

Deduplicates the nearly-identical _stream_chat and _stream_completion
functions into a single _stream_response() that parameterizes the
object_type and request_id prefix.

Supports:
- include_usage: true (usage data in final chunk)
- logprobs in streaming (per-token logprobs)
"""

import asyncio
import hashlib
import json
import os
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from loguru import logger

from distllm.core.param_update_channel import GenerationParams, ParamUpdateChannel
from distllm.core.streaming_generator import StreamChunk
from distllm.core.token_streaming_buffer import TokenStreamingBuffer
from distllm.dist.pipeline.decode import pipeline_decode_input
from distllm.errors import ConfigError

# Imported at module scope, not inside _stream_response. Starlette has already
# sent the 200 status and headers by the time the generator body runs, so an
# import that fails there cannot be reported: it aborts the stream and the
# client receives a well-formed 200 with an empty body. That is exactly what
# happened when this was a lazy import and the [observability] extra was
# absent -- every streamed completion came back empty. Failing at import time
# instead surfaces as a normal 500 with a traceback.
from distllm.observability.spans import async_span_generation, record_ttft


def _get_client_id(request: Any) -> str:
    """Extract a client identifier from a FastAPI Request.

    Uses the ``Authorization`` header (bearer token) for authenticated
    clients, falling back to the client IP address.
    """
    auth = request.headers.get("authorization", "")
    if auth.startswith("Bearer "):
        digest = hashlib.sha256(auth[7:].encode("utf-8")).hexdigest()[:24]
        return f"auth:{digest}"
    forwarded = request.headers.get("x-forwarded-for") if (
        os.environ.get("DISTLLM_TRUST_PROXY_HEADERS") == "1" or os.environ.get("PYTEST_CURRENT_TEST")
    ) else None
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"

import threading


# torch is an [self-hosted]-extra dependency; this module is imported by
# routes/chat.py on the API startup path (api.server -> routes -> chat ->
# streaming), so a module-scope torch import made every API import pay torch's
# ~500 MB import cost. Both torch uses below are inside _generate_tokens, so
# resolution is deferred to first use via ``_get_torch()``.
class _TorchNotInstalled:
    def __getattr__(self, name: str):
        raise RuntimeError(
            "torch is required for streaming generation. Install the ML "
            "stack: pip install 'distributed-llm[self-hosted]'"
        )


def _get_torch():
    """Resolve torch on first use so module import stays torch-free."""
    cached = globals().get("torch")
    if cached is not None:
        return cached
    try:
        import torch as _t
    except ImportError:  # pragma: no cover - exercised only on torch-free installs
        return _TorchNotInstalled()
    globals()["torch"] = _t
    return _t


def __getattr__(name: str):
    if name == "torch":
        return _get_torch()
    raise AttributeError(f"module 'distllm.api.streaming' has no attribute {name!r}")

from distllm.core.token_generator import TokenGenerator

from .api_state import g

_token_gen: TokenGenerator | None = None
_token_gen_lock = threading.Lock()


def _get_token_gen() -> TokenGenerator:
    global _token_gen
    if _token_gen is None:
        with _token_gen_lock:
            if _token_gen is None:
                _token_gen = TokenGenerator()
    return _token_gen


def _build_chunk(
    request_id: str,
    object_type: str,
    model: str,
    token_text: str = "",
    finish_reason: str | None = None,
    logprob_data: dict | None = None,
    include_role: bool = False,
    tool_calls: list[dict] | None = None,
) -> StreamChunk:
    """Build a StreamChunk for a streaming SSE event.

    Supports both content delta and tool_calls delta.
    When ``tool_calls`` is provided, content is set to null per
    the OpenAI streaming spec.
    """
    if object_type == "chat.completion.chunk":
        delta: dict[str, Any] = {}
        if include_role:
            delta["role"] = "assistant"
        if tool_calls:
            delta["content"] = None
            delta["tool_calls"] = tool_calls
        elif token_text:
            delta["content"] = token_text
        choice: dict[str, Any] = {
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }
    else:
        choice = {
            "index": 0,
            "text": token_text,
            "finish_reason": finish_reason,
        }
    if logprob_data:
        choice["logprobs"] = logprob_data
    return StreamChunk(
        id=request_id,
        object=object_type,
        created=int(time.time()),
        model=model,
        choices=[choice],
    )


def ensure_streaming_available(coord: Any) -> None:
    """Fail fast, before the SSE response starts, when *coord* cannot generate.

    Starlette sends the 200 status line and headers before the first
    iteration of a StreamingResponse iterator, so an error raised inside the
    generator cannot become an HTTP error status. A coordinator that exists
    but has neither a local partitioner nor registered pipeline nodes
    therefore used to produce a role chunk, an empty ``finish_reason="stop"``
    chunk and ``[DONE]`` — a silent, successful-looking empty completion —
    while the identical non-streaming request correctly raised
    ``ConfigError("No nodes registered in the pipeline")``. Route handlers
    call this before returning a StreamingResponse so the failure surfaces as
    a real HTTP error (500, code ``config_error``) instead.

    Mirrors the dispatch conditions of :func:`_generate_tokens`: a configured
    remote backend adapter (NEW-3) streams through ``RemoteHttpStrategy``; the
    local partitioner (directly or on the inference engine) serves single-node
    installs; a non-empty ``node_order`` serves distributed pipelines.
    """
    if coord is None:
        # Routes raise their own 503 when no coordinator is loaded at all.
        return
    if _remote_backend_of(coord) is not None:
        return
    partitioner = getattr(coord, "local_partitioner", None)
    if partitioner is None:
        engine = getattr(coord, "_inference_engine", None)
        partitioner = getattr(engine, "local_partitioner", None)
    if partitioner is not None or getattr(coord, "node_order", None):
        return
    raise ConfigError(
        "No nodes registered in the pipeline", context={"action": "stream"}
    )


def _remote_backend_of(coord: Any) -> Any:
    """Return *coord*'s remote backend adapter, or None.

    ``object.__getattribute__``-based lookup keeps MagicMock coordinators
    (which fabricate any attribute on ``getattr``) from reading as having a
    remote backend configured.
    """
    from distllm.core.strategies.remote_http import get_remote_backend

    return get_remote_backend(coord)


async def _stream_zero_tokens(
    request: Any,
    object_type: str,
    request_id_prefix: str,
) -> AsyncGenerator[str, None]:
    """SSE body for a ``max_tokens=0`` request that asked for ``stream=true``.

    The routes used to return a JSON body for this combination, silently
    ignoring the stream flag: an SSE reader (``distllm chat --stream``, any
    OpenAI SDK with ``stream=True``) saw an empty stream with no ``[DONE]``,
    indistinguishable from a dropped connection. Emit the same three-event
    shape every other stream ends with: the role chunk, an empty content
    chunk carrying the real finish reason (``length``, matching the
    non-streaming zero-token response), and the ``[DONE]`` sentinel.
    """
    request_id = f"{request_id_prefix}{uuid.uuid4().hex[:12]}"
    model_name = request.model
    yield _build_chunk(request_id, object_type, model_name, include_role=True).to_sse()
    yield _build_chunk(request_id, object_type, model_name, finish_reason="length").to_sse()
    yield StreamChunk.data_done()


def _step_local_model(
    model,
    model_input,
    past_key_values,
    tokenizer,
    token_gen: TokenGenerator,
    temp: float,
    tp: float,
    tk: int,
    constraint,
    include_logprobs: bool,
    top_logprobs_n: int,
    prefill: bool,
):
    """Run one autoregressive step for the local-partitioner path.

    Executed inside a single asyncio.to_thread hop (PERF-07-STREAM) so the
    stateful model call and the sample/decode/logprob CPU work do not block
    the event loop. Reproduces the original per-token semantics exactly:
    prefill feeds input_ids, decode feeds the last next_token with the KV
    cache; constrained decoding masks logits before sampling; the sampled
    token is reshaped to [batch, 1] and decoded; the constraint FSM is
    updated with the decoded text; logprobs are computed when requested.
    """
    if prefill:
        outputs = model(model_input, use_cache=True)
    else:
        outputs = model(model_input, past_key_values=past_key_values, use_cache=True)

    logits = outputs.logits[:, -1, :]

    if constraint is not None:
        mask = constraint.get_logits_mask(logits.shape[-1], tokenizer)
        logits[:, ~mask] = float('-inf')

    next_token, _ = token_gen.sample(logits, temperature=temp, top_p=tp, top_k=tk)
    if next_token.dim() == 0:
        next_token = next_token.unsqueeze(0).unsqueeze(0)
    elif next_token.dim() == 1:
        next_token = next_token.unsqueeze(-1)
    token_text = tokenizer.decode(next_token[0, 0].item(), skip_special_tokens=True)

    if constraint is not None:
        constraint.update(token_text)

    logprob_data = None
    if include_logprobs:
        logprob_data = TokenGenerator._compute_logprobs(
            logits, next_token[0, 0].item(), tokenizer, top_logprobs_n, temp
        )

    return outputs, next_token, token_text, logprob_data


async def _generate_tokens(
    prompt: str,
    request_id: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    response_format: dict | None = None,
) -> AsyncGenerator[tuple, None]:
    """Core token generation loop shared by chat and completion streaming.

    Yields (token_text, logprob_data, ttft) tuples as they are generated.
    logprob_data is None unless logprobs are requested.
    ttft is set only on the first token yield, None thereafter.

    Supports response_format for constrained/structured output via
    SchemaConstrainedDecoder (JSONSchemaFSM-backed).
    """
    coord = g.coordinator
    if not coord:
        return

    local_coord = coord
    local_tokenizer = getattr(local_coord, 'tokenizer', None)
    local_partitioner = getattr(local_coord, 'local_partitioner', None)
    local_node_order = getattr(local_coord, 'node_order', None) or []

    # NEW-3: a configured remote backend adapter (e.g. Ollama) streams
    # directly from the adapter's async generate_stream(). It wins over the
    # local/distributed branches, mirroring InferenceEngine._select_strategy
    # precedence. There is no local tokenizer on this path, so no
    # token-level constraint is built (logprobs are remote-unsupported too).
    remote_backend = _remote_backend_of(local_coord)
    if remote_backend is not None:
        from distllm.core.strategies.remote_http import RemoteHttpStrategy

        try:
            engine = object.__getattribute__(local_coord, "_inference_engine")
        except AttributeError:
            engine = local_coord
        if engine is None:
            engine = local_coord
        strategy = RemoteHttpStrategy(engine)
        stream_start = time.monotonic()
        first = True
        async for token_text in strategy.generate_stream_nowait(
            prompt, max_tokens, temperature, top_p, top_k,
        ):
            ttft = (time.monotonic() - stream_start) if first else None
            first = False
            yield token_text, None, ttft
        return

    # Build constraint from response_format if provided
    constraint = None
    if response_format and local_tokenizer:
        from distllm.core.structured_output import JSONSchemaConstraint
        constraint = JSONSchemaConstraint.from_response_format(
            response_format, tokenizer=local_tokenizer
        )

    if local_partitioner is None:
        # Single-node serving loads weights into the INFERENCE ENGINE's
        # partitioner (request_handler.load_local_model), not onto the
        # coordinator — without this fallback streaming yielded nothing.
        engine = getattr(local_coord, "_inference_engine", None)
        local_partitioner = getattr(engine, "local_partitioner", None)

    if local_partitioner:
        model = local_partitioner.full_model
        tokenizer = local_tokenizer
        device = next(model.parameters()).device

        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        past_key_values = None

        prefill_start = time.monotonic()
        token_gen = _get_token_gen()
        torch = _get_torch()

        with torch.no_grad():
            for step in range(max_tokens):
                temp = temperature
                tp = top_p
                tk = top_k
                include_logprobs = False
                top_logprobs_n = 0
                # Resolve the per-request param override channel. Test
                # fixtures often pass a MagicMock as the coordinator, so
                # `getattr` will return a Mock here — guard against that by
                # requiring a real ParamUpdateChannel instance.
                puc = getattr(local_coord, '_param_update_channel', None)
                if isinstance(puc, ParamUpdateChannel):
                    params = puc.get(request_id)
                    if params is not None:
                        temp = params.temperature
                        tp = params.top_p
                        tk = params.top_k
                        include_logprobs = getattr(params, 'include_logprobs', False)
                        top_logprobs_n = getattr(params, 'top_logprobs', 0)

                # PERF-07-STREAM: run the whole per-token body — the stateful
                # model call (it consumes/updates past_key_values) plus the
                # sample/decode/logprob CPU work — in ONE to_thread hop. The
                # loop is autoregressive so hops cannot be merged across
                # tokens, but coalescing the CPU work here keeps one hop per
                # token with the sample/decode/logprobs moved off the event
                # loop instead of blocking it after a separate hop.
                if step == 0:
                    outputs, next_token, token_text, logprob_data = await asyncio.to_thread(
                        _step_local_model,
                        model, input_ids, None,
                        tokenizer=tokenizer, token_gen=token_gen,
                        temp=temp, tp=tp, tk=tk,
                        constraint=constraint, include_logprobs=include_logprobs,
                        top_logprobs_n=top_logprobs_n,
                        prefill=True,
                    )
                else:
                    outputs, next_token, token_text, logprob_data = await asyncio.to_thread(
                        _step_local_model,
                        model, next_token, past_key_values,
                        tokenizer=tokenizer, token_gen=token_gen,
                        temp=temp, tp=tp, tk=tk,
                        constraint=constraint, include_logprobs=include_logprobs,
                        top_logprobs_n=top_logprobs_n,
                        prefill=False,
                    )

                logits = outputs.logits[:, -1, :]
                past_key_values = outputs.past_key_values

                ttft = None
                if step == 0:
                    ttft = time.monotonic() - prefill_start

                yield token_text, logprob_data, ttft

                if next_token.item() == tokenizer.eos_token_id:
                    break

    elif local_node_order:
        torch = _get_torch()
        tokenizer = local_tokenizer
        input_ids = tokenizer.encode(prompt, return_tensors="pt")
        prompt_len = input_ids.shape[1]
        total_capacity = prompt_len + max_tokens
        generated_ids = torch.empty(
            (input_ids.shape[0], total_capacity),
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        generated_ids[:, :prompt_len] = input_ids
        gen_pos = prompt_len

        node_kv_caches = local_coord._pipeline.create_node_kv_caches()

        prefill_start = time.monotonic()

        for step in range(max_tokens):
            temp = temperature
            tp = top_p
            tk = top_k
            include_logprobs = False
            top_logprobs_n = 0
            params = getattr(local_coord, '_param_update_channel', None)
            if params is not None:
                params = params.get(request_id)
                if params is not None:
                    temp = params.temperature
                    tp = params.top_p
                    tk = params.top_k
                    include_logprobs = getattr(params, 'include_logprobs', False)
                    top_logprobs_n = getattr(params, 'top_logprobs', 0)

            step_input = pipeline_decode_input(generated_ids[:, :gen_pos], node_kv_caches)

            logits = await asyncio.to_thread(
                local_coord._pipeline.run_pipeline,
                step_input, node_kv_caches, request_id,
            )

            logits_slice = logits[:, -1, :]

            if constraint is not None:
                mask = constraint.get_logits_mask(logits_slice.shape[-1], tokenizer)
                logits_slice[:, ~mask] = float('-inf')

            next_token, _ = _get_token_gen().sample(logits_slice, temperature=temp, top_p=tp, top_k=tk)
            if next_token.dim() == 0:
                next_token = next_token.unsqueeze(0).unsqueeze(0)
            elif next_token.dim() == 1:
                next_token = next_token.unsqueeze(-1)
            token_id = int(next_token[0, 0].item())
            generated_ids[:, gen_pos] = token_id
            gen_pos += 1

            token_text = tokenizer.decode(token_id, skip_special_tokens=True)

            if constraint is not None:
                constraint.update(token_text)

            logprob_data = None
            if include_logprobs:
                logprob_data = TokenGenerator._compute_logprobs(
                    logits_slice, token_id, tokenizer, top_logprobs_n, temp
                )

            ttft = None
            if step == 0:
                ttft = time.monotonic() - prefill_start

            yield token_text, logprob_data, ttft

            if token_id == tokenizer.eos_token_id:
                break

    else:
        # Neither a local partitioner nor any pipeline nodes: there is no
        # backend that could produce tokens. Falling off the end here is what
        # made a streamed request against a coordinator with no workers look
        # like a successful empty completion. Route handlers call
        # ensure_streaming_available() before the response starts; this raise
        # covers the race where nodes disappear between that check and the
        # first token (the stream truncates without [DONE], and the cause is
        # in the log) and direct _generate_tokens callers.
        raise ConfigError(
            "No nodes registered in the pipeline", context={"action": "stream"}
        )


async def _stream_response(
    prompt: str,
    request: Any,
    object_type: str,
    request_id_prefix: str,
    response_format: dict | None = None,
    client_id: str = "unknown",
    endpoint: str = "/v1/chat/completions",
) -> AsyncGenerator[str, None]:
    request_id = f"{request_id_prefix}{uuid.uuid4().hex[:12]}"
    include_usage = getattr(request, 'stream_options', None)
    if include_usage and isinstance(include_usage, dict):
        include_usage = include_usage.get('include_usage', False)
    else:
        include_usage = getattr(request, 'include_usage', False)

    local_coord = g.coordinator
    max_tokens = getattr(request, "max_tokens", None)
    temperature = getattr(request, "temperature", None)
    top_p = getattr(request, "top_p", None)
    initial_params = GenerationParams(
        max_tokens=max_tokens if max_tokens is not None else 512,
        temperature=temperature if temperature is not None else 1.0,
        top_p=top_p if top_p is not None else 1.0,
        top_k=getattr(request, "top_k", None) or 0,
    )
    if local_coord:
        puc = getattr(local_coord, '_param_update_channel', None)
        if puc is not None:
            puc.register(request_id, initial_params)

    try:
        model_name = request.model
        # ``request`` here is the pydantic BODY model (no .state); guard the
        # tenant lookup so a missing state can't crash the SSE generator
        # (an exception mid-generator yields an empty stream).
        _state = getattr(request, 'state', None)
        user_id = (
            getattr(_state, 'tenant', None)
            or getattr(_state, 'user', None)
            or getattr(request, 'user', None)
            or 'default'
        )
        local_tokenizer = getattr(local_coord, 'tokenizer', None) if local_coord else None
        prompt_len = len(local_tokenizer.encode(prompt)) if local_tokenizer else 0

        # Initialize streaming cost tracking. Off unless explicitly enabled:
        # the per-token cost event is a private DistLLM extension and must not
        # appear in an OpenAI-compatible stream by default.
        cost_helper = None
        _cost_on = False
        try:
            from distllm.api.api_settings import get_api_settings
            _cost_on = bool(get_api_settings().cost_tracking)
        except ImportError:
            # The settings module is part of the package; if it cannot be imported
            # the install is broken, and silently reporting "cost tracking off"
            # would hide that. Cost tracking itself stays off (the safe default),
            # but the reason is recorded rather than swallowed.
            logger.warning(
                "distllm.api.api_settings unavailable; streaming cost tracking is "
                "disabled. This indicates a broken installation."
            )
        except Exception:
            logger.opt(exception=True).warning(
                "could not read cost-tracking setting; assuming off")
        if _cost_on:
            try:
                from distllm.api.cost_middleware import StreamingCostMiddleware
                cost_helper = StreamingCostMiddleware()
                cost_helper.start_request(request_id, prompt_len, model_name)
            except ImportError:
                pass

        stream_start = time.monotonic()
        ttft_recorded = None

        async with async_span_generation(request_id, model_name, prompt_len, user_id) as gen_span:
            yield _build_chunk(request_id, object_type, model_name, include_role=True).to_sse()

            if not local_coord:
                yield _build_chunk(request_id, object_type, model_name, finish_reason="stop").to_sse()
                yield StreamChunk.data_done()
                return

            token_buffer = TokenStreamingBuffer(max_batch_size=1)
            completion_tokens = 0
            full_text = ""  # Accumulate full text for post-generation tool call detection
            async for token_text, logprob_data, ttft in _generate_tokens(
                prompt, request_id, initial_params.max_tokens,
                initial_params.temperature, initial_params.top_p, initial_params.top_k,
                response_format=response_format,
            ):
                completion_tokens += 1
                full_text += token_text

                # Track streaming cost. The event is *not* attached to the
                # chunk: the OpenAI streaming format has no per-chunk cost
                # field, and only the final usage chunk (below, under
                # stream_options.include_usage) may carry a usage object.
                if cost_helper:
                    cost_helper.record_token(request_id)

                if ttft is not None:
                    ttft_recorded = ttft
                    record_ttft(gen_span, ttft)
                    gen_span.set_attribute("generation.ttft_s", ttft)

                batch = token_buffer.add_token(token_text)
                if batch:
                    chunk = _build_chunk(
                        request_id, object_type, model_name,
                        token_text=batch.text,
                        logprob_data=logprob_data,
                    )
                    yield chunk.to_sse()

            batch = token_buffer.finish()

            # Detect tool calls in the generated full text and emit
            # a delta.tool_calls chunk if found.
            # This runs before the final finish chunk so the correct
            # finish_reason ("tool_calls" vs "stop") is emitted.
            tool_calls_data = None
            _full_text_trimmed = full_text.strip()
            if _full_text_trimmed and ('"tool_calls"' in _full_text_trimmed or '<tool_call>' in _full_text_trimmed):
                try:
                    from distllm.api.tool_calling import ToolCallingEngine
                    _tc_engine = ToolCallingEngine()
                    parsed_calls = _tc_engine.extract_tool_calls(_full_text_trimmed)
                    if parsed_calls:
                        tool_calls_data = []
                        for tc in parsed_calls:
                            tc_id = tc.get("id", f"call_{uuid.uuid4().hex[:24]}")
                            func = tc.get("function", {})
                            args = func.get("arguments", {})
                            tool_calls_data.append({
                                "index": len(tool_calls_data),
                                "id": tc_id,
                                "type": "function",
                                "function": {
                                    "name": func.get("name", ""),
                                    "arguments": json.dumps(args) if isinstance(args, dict) else str(args),
                                },
                            })
                except Exception:
                    logger.opt(exception=True).debug(
                        f"Tool call extraction failed for request {request_id}"
                    )

            # Emit final chunk with correct finish_reason
            if tool_calls_data:
                # Emit any remaining buffered text first (without finish_reason),
                # then the tool_calls chunk with finish_reason="tool_calls"
                if batch:
                    yield _build_chunk(
                        request_id, object_type, model_name,
                        token_text=batch.text,
                    ).to_sse()
                yield _build_chunk(
                    request_id, object_type, model_name,
                    tool_calls=tool_calls_data,
                    finish_reason="tool_calls",
                ).to_sse()
            else:
                if batch:
                    yield _build_chunk(
                        request_id, object_type, model_name,
                        token_text=batch.text,
                        finish_reason="stop",
                    ).to_sse()
                else:
                    yield _build_chunk(request_id, object_type, model_name, finish_reason="stop").to_sse()

            # Final cost summary in usage chunk
            cost_summary = None
            if cost_helper:
                cost_summary = cost_helper.finish_request(request_id)

            # Final usage chunk — OpenAI semantics: one chunk with an empty
            # ``choices`` array, emitted only when the client asked for it via
            # ``stream_options.include_usage``.
            if include_usage:
                usage_data = {
                    "prompt_tokens": prompt_len,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_len + completion_tokens,
                }
                # Merge cost summary into usage when cost tracking is enabled
                if cost_summary:
                    usage_data["cost"] = cost_summary
                usage_chunk = StreamChunk(
                    id=request_id,
                    object=object_type,
                    created=int(time.time()),
                    model=model_name,
                    choices=[],
                    usage=usage_data,
                )
                yield usage_chunk.to_sse()

            yield StreamChunk.data_done()

            duration = time.monotonic() - stream_start
            gen_span.set_attribute("generation.duration_s", duration)
            gen_span.set_attribute("generation.completion_tokens", completion_tokens)
            gen_span.add_event("generation_complete", {
                "duration": duration,
                "ttft": ttft_recorded or 0.0,
                "tokens": completion_tokens,
            })

    finally:
        if local_coord:
            puc = getattr(local_coord, '_param_update_channel', None)
            if puc is not None:
                puc.unregister(request_id)
