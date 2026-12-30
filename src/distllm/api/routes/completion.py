"""Text completion routes: POST /v1/completions."""

import asyncio
import json
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ..api_state import g
from ..auth_deps import require_role
from ..errors import error_openapi_entry
from ..streaming import (
    _get_client_id,
    _stream_response,
    _stream_zero_tokens,
    ensure_streaming_available,
)

# Shorthand used in route ``responses={...}`` dicts so Swagger UI renders the
# concrete error envelope every failure path returns.
ERR_ENTRY = error_openapi_entry


router = APIRouter(tags=["completion"], dependencies=[Depends(require_role("inference-only"))])


class CompletionRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{
                "model": "distributed-llm",
                "prompt": "Once upon a time",
                "max_tokens": 128,
                "temperature": 0.8,
                "stream": False,
            }]
        }
    )
    model: str = Field(default="distributed-llm", description="Model identifier")
    prompt: str = Field(..., min_length=1, max_length=131072, description="The prompt text to generate from")
    max_tokens: int = Field(default=256, ge=0, le=8192, description="Maximum tokens to generate (0=return immediately, 1-8192)")
    temperature: float = Field(default=0.7, ge=0, le=2.0, description="Sampling temperature (0-2.0)")
    top_p: float = Field(default=0.9, ge=0, le=1.0, description="Nucleus sampling threshold (0-1)")
    top_k: int = Field(default=0, ge=0, description="Top-k sampling (0 = disabled)")
    stream: bool = Field(default=False, description="Whether to stream the response")
    response_format: dict | None = Field(default=None, description="Response format constraint, e.g. {'type': 'json_object'} or {'type': 'json_schema', 'schema': {...}}")
    priority: int = Field(default=2, ge=0, le=3, description="Request priority: 0=critical, 1=high, 2=normal, 3=low")
    user: str | None = Field(default=None, description="Tenant/user identifier for rate limiting")
    tools: list[dict] | None = Field(default=None, description="List of tools the model may call")
    tool_choice: str | None = Field(default=None, description="Controls tool calling: 'none', 'auto', or 'required'")


class CompletionChoice(BaseModel):
    index: int = 0
    text: str = ""
    delta: str | None = None
    finish_reason: str | None = None
    tool_calls: list[dict] | None = None


class CompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"cmpl-{uuid.uuid4().hex[:12]}")
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = "distributed-llm"
    choices: list[CompletionChoice]
    generation_time: float | None = None


@router.post(
    "/v1/completions",
    summary="Create text completion",
    description="Generate text completions from a prompt. Supports streaming, structured output via response_format, and priority scheduling. OpenAI-compatible request/response format.",
    response_description="Text completion (JSON) or an SSE `text/event-stream` when stream=true",
    response_model=CompletionResponse,
    responses={
        200: {
            "description": "Text completion (JSON) or SSE chunk stream",
            "content": {
                "application/json": {
                    "example": {
                        "id": "cmpl-1a2b3c4d5e6f",
                        "object": "text_completion",
                        "created": 1756000000,
                        "model": "distributed-llm",
                        "choices": [{"index": 0, "text": " there was a small cluster of machines.", "finish_reason": "stop"}],
                        "generation_time": 0.098,
                    },
                },
                "text/event-stream": {
                    "schema": {"type": "string", "format": "binary"},
                    "example": (
                        'data: {"id":"cmpl-1a2b3c","object":"text_completion.chunk","choices":[{"index":0,"delta":{"text":"Hello"},"finish_reason":null}]}\n\n'
                        'data: {"id":"cmpl-1a2b3c","object":"text_completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                        "data: [DONE]\n\n"
                    ),
                },
            },
        },
        401: ERR_ENTRY("Missing or invalid API key (`Authorization: Bearer <key>`); checked before rate limiting, prompt-injection scanning and dedup", type_="auth_error", code="authentication_error"),
        403: ERR_ENTRY("Blocked by PromptInjectionMiddleware (error: prompt_injection_detected, score >= 0.9)", type_="auth_error", code="forbidden"),
        413: ERR_ENTRY("Request body exceeds the size limit", type_="request_too_large", code="413"),
        429: ERR_ENTRY("Rate limit or auth-failure limit exceeded; retry after the interval in the error body", type_="rate_limit_error", code="rate_limit_exceeded"),
        503: ERR_ENTRY("No model loaded", type_="service_unavailable", code="503"),
        504: ERR_ENTRY("Request exceeded the 300s inference timeout", type_="timeout_error", code="504"),
    },
)
async def completions(request: Request, body: CompletionRequest):
    """Text completions endpoint."""
    # Set observability state for middleware
    request.state.model = body.model
    request.state.tenant = body.user or "default"

    from distllm.core.serving_readiness import serving_unavailable_reason

    coord = g.coordinator
    reason = serving_unavailable_reason(coord)
    if reason:
        request.state.serving_unavailable = True
        raise HTTPException(status_code=503, detail=reason)

    # Build schema constraint for structured output
    schema = None
    if body.response_format:
        fmt_type = body.response_format.get("type", "")
        if fmt_type == "json_object":
            schema = {}
        elif fmt_type == "json_schema" and "schema" in body.response_format:
            schema = body.response_format["schema"]

    # Tool calling setup: register schemas and augment the prompt so the model
    # can emit a tool-call block that the response surfaces in choice.tool_calls.
    tool_engine = None
    tool_schemas: list[dict] = []
    prompt = body.prompt
    if body.tools:
        from ..tool_calling import ToolCallingEngine

        tool_engine = ToolCallingEngine()
        tool_schemas = tool_engine.parse_schemas(body.tools)
        tool_engine.register_tools_from_schemas(body.tools)
        prompt, _ = tool_engine.build_tool_prompt(
            tool_schemas,
            [{"role": "user", "content": body.prompt}],
            tool_choice=body.tool_choice,
        )

    if body.max_tokens == 0:
        if body.stream:
            # Same defect as chat.py: stream=true previously fell through to a
            # JSON body, so an SSE reader saw an empty stream with no [DONE].
            return StreamingResponse(
                _stream_zero_tokens(body, "text_completion.chunk", "cmpl-"),
                media_type="text/event-stream",
            )
        return CompletionResponse(
            model=body.model,
            choices=[CompletionChoice(text="", finish_reason="length")],
        )

    if body.stream:
        # Same pre-stream guard as chat.py: fail with a real HTTP status when
        # the coordinator can produce no tokens, instead of a 200 SSE stream
        # that is only role + empty stop + [DONE].
        ensure_streaming_available(coord)
        client_id = _get_client_id(request)
        return StreamingResponse(
            _stream_response(
                prompt, body, "text_completion.chunk", "cmpl-",
                response_format=body.response_format,
                client_id=client_id, endpoint="/v1/completions",
            ),
            media_type="text/event-stream",
        )

    start_time = time.time()

    result = await asyncio.to_thread(
        coord.generate,
        prompt,
        body.max_tokens,
        body.temperature,
        body.top_p,
        user_id=getattr(request.state, "tenant", "default"),
    )
    elapsed = time.time() - start_time

    generated = result

    # Tool-call detection: mirror chat.py — surface parsed calls on the choice.
    tool_calls = None
    finish_reason = "stop"
    if tool_engine is not None and generated and tool_engine.has_tool_calls(generated):
        parsed_calls = tool_engine.extract_tool_calls(generated)
        if parsed_calls:
            tool_calls = [
                {
                    "id": tc.get("id", f"call_{uuid.uuid4().hex[:24]}"),
                    "type": "function",
                    "function": {
                        "name": tc.get("function", {}).get("name", ""),
                        "arguments": (
                            tc.get("function", {}).get("arguments")
                            if isinstance(tc.get("function", {}).get("arguments"), str)
                            else json.dumps(tc.get("function", {}).get("arguments", {}))
                        ),
                    },
                }
                for tc in parsed_calls
            ]
            finish_reason = "tool_calls"

    # Validate structured output if response_format specified
    if body.response_format and generated:
        from distllm.core.structured_output import validate_structured_output
        fmt_type = body.response_format.get("type", "")
        validation_schema = None
        if fmt_type == "json_schema" and "schema" in body.response_format:
            validation_schema = body.response_format["schema"]
        elif fmt_type == "json_object":
            validation_schema = {}
        if validation_schema is not None:
            validated = validate_structured_output(generated, validation_schema)
            if validated is None:
                from loguru import logger
                logger.warning(f"Structured output validation failed for response_format={fmt_type}")

    return CompletionResponse(
        model=body.model,
        choices=[
            CompletionChoice(
                text="" if tool_calls else generated,
                finish_reason=finish_reason,
                tool_calls=tool_calls,
            )
        ],
        generation_time=round(elapsed, 3),
    )
