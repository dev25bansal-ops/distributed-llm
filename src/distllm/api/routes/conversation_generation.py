"""Generate from server-owned history and commit complete conversation turns."""

from __future__ import annotations

import asyncio
import json
from contextlib import aclosing, suppress

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from distllm.api.quota_middleware import _estimate_token_count
from distllm.core.team_store import (
    TeamConflictError,
    TeamForbiddenError,
    TeamNotFoundError,
    TeamStorageError,
)

from .chat import ChatCompletionRequest, chat_completions
from .team import account, conversations, private_response, storage_errors

router = APIRouter(tags=["team"], dependencies=[Depends(private_response)])
HEARTBEAT_SECONDS = 10
GENERATION_TIMEOUT_SECONDS = 300


class ConversationTurn(BaseModel):
    # History, author and owner are always obtained from the database.
    model_config = ConfigDict(extra="forbid")
    content: str = Field(min_length=1, max_length=32768)
    version: int = Field(ge=0)
    model: str = "distributed-llm"
    max_tokens: int = Field(default=256, ge=0, le=8192)
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=0.9, ge=0, le=1)
    stream: bool = False


async def _release(store, actor, identity, turn):
    # Disconnect cancellation must not interrupt lease cleanup.
    with anyio.CancelScope(shield=True):
        # A persisted lease expires if storage is unavailable during cleanup.
        with suppress(TeamStorageError):
            await asyncio.to_thread(store.release_turn, actor, identity, turn)


async def _events(request, upstream, store, actor, identity, turn, body):
    """Forward tokens after fresh ACL checks; publish DONE only after commit."""
    iterator = upstream.body_iterator
    pending = None
    buffer, answer = "", ""
    complete = False
    session = request.state.team_session_id
    try:
        async with asyncio.timeout(GENERATION_TIMEOUT_SECONDS):
            while not complete:
                if await request.is_disconnected():
                    raise asyncio.CancelledError()
                await asyncio.to_thread(store.check_turn, actor, identity, turn, session)
                pending = asyncio.create_task(anext(iterator))
                while not (await asyncio.wait({pending}, timeout=HEARTBEAT_SECONDS))[0]:
                    if await request.is_disconnected():
                        raise asyncio.CancelledError()
                    await asyncio.to_thread(store.check_turn, actor, identity, turn, session)
                    yield ": keep-alive\n\n"
                try:
                    chunk = pending.result()
                except StopAsyncIteration as exc:
                    raise RuntimeError("Inference stream ended before completion") from exc
                finally:
                    pending = None
                # A permission change during a slow token stops delivery/commit.
                await asyncio.to_thread(store.check_turn, actor, identity, turn, session)
                buffer += chunk.decode() if isinstance(chunk, bytes) else chunk
                while "\n\n" in buffer:
                    frame, buffer = buffer.split("\n\n", 1)
                    payload = "\n".join(
                        line[5:].lstrip() for line in frame.splitlines() if line.startswith("data:")
                    )
                    if not payload:
                        continue
                    if payload == "[DONE]":
                        complete = True
                        break
                    data = json.loads(payload)
                    if data.get("error"):
                        raise RuntimeError("Inference stream failed")
                    choices = data.get("choices") or []
                    delta = choices[0].get("delta", {}) if choices else {}
                    if delta.get("tool_calls"):
                        raise RuntimeError("Tool output requires the stateless tools API")
                    answer += delta.get("content") or ""
                    if len(answer) > 262144:
                        raise TeamConflictError("Response content limit reached")
                    yield "data: " + json.dumps(data) + "\n\n"
            await asyncio.to_thread(
                store.finish_turn,
                actor,
                identity,
                turn,
                body.content,
                answer,
                session,
            )
            yield (
                "data: "
                + json.dumps(
                    {
                        "object": "conversation.committed",
                        "conversation_id": identity,
                        "version": body.version + 1,
                    }
                )
                + "\n\n"
            )
            yield "data: [DONE]\n\n"
    finally:
        with anyio.CancelScope(shield=True):
            if pending is not None:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            close = getattr(iterator, "aclose", None)
            try:
                if close is not None:
                    await close()
            finally:
                await _release(store, actor, identity, turn)


def _failure(exc):
    if isinstance(exc, TeamStorageError):
        return 503, "Account storage unavailable"
    if isinstance(exc, TeamNotFoundError):
        return 404, "Conversation access is no longer available"
    if isinstance(exc, TeamForbiddenError):
        return 403, "Conversation or session permission changed"
    if isinstance(exc, TeamConflictError):
        return 409, str(exc)
    if isinstance(exc, TimeoutError):
        return 504, "Conversation generation timed out; refresh and retry"
    return 502, "Conversation generation failed; refresh and retry"


async def _safe_stream(events):
    try:
        async with aclosing(events):
            async for event in events:
                yield event
    except Exception as exc:
        status, message = _failure(exc)
        yield "data: " + json.dumps({"error": {"code": status, "message": message}}) + "\n\n"


@router.post("/v1/conversations/{identity}/messages")
async def conversation_message(identity: str, body: ConversationTurn, request: Request):
    actor = account(request)
    with storage_errors():
        store = await asyncio.to_thread(conversations)
        begun = await asyncio.to_thread(
            store.begin_turn, actor, identity, body.version, body.content
        )
    turn = begun["id"]
    try:
        request.state.conversation_input_tokens = await asyncio.to_thread(
            _estimate_token_count,
            " ".join(message["content"] for message in begun["messages"]),
        )
        # Streaming avoids the stateless JSON route's prompt replay buffer.
        upstream = await chat_completions(
            request,
            ChatCompletionRequest(
                model=body.model,
                messages=begun["messages"],
                max_tokens=body.max_tokens,
                temperature=body.temperature,
                top_p=body.top_p,
                stream=True,
                user=actor,
            ),
        )
        if not isinstance(upstream, StreamingResponse):
            await _release(store, actor, identity, turn)
            upstream.headers["Cache-Control"] = "no-store"
            return upstream
    except BaseException:
        await _release(store, actor, identity, turn)
        raise
    events = _events(request, upstream, store, actor, identity, turn, body)
    if body.stream:
        return StreamingResponse(
            _safe_stream(events),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
            },
        )
    answer = ""
    try:
        async with aclosing(events):
            async for event in events:
                if not event.startswith("data: ") or event.strip() == "data: [DONE]":
                    continue
                data = json.loads(event[6:])
                choices = data.get("choices") or []
                if choices:
                    answer += choices[0].get("delta", {}).get("content") or ""
    except Exception as exc:
        status, message = _failure(exc)
        raise HTTPException(status, message) from exc
    request.state.conversation_output_tokens = await asyncio.to_thread(
        _estimate_token_count, answer
    )
    return {
        "conversation_id": identity,
        "version": body.version + 1,
        "message": {"role": "assistant", "content": answer},
    }
