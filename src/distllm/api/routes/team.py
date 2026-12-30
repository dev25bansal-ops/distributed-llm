"""Invite-only app accounts and personal/shared conversation management."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field, SecretStr, field_validator

from distllm.core.conversation_store import ConversationStore
from distllm.core.team_store import (
    TeamConflictError,
    TeamForbiddenError,
    TeamNotFoundError,
    TeamStorageError,
    get_team_store,
)

from ..auth_deps import require_role
from ..ip_utils import get_client_ip


def private_response(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"


router = APIRouter(prefix="/v1", tags=["team"], dependencies=[Depends(private_response)])
admin = Depends(require_role("admin"))


@contextmanager
def storage_errors():
    try:
        yield
    except TeamStorageError as exc:
        raise HTTPException(503, "Account storage unavailable") from exc
    except TeamNotFoundError as exc:
        raise HTTPException(404, "Resource not found") from exc
    except TeamForbiddenError as exc:
        raise HTTPException(403, str(exc)) from exc
    except TeamConflictError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def account(request: Request) -> str:
    user_id = getattr(request.state, "team_user_id", None)
    if not user_id:
        raise HTTPException(
            403, "A team account session is required; service keys do not open personal chats"
        )
    return user_id


def conversations() -> ConversationStore:
    return ConversationStore(get_team_store())


class CreateUser(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    role: Literal["admin", "member"] = "member"

    @field_validator("name")
    @classmethod
    def meaningful_name(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Name is required")
        return value


class SetUserActive(BaseModel):
    active: bool


class Invitation(BaseModel):
    invitation: SecretStr


class CreateConversation(BaseModel):
    title: str = Field(default="New conversation", min_length=1, max_length=120)
    system_prompt: str = Field(default="", max_length=8192)


class RenameConversation(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class ShareConversation(BaseModel):
    role: Literal["viewer", "editor"] = "viewer"
    include_history: Literal[True]


@router.post("/team/users", status_code=201, dependencies=[admin])
def create_user(body: CreateUser):
    with storage_errors():
        return get_team_store().create_user(body.name, body.role)


@router.get("/team/users", dependencies=[admin])
def list_users():
    with storage_errors():
        return {"data": get_team_store().list_users()}


@router.post("/team/users/{user_id}/invitation", dependencies=[admin])
def invite_user(user_id: str):
    with storage_errors():
        return get_team_store().invite_user(user_id)


@router.patch("/team/users/{user_id}", dependencies=[admin])
def set_user_active(user_id: str, body: SetUserActive, request: Request):
    if not body.active and user_id == getattr(request.state, "team_user_id", None):
        raise HTTPException(409, "Cannot disable the account used for this request")
    with storage_errors():
        get_team_store().set_user_active(user_id, body.active)
        return {"id": user_id, "active": body.active}


@router.post("/auth/invitation")
def accept_invitation(body: Invitation, request: Request):
    # Failed invitation attempts share the established per-client auth limiter;
    # no global constant key bucket may lock out unrelated clients.
    from ..middleware import _rate_limiter

    ip = get_client_ip(request)
    if _rate_limiter.is_rate_limited(ip):
        raise HTTPException(
            429,
            "Too many failed authentication attempts",
            headers={
                "Retry-After": str(_rate_limiter.retry_after(ip)),
            },
        )
    secret = body.invitation.get_secret_value()
    with storage_errors():
        result = (
            get_team_store().accept_invitation(secret)
            if secret.startswith("dli_") and len(secret) <= 256
            else None
        )
    if result is None:
        _rate_limiter.record_attempt(ip)
        raise HTTPException(401, "Invalid or expired invitation")
    return result


@router.get("/account")
def current_account(request: Request):
    user_id = account(request)
    with storage_errors(), get_team_store().connection() as conn:
        return get_team_store().user(conn, user_id)


@router.post("/account/logout", status_code=204)
def logout(request: Request):
    user_id = account(request)
    with storage_errors():
        get_team_store().logout(request.state.team_session_id, user_id)
    return Response(status_code=204, headers={"Cache-Control": "no-store"})


@router.get("/conversations")
def list_conversations(
    request: Request, limit: int = Query(100, ge=1, le=100), offset: int = Query(0, ge=0)
):
    user_id = account(request)
    with storage_errors():
        return {"data": conversations().list(user_id, limit=limit, offset=offset)}


@router.post("/conversations", status_code=201)
def create_conversation(body: CreateConversation, request: Request):
    user_id = account(request)
    with storage_errors():
        return conversations().create(user_id, body.title, body.system_prompt)


@router.get("/conversations/{identity}")
def get_conversation(identity: str, request: Request):
    user_id = account(request)
    with storage_errors():
        return conversations().get(user_id, identity)


@router.patch("/conversations/{identity}")
def rename_conversation(identity: str, body: RenameConversation, request: Request):
    user_id = account(request)
    with storage_errors():
        return conversations().rename(user_id, identity, body.title)


@router.delete("/conversations/{identity}", status_code=204)
def delete_conversation(identity: str, request: Request):
    user_id = account(request)
    with storage_errors():
        conversations().delete(user_id, identity)
    return Response(status_code=204, headers={"Cache-Control": "no-store"})


@router.put("/conversations/{identity}/members/{user_id}")
def share_conversation(identity: str, user_id: str, body: ShareConversation, request: Request):
    actor = account(request)
    with storage_errors():
        conversations().share(actor, identity, user_id, body.role)
    return {"user_id": user_id, "role": body.role, "scope": "entire history and future messages"}


@router.delete("/conversations/{identity}/members/{user_id}", status_code=204)
def unshare_conversation(identity: str, user_id: str, request: Request):
    actor = account(request)
    with storage_errors():
        conversations().unshare(actor, identity, user_id)
    return Response(status_code=204, headers={"Cache-Control": "no-store"})
