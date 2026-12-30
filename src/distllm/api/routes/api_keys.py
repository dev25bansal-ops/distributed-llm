"""API Key Management — create, list, revoke API keys.

Endpoints under ``/v1/api-keys`` for programmatic key management.
Requires ``admin`` role.

All key material is stored via ``ApiKeyStore.add_key`` (PBKDF2-HMAC-SHA256
with a fresh random salt — the same format ``authenticate`` verifies
against).  The raw key is returned exactly once, on creation; it is never
logged or persisted by this module.
"""

from __future__ import annotations

import secrets
from datetime import UTC, datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request
from loguru import logger
from pydantic import AwareDatetime, BaseModel, Field, field_validator

from distllm.core.api_key_database import ApiKeyStorageError
from distllm.core.api_key_store import get_api_key_store

from ..auth_deps import require_coordinator, require_role
from ..errors import error_openapi_entry

# Shorthand used in route ``responses={...}`` dicts so Swagger UI renders the
# concrete error envelope every failure path returns.
ERR_ENTRY = error_openapi_entry

router = APIRouter(
    prefix="/v1/api-keys",
    tags=["api-keys"],
    dependencies=[Depends(require_coordinator), Depends(require_role("admin"))],
)


class CreateAPIKeyRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=64, description="Human-readable label")
    role: str = Field(default="inference-only", description="Role: admin, user-admin, model-admin, inference-only, read-only, auditor")
    expires_at: AwareDatetime | None = Field(
        default=None, description="Optional future expiration, including a timezone"
    )

    @field_validator("expires_at")
    @classmethod
    def future_expiration(cls, value):
        if value is not None and value <= datetime.now(UTC):
            raise ValueError("expires_at must be in the future")
        return value


class CreateAPIKeyResponse(BaseModel):
    id: str
    label: str
    role: str
    key: str  # Only returned on creation
    created_at: str
    expires_at: str | None = None
    persistent: bool


class APIKeyObject(BaseModel):
    id: str
    label: str
    role: str
    created_at: str
    last_used_at: str | None = None
    expires_at: str | None = None


class APIKeyListResponse(BaseModel):
    object: str = "list"
    data: list[APIKeyObject]
    persistent: bool


def _iso(ts: float | None) -> str:
    """Format a unix timestamp as an ISO-8601 UTC string."""
    if ts is None:
        ts = 0.0
    return datetime.fromtimestamp(ts, tz=UTC).isoformat()


def _created_at_for(store, key_id: str) -> float | None:
    """Best-effort creation timestamp of the newest entry with *key_id*.

    Reads metadata only (list_keys never exposes key material).
    Returns None when the entry cannot be found or has no timestamp.
    """
    created_at: float | None = None
    for entry in store.list_keys():
        if entry["key_id"] == key_id:
            ts = entry.get("created_at")
            if isinstance(ts, (int, float)):
                created_at = float(ts)
    return created_at


@router.post(
    "",
    response_model=CreateAPIKeyResponse,
    status_code=201,
    summary="Create a new API key",
    responses={
        401: ERR_ENTRY("Missing or invalid API key (`Authorization: Bearer <key>`)", type_="auth_error", code="authentication_error"),
        403: ERR_ENTRY("Authenticated but not permitted (requires the admin role)", type_="auth_error", code="forbidden"),
        422: ERR_ENTRY("Invalid label, role, or expiry (must be future and include timezone)", type_="invalid_request_error", code="invalid_request"),
        503: ERR_ENTRY("Authoritative key storage unavailable", type_="service_unavailable", code="service_unavailable"),
    },
)
def create_api_key(body: CreateAPIKeyRequest):
    """Create a new API key.

    The raw key is returned exactly once in the response body; only its
    salted PBKDF2 hash is stored, so it cannot be retrieved again.
    """
    raw_key = f"sk-{secrets.token_urlsafe(40)}"
    try:
        store = get_api_key_store()
        # add_key validates the role and hashes with a fresh random salt via
        # the same code path authenticate() verifies against — never build
        # StoredKey entries by hand here.
        key_id = store.add_key(
            raw_key, role=body.role, label=body.label,
            expires_at=body.expires_at.timestamp() if body.expires_at is not None else None,
        )
        created_at = _iso(_created_at_for(store, key_id))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ApiKeyStorageError as exc:
        raise HTTPException(status_code=503, detail="API-key storage unavailable") from exc

    logger.info(f"API key created: {key_id} (role={body.role}, label={body.label})")
    return CreateAPIKeyResponse(
        id=key_id,
        label=body.label,
        role=body.role,
        key=raw_key,
        created_at=created_at,
        expires_at=body.expires_at.astimezone(UTC).isoformat() if body.expires_at is not None else None,
        persistent=store.persistent,
    )


@router.get(
    "",
    response_model=APIKeyListResponse,
    summary="List all API keys (key values are never returned)",
    responses={
        401: ERR_ENTRY("Missing or invalid API key (`Authorization: Bearer <key>`)", type_="auth_error", code="authentication_error"),
        403: ERR_ENTRY("Authenticated but not permitted (requires the admin role)", type_="auth_error", code="forbidden"),
        503: ERR_ENTRY("Authoritative key storage unavailable", type_="service_unavailable", code="service_unavailable"),
    },
)
def list_api_keys():
    """List all API keys (key values are NOT returned)."""
    try:
        store = get_api_key_store()
        keys = store.list_keys()
    except ApiKeyStorageError as exc:
        raise HTTPException(status_code=503, detail="API-key storage unavailable") from exc
    return APIKeyListResponse(
        persistent=store.persistent,
        data=[
            APIKeyObject(
                id=k["key_id"],
                label=k["label"],
                role=k["role"],
                created_at=_iso(k.get("created_at")),
                expires_at=_iso(k["expires_at"]) if k.get("expires_at") is not None else None,
            )
            for k in keys
        ],
    )


@router.delete(
    "/{key_id}",
    summary="Revoke an API key by ID",
    responses={
        400: ERR_ENTRY("Cannot revoke the API key used for this request", type_="invalid_request_error", code="invalid_request"),
        401: ERR_ENTRY("Missing or invalid API key (`Authorization: Bearer <key>`)", type_="auth_error", code="authentication_error"),
        403: ERR_ENTRY("Authenticated but not permitted (requires the admin role)", type_="auth_error", code="forbidden"),
        404: ERR_ENTRY("API key with the given ID not found", type_="invalid_request_error", code="not_found"),
        409: ERR_ENTRY("Cannot revoke the last active admin key", type_="invalid_request_error", code="conflict"),
        503: ERR_ENTRY("Authoritative key storage unavailable", type_="service_unavailable", code="service_unavailable"),
    },
)
def revoke_api_key(key_id: str, request: Request):
    """Revoke an API key by ID (every stored entry with that ID).

    Revoking the caller's own key is rejected — it would lock the admin out
    mid-session with no remaining management credential.
    """
    caller_key_id = getattr(request.state, "api_key_id", None)
    if caller_key_id is not None and caller_key_id == key_id:
        raise HTTPException(
            status_code=400,
            detail="Cannot revoke the API key used for this request",
        )

    try:
        store = get_api_key_store()
        removed = store.remove_key(key_id, preserve_admin=True)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ApiKeyStorageError as exc:
        raise HTTPException(status_code=503, detail="API-key storage unavailable") from exc
    if not removed:
        raise HTTPException(status_code=404, detail=f"API key '{key_id}' not found")
    logger.info(f"API key revoked: {key_id}")
    return {"status": "revoked", "id": key_id}
