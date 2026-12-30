"""Exercise durable key APIs through the real authentication middleware."""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from distllm.api.api_state import _state
from distllm.api.auth_deps import require_role
from distllm.api.middleware import AuthMiddleware
from distllm.api.routes.api_keys import router
from distllm.core.api_key_store import get_api_key_store, reset_api_key_store

ADMIN = "persistence-test-admin-credential"
HEADER = {"Authorization": f"Bearer {ADMIN}"}


@pytest.fixture
def service(tmp_path, monkeypatch):
    path = tmp_path / "api-keys.sqlite3"
    monkeypatch.setenv("DISTLLM_API_KEYS_DB", str(path))
    monkeypatch.setenv(
        "API_KEYS",
        json.dumps({"keys": [{"key": ADMIN, "role": "admin", "key_id": "administrator"}]}),
    )
    reset_api_key_store()
    original = _state.coordinator
    _state.coordinator = MagicMock()
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(router)

    @app.get("/identity")
    def identity(request: Request):
        return {"id": request.state.api_key_id, "role": request.state.api_key_role}

    @app.get("/inference-operation")
    async def inference_operation(request: Request):
        await require_role("inference-only")(request)
        return {"allowed": True}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, path
    _state.coordinator = original
    reset_api_key_store()


def test_create_use_restart_list_revoke_restart(service):
    client, path = service
    expires_at = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    response = client.post(
        "/v1/api-keys", headers=HEADER, json={"label": "editor", "expires_at": expires_at}
    )
    assert response.status_code == 201
    created = response.json()
    assert created["persistent"] is True
    assert created["expires_at"] == expires_at
    key_header = {"Authorization": f"Bearer {created['key']}"}
    assert client.get("/identity", headers=key_header).json() == {
        "id": created["id"],
        "role": "inference-only",
    }
    reset_api_key_store()
    assert client.get("/inference-operation", headers=key_header).status_code == 200
    listing = client.get("/v1/api-keys", headers=HEADER)
    assert listing.status_code == 200
    assert listing.json()["persistent"] is True
    assert created["key"] not in listing.text
    assert ADMIN not in listing.text
    assert created["key"].encode() not in path.read_bytes()
    assert client.delete(f"/v1/api-keys/{created['id']}", headers=HEADER).status_code == 200
    assert client.get("/identity", headers=key_header).status_code == 401
    reset_api_key_store()
    assert client.get("/identity", headers=key_header).status_code == 401


def test_scoped_role_cannot_manage_keys(service):
    client, _ = service
    created = client.post("/v1/api-keys", headers=HEADER, json={"label": "client"}).json()
    headers = {"Authorization": f"Bearer {created['key']}"}
    assert (
        client.post(
            "/v1/api-keys", headers=headers, json={"label": "escalation", "role": "admin"}
        ).status_code
        == 403
    )
    assert client.get("/v1/api-keys", headers=headers).status_code == 403
    assert client.delete("/v1/api-keys/administrator", headers=headers).status_code == 403


def test_expiry_is_enforced_after_authentication_was_cached(service, monkeypatch):
    client, _ = service
    deadline = time.time() + 3600
    response = client.post(
        "/v1/api-keys",
        headers=HEADER,
        json={"label": "expires", "expires_at": datetime.fromtimestamp(deadline, UTC).isoformat()},
    )
    assert response.status_code == 201
    headers = {"Authorization": f"Bearer {response.json()['key']}"}
    assert client.get("/identity", headers=headers).status_code == 200
    monkeypatch.setattr("distllm.core.api_key_store.time.time", lambda: deadline + 1)
    assert client.get("/identity", headers=headers).status_code == 401


@pytest.mark.parametrize("expires_at", ["2000-01-01T00:00:00Z", "2100-01-01T00:00:00", "invalid"])
def test_api_refuses_past_naive_or_invalid_expiry(service, expires_at):
    client, _ = service
    response = client.post(
        "/v1/api-keys", headers=HEADER, json={"label": "bad expiry", "expires_at": expires_at}
    )
    assert response.status_code == 422
    assert get_api_key_store().get_key_count() == 1


def test_storage_loss_rejects_warm_credentials_and_keeps_liveness(service):
    client, path = service
    assert client.get("/identity", headers=HEADER).status_code == 200
    path.rename(path.with_suffix(".moved"))
    response = client.get("/identity", headers=HEADER)
    assert response.status_code == 503
    assert "storage" in response.text
    assert ADMIN not in response.text
    assert str(path) not in response.text
    assert client.get("/health").status_code == 200
    assert not path.exists()


def test_self_revocation_is_still_rejected(service):
    client, _ = service
    assert client.delete("/v1/api-keys/administrator", headers=HEADER).status_code == 400
    reset_api_key_store()
    assert client.get("/identity", headers=HEADER).status_code == 200


def test_create_write_failure_returns_503_and_creates_no_memory_only_key(service):
    client, _ = service
    store = get_api_key_store()
    with patch.object(store._database, "_write", side_effect=sqlite3.OperationalError("disk full")):
        response = client.post("/v1/api-keys", headers=HEADER, json={"label": "failed-create"})
    assert response.status_code == 503
    assert "disk full" not in response.text
    assert store.get_key_count() == 1


def test_revoke_write_failure_returns_503_without_claiming_success(service):
    client, _ = service
    created = client.post("/v1/api-keys", headers=HEADER, json={"label": "retained"}).json()
    store = get_api_key_store()
    with patch.object(store._database, "_write", side_effect=sqlite3.OperationalError("disk full")):
        response = client.delete(f"/v1/api-keys/{created['id']}", headers=HEADER)
    assert response.status_code == 503
    assert "disk full" not in response.text
    reset_api_key_store()
    headers = {"Authorization": f"Bearer {created['key']}"}
    assert client.get("/identity", headers=headers).status_code == 200
