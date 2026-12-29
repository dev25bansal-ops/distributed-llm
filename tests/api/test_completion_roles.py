"""Completion permissions must hold before backend admission and SSE headers."""

import json
import secrets

import pytest
from fastapi.testclient import TestClient

from distllm.api.api_state import g
from distllm.api.server import app
from distllm.core.api_key_store import reset_api_key_store


@pytest.fixture(scope="module")
def role_keys():
    keys = {role: secrets.token_urlsafe(32) for role in
            ("admin", "model-admin", "inference-only", "user-admin", "auditor", "read-only")}
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("API_KEYS", json.dumps({"keys": [
            {"key": key, "role": role, "key_id": role} for role, key in keys.items()
        ]}))
        reset_api_key_store()
        yield keys
        reset_api_key_store()


@pytest.mark.parametrize("role", ("admin", "model-admin", "inference-only", "user-admin", "auditor", "read-only"))
@pytest.mark.parametrize("path", ("/v1/chat/completions", "/v1/completions"))
@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize("max_tokens", (0, 1))
def test_completion_requires_inference_permission(role_keys, monkeypatch, role, path, stream, max_tokens):
    # An absent backend distinguishes permission refusal from an admitted
    # request without loading a model. The live runner verifies 200 responses
    # for permitted roles against a real checkpoint.
    monkeypatch.setattr(g, "coordinator", None)
    body = {"stream": stream, "max_tokens": max_tokens}
    if path == "/v1/chat/completions":
        body["messages"] = [{"role": "user", "content": "hello"}]
    else:
        body["prompt"] = "hello"
    client = TestClient(app)
    response = client.post(path, json=body, headers={"Authorization": f"Bearer {role_keys[role]}"})
    permitted = role in ("admin", "model-admin", "inference-only")
    assert response.status_code == (503 if permitted else 403), response.text
    assert response.headers["content-type"].startswith("application/json")


@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize("path", ("/v1/chat/completions", "/v1/completions"))
def test_completion_without_credentials_is_unauthorized(role_keys, monkeypatch, path, stream):
    monkeypatch.setattr(g, "coordinator", None)
    body = {"stream": stream, "max_tokens": 0, "prompt": "hello",
            "messages": [{"role": "user", "content": "hello"}]}
    response = TestClient(app).post(path, json=body)
    assert response.status_code == 401
