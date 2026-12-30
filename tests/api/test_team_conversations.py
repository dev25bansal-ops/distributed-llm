"""Account and conversation routes through the real authentication middleware."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from distllm.api.api_state import _state
from distllm.api.middleware import AuthMiddleware
from distllm.api.quota_middleware import QuotaMiddleware
from distllm.api.routes import conversation_generation as generation
from distllm.api.routes.team import router
from distllm.core.api_key_store import reset_api_key_store
from distllm.core.conversation_store import ConversationStore
from distllm.core.team_store import get_team_store, reset_team_store
from distllm.plugins.auth_plugin import AuthPlugin

ADMIN = {"Authorization": "Bearer account-tests-service-admin"}


def headers(session):
    return {"Authorization": "Bearer " + session["access_token"]}


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTLLM_API_KEYS_DB", str(tmp_path / "keys.sqlite3"))
    monkeypatch.setenv("DISTLLM_TEAM_DB", str(tmp_path / "team.sqlite3"))
    monkeypatch.setenv(
        "API_KEYS",
        json.dumps(
            {
                "keys": [
                    {
                        "key": "account-tests-service-admin",
                        "role": "admin",
                        "key_id": "bootstrap",
                    }
                ]
            }
        ),
    )
    reset_api_key_store()
    reset_team_store()
    old = _state.coordinator
    _state.coordinator = MagicMock()
    app = FastAPI()
    meter = MagicMock()
    meter.enforce_quota.return_value = (True, "")
    monkeypatch.setattr("distllm.api.quota_middleware.get_usage_meter", lambda: meter)
    app.add_middleware(QuotaMiddleware, enable=True, tenant_billing=False)
    plugin = AuthPlugin()
    plugin.on_init({})

    @app.middleware("http")
    async def plugin_auth(request: Request, call_next):
        result = plugin.on_request(
            {
                "path": request.url.path,
                "method": request.method,
                "api_key_role": getattr(request.state, "api_key_role", ""),
            }
        )
        if result and result.get("_reject"):
            return JSONResponse(result, status_code=result["_reject"]["status"])
        return await call_next(request)

    app.add_middleware(AuthMiddleware)
    app.include_router(router)
    app.include_router(generation.router)
    state = SimpleNamespace(mode="normal", calls=[], change=None, closed=False, meter=meter)

    async def completion(request, body):
        state.calls.append(body.model_dump())
        if state.mode == "preflight":
            from fastapi import HTTPException

            raise HTTPException(503, "No model loaded")

        async def stream():
            try:
                frame = (
                    "data: " + json.dumps({"choices": [{"delta": {"content": "Hello "}}]}) + "\n\n"
                )
                if state.mode == "fragmented":
                    yield frame[:11]
                    yield frame[11:]
                else:
                    yield frame
                if state.change:
                    state.change()
                if state.mode == "fail":
                    raise OSError("sensitive backend traceback")
                if state.mode == "truncated":
                    return
                if state.mode == "slow":
                    await asyncio.sleep(1)
                yield "data: " + json.dumps({"choices": [{"delta": {"content": "world"}}]}) + "\n\n"
                yield "data: [DONE]\n\n"
            finally:
                state.closed = True

        return StreamingResponse(stream(), media_type="text/event-stream")

    monkeypatch.setattr(generation, "chat_completions", completion)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, state
    _state.coordinator = old
    reset_api_key_store()
    reset_team_store()


def register(client, name="Alice", role="member"):
    result = client.post("/v1/team/users", headers=ADMIN, json={"name": name, "role": role})
    assert result.status_code == 201
    response = client.post("/v1/auth/invitation", json={"invitation": result.json()["invitation"]})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def conversation(client, session):
    response = client.post(
        "/v1/conversations",
        headers=headers(session),
        json={
            "title": "Personal",
            "system_prompt": "Keep answers concise",
        },
    )
    assert response.status_code == 201
    return response.json()["id"]


def test_invitation_exchange_needs_no_service_key_and_cannot_replay(service):
    client, _ = service
    issued = client.post("/v1/team/users", headers=ADMIN, json={"name": "Alice"}).json()
    for status in (200, 401):
        response = client.post("/v1/auth/invitation", json={"invitation": issued["invitation"]})
        assert response.status_code == status
        if status == 200:
            session = response.json()
    assert issued["invitation"] not in response.text
    assert client.get("/v1/account", headers=headers(session)).json()["name"] == "Alice"
    reset_team_store()
    assert client.get("/v1/account", headers=headers(session)).status_code == 200
    assert client.post("/v1/account/logout", headers=headers(session)).status_code == 204
    assert client.get("/v1/account", headers=headers(session)).status_code == 401


def test_roles_and_service_keys_do_not_open_personal_history(service):
    client, _ = service
    alice = register(client)
    identity = conversation(client, alice)
    assert client.get("/v1/team/users", headers=headers(alice)).status_code == 403
    assert (
        client.post(
            "/v1/team/users", headers=headers(alice), json={"name": "Escalate", "role": "admin"}
        ).status_code
        == 403
    )
    for path in ("/v1/account", "/v1/conversations", f"/v1/conversations/{identity}"):
        assert client.get(path, headers=ADMIN).status_code == 403
    admin = register(client, "Team admin", "admin")
    assert client.get("/v1/team/users", headers=headers(admin)).status_code == 200
    assert client.get(f"/v1/conversations/{identity}", headers=headers(admin)).status_code == 404
    assert client.get("/v1/conversations", headers=headers(admin)).json() == {"data": []}


def test_disable_revokes_sessions_and_invites(service):
    client, _ = service
    alice = register(client)
    identity = alice["user"]["id"]
    invite = client.post(f"/v1/team/users/{identity}/invitation", headers=ADMIN).json()[
        "invitation"
    ]
    assert (
        client.patch(
            f"/v1/team/users/{identity}", headers=ADMIN, json={"active": False}
        ).status_code
        == 200
    )
    assert client.get("/v1/account", headers=headers(alice)).status_code == 401
    assert client.post("/v1/auth/invitation", json={"invitation": invite}).status_code == 401


def test_sharing_requires_history_acknowledgement_and_owner(service):
    client, _ = service
    alice, bob = register(client), register(client, "Bob")
    identity = conversation(client, alice)
    path = f"/v1/conversations/{identity}/members/{bob['user']['id']}"
    for payload in ({"role": "viewer"}, {"role": "viewer", "include_history": False}):
        assert client.put(path, headers=headers(alice), json=payload).status_code == 422
    assert (
        client.put(
            path, headers=headers(alice), json={"role": "viewer", "include_history": True}
        ).status_code
        == 200
    )
    detail = client.get(f"/v1/conversations/{identity}", headers=headers(bob))
    assert detail.json()["permission"] == "viewer"
    assert detail.headers["cache-control"] == "no-store"
    assert (
        client.patch(
            f"/v1/conversations/{identity}", headers=headers(bob), json={"title": "No"}
        ).status_code
        == 403
    )
    assert client.delete(f"/v1/conversations/{identity}", headers=headers(bob)).status_code == 403
    assert client.delete(path, headers=headers(bob)).status_code == 403
    assert client.delete(path, headers=headers(alice)).status_code == 204
    assert client.get(f"/v1/conversations/{identity}", headers=headers(bob)).status_code == 404


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode", ["normal", "fragmented"])
def test_generation_commits_and_uses_only_server_history(service, stream, mode):
    client, state = service
    state.mode = mode
    alice = register(client)
    identity = conversation(client, alice)
    path = f"/v1/conversations/{identity}"
    response = client.post(
        path + "/messages",
        headers=headers(alice),
        json={"content": "First", "version": 0, "stream": stream},
    )
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    if stream:
        assert "conversation.committed" in response.text
        assert response.text.rstrip().endswith("data: [DONE]")
    else:
        assert response.json()["message"]["content"] == "Hello world"
    saved = client.get(path, headers=headers(alice)).json()
    assert saved["version"] == 1 and not saved["generating"]
    assert [m["content"] for m in saved["messages"]] == ["First", "Hello world"]
    assert (
        client.post(
            path + "/messages", headers=headers(alice), json={"content": "Stale", "version": 0}
        ).status_code
        == 409
    )
    assert (
        client.post(
            path + "/messages", headers=headers(alice), json={"content": "Next", "version": 1}
        ).status_code
        == 200
    )
    assert [m["content"] for m in state.calls[-1]["messages"]] == [
        "Keep answers concise",
        "First",
        "Hello world",
        "Next",
    ]
    assert state.calls[-1]["user"] == alice["user"]["id"]
    assert state.closed


@pytest.mark.parametrize("field", ["owner_id", "messages", "author_id", "user"])
def test_client_cannot_inject_owner_or_history(service, field):
    client, state = service
    alice = register(client)
    identity = conversation(client, alice)
    result = client.post(
        f"/v1/conversations/{identity}/messages",
        headers=headers(alice),
        json={"content": "Hello", "version": 0, field: "forged"},
    )
    assert result.status_code == 422 and not state.calls


@pytest.mark.parametrize("mode,status", [("preflight", 503), ("fail", 502), ("truncated", 502)])
@pytest.mark.parametrize("stream", [False, True])
def test_failures_release_turn_and_never_save_partial_history(service, mode, status, stream):
    client, state = service
    state.mode = mode
    alice = register(client)
    identity = conversation(client, alice)
    path = f"/v1/conversations/{identity}"
    response = client.post(
        path + "/messages",
        headers=headers(alice),
        json={"content": "Hello", "version": 0, "stream": stream},
    )
    assert response.status_code == (200 if stream and mode != "preflight" else status)
    assert "sensitive backend" not in response.text
    if stream:
        assert "[DONE]" not in response.text
        assert "conversation.committed" not in response.text
    saved = client.get(path, headers=headers(alice)).json()
    assert saved["version"] == 0 and saved["messages"] == [] and not saved["generating"]


@pytest.mark.parametrize("change", ["remove", "downgrade", "disable", "logout"])
def test_midstream_permission_change_stops_tokens_and_commit(service, change):
    client, state = service
    alice, bob = register(client), register(client, "Bob")
    identity = conversation(client, alice)
    store = ConversationStore(get_team_store())
    aid, bid = alice["user"]["id"], bob["user"]["id"]
    store.share(aid, identity, bid, "editor")
    principal = store.team.authenticate(bob["access_token"])
    if change == "remove":
        state.change = lambda: store.unshare(aid, identity, bid)
    elif change == "downgrade":
        state.change = lambda: store.share(aid, identity, bid, "viewer")
    elif change == "disable":
        state.change = lambda: store.team.set_user_active(bid, False)
    else:
        state.change = lambda: store.team.logout(principal["session_id"], bid)
    response = client.post(
        f"/v1/conversations/{identity}/messages",
        headers=headers(bob),
        json={"content": "Hi", "version": 0, "stream": True},
    )
    assert '"error"' in response.text
    assert "world" not in response.text and "[DONE]" not in response.text
    assert store.get(aid, identity)["messages"] == []
    assert not store.get(aid, identity)["generating"]
    assert state.closed


def test_timeout_during_slow_token_releases_lease(service, monkeypatch):
    client, state = service
    state.mode = "slow"
    monkeypatch.setattr(generation, "HEARTBEAT_SECONDS", 0.01)
    monkeypatch.setattr(generation, "GENERATION_TIMEOUT_SECONDS", 0.1)
    alice = register(client)
    identity = conversation(client, alice)
    response = client.post(
        f"/v1/conversations/{identity}/messages",
        headers=headers(alice),
        json={"content": "Hi", "version": 0},
    )
    assert response.status_code == 504
    assert not client.get(f"/v1/conversations/{identity}", headers=headers(alice)).json()[
        "generating"
    ]
    assert state.closed


def test_storage_loss_fails_closed_with_sanitized_response(service):
    client, _ = service
    alice = register(client)
    path = get_team_store().path
    path.rename(path.with_suffix(".moved"))
    response = client.get("/v1/conversations", headers=headers(alice))
    assert response.status_code == 503
    assert str(path) not in response.text and alice["access_token"] not in response.text
    assert not path.exists()


@pytest.mark.parametrize("stream", [False, True])
def test_owned_generation_obeys_user_quota_and_records_estimated_usage(service, stream):
    client, state = service
    alice = register(client)
    identity = conversation(client, alice)
    path = f"/v1/conversations/{identity}/messages"
    state.meter.enforce_quota.return_value = (False, "Quota reached")
    blocked = client.post(
        path, headers=headers(alice), json={"content": "First", "version": 0, "stream": stream}
    )
    assert blocked.status_code == 429 and not state.calls
    assert state.meter.enforce_quota.call_args.args == ("team-" + alice["user"]["id"],)
    state.meter.enforce_quota.return_value = (True, "")
    state.meter.record_request.reset_mock()
    accepted = client.post(
        path, headers=headers(alice), json={"content": "First", "version": 0, "stream": stream}
    )
    assert accepted.status_code == 200
    usage = state.meter.record_request.call_args.kwargs
    assert usage["tenant_id"] == "team-" + alice["user"]["id"]
    assert usage["input_tokens"] > 0 and usage["output_tokens"] > 0
    # Merely fetching personal history does not consume an inference quota.
    state.meter.enforce_quota.reset_mock()
    assert client.get(f"/v1/conversations/{identity}", headers=headers(alice)).status_code == 200
    state.meter.enforce_quota.assert_not_called()
