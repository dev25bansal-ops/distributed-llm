"""Route-permission matrix tests for /v1/federated/* (RBAC audit).

Pins:
* read routes (GET /stats, /versions) require a valid key (read-only role
  dependency; every known role satisfies it — explicit defense-in-depth).
* mutating routes (POST/DELETE) reject a read-only key with 403.
* input validation: empty node_id / adapter_path, non-positive or non-finite
  loss are rejected with 422.
* public-key route: unknown node -> 404; rotation replaces cleanly and
  reports ``replaced: true``; old key stops verifying immediately.
* unregistering a node also drops its public key (no stale credential).
"""

from __future__ import annotations

import secrets

import pytest
from cryptography.hazmat.primitives.asymmetric import ed25519
from fastapi.testclient import TestClient

from distllm.api.api_state import g, reset_app_state_for_testing
from distllm.api.circuit_breaker_middleware import (
    CircuitState,
    _breaker as _circuit_breaker,
)
from distllm.api.server import app
from distllm.core.api_key_store import reset_api_key_store
from distllm.dist.byzantine import _encode_public_key, _sign_bytes
from distllm.dist.federated_merge import FederatedMergeCoordinator

ADMIN_KEY = "test-fed-admin-key"
READONLY_KEY = "test-fed-readonly-key"
INFERENCE_KEY = "test-fed-inference-key"

_API_KEYS_JSON = (
    '{"keys": ['
    f'{{"key": "{ADMIN_KEY}", "role": "admin", "label": "admin"}},'
    f'{{"key": "{READONLY_KEY}", "role": "read-only", "label": "ro"}},'
    f'{{"key": "{INFERENCE_KEY}", "role": "inference-only", "label": "inf"}}'
    "]}"
)


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", _API_KEYS_JSON)
    reset_app_state_for_testing()
    reset_api_key_store()
    _circuit_breaker._state = CircuitState.CLOSED
    _circuit_breaker._failures = 0
    _circuit_breaker._successes = 0
    _circuit_breaker._last_failure_time = 0.0
    _circuit_breaker._half_open_calls = 0
    _circuit_breaker._recent_results.clear()


@pytest.fixture
def coord() -> FederatedMergeCoordinator:
    c = FederatedMergeCoordinator(min_nodes_per_round=1)
    c.register_node("n1", dataset_size=100)
    assert c.start_round() is not None
    return c


@pytest.fixture
def client(coord, monkeypatch) -> TestClient:
    original_get = g.get
    monkeypatch.setattr(
        g,
        "get",
        lambda key, default=None: (
            coord if key == "federated_merge" else original_get(key, default)
        ),
    )
    return TestClient(app)


def _auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def _sig(priv, node_id, round_id, path, loss, ds) -> str:
    return _sign_bytes(priv, f"{node_id}|{round_id}|{path}|{loss}|{ds}")


class TestReadRoutesRequireValidKey:
    """GET /stats and /versions: explicit read-only role dependency."""

    @pytest.mark.parametrize("path", ["/v1/federated/stats", "/v1/federated/versions"])
    def test_no_auth_401(self, client, path):
        assert client.get(path).status_code == 401

    @pytest.mark.parametrize("path", ["/v1/federated/stats", "/v1/federated/versions"])
    def test_admin_key_200(self, client, path):
        assert client.get(path, headers=_auth(ADMIN_KEY)).status_code == 200

    @pytest.mark.parametrize("path", ["/v1/federated/stats", "/v1/federated/versions"])
    def test_readonly_key_200(self, client, path):
        # read-only satisfies itself through the role hierarchy
        assert client.get(path, headers=_auth(READONLY_KEY)).status_code == 200

    @pytest.mark.parametrize("path", ["/v1/federated/stats", "/v1/federated/versions"])
    def test_inference_key_200(self, client, path):
        # inference-only satisfies read-only per role_satisfies
        assert client.get(path, headers=_auth(INFERENCE_KEY)).status_code == 200


class TestMutatingRoutesRejectWeakRoles:
    """Admin-only mutations must 403 for read-only / inference-only keys."""

    MUTATIONS = [
        ("POST", "/v1/federated/nodes", {"node_id": "n2"}),
        ("DELETE", "/v1/federated/nodes/n1", None),
        ("POST", "/v1/federated/rounds", None),
        (
            "POST",
            "/v1/federated/rounds/submit",
            {"node_id": "n1", "adapter_path": "/tmp/a.pt", "loss": 0.1},
        ),
        (
            "POST",
            "/v1/federated/nodes/n1/public-key",
            {"public_key": "AAAA"},
        ),
        ("POST", "/v1/federated/rounds/merge", None),
    ]

    @pytest.mark.parametrize("method,path,body", MUTATIONS)
    def test_readonly_403(self, client, method, path, body):
        resp = client.request(method, path, json=body, headers=_auth(READONLY_KEY))
        assert resp.status_code == 403, (path, resp.text)

    @pytest.mark.parametrize("method,path,body", MUTATIONS)
    def test_inference_only_403(self, client, method, path, body):
        resp = client.request(method, path, json=body, headers=_auth(INFERENCE_KEY))
        assert resp.status_code == 403, (path, resp.text)

    @pytest.mark.parametrize("method,path,body", MUTATIONS)
    def test_unauthenticated_401(self, client, method, path, body):
        resp = client.request(method, path, json=body)
        assert resp.status_code == 401, (path, resp.text)


class TestInputValidation422:
    def test_register_empty_node_id_422(self, client):
        resp = client.post(
            "/v1/federated/nodes",
            json={"node_id": ""},
            headers=_auth(ADMIN_KEY),
        )
        assert resp.status_code == 422

    def test_submit_empty_node_id_422(self, client):
        resp = client.post(
            "/v1/federated/rounds/submit",
            json={"node_id": "", "adapter_path": "/tmp/a.pt", "loss": 0.1},
            headers=_auth(ADMIN_KEY),
        )
        assert resp.status_code == 422

    def test_submit_empty_adapter_path_422(self, client):
        resp = client.post(
            "/v1/federated/rounds/submit",
            json={"node_id": "n1", "adapter_path": "", "loss": 0.1},
            headers=_auth(ADMIN_KEY),
        )
        assert resp.status_code == 422

    @pytest.mark.parametrize("bad_loss", [0, 0.0, -1.0])
    def test_submit_nonpositive_loss_422(self, client, bad_loss):
        resp = client.post(
            "/v1/federated/rounds/submit",
            json={
                "node_id": "n1",
                "adapter_path": "/tmp/a.pt",
                "loss": bad_loss,
            },
            headers=_auth(ADMIN_KEY),
        )
        assert resp.status_code == 422

    def test_submit_infinite_loss_422(self, client):
        # JSON has no Infinity literal; 1e999 parses to inf in Python's json
        # decoder, and pydantic allow_inf_nan=False rejects it.
        resp = client.post(
            "/v1/federated/rounds/submit",
            content='{"node_id": "n1", "adapter_path": "/tmp/a.pt", "loss": 1e999}',
            headers={**_auth(ADMIN_KEY), "Content-Type": "application/json"},
        )
        assert resp.status_code == 422


class TestPublicKeyExistenceAndRotation:
    def test_unknown_node_404(self, client):
        priv = ed25519.Ed25519PrivateKey.generate()
        resp = client.post(
            "/v1/federated/nodes/ghost/public-key",
            json={"public_key": _encode_public_key(priv.public_key())},
            headers=_auth(ADMIN_KEY),
        )
        assert resp.status_code == 404
        assert "not registered" in resp.text

    def test_rotation_replaces_cleanly_and_reports_replaced(self, client, coord):
        k1 = ed25519.Ed25519PrivateKey.generate()
        k2 = ed25519.Ed25519PrivateKey.generate()
        r1 = client.post(
            "/v1/federated/nodes/n1/public-key",
            json={"public_key": _encode_public_key(k1.public_key())},
            headers=_auth(ADMIN_KEY),
        )
        assert r1.status_code == 200
        assert r1.json()["replaced"] is False
        # Rotation: register a different key for the same node.
        r2 = client.post(
            "/v1/federated/nodes/n1/public-key",
            json={"public_key": _encode_public_key(k2.public_key())},
            headers=_auth(ADMIN_KEY),
        )
        assert r2.status_code == 200
        assert r2.json()["replaced"] is True

        rid = coord.get_current_round().round_id
        # Old key no longer verifies.
        old_sig = _sig(k1, "n1", rid, "/tmp/a.pt", 0.1, 100)
        resp = client.post(
            "/v1/federated/rounds/submit",
            json={
                "node_id": "n1", "adapter_path": "/tmp/a.pt",
                "loss": 0.1, "dataset_size": 100, "signature": old_sig,
            },
            headers=_auth(ADMIN_KEY),
        )
        assert resp.status_code == 400
        # New key verifies.
        new_sig = _sig(k2, "n1", rid, "/tmp/a.pt", 0.1, 100)
        resp = client.post(
            "/v1/federated/rounds/submit",
            json={
                "node_id": "n1", "adapter_path": "/tmp/a.pt",
                "loss": 0.1, "dataset_size": 100, "signature": new_sig,
            },
            headers=_auth(ADMIN_KEY),
        )
        assert resp.status_code == 200, resp.text

    def test_unregister_drops_public_key_no_stale_credential(self, client, coord):
        """Deleting a node also removes its key; re-registered node is unkeyed."""
        k1 = ed25519.Ed25519PrivateKey.generate()
        resp = client.post(
            "/v1/federated/nodes/n1/public-key",
            json={"public_key": _encode_public_key(k1.public_key())},
            headers=_auth(ADMIN_KEY),
        )
        assert resp.status_code == 200
        assert "n1" in coord._node_public_keys

        # Unregister via the admin route (leaves the current round cleanly
        # because the node is dropped from _nodes and its key is popped).
        resp = client.delete("/v1/federated/nodes/n1", headers=_auth(ADMIN_KEY))
        assert resp.status_code == 200
        assert "n1" not in coord._node_public_keys
        assert "n1" not in coord.get_node_states()

        # Re-register the node and start a fresh round via the API: because
        # the old key was dropped, an unsigned submit is accepted again
        # (default opt-in off) rather than rejected against the stale key.
        assert client.post(
            "/v1/federated/nodes", json={"node_id": "n1", "dataset_size": 50},
            headers=_auth(ADMIN_KEY),
        ).status_code == 200
        assert client.post(
            "/v1/federated/rounds", headers=_auth(ADMIN_KEY)
        ).status_code == 200
        resp = client.post(
            "/v1/federated/rounds/submit",
            json={"node_id": "n1", "adapter_path": "/tmp/a.pt", "loss": 0.1},
            headers=_auth(ADMIN_KEY),
        )
        assert resp.status_code == 200, resp.text

    def test_coordinator_register_returns_replaced_flag(self):
        c = FederatedMergeCoordinator(min_nodes_per_round=1)
        k1 = ed25519.Ed25519PrivateKey.generate()
        k2 = ed25519.Ed25519PrivateKey.generate()
        assert c.register_node_public_key(
            "n1", _encode_public_key(k1.public_key())) is False
        assert c.register_node_public_key(
            "n1", _encode_public_key(k2.public_key())) is True
