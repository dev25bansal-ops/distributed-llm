"""Tests for federated signing routes: signature pass-through + public-key
registration (POST /v1/federated/nodes/{node_id}/public-key).

Uses a real FederatedMergeCoordinator (no mock) behind ``g.get`` so the
signature verification path is exercised end to end.  Auth conventions
mirror tests/api/test_federated.py: single admin API_KEY env var, full app
TestClient with the API key middleware.
"""

from __future__ import annotations

import base64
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


@pytest.fixture(autouse=True)
def _clean_state() -> None:
    import os as _os

    _os.environ.pop("API_KEYS", None)
    reset_app_state_for_testing()
    reset_api_key_store()
    _circuit_breaker._state = CircuitState.CLOSED
    _circuit_breaker._failures = 0
    _circuit_breaker._successes = 0
    _circuit_breaker._last_failure_time = 0.0
    _circuit_breaker._half_open_calls = 0
    _circuit_breaker._recent_results.clear()


@pytest.fixture
def admin_key() -> str:
    return secrets.token_hex(32)


@pytest.fixture
def coord() -> FederatedMergeCoordinator:
    c = FederatedMergeCoordinator(min_nodes_per_round=1)
    c.register_node("n1", dataset_size=100)
    assert c.start_round() is not None
    return c


@pytest.fixture
def client(admin_key: str, coord, monkeypatch) -> TestClient:
    monkeypatch.setenv("API_KEY", admin_key)
    reset_api_key_store()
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


class TestRegisterPublicKeyRoute:
    def test_register_key_success(self, client, admin_key, coord):
        priv = ed25519.Ed25519PrivateKey.generate()
        pub_b64 = _encode_public_key(priv.public_key())
        resp = client.post(
            "/v1/federated/nodes/n1/public-key",
            json={"public_key": pub_b64},
            headers=_auth(admin_key),
        )
        assert resp.status_code == 200, resp.text
        assert resp.json() == {
            "status": "registered", "node_id": "n1", "replaced": False
        }
        # Key is really in the coordinator.
        assert "n1" in coord._node_public_keys

    def test_register_key_then_signed_submit_accepted(self, client, admin_key, coord):
        priv = ed25519.Ed25519PrivateKey.generate()
        resp = client.post(
            "/v1/federated/nodes/n1/public-key",
            json={"public_key": _encode_public_key(priv.public_key())},
            headers=_auth(admin_key),
        )
        assert resp.status_code == 200
        rid = coord.get_current_round().round_id
        sig = _sig(priv, "n1", rid, "/tmp/a.pt", 0.1, 100)
        resp = client.post(
            "/v1/federated/rounds/submit",
            json={
                "node_id": "n1",
                "adapter_path": "/tmp/a.pt",
                "loss": 0.1,
                "dataset_size": 100,
                "signature": sig,
            },
            headers=_auth(admin_key),
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["status"] == "submitted"

    def test_invalid_public_key_returns_400(self, client, admin_key):
        resp = client.post(
            "/v1/federated/nodes/n1/public-key",
            json={"public_key": "not-a-valid-ed25519-key!!"},
            headers=_auth(admin_key),
        )
        assert resp.status_code == 400

    def test_empty_public_key_returns_400(self, client, admin_key):
        resp = client.post(
            "/v1/federated/nodes/n1/public-key",
            json={"public_key": "   "},
            headers=_auth(admin_key),
        )
        assert resp.status_code == 400

    def test_register_key_no_coordinator_503(self, client, admin_key, monkeypatch):
        monkeypatch.setattr(g, "get", lambda key, default=None: None)
        priv = ed25519.Ed25519PrivateKey.generate()
        resp = client.post(
            "/v1/federated/nodes/n1/public-key",
            json={"public_key": _encode_public_key(priv.public_key())},
            headers=_auth(admin_key),
        )
        assert resp.status_code == 503

    def test_register_key_requires_auth(self, client):
        priv = ed25519.Ed25519PrivateKey.generate()
        resp = client.post(
            "/v1/federated/nodes/n1/public-key",
            json={"public_key": _encode_public_key(priv.public_key())},
        )
        assert resp.status_code == 401


class TestSubmitSignaturePassThrough:
    def test_signed_submit_with_wrong_signature_rejected_400(
        self, client, admin_key, coord
    ):
        priv = ed25519.Ed25519PrivateKey.generate()
        client.post(
            "/v1/federated/nodes/n1/public-key",
            json={"public_key": _encode_public_key(priv.public_key())},
            headers=_auth(admin_key),
        )
        resp = client.post(
            "/v1/federated/rounds/submit",
            json={
                "node_id": "n1",
                "adapter_path": "/tmp/a.pt",
                "loss": 0.1,
                "dataset_size": 100,
                "signature": "AAAA",
            },
            headers=_auth(admin_key),
        )
        assert resp.status_code == 400
        assert "Adapter not accepted" in resp.text

    def test_signature_field_is_optional_unsigned_unkeyed_still_works(
        self, client, admin_key
    ):
        resp = client.post(
            "/v1/federated/rounds/submit",
            json={
                "node_id": "n1",
                "adapter_path": "/tmp/a.pt",
                "loss": 0.1,
                "dataset_size": 100,
            },
            headers=_auth(admin_key),
        )
        assert resp.status_code == 200

    def test_keyed_node_unsigned_submit_rejected(self, client, admin_key, coord):
        priv = ed25519.Ed25519PrivateKey.generate()
        client.post(
            "/v1/federated/nodes/n1/public-key",
            json={"public_key": _encode_public_key(priv.public_key())},
            headers=_auth(admin_key),
        )
        resp = client.post(
            "/v1/federated/rounds/submit",
            json={
                "node_id": "n1",
                "adapter_path": "/tmp/a.pt",
                "loss": 0.1,
                "dataset_size": 100,
            },
            headers=_auth(admin_key),
        )
        assert resp.status_code == 400


class TestRequireSignedSubmissionsFlag:
    """Coordinator-level opt-in flag: unkeyed nodes rejected when True."""

    def test_flag_true_rejects_unkeyed_submit(self, admin_key, monkeypatch):
        c = FederatedMergeCoordinator(
            min_nodes_per_round=1, require_signed_submissions=True)
        c.register_node("n1", dataset_size=100)
        c.start_round()
        assert c.submit_node_adapter(
            "n1", "/tmp/a.pt", 0.1, dataset_size=100) is False

    def test_flag_true_accepts_keyed_signed_submit(self):
        from distllm.dist.byzantine import _encode_public_key as enc

        priv = ed25519.Ed25519PrivateKey.generate()
        c = FederatedMergeCoordinator(
            min_nodes_per_round=1, require_signed_submissions=True)
        c.register_node("n1", dataset_size=100)
        c.register_node_public_key("n1", enc(priv.public_key()))
        c.start_round()
        rid = c.get_current_round().round_id
        sig = _sig(priv, "n1", rid, "/tmp/a.pt", 0.1, 100)
        assert c.submit_node_adapter(
            "n1", "/tmp/a.pt", 0.1, dataset_size=100, signature=sig) is True

    def test_default_false_accepts_unkeyed_submit(self):
        c = FederatedMergeCoordinator(min_nodes_per_round=1)
        c.register_node("n1", dataset_size=100)
        c.start_round()
        assert c.require_signed_submissions is False
        assert c.submit_node_adapter(
            "n1", "/tmp/a.pt", 0.1, dataset_size=100) is True

    def test_env_var_sets_flag(self, monkeypatch):
        monkeypatch.setenv("DISTLLM_FEDERATED_REQUIRE_SIGNED", "1")
        c = FederatedMergeCoordinator(min_nodes_per_round=1)
        assert c.require_signed_submissions is True
        monkeypatch.setenv("DISTLLM_FEDERATED_REQUIRE_SIGNED", "0")
        c2 = FederatedMergeCoordinator(min_nodes_per_round=1)
        assert c2.require_signed_submissions is False

    def test_constructor_arg_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("DISTLLM_FEDERATED_REQUIRE_SIGNED", "0")
        c = FederatedMergeCoordinator(
            min_nodes_per_round=1, require_signed_submissions=True)
        assert c.require_signed_submissions is True
