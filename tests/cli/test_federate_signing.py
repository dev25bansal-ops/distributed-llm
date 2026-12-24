"""Tests for distllm.cli.federate_signing (pure-function signing helpers).

Also covers the CLI `federate register-key` command's public-key derivation
path.  No server needed: signing is pure Ed25519 over the canonical payload
``node_id|round_id|adapter_path|loss|dataset_size``.
"""

from __future__ import annotations

import base64

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from distllm.dist.byzantine import _encode_public_key, _verify_bytes
from distllm.cli.federate_signing import (
    canonical_payload,
    derive_public_key_b64,
    sign_adapter_submission,
)


def _keypair_b64() -> tuple[str, str]:
    priv = ed25519.Ed25519PrivateKey.generate()
    seed = priv.private_bytes(
        serialization.Encoding.Raw,
        serialization.PrivateFormat.Raw,
        serialization.NoEncryption(),
    )
    return base64.b64encode(seed).decode("ascii"), _encode_public_key(priv.public_key())


class TestSigningHelpers:
    def test_canonical_payload_shape(self):
        assert (
            canonical_payload("n1", "round-7", "/tmp/a.pt", 0.25, 42)
            == "n1|round-7|/tmp/a.pt|0.25|42"
        )

    def test_derive_public_key_matches_signing_key(self):
        seed_b64, expected_pub = _keypair_b64()
        assert derive_public_key_b64(seed_b64) == expected_pub

    def test_signature_verifies_against_derived_public_key(self):
        seed_b64, pub_b64 = _keypair_b64()
        sig = sign_adapter_submission(
            seed_b64,
            node_id="n1",
            round_id="federated-round-1234",
            adapter_path="/tmp/a.pt",
            loss=0.1,
            dataset_size=100,
        )
        payload = canonical_payload(
            "n1", "federated-round-1234", "/tmp/a.pt", 0.1, 100)
        from distllm.dist.byzantine import _decode_public_key

        assert _verify_bytes(_decode_public_key(pub_b64), payload, sig) is True

    def test_signature_rejected_for_tampered_dataset_size(self):
        seed_b64, pub_b64 = _keypair_b64()
        sig = sign_adapter_submission(
            seed_b64, "n1", "r1", "/tmp/a.pt", 0.1, 100)
        from distllm.dist.byzantine import _decode_public_key

        tampered = canonical_payload("n1", "r1", "/tmp/a.pt", 0.1, 999)
        assert _verify_bytes(_decode_public_key(pub_b64), tampered, sig) is False

    def test_bad_signing_key_raises(self):
        with pytest.raises(ValueError, match="32-byte"):
            derive_public_key_b64(base64.b64encode(b"short").decode())

    def test_accepts_32_byte_seed(self):
        seed_b64, _ = _keypair_b64()
        assert len(base64.b64decode(seed_b64)) == 32


class TestRegisterKeyCommandDerivation:
    def test_cli_register_key_derives_public_key_and_posts(self, monkeypatch):
        """`model federate register-key --signing-key ...` derives pubkey + POSTs."""
        import httpx
        from typer.testing import CliRunner

        from distllm.cli.main import app

        seed_b64, expected_pub = _keypair_b64()
        captured = {}

        class FakeResp:
            status_code = 200
            text = ""

        class FakeClient:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def post(self, url, *a, **k):
                captured["url"] = url
                captured["json"] = k.get("json")
                return FakeResp()

        monkeypatch.setattr(httpx, "Client", FakeClient)
        result = CliRunner().invoke(
            app,
            ["model", "federate", "register-key",
             "--node-id", "n1", "--signing-key", seed_b64],
        )
        assert result.exit_code == 0, result.output
        assert captured["url"].endswith(
            "/v1/federated/nodes/n1/public-key")
        assert captured["json"] == {"public_key": expected_pub}


class TestFederateFlowAgainstFreshCoordinator:
    """Regression: `federate train` / `register-key` must work on a fresh
    coordinator — register the node and start a round before submitting."""

    def test_register_key_registers_node_first(self, monkeypatch):
        import httpx
        from typer.testing import CliRunner

        from distllm.cli.main import app

        seed_b64, _ = _keypair_b64()
        calls: list[str] = []

        class FakeResp:
            status_code = 200
            text = ""

        class FakeClient:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def post(self, url, *a, **k):
                calls.append(url)
                return FakeResp()

        monkeypatch.setattr(httpx, "Client", FakeClient)
        result = CliRunner().invoke(
            app,
            ["model", "federate", "register-key",
             "--node-id", "n1", "--signing-key", seed_b64],
        )
        assert result.exit_code == 0, result.output
        # Node registration must happen before the public-key POST.
        assert calls[-2].endswith("/v1/federated/nodes")
        assert calls[-1].endswith("/v1/federated/nodes/n1/public-key")

    def test_train_registers_node_and_starts_round(self, monkeypatch, tmp_path):
        """Fresh coordinator (no nodes, no round): train must register + start."""
        import httpx
        from typer.testing import CliRunner

        from distllm.cli.main import app

        data = tmp_path / "train.jsonl"
        data.write_text('{"prompt":"a","response":"b"}\n', encoding="utf-8")

        calls: list[tuple[str, str, dict | None]] = []
        state = {"registered": False, "round": None}

        class FakeMgr:
            def __init__(self, *a, **k):
                pass

            def set_base_model(self, *a, **k):
                return None

            def load_adapter(self, *a, **k):
                return True

            def start_federated_training(self, **kw):
                return {"adapter_id": "a", "avg_loss": 0.5, "steps": 1,
                        "epochs": 1, "weights": {}}

        class FakePartitioner:
            def __init__(self, *a, **k):
                self.full_model = object()
                self.tokenizer = object()

            def load_full_model(self):
                return None

        class FakeResp:
            def __init__(self, status_code: int, payload: dict | None = None):
                self.status_code = status_code
                self._payload = payload or {}
                self.text = ""

            def json(self):
                return self._payload

        class FakeClient:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def post(self, url, *a, **k):
                calls.append(("POST", url, k.get("json")))
                if url.endswith("/v1/federated/nodes"):
                    state["registered"] = True
                    return FakeResp(200, {"node_id": "cli-a", "status": "idle"})
                if url.endswith("/v1/federated/rounds"):
                    if not state["registered"]:
                        return FakeResp(400, {"detail": "Not enough nodes"})
                    state["round"] = "federated-round-test"
                    return FakeResp(200, {"round_id": state["round"]})
                if url.endswith("/v1/federated/rounds/submit"):
                    if state["round"] is None:
                        return FakeResp(400, {"detail": "Adapter not accepted"})
                    return FakeResp(200, {"status": "submitted"})
                if url.endswith("/v1/federated/rounds/merge"):
                    return FakeResp(200, {"status": "merged", "path": "/tmp/merged.pt"})
                return FakeResp(200, {})

            def get(self, url, *a, **k):
                calls.append(("GET", url, None))
                if url.endswith("/v1/federated/stats"):
                    return FakeResp(200, {
                        "current_round_id": state["round"],
                        "current_round_status": "collecting" if state["round"] else None,
                    })
                return FakeResp(200, {})

        monkeypatch.setattr("distllm.models.adapter.AdapterManager", FakeMgr)
        monkeypatch.setattr("distllm.models.partitioner.ModelPartitioner", FakePartitioner)
        monkeypatch.setattr(httpx, "Client", FakeClient)

        result = CliRunner().invoke(app, [
            "model", "federate", "train",
            "--model", "m", "--adapter", "a", "--data", str(data),
            "--epochs", "1", "--rounds", "1",
        ])
        assert result.exit_code == 0, result.output
        paths = [u for _, u, _ in calls]
        assert any(u.endswith("/v1/federated/nodes") for u in paths)
        assert any(u.endswith("/v1/federated/rounds") for u in paths)
        assert "Federated training complete" in result.output
