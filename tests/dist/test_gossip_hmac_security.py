"""Negative security tests for the gossip protocol HMAC path.

Mirrors the Kademlia DHT negative-test pattern (``test_kademlia_dht_security.py``)
against ``GossipProtocol``:

1. ``verify_message`` rejects missing / empty / forged / wrong-key / tampered
   signatures and tampered bodies.
2. ``authorize_fetch_request`` fails closed with a shared key configured:
   missing, malformed, and invalid signatures are rejected.
3. The signing scope covers every field that ``process_advertisement`` /
   ``handle_bloom_exchange`` consume — a captured signed message must not be
   re-wrappable with attacker-chosen outer fields (``_body`` bypass).
4. ``process_advertisement`` / ``process_response`` ignore unsigned or
   tampered inputs without mutating state.
5. A shared key configured via ``hmac_key`` or ``DISTLLM_GOSSIP_HMAC_KEY``
   behaves identically.
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import sys
from pathlib import Path

# Pin imports to THIS worktree's src/ (see test_kademlia_dht_security.py):
# an editable install may point ``distllm`` at a sibling worktree.
_THIS_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_THIS_SRC) not in sys.path:
    sys.path.insert(0, str(_THIS_SRC))

_GOSSIP_PATH = _THIS_SRC / "distllm" / "dist" / "p2p" / "gossip.py"


def _load_gossip_module():
    try:
        mod = importlib.import_module("distllm.dist.p2p.gossip")
        mod_file = getattr(mod, "__file__", None)
        if mod_file and Path(mod_file).resolve() == _GOSSIP_PATH.resolve():
            return mod
    except ImportError:
        pass
    alt = "_worktree_gossip_under_test"
    spec = importlib.util.spec_from_file_location(alt, _GOSSIP_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {_GOSSIP_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alt] = mod
    spec.loader.exec_module(mod)
    return mod


_gossip = _load_gossip_module()
GossipProtocol = _gossip.GossipProtocol

import pytest  # noqa: E402

SHARED_KEY = "gossip-shared-secret-for-security-tests"
OTHER_KEY = "a-completely-different-gossip-secret"
GOSSIP_ENV_KEY = "DISTLLM_GOSSIP_HMAC_KEY"


@pytest.fixture(autouse=True)
def _scrub_gossip_env(monkeypatch):
    """Isolate each test from ambient gossip key / insecure-mode settings."""
    monkeypatch.delenv(GOSSIP_ENV_KEY, raising=False)
    monkeypatch.delenv("DISTLLM_ALLOW_INSECURE_GOSSIP_KEY", raising=False)
    monkeypatch.delenv("DISTLLM_DEV_MODE", raising=False)


def _proto(node_id: str = "node-a", key: str = SHARED_KEY) -> GossipProtocol:
    return GossipProtocol(node_id=node_id, hmac_key=key)


# ---------------------------------------------------------------------------
# 1. verify_message negative cases
# ---------------------------------------------------------------------------


class TestVerifyMessageRejects:
    def test_missing_hmac_rejected(self):
        p = _proto()
        assert p.verify_message({"node_id": "node-b", "cache_prefixes": ["x"]}) is False

    @pytest.mark.parametrize("bad_sig", ["", "deadbeef", "0" * 64, "not-hex", "zz" * 32])
    def test_forged_signatures_rejected(self, bad_sig):
        p = _proto()
        msg = {"node_id": "node-b", "cache_prefixes": ["x"], "_hmac": bad_sig}
        assert p.verify_message(msg) is False

    @pytest.mark.parametrize("bad_sig", [None, 12345, ["x"], {"x": 1}, True])
    def test_non_string_signature_rejected_not_raises(self, bad_sig):
        p = _proto()
        msg = {"node_id": "node-b", "_hmac": bad_sig}
        assert p.verify_message(msg) is False

    def test_wrong_key_rejected(self):
        signer = _proto("node-b", OTHER_KEY)
        verifier = _proto("node-a", SHARED_KEY)
        signed = signer.sign_message({"node_id": "node-b", "cache_prefixes": ["x"]})
        assert verifier.verify_message(signed) is False

    def test_tampered_body_field_rejected(self):
        p = _proto()
        signed = p.sign_message({"node_id": "node-b", "cache_prefixes": ["x"]})
        signed["cache_prefixes"] = ["evil"]
        assert p.verify_message(signed) is False

    def test_tampered_added_field_rejected(self):
        p = _proto()
        signed = p.sign_message({"node_id": "node-b", "cache_prefixes": ["x"]})
        signed["injected"] = "evil"
        assert p.verify_message(signed) is False

    def test_tampered_removed_field_rejected(self):
        p = _proto()
        signed = p.sign_message({"node_id": "node-b", "cache_prefixes": ["x"], "n": 1})
        del signed["n"]
        assert p.verify_message(signed) is False

    def test_single_bit_flip_in_signature_rejected(self):
        p = _proto()
        signed = p.sign_message({"node_id": "node-b", "cache_prefixes": ["x"]})
        sig = signed["_hmac"]
        signed["_hmac"] = ("1" if sig[0] == "0" else "0") + sig[1:]
        assert p.verify_message(signed) is False

    def test_valid_signature_verifies(self):
        p = _proto()
        signed = p.sign_message({"node_id": "node-b", "cache_prefixes": ["x"]})
        assert p.verify_message(signed) is True


# ---------------------------------------------------------------------------
# 2. authorize_fetch_request fails closed with shared key
# ---------------------------------------------------------------------------


class TestAuthorizeFetchRequestFailClosed:
    def test_missing_signature_rejected(self):
        p = _proto()
        ok, reason = p.authorize_fetch_request({"requester_id": "node-b", "prefix_hashes": ["x"]})
        assert ok is False
        assert reason == "missing_signature"

    def test_none_request_rejected(self):
        p = _proto()
        ok, reason = p.authorize_fetch_request(None)
        assert ok is False

    @pytest.mark.parametrize("bad_sig", [123, ["x"], {"a": 1}, None])
    def test_malformed_signature_rejected(self, bad_sig):
        p = _proto()
        req = {"requester_id": "node-b", "prefix_hashes": ["x"], "_hmac": bad_sig}
        ok, reason = p.authorize_fetch_request(req)
        assert ok is False

    def test_forged_signature_rejected(self):
        p = _proto()
        req = {"requester_id": "node-b", "prefix_hashes": ["x"], "_hmac": "deadbeef"}
        ok, reason = p.authorize_fetch_request(req)
        assert ok is False
        assert reason == "invalid_signature"

    def test_valid_signed_request_authorized(self):
        p = _proto()
        req = p.sign_fetch_request({"requester_id": "node-b", "prefix_hashes": ["x"]})
        ok, reason = p.authorize_fetch_request(req)
        assert ok is True
        assert reason == ""

    def test_tampered_signed_request_rejected(self):
        p = _proto()
        req = p.sign_fetch_request({"requester_id": "node-b", "prefix_hashes": ["x"]})
        req["prefix_hashes"] = ["x", "y"]
        ok, _ = p.authorize_fetch_request(req)
        assert ok is False


# ---------------------------------------------------------------------------
# 3. signing scope: _body rewrap bypass
# ---------------------------------------------------------------------------


class TestSigningScopeCoversConsumedFields:
    """A signature must bind every field the receiver acts on.

    ``process_advertisement`` reads top-level ``node_id`` / ``cache_prefixes``
    / ``vector_clock`` / ``tombstones`` / ``entry_metadata``.  If verification
    only signs a nested ``_body`` while processing reads the outer dict, an
    attacker who captured one legitimately signed message (no key needed) can
    re-wrap it as ``{"_body": <captured body>, ...arbitrary outer fields...}``
    and pass verification.
    """

    def test_rewrapped_captured_message_does_not_verify(self):
        p = GossipProtocol(node_id="victim", hmac_key=SHARED_KEY)
        peer = GossipProtocol(node_id="peer", hmac_key=SHARED_KEY)
        captured = peer.sign_message({"node_id": "peer", "cache_prefixes": ["good"]})
        body = {k: v for k, v in captured.items() if k != "_hmac"}
        forged = {
            "node_id": "evil",
            "cache_prefixes": ["deadbeef" * 5],
            "vector_clock": {"evil": 10**6},
            "tombstones": {},
            "entry_metadata": {},
            "_body": body,
            "_hmac": captured["_hmac"],
        }
        assert p.verify_message(forged) is False

    def test_rewrapped_captured_message_cannot_poison_state(self):
        p = GossipProtocol(node_id="victim", hmac_key=SHARED_KEY)
        peer = GossipProtocol(node_id="peer", hmac_key=SHARED_KEY)
        captured = peer.sign_message({"node_id": "peer", "cache_prefixes": ["good"]})
        body = {k: v for k, v in captured.items() if k != "_hmac"}
        forged = {
            "node_id": "evil",
            "cache_prefixes": ["deadbeef" * 5],
            "tombstones": {},
            "entry_metadata": {},
            "_body": body,
            "_hmac": captured["_hmac"],
        }
        missing = p.process_advertisement(forged)
        assert missing == []
        assert "evil" not in p.state.known_peers
        assert ("deadbeef" * 5) not in p.state.cache_index

    def test_rewrapped_captured_message_rejected_by_authorize_fetch(self):
        p = GossipProtocol(node_id="victim", hmac_key=SHARED_KEY)
        peer = GossipProtocol(node_id="peer", hmac_key=SHARED_KEY)
        captured = peer.sign_message({"requester_id": "peer", "prefix_hashes": ["a"]})
        body = {k: v for k, v in captured.items() if k != "_hmac"}
        forged = {
            "requester_id": "evil",
            "prefix_hashes": ["secret-prefix"],
            "_body": body,
            "_hmac": captured["_hmac"],
        }
        ok, _ = p.authorize_fetch_request(forged)
        assert ok is False

    def test_plain_signed_message_without_body_still_verifies(self):
        # Guard against over-fixing: normal messages (no _body) must verify.
        p = GossipProtocol(node_id="victim", hmac_key=SHARED_KEY)
        signed = p.sign_message({"node_id": "peer", "cache_prefixes": ["good"]})
        assert p.verify_message(signed) is True


# ---------------------------------------------------------------------------
# 4. unsigned / tampered advertisements do not mutate state
# ---------------------------------------------------------------------------


class TestProcessAdvertisementRejects:
    def test_unsigned_advertisement_ignored(self):
        p = _proto()
        ad = {
            "node_id": "evil",
            "cache_prefixes": ["deadbeef" * 5],
            "tombstones": {},
            "entry_metadata": {},
        }
        assert p.process_advertisement(ad) == []
        assert "evil" not in p.state.known_peers
        assert ("deadbeef" * 5) not in p.state.cache_index

    def test_tampered_advertisement_ignored(self):
        p = _proto()
        ad = p.sign_message({"node_id": "peer", "cache_prefixes": ["good"], "tombstones": {}})
        ad["cache_prefixes"] = ["evil"]
        assert p.process_advertisement(ad) == []
        assert "evil" not in p.state.cache_index

    def test_valid_advertisement_processed(self):
        p = _proto()
        ad = p.sign_message({"node_id": "peer", "cache_prefixes": ["good"], "tombstones": {}})
        missing = p.process_advertisement(ad)
        assert missing == ["good"]
        assert "peer" in p.state.known_peers


class TestProcessResponseRejects:
    def test_tampered_signed_response_ignored(self):
        p = _proto()
        resp = p.sign_fetch_request(
            {"success": True, "cache_entries": {"abcd": "ref-1"}}
        )
        resp["cache_entries"] = {"abcd": "evil-ref"}
        assert p.process_response(resp) == 0

    def test_unsigned_response_with_entries_accepted_for_internal_call(self):
        # Internal layer: signature presence enforcement is at network
        # boundaries; absent _hmac is processed (documented contract).
        p = _proto()
        assert p.process_response({"success": True, "cache_entries": {}}) == 0

    def test_signed_response_accepted(self):
        p = _proto()
        resp = p.sign_fetch_request(
            {"success": True, "cache_entries": {"abcd": "ref-1"}}
        )
        assert p.process_response(resp) == 1


# ---------------------------------------------------------------------------
# 5. key source parity: constructor arg vs env
# ---------------------------------------------------------------------------


class TestKeySourceParity:
    def test_env_key_verifies_constructor_signed_message(self, monkeypatch):
        monkeypatch.setenv(GOSSIP_ENV_KEY, SHARED_KEY)
        env_proto = GossipProtocol(node_id="env-node")
        arg_proto = GossipProtocol(node_id="arg-node", hmac_key=SHARED_KEY)
        signed = arg_proto.sign_message({"node_id": "arg-node", "cache_prefixes": ["a"]})
        assert env_proto.verify_message(signed) is True

    def test_env_key_rejects_forged_signature(self, monkeypatch):
        monkeypatch.setenv(GOSSIP_ENV_KEY, SHARED_KEY)
        env_proto = GossipProtocol(node_id="env-node")
        forged = {"node_id": "x", "cache_prefixes": ["a"], "_hmac": "0" * 64}
        assert env_proto.verify_message(forged) is False

    def test_no_key_without_insecure_opt_in_raises(self, monkeypatch):
        monkeypatch.delenv(GOSSIP_ENV_KEY, raising=False)
        monkeypatch.delenv("DISTLLM_ALLOW_INSECURE_GOSSIP_KEY", raising=False)
        monkeypatch.delenv("DISTLLM_DEV_MODE", raising=False)
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        with pytest.raises(ValueError, match="requires a per-deployment HMAC key"):
            GossipProtocol(node_id="n1")
