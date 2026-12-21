"""Hostile-input and verifier-scope audit for the DistLLM P2P / NAT / node layer.

Companion to ``test_kademlia_dht_security.py`` and ``test_gossip_hmac_security.py``.
This file covers the rest of the HMAC-verifier surface:

1. Every verifier returns ``False`` (never raises) when handed hostile JSON /
   wire types: non-str token/nonce/signature, ``Infinity`` / ``NaN`` /
   ``1e999`` numeric fields, huge ints, cycles, deeply nested structures.
   A verifier crash is a remote DoS on a reachable endpoint.
2. Signature scope checks: what is signed matches what the consumer acts on.
3. ``_serialize_for_hmac`` canonicality / ambiguity probes (documenting the
   exact behaviour with assertions, including KNOWN collisions that cannot be
   fixed without a wire-format break).
4. The gossip exchange route / transport boundary: a shared-key server signs
   its exchange response, the transport rejects unsigned/tampered responses,
   and signed ``bloom_exchange`` messages are dispatched instead of crashing.
5. The bloom pre-check response (``_sync_with_bloom_precheck``) must be
   HMAC-verified before its tombstones / metadata are merged — previously the
   replicator re-signed attacker data with its own key (vacuous verify).
6. ``TURNClient`` / ``TURNServer`` / ``_StunProtocol.authenticate_request``
   hostile types and post-MESSAGE-INTEGRITY attribute smuggling.
7. ``cluster-key`` comparison (``NodeServicer._check_auth`` and
   ``ClusterKeyInterceptor``) hostile non-str / non-ASCII values.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import struct
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Pin imports to THIS worktree's src/ (see test_kademlia_dht_security.py).
# ---------------------------------------------------------------------------
_THIS_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_THIS_SRC) not in sys.path:
    sys.path.insert(0, str(_THIS_SRC))


def _load_from_worktree(module_name: str, rel_path: str, alt: str):
    """Import *module_name* if it resolves to this worktree, else load file."""
    target = (_THIS_SRC / rel_path).resolve()
    try:
        mod = importlib.import_module(module_name)
        mod_file = getattr(mod, "__file__", None)
        if mod_file and Path(mod_file).resolve() == target:
            return mod
    except ImportError:
        pass
    spec = importlib.util.spec_from_file_location(alt, target)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {target}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alt] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_gossip_route_module():
    """Load this worktree's ``distllm.api.routes.gossip``.

    The routes module uses relative imports (``from ..api_state import g``), so
    when the ambient ``distllm`` package resolves to another checkout we load
    the file under its canonical package name instead of a synthetic one.
    """
    target = (_THIS_SRC / "distllm" / "api" / "routes" / "gossip.py").resolve()
    try:
        mod = importlib.import_module("distllm.api.routes.gossip")
        mod_file = getattr(mod, "__file__", None)
        if mod_file and Path(mod_file).resolve() == target:
            return mod
    except ImportError:
        pass
    import distllm.api.routes  # noqa: F401  (ensure parent package exists)

    name = "distllm.api.routes.gossip"
    spec = importlib.util.spec_from_file_location(name, target)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {target}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_gossip = _load_from_worktree(
    "distllm.dist.p2p.gossip", "distllm/dist/p2p/gossip.py", "_wt_gossip_audit"
)
_transport = _load_from_worktree(
    "distllm.dist.p2p.transport",
    "distllm/dist/p2p/transport.py",
    "_wt_transport_audit",
)
_kademlia = _load_from_worktree(
    "distllm.dist.p2p.kademlia_dht",
    "distllm/dist/p2p/kademlia_dht.py",
    "_wt_kademlia_audit",
)
_nat = _load_from_worktree(
    "distllm.dist.nat", "distllm/dist/nat.py", "_wt_nat_audit"
)
_ice = _load_from_worktree(
    "distllm.dist.ice_transport",
    "distllm/dist/ice_transport.py",
    "_wt_ice_audit",
)
_node_client = _load_from_worktree(
    "distllm.dist.node_client",
    "distllm/dist/node_client.py",
    "_wt_node_client_audit",
)
_node_service = _load_from_worktree(
    "distllm.dist.node_service",
    "distllm/dist/node_service.py",
    "_wt_node_service_audit",
)

GossipProtocol = _gossip.GossipProtocol
GossipReplicator = _gossip.GossipReplicator
GossipClient = _gossip.GossipClient
GossipTransport = _transport.GossipTransport
KademliaDHT = _kademlia.KademliaDHT
TurnRelayServer = _nat.TurnRelayServer
_StunProtocol = _ice._StunProtocol
TURNServer = _ice.TURNServer
_verify_weight_payload = _node_client._verify_weight_payload
compute_weights_hmac = _node_client.compute_weights_hmac
WEIGHTS_HMAC_METADATA_KEY = _node_client.WEIGHTS_HMAC_METADATA_KEY
NodeServicer = _node_service.NodeServicer
ClusterKeyInterceptor = _node_service.ClusterKeyInterceptor

SHARED_KEY = "p2p-audit-shared-secret-0123456789"
OTHER_KEY = "p2p-audit-other-secret-9876543210"


@pytest.fixture(autouse=True)
def _scrub_env(monkeypatch):
    for var in (
        "DISTLLM_GOSSIP_HMAC_KEY",
        "DISTLLM_ALLOW_INSECURE_GOSSIP_KEY",
        "DISTLLM_DEV_MODE",
        "DISTLLM_DHT_SECRET",
        "DISTLLM_DHT_REQUIRE_SECRET",
        "DISTLLM_RELAY_HMAC_KEY",
    ):
        monkeypatch.delenv(var, raising=False)


# ===========================================================================
# 1. Gossip verifiers — hostile inputs must return False, never raise
# ===========================================================================


class TestGossipVerifierHostileInputs:
    """Hashable/unhashable junk, cycles, huge ints, non-finite floats."""

    BAD_SIGNATURES = [
        None,
        123,
        4.5,
        True,
        b"bytes",
        ["a"],
        {"a": 1},
        object(),
        "x" * 64,  # well-formed ASCII but wrong
        "é" * 64,  # non-ASCII str: compare_digest raises TypeError
        "\ud800" * 8,  # lone surrogate
        "0" * 64,
    ]

    @pytest.fixture
    def proto(self):
        return GossipProtocol(node_id="node-a", hmac_key=SHARED_KEY)

    @pytest.mark.parametrize("bad_sig", BAD_SIGNATURES)
    def test_verify_message_bad_signature_returns_false(self, proto, bad_sig):
        assert proto.verify_message({"node_id": "x", "_hmac": bad_sig}) is False

    @pytest.mark.parametrize("bad_sig", BAD_SIGNATURES)
    def test_verify_message_any_key_bad_signature_returns_false(self, proto, bad_sig):
        assert proto.verify_message_any_key({"node_id": "x", "_hmac": bad_sig}) is False

    @pytest.mark.parametrize("bad_message", [None, 1, "str", [], 4.2, True])
    def test_verify_message_non_dict_returns_false(self, proto, bad_message):
        assert proto.verify_message(bad_message) is False
        assert proto.verify_message_any_key(bad_message) is False

    @pytest.mark.parametrize(
        "bad_field",
        [float("inf"), float("-inf"), float("nan"), "HUGE_INT"],
    )
    def test_verify_message_non_finite_or_huge_number(self, proto, bad_field):
        # json.dumps accepts Infinity/NaN (non-standard JSON) and raises
        # ValueError for ints > 4300 digits — both must be rejected, not raise.
        # (The huge int is constructed here; pytest cannot stringify it for a
        # parametrized test id.)
        if bad_field == "HUGE_INT":
            bad_field = 10**5000
        assert proto.verify_message({"x": bad_field, "_hmac": "0" * 64}) is False

    def test_verify_message_cyclic_and_deep_structures(self, proto):
        cyc: dict = {}
        cyc["self"] = cyc
        assert proto.verify_message({"x": cyc, "_hmac": "0" * 64}) is False
        deep: object = []
        for _ in range(3000):
            deep = [deep]
        assert proto.verify_message({"x": deep, "_hmac": "0" * 64}) is False

    def test_verify_message_unserializable_object(self, proto):
        assert proto.verify_message({"x": object(), "_hmac": "0" * 64}) is False

    @pytest.mark.parametrize("bad_sig", [None, 1, [], {"a": 1}, "é" * 64])
    def test_authorize_fetch_request_bad_signature_shape(self, proto, bad_sig):
        ok, reason = proto.authorize_fetch_request(
            {"requester_id": "r", "prefix_hashes": ["h"], "_hmac": bad_sig}
        )
        assert ok is False
        assert reason == "missing_signature"

    def test_authorize_fetch_request_ascii_non_hex_is_invalid(self, proto):
        ok, reason = proto.authorize_fetch_request(
            {"requester_id": "r", "prefix_hashes": ["h"], "_hmac": "not-hex"}
        )
        assert ok is False
        assert reason == "invalid_signature"

    @pytest.mark.parametrize("bad_req", [None, 1, "str", [], True])
    def test_authorize_fetch_request_non_dict(self, proto, bad_req):
        ok, reason = proto.authorize_fetch_request(bad_req)
        assert ok is False
        assert reason == "missing_request"

    @pytest.mark.parametrize(
        "bad_response",
        [None, 1, "str", [], {"success": True, "cache_entries": [1, 2]}],
    )
    def test_process_response_malformed_never_raises(self, proto, bad_response):
        # Non-dict -> 0.  A list cache_entries on a signed response is
        # authenticated-but-malformed: must be ignored (0), not raise.
        if isinstance(bad_response, dict):
            bad_response = proto.sign_message(bad_response)
        assert proto.process_response(bad_response) == 0

    def test_process_advertisement_non_dict_does_not_raise(self, proto):
        for bad in (None, 1, "str", []):
            assert proto.process_advertisement(bad) == []
            assert proto.process_advertisement_any_key(bad) == []

    def test_handle_bloom_exchange_non_dict_rejected(self, proto):
        resp = proto.handle_bloom_exchange(None)  # type: ignore[arg-type]
        assert resp["success"] is False

    def test_signed_message_with_missing_required_keys_rejected(self, proto):
        # A *validly signed* advertisement missing node_id/cache_prefixes must
        # not crash the verifier path with KeyError (500 on the route).
        signed = proto.sign_message({"node_id": "x"})
        assert proto.process_advertisement(signed) == []

    def test_signed_advertisement_invalid_types_rejected(self, proto):
        # node_id must be str, cache_prefixes a list — invalid types are
        # rejected rather than iterated ("abc" -> ['a','b','c']).
        signed = proto.sign_message({"node_id": 123, "cache_prefixes": "abc"})
        assert proto.process_advertisement(signed) == []


# ===========================================================================
# 2. Transport verifier hostile inputs
# ===========================================================================


class TestTransportVerifierHostileInputs:
    @pytest.fixture
    def transport(self):
        return GossipTransport(node_id="t", hmac_key=SHARED_KEY)

    @pytest.mark.parametrize(
        "bad",
        [
            None,
            1,
            "str",
            [],
            {"a": 1},
            {"_hmac": None},
            {"_hmac": 42},
            {"_hmac": b"x"},
            {"_hmac": "é" * 64},
            {"_hmac": "0" * 64, "x": 10**5000},
            {"_hmac": "0" * 64, "x": float("nan")},
            {"_hmac": "0" * 64, "x": object()},
        ],
    )
    def test_verify_message_hostile_returns_false(self, transport, bad):
        assert transport._verify_message(bad) is False

    def test_sign_after_sign_is_idempotent_verify(self, transport):
        msg = {"node_id": "n", "cache_prefixes": ["a"]}
        once = transport._sign_message(msg)
        twice = transport._sign_message(once)
        assert transport._verify_message(once) is True
        assert transport._verify_message(twice) is True
        # The signed bytes must not include the previous _hmac.
        serialized = json.dumps(msg, separators=(",", ":"), sort_keys=True).encode()
        import hashlib
        import hmac as _hmac

        expected = _hmac.new(SHARED_KEY.encode(), serialized, hashlib.sha256).hexdigest()
        assert once["_hmac"] == expected
        assert twice["_hmac"] == expected


# ===========================================================================
# 3. DHT verifier hostile inputs (non-ASCII token / non-finite expiry)
# ===========================================================================


class TestDhtVerifierHostileInputs:
    @pytest.fixture
    def dht(self):
        return KademliaDHT(shared_secret=SHARED_KEY)

    @pytest.mark.parametrize(
        "bad_token",
        [
            12345,
            True,
            ["x"],
            {"x": 1},
            b"bytes",
            "é" * 64,
            "\ud800" * 8,
            "",
            "0" * 64,
        ],
    )
    def test_verify_store_token_bad_token_returns_false(self, dht, bad_token):
        import time

        expires = int(time.time()) + 60
        assert (
            dht._verify_store_token("ab" * 20, "k", "deadbeef", bad_token, expires)
            is False
        )

    @pytest.mark.parametrize(
        "bad_expires", [None, "not-an-int", float("inf"), float("-inf"), "HUGE_INT"]
    )
    def test_verify_store_token_bad_expires_returns_false(self, dht, bad_expires):
        import time

        expires = int(time.time()) + 60
        token = dht._make_store_token("ab" * 20, "k", "deadbeef", expires)
        if bad_expires == "HUGE_INT":
            bad_expires = 10**5000
        assert (
            dht._verify_store_token("ab" * 20, "k", "deadbeef", token, bad_expires)
            is False
        )

    def test_valid_token_still_accepted(self, dht):
        import time

        expires = int(time.time()) + 60
        token = dht._make_store_token("ab" * 20, "k", "deadbeef", expires)
        assert (
            dht._verify_store_token("ab" * 20, "k", "deadbeef", token, expires) is True
        )


# ===========================================================================
# 4. NAT relay session-token verifier
# ===========================================================================


class TestNatRelaySessionTokenHostileInputs:
    @pytest.fixture
    def server(self):
        return TurnRelayServer(hmac_key=SHARED_KEY)

    @pytest.mark.parametrize(
        "bad_token",
        [None, 123, 4.5, True, b"bytes", ["a"], {"a": 1}, "", ".", "a.b.c", "é" * 64,
         "x", "sid." + "é" * 64, "sid." + "0" * 64],
    )
    def test_validate_session_token_hostile_returns_false(self, server, bad_token):
        assert server._validate_session_token(bad_token) is False

    def test_validate_session_token_valid(self, server):
        import hashlib
        import hmac as _hmac

        sid = "session-123"
        sig = _hmac.new(SHARED_KEY.encode(), sid.encode(), hashlib.sha256).hexdigest()
        assert server._validate_session_token(f"{sid}.{sig}") is True
        assert server._validate_session_token(f"{sid}.{sig[:-1]}0") is False

    def test_no_key_fails_closed(self):
        import os

        os.environ.pop("DISTLLM_RELAY_HMAC_KEY", None)
        server = TurnRelayServer()
        assert server._validate_session_token("sid.sig") is False


# ===========================================================================
# 5. STUN/TURN verifiers (ice_transport)
# ===========================================================================


class TestIceVerifierHostileInputs:
    @pytest.mark.parametrize(
        "bad_request",
        [None, 123, "str", b"", b"short", b"\x00" * 20, [1, 2, 3]],
    )
    def test_authenticate_request_hostile_request_returns_false(self, bad_request):
        assert _StunProtocol.authenticate_request(bad_request, b"key") is False

    @pytest.mark.parametrize("bad_key", [None, "str", 123, [], b""])
    def test_authenticate_request_hostile_key_returns_false(self, bad_key):
        # Build a structurally valid STUN message so we get past parse_message.
        msg = _StunProtocol.build_stun_header(0x0003, 0, b"0" * 12)
        assert _StunProtocol.authenticate_request(msg, bad_key) is False

    def test_signed_request_accepted_and_post_mi_attribute_rejected(self):
        key = _StunProtocol.compute_long_term_key("user", "realm", "pass")
        body = bytearray()
        _StunProtocol._add_attr(body, 0x0006, b"user")  # USERNAME
        _StunProtocol._add_attr(body, 0x0014, b"realm")  # REALM
        _StunProtocol._add_attr(body, 0x0015, b"nonce")  # NONCE
        header = _StunProtocol.build_stun_header(0x0003, len(body), b"0" * 12)
        base = header + bytes(body)

        signed = _StunProtocol.add_message_integrity(base, key, include_fingerprint=True)
        assert _StunProtocol.authenticate_request(signed, key) is True

        # SCOPE MISMATCH regression: parse_message() reads every attribute in
        # the datagram, but the HMAC only covers bytes up to MESSAGE-INTEGRITY.
        # Attributes appended after MI (e.g. LIFETIME, a duplicate USERNAME)
        # must NOT pass verification.
        smuggled_lifetime = signed + struct.pack(">HHI", 0x000D, 4, 3600)
        assert _StunProtocol.authenticate_request(smuggled_lifetime, key) is False

        duplicate_username = signed + struct.pack(">HH", 0x0006, 4) + b"u2\x00\x00"
        assert _StunProtocol.authenticate_request(duplicate_username, key) is False

        # Without FINGERPRINT the MI is the last attribute; nothing may follow.
        signed_no_fp = _StunProtocol.add_message_integrity(base, key)
        assert _StunProtocol.authenticate_request(signed_no_fp, key) is True
        assert (
            _StunProtocol.authenticate_request(
                signed_no_fp + struct.pack(">HH", 0x000D, 0), key
            )
            is False
        )

    def test_turn_server_verify_auth_hostile_types_fail_closed(self):
        srv = TURNServer(users={"user": "pass"}, realm="realm")
        for args in [
            (None, "realm", "n", b""),
            (["a"], "realm", "n", b""),
            ({"a": 1}, "realm", "n", b""),
            ("user", ["x"], "n", b""),
            ("user", "realm", {"a": 1}, b""),
            ("user", "realm", None, b""),
            ("user", "realm", "n", None),
            ("user", "realm", "n", b"garbage"),
        ]:
            assert srv._verify_auth(*args) is False


# ===========================================================================
# 6. Weight-transfer HMAC verifier (node_client)
# ===========================================================================


class TestWeightHmacVerifierHostileInputs:
    def test_non_str_and_non_ascii_tags_rejected_cleanly(self):
        payload = b"weights"
        for bad_tag in (123, ["x"], {"a": 1}, True, "é" * 64, "\ud800" * 8, ""):
            assert (
                _verify_weight_payload(
                    payload,
                    SHARED_KEY,
                    {WEIGHTS_HMAC_METADATA_KEY: bad_tag},
                    "ctx",
                )
                is None
            )

    def test_valid_tag_accepted_and_tampered_rejected(self):
        payload = b"weights"
        tag = compute_weights_hmac(SHARED_KEY, payload)
        assert (
            _verify_weight_payload(
                payload, SHARED_KEY, {WEIGHTS_HMAC_METADATA_KEY: tag}, "ctx"
            )
            == payload
        )
        assert (
            _verify_weight_payload(
                payload + b"!", SHARED_KEY, {WEIGHTS_HMAC_METADATA_KEY: tag}, "ctx"
            )
            is None
        )

    @pytest.mark.parametrize("bad_payload", [None, 123, "str", ["a"]])
    def test_non_bytes_payload_rejected_cleanly(self, bad_payload):
        tag = compute_weights_hmac(SHARED_KEY, b"x")
        assert (
            _verify_weight_payload(
                bad_payload,
                SHARED_KEY,
                {WEIGHTS_HMAC_METADATA_KEY: tag},
                "ctx",
            )
            is None
        )

    @pytest.mark.parametrize("bad_metadata", [None, [], "str", 123])
    def test_non_mapping_metadata_rejected_cleanly(self, bad_metadata):
        assert (
            _verify_weight_payload(b"weights", SHARED_KEY, bad_metadata, "ctx")
            is None
        )

    def test_non_ascii_legacy_checksum_rejected_cleanly(self):
        assert (
            _verify_weight_payload(
                b"weights",
                SHARED_KEY,
                {_node_client.LEGACY_CHECKSUM_METADATA_KEY: "täg"},
                "ctx",
            )
            is None
        )


# ===========================================================================
# 7. gRPC cluster-key comparison hostile values
# ===========================================================================


class _FakeDetails:
    def __init__(self, metadata):
        self.invocation_metadata = list(metadata)


class TestClusterKeyVerifierHostileInputs:
    def test_node_servicer_check_auth_hostile_value_returns_false(self):
        servicer = NodeServicer(worker_node=None, cluster_key="secret")

        class Req:
            pass

        for bad in (123, b"bytes", ["a"], {"a": 1}, "sécret"):
            req = Req()
            req.cluster_key = bad
            assert servicer._check_auth(req) is False

        good = Req()
        good.cluster_key = "secret"
        assert servicer._check_auth(good) is True

    def test_interceptor_hostile_metadata_value_rejects(self):
        interceptor = ClusterKeyInterceptor(cluster_key="secret")

        def continuation(details):
            return "allowed"

        for bad in (123, b"bytes", "sécret", ["a"]):
            handler = interceptor.intercept_service(
                continuation, _FakeDetails([("cluster-key", bad)])
            )
            assert handler is interceptor._unauthenticated_handler

        ok = interceptor.intercept_service(
            continuation, _FakeDetails([("cluster-key", "secret")])
        )
        assert ok == "allowed"

    def test_interceptor_non_ascii_configured_key_rejects(self):
        interceptor = ClusterKeyInterceptor(cluster_key="sécret")
        handler = interceptor.intercept_service(
            lambda d: "allowed", _FakeDetails([("cluster-key", "sécret")])
        )
        assert handler is interceptor._unauthenticated_handler


# ===========================================================================
# 8. Gossip exchange boundary: route + transport + bloom precheck
# ===========================================================================


def _sign_exchange(payload: dict, key: str = SHARED_KEY) -> dict:
    """Sign with the transport's canonical scheme (whole dict minus _hmac)."""
    unsigned = {k: v for k, v in payload.items() if k != "_hmac"}
    serialized = json.dumps(unsigned, separators=(",", ":"), sort_keys=True).encode()
    import hashlib
    import hmac as _hmac

    out = dict(unsigned)
    out["_hmac"] = _hmac.new(key.encode(), serialized, hashlib.sha256).hexdigest()
    return out


class TestGossipExchangeBoundary:
    @staticmethod
    def _transport(key=SHARED_KEY):
        return GossipTransport(
            node_id="t-node",
            peer_resolver=lambda pid: ("127.0.0.1", 50052),
            hmac_key=key,
        )

    @staticmethod
    def _fake_response(body: dict):
        fake = MagicMock()
        fake.status_code = 200
        fake.text = json.dumps(body)
        return fake

    def test_exchange_unsigned_response_rejected_when_key_configured(self):
        transport = self._transport()
        session = MagicMock()
        session.post.return_value = self._fake_response(
            {"node_id": "peer", "cache_prefixes": ["a"], "total_cache_entries": 1}
        )
        transport._session = session
        assert transport.exchange_advertisements("peer-1", {"node_id": "me"}) is None

    def test_exchange_tampered_response_rejected(self):
        transport = self._transport()
        signed = _sign_exchange(
            {"node_id": "peer", "cache_prefixes": ["a"], "total_cache_entries": 1}
        )
        signed["cache_prefixes"] = ["evil"]  # tamper after signing
        session = MagicMock()
        session.post.return_value = self._fake_response(signed)
        transport._session = session
        assert transport.exchange_advertisements("peer-1", {"node_id": "me"}) is None

    def test_exchange_validly_signed_response_accepted(self):
        transport = self._transport()
        signed = _sign_exchange(
            {"node_id": "peer", "cache_prefixes": ["a"], "total_cache_entries": 1}
        )
        session = MagicMock()
        session.post.return_value = self._fake_response(signed)
        transport._session = session
        result = transport.exchange_advertisements("peer-1", {"node_id": "me"})
        assert result is not None
        assert result["node_id"] == "peer"

    def test_exchange_no_key_legacy_accepts_unsigned(self):
        transport = self._transport(key=None)
        session = MagicMock()
        session.post.return_value = self._fake_response({"node_id": "peer"})
        transport._session = session
        result = transport.exchange_advertisements("peer-1", {"node_id": "me"})
        assert result is not None

    def test_route_returns_signed_advertisement_under_shared_key(self):
        """The /api/v1/gossip/exchange route must sign its response when a
        shared key is configured, else a shared-key peer rejects every reply."""
        import asyncio
        import types

        route_mod = _load_gossip_route_module()
        from distllm.api import api_state

        server = GossipProtocol(node_id="server", hmac_key=SHARED_KEY)
        client = GossipProtocol(node_id="client", hmac_key=SHARED_KEY)
        client.store_local("h1", "ref1")

        class Coord:
            pass

        coord = Coord()
        coord._gossip_protocol = server
        original = api_state.g.coordinator
        api_state.g.coordinator = coord
        try:
            ad = client.sign_message(client.advertise(delta_only=False))
            resp = asyncio.run(
                route_mod.exchange_gossip_advertisement(ad, types.SimpleNamespace())
            )
        finally:
            api_state.g.coordinator = original
        assert "_hmac" in resp, "shared-key exchange response must be signed"
        assert client.verify_message(resp) is True

    def test_route_dispatches_signed_bloom_exchange(self):
        """A signed bloom_exchange message sent to the exchange endpoint must
        be dispatched to handle_bloom_exchange(), not crash with KeyError."""
        import asyncio
        import types

        route_mod = _load_gossip_route_module()
        from distllm.api import api_state

        server = GossipProtocol(node_id="server", hmac_key=SHARED_KEY)
        server.store_local("h1", "ref1")
        client = GossipProtocol(node_id="client", hmac_key=SHARED_KEY)

        class Coord:
            pass

        coord = Coord()
        coord._gossip_protocol = server
        original = api_state.g.coordinator
        api_state.g.coordinator = coord
        try:
            bloom_msg = client.sign_message(
                {
                    "node_id": "client",
                    "type": "bloom_exchange",
                    "bloom_filter": client.build_bloom_filter(),
                    "entry_metadata": {},
                    "tombstones": {},
                    "vector_clock": {},
                }
            )
            resp = asyncio.run(
                route_mod.exchange_gossip_advertisement(
                    bloom_msg, types.SimpleNamespace()
                )
            )
        finally:
            api_state.g.coordinator = original
        assert resp["success"] is True
        assert "_hmac" in resp
        assert client.verify_message(resp) is True


class TestBloomPrecheckResponseMustVerify:
    """_sync_with_bloom_precheck merges tombstones/entries from the response."""

    class _Client:
        def __init__(self, response):
            self._response = response

        def exchange(self, peer_id, msg):
            return self._response

        def request_entries(self, peer_id, req):
            return {"success": False, "cache_entries": {}}

    def _make_replicator(self, protocol, response):
        return GossipReplicator(
            protocol=protocol,
            client=self._Client(response),
            interval_s=60.0,
            fanout=1,
            enable_key_rotation=False,
        )

    def test_unsigned_bloom_response_cannot_tombstone_shared_key_state(self):
        proto = GossipProtocol(node_id="node-a", hmac_key=SHARED_KEY)
        proto.store_local("victim-prefix", "ref")
        poisoned = {
            "success": True,
            "node_id": "attacker",
            "type": "bloom_exchange",
            "cache_entries": {"evil": "ref-evil"},
            "tombstones": {"victim-prefix": 1e18},
            "entry_metadata": {},
            "vector_clock": {},
        }
        replicator = self._make_replicator(proto, poisoned)
        result = replicator.sync_once()
        assert result["entries_fetched"] == 0
        assert "victim-prefix" in proto.state.local_entries
        assert "victim-prefix" not in proto.state.tombstones
        assert "evil" not in proto.state.cache_index

    def test_signed_bloom_response_from_peer_applied(self):
        proto = GossipProtocol(node_id="node-a", hmac_key=SHARED_KEY)
        proto.add_peer("peer-b")
        proto.store_local("victim-prefix", "ref")
        peer = GossipProtocol(node_id="peer-b", hmac_key=SHARED_KEY)
        signed = peer.sign_message(
            {
                "success": True,
                "node_id": "peer-b",
                "type": "bloom_exchange",
                "cache_entries": {"h9": "ref9"},
                "tombstones": {"old-prefix": 1e18},
                "entry_metadata": {},
                "vector_clock": {},
            }
        )
        replicator = self._make_replicator(proto, signed)
        result = replicator.sync_once()
        assert result["entries_fetched"] == 1
        assert "h9" in proto.state.cache_index
        assert "old-prefix" in proto.state.tombstones

    def test_invalid_hmac_bloom_response_rejected_even_in_legacy_mode(self):
        # Legacy mode (no shared key): unsigned tolerated, but a present-and-
        # invalid _hmac must still be rejected.
        proto = GossipProtocol(node_id="node-a", hmac_key=None)
        proto.store_local("victim-prefix", "ref")
        poisoned = {
            "success": True,
            "node_id": "attacker",
            "type": "bloom_exchange",
            "cache_entries": {"evil": "ref-evil"},
            "tombstones": {"victim-prefix": 1e18},
            "_hmac": "0" * 64,
        }
        replicator = self._make_replicator(proto, poisoned)
        result = replicator.sync_once()
        assert result["entries_fetched"] == 0
        assert "victim-prefix" in proto.state.local_entries
        assert "victim-prefix" not in proto.state.tombstones


# ===========================================================================
# 9. _serialize_for_hmac canonicality & ambiguity probes
# ===========================================================================


class TestSerializeForHmacCanonicality:
    def test_dict_order_invariance(self):
        a = {"b": 1, "a": {"z": 2, "y": 3}}
        b = {"a": {"y": 3, "z": 2}, "b": 1}
        assert _gossip._serialize_for_hmac(a) == _gossip._serialize_for_hmac(b)

    def test_compact_separators(self):
        assert _gossip._serialize_for_hmac({"a": 1, "b": 2}) == b'{"a":1,"b":2}'

    def test_unicode_nfc_vs_nfd_are_distinct(self):
        # No unicode normalisation is applied: NFC and NFD spellings serialize
        # differently (so they are NOT a signature collision, unlike naive
        # str equality).  A signer/verifier mismatch only arises if one side
        # normalises its dict between signing and verifying.
        nfc = {"k": "\u00e9"}
        nfd = {"k": "e\u0301"}
        assert nfc != nfd
        assert _gossip._serialize_for_hmac(nfc) != _gossip._serialize_for_hmac(nfd)

    def test_known_json_coercion_collisions_are_wire_unreachable(self):
        # json.dumps coerces non-string dict keys to strings and tuples to
        # arrays.  That is a collision *in Python*, but JSON wire payloads
        # only carry string keys and arrays, so a remote attacker cannot
        # exploit it.
        assert _gossip._serialize_for_hmac({1: "a"}) == _gossip._serialize_for_hmac({"1": "a"})
        assert _gossip._serialize_for_hmac({"x": (1, 2)}) == _gossip._serialize_for_hmac({"x": [1, 2]})

    def test_bool_vs_int_and_int_vs_float_distinct(self):
        assert _gossip._serialize_for_hmac({"x": True}) != _gossip._serialize_for_hmac({"x": 1})
        assert _gossip._serialize_for_hmac({"x": 1}) != _gossip._serialize_for_hmac({"x": 1.0})

    def test_nan_is_a_collision_and_non_standard_json(self):
        # json.dumps default allow_nan=True emits bare NaN/Infinity.  Two
        # different NaN bit-patterns (and +NaN/-NaN) serialize identically,
        # and the output is not valid strict JSON (a non-Python peer rejects
        # it).  Documented KNOWN limitation: signature still binds the exact
        # bytes, and NaN has no meaningful distinct values.
        s_nan = _gossip._serialize_for_hmac({"x": float("nan")})
        s_ninf = _gossip._serialize_for_hmac({"x": float("-nan")})
        assert s_nan == s_ninf == b'{"x":NaN}'
        assert _gossip._serialize_for_hmac({"x": float("inf")}) == b'{"x":Infinity}'

    def test_mixed_key_types_raise_typeerror_but_verifier_tuple_is_safe(self):
        import pytest

        with pytest.raises(TypeError):
            _gossip._serialize_for_hmac({1: "a", "1": "b"})
        proto = GossipProtocol("n", hmac_key=SHARED_KEY)
        assert proto.verify_message({1: "a", "1": "b", "_hmac": "0" * 64}) is False

    def test_huge_int_raises_valueerror_but_verifier_is_safe(self):
        proto = GossipProtocol("n", hmac_key=SHARED_KEY)
        assert proto.verify_message({"x": 10**5000, "_hmac": "0" * 64}) is False
