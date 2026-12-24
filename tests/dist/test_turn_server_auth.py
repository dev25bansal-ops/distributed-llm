"""Security tests for TURNServer request authentication (RFC 5766 §4).

Background
----------
``TURNServer`` maintains allocations keyed by the client 5-tuple (source
address).  ``_handle_allocate`` verified MESSAGE-INTEGRITY, but the other
request handlers (Refresh, CreatePermission, ChannelBind) acted on the
allocation keyed by source address *without* verifying MESSAGE-INTEGRITY.

RFC 5766 §4: "the server MUST demand that all requests from the client be
authenticated using this mechanism" (long-term credential mechanism);
non-Allocate requests must use the same username as the allocation that
created it, else "the request MUST be rejected with a 441 (Wrong Credentials)
error."  §10.2 says Send indications are never authenticated, but "If no such
permission exists, the message is discarded" (the handler used to auto-create
permissions).

These tests drive ``TURNServer._handle_message`` with a fake socket and cover:
  * missing MESSAGE-INTEGRITY -> 401 (with REALM + NONCE challenge)
  * wrong key / invalid MESSAGE-INTEGRITY -> 401
  * valid credentials of another user -> 441 Wrong Credentials
  * valid owner credentials -> request succeeds
  * Send indication without a permission -> discarded (no relay, no permission)
  * Send indication with a permission -> relayed
  * Allocate challenge -> authenticated Allocate -> Refresh/CreatePermission/
    ChannelBind round-trip works end to end.
"""

from __future__ import annotations

import importlib
import importlib.util
import struct
import sys
from pathlib import Path

import pytest

_THIS_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_THIS_SRC) not in sys.path:
    sys.path.insert(0, str(_THIS_SRC))

_ICE_PATH = _THIS_SRC / "distllm" / "dist" / "ice_transport.py"


def _load_ice_module():
    try:
        mod = importlib.import_module("distllm.dist.ice_transport")
        mod_file = getattr(mod, "__file__", None)
        if mod_file and Path(mod_file).resolve() == _ICE_PATH.resolve():
            return mod
    except ImportError:
        pass
    alt = "_worktree_ice_under_test"
    spec = importlib.util.spec_from_file_location(alt, _ICE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {_ICE_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alt] = mod
    spec.loader.exec_module(mod)
    return mod


_ice = _load_ice_module()
_StunProtocol = _ice._StunProtocol
TURNServer = _ice.TURNServer

# STUN/TURN constants used by the tests
ATTR_USERNAME = _ice.ATTR_USERNAME
ATTR_REALM = _ice.ATTR_REALM
ATTR_NONCE = _ice.ATTR_NONCE
ATTR_MESSAGE_INTEGRITY = _ice.ATTR_MESSAGE_INTEGRITY
ATTR_ERROR_CODE = _ice.ATTR_ERROR_CODE
ATTR_LIFETIME = _ice.ATTR_LIFETIME
ATTR_XOR_PEER_ADDRESS = _ice.ATTR_XOR_PEER_ADDRESS
ATTR_DATA = _ice.ATTR_DATA
ATTR_CHANNEL_NUMBER = _ice.ATTR_CHANNEL_NUMBER

TURN_ALLOCATE_REQUEST = _ice.TURN_ALLOCATE_REQUEST
TURN_ALLOCATE_RESPONSE = _ice.TURN_ALLOCATE_RESPONSE
TURN_ALLOCATE_ERROR = _ice.TURN_ALLOCATE_ERROR
TURN_REFRESH_REQUEST = _ice.TURN_REFRESH_REQUEST
TURN_REFRESH_RESPONSE = _ice.TURN_REFRESH_RESPONSE
TURN_REFRESH_ERROR = _ice.TURN_REFRESH_ERROR
TURN_CREATE_PERMISSION_REQUEST = _ice.TURN_CREATE_PERMISSION_REQUEST
TURN_CREATE_PERMISSION_RESPONSE = _ice.TURN_CREATE_PERMISSION_RESPONSE
TURN_CREATE_PERMISSION_ERROR = _ice.TURN_CREATE_PERMISSION_ERROR
TURN_CHANNEL_BIND_REQUEST = _ice.TURN_CHANNEL_BIND_REQUEST
TURN_CHANNEL_BIND_RESPONSE = _ice.TURN_CHANNEL_BIND_RESPONSE
TURN_CHANNEL_BIND_ERROR = _ice.TURN_CHANNEL_BIND_ERROR
TURN_SEND_INDICATION = _ice.TURN_SEND_INDICATION
CHANNEL_DATA_MIN = _ice.CHANNEL_DATA_MIN

REALM = "turn.example.com"
USERS = {"alice": "alice-password", "bob": "bob-password"}
CLIENT_ADDR = ("203.0.113.10", 40000)
PEER_ADDR = ("198.51.100.7", 5000)


class _FakeSock:
    """Captures datagrams sent by the server."""

    def __init__(self):
        self.sent: list[tuple[bytes, tuple]] = []

    def sendto(self, data: bytes, addr: tuple) -> int:
        self.sent.append((bytes(data), addr))
        return len(data)

    def settimeout(self, _t: float) -> None:
        pass

    def close(self) -> None:
        pass


def _make_server() -> TURNServer:
    server = TURNServer(users=dict(USERS), realm=REALM)
    server._sock = _FakeSock()
    return server


def _parse_response(data: bytes) -> dict:
    return _StunProtocol.parse_message(data)


def _error_code(parsed: dict) -> int | None:
    return parsed.get("error_code")


def _add_auth_attrs(
    body: bytearray,
    username: str,
    realm: str,
    nonce: str,
) -> None:
    _StunProtocol._add_attr(body, ATTR_USERNAME, username.encode())
    _StunProtocol._add_attr(body, ATTR_REALM, realm.encode())
    _StunProtocol._add_attr(body, ATTR_NONCE, nonce.encode())


def _sign_request(
    msg_type: int,
    body: bytes,
    trans_id: bytes,
    username: str,
    password: str,
    realm: str,
    nonce: str,
    *,
    corrupt_key: bool = False,
) -> bytes:
    """Build a STUN request with long-term credential attributes + MI."""
    auth_body = bytearray()
    _add_auth_attrs(auth_body, username, realm, nonce)
    full_body = bytes(auth_body) + body
    header = _StunProtocol.build_stun_header(msg_type, len(full_body), trans_id)
    key = _StunProtocol.compute_long_term_key(username, realm, password)
    if corrupt_key:
        key = bytes(b ^ 0xFF for b in key)
    return _StunProtocol.add_message_integrity(
        header + full_body, key, include_fingerprint=True
    )


def _allocate_owner(server: TURNServer, username: str = "alice") -> None:
    """Create an allocation for CLIENT_ADDR as *username* through the wire path."""
    password = USERS[username]
    nonce = server._generate_nonce(CLIENT_ADDR)
    tid = b"A" * 12

    # Challenge (unauthenticated Allocate) to confirm 401 first
    challenge_req = _StunProtocol.build_allocate_request(600, tid)
    # build_allocate_request includes REQUESTED-TRANSPORT; that's fine for challenge
    server._sock.sent.clear()
    server._handle_message(challenge_req, CLIENT_ADDR)
    assert len(server._sock.sent) == 1
    challenge = _parse_response(server._sock.sent[0][0])
    assert challenge["msg_type"] == TURN_ALLOCATE_ERROR
    assert _error_code(challenge) == 401

    # Authenticated allocate with the generated nonce
    body = bytearray()
    _StunProtocol._add_attr(
        body, _ice.ATTR_REQUESTED_TRANSPORT, struct.pack("!B", _ice.TRANSPORT_UDP) + b"\x00" * 3
    )
    req = _sign_request(
        TURN_ALLOCATE_REQUEST, bytes(body), tid, username, password, REALM, nonce
    )
    server._sock.sent.clear()
    server._handle_message(req, CLIENT_ADDR)
    assert len(server._sock.sent) == 1
    resp = _parse_response(server._sock.sent[0][0])
    assert resp["msg_type"] == TURN_ALLOCATE_RESPONSE, resp
    assert CLIENT_ADDR in server._allocations


def _refresh_body(lifetime: int = 600) -> bytes:
    b = bytearray()
    _StunProtocol._add_attr(b, ATTR_LIFETIME, struct.pack(">I", lifetime))
    return bytes(b)


def _create_permission_body(peer: tuple[str, int] = PEER_ADDR) -> bytes:
    b = bytearray()
    _StunProtocol._add_attr(b, ATTR_XOR_PEER_ADDRESS, _StunProtocol._pack_address(*peer))
    return bytes(b)


def _channel_bind_body(channel: int = CHANNEL_DATA_MIN, peer: tuple[str, int] = PEER_ADDR) -> bytes:
    b = bytearray()
    _StunProtocol._add_attr(b, ATTR_CHANNEL_NUMBER, struct.pack(">H", channel) + b"\x00\x00")
    _StunProtocol._add_attr(b, ATTR_XOR_PEER_ADDRESS, _StunProtocol._pack_address(*peer))
    return bytes(b)


def _send_indication_body(peer: tuple[str, int], payload: bytes) -> bytes:
    b = bytearray()
    _StunProtocol._add_attr(b, ATTR_XOR_PEER_ADDRESS, _StunProtocol._pack_address(*peer))
    _StunProtocol._add_attr(b, ATTR_DATA, payload)
    return bytes(b)


# ===========================================================================
# 1. Refresh requires authentication (RFC 5766 §4, §7.2)
# ===========================================================================


class TestRefreshAuth:
    def test_missing_message_integrity_rejected_401(self):
        server = _make_server()
        _allocate_owner(server)
        tid = b"R" * 12
        body = _refresh_body(900)
        req = _StunProtocol.build_stun_header(
            TURN_REFRESH_REQUEST, len(body), tid
        ) + body
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)

        assert len(server._sock.sent) == 1
        resp = _parse_response(server._sock.sent[0][0])
        assert resp["msg_type"] == TURN_REFRESH_ERROR
        assert _error_code(resp) == 401
        assert ATTR_REALM in resp["attributes"]
        assert ATTR_NONCE in resp["attributes"]
        # Allocation lifetime unchanged
        assert server._allocations[CLIENT_ADDR].lifetime != 900

    def test_wrong_key_rejected_401(self):
        server = _make_server()
        _allocate_owner(server)
        nonce = server._generate_nonce(CLIENT_ADDR)
        req = _sign_request(
            TURN_REFRESH_REQUEST, _refresh_body(900), b"R" * 12,
            "alice", USERS["alice"], REALM, nonce, corrupt_key=True,
        )
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)

        resp = _parse_response(server._sock.sent[0][0])
        assert resp["msg_type"] == TURN_REFRESH_ERROR
        assert _error_code(resp) == 401
        assert server._allocations[CLIENT_ADDR].lifetime != 900

    def test_other_valid_user_rejected_441_wrong_credentials(self):
        server = _make_server()
        _allocate_owner(server, "alice")
        nonce = server._generate_nonce(CLIENT_ADDR)
        # bob is a valid user with valid credentials, but not the allocation owner
        req = _sign_request(
            TURN_REFRESH_REQUEST, _refresh_body(900), b"R" * 12,
            "bob", USERS["bob"], REALM, nonce,
        )
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)

        resp = _parse_response(server._sock.sent[0][0])
        assert resp["msg_type"] == TURN_REFRESH_ERROR
        assert _error_code(resp) == 441
        assert server._allocations[CLIENT_ADDR].lifetime != 900

    def test_valid_owner_credentials_refresh_succeeds(self):
        server = _make_server()
        _allocate_owner(server)
        nonce = server._generate_nonce(CLIENT_ADDR)
        req = _sign_request(
            TURN_REFRESH_REQUEST, _refresh_body(900), b"R" * 12,
            "alice", USERS["alice"], REALM, nonce,
        )
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)

        assert len(server._sock.sent) == 1
        resp = _parse_response(server._sock.sent[0][0])
        assert resp["msg_type"] == TURN_REFRESH_RESPONSE
        assert _error_code(resp) is None
        assert server._allocations[CLIENT_ADDR].lifetime == 900

    def test_authenticated_refresh_but_no_allocation_437(self):
        server = _make_server()
        nonce = server._generate_nonce(CLIENT_ADDR)
        req = _sign_request(
            TURN_REFRESH_REQUEST, _refresh_body(900), b"R" * 12,
            "alice", USERS["alice"], REALM, nonce,
        )
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)

        resp = _parse_response(server._sock.sent[0][0])
        assert resp["msg_type"] == TURN_REFRESH_ERROR
        assert _error_code(resp) == 437

    def test_mi_without_username_is_400(self):
        server = _make_server()
        _allocate_owner(server)
        # MI present, USERNAME/REALM/NONCE absent -> 400 Bad Request (RFC 5389 §10.2.2)
        body = _refresh_body(900)
        header = _StunProtocol.build_stun_header(TURN_REFRESH_REQUEST, len(body), b"R" * 12)
        key = _StunProtocol.compute_long_term_key("alice", REALM, USERS["alice"])
        req = _StunProtocol.add_message_integrity(header + body, key)
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)
        resp = _parse_response(server._sock.sent[0][0])
        assert resp["msg_type"] == TURN_REFRESH_ERROR
        assert _error_code(resp) == 400


# ===========================================================================
# 2. CreatePermission requires authentication (RFC 5766 §4, §9.2)
# ===========================================================================


class TestCreatePermissionAuth:
    def test_missing_integrity_rejected_401(self):
        server = _make_server()
        _allocate_owner(server)
        body = _create_permission_body()
        req = _StunProtocol.build_stun_header(
            TURN_CREATE_PERMISSION_REQUEST, len(body), b"P" * 12
        ) + body
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)

        resp = _parse_response(server._sock.sent[0][0])
        assert resp["msg_type"] == TURN_CREATE_PERMISSION_ERROR
        assert _error_code(resp) == 401
        assert PEER_ADDR not in server._allocations[CLIENT_ADDR].permissions

    def test_wrong_key_rejected_401(self):
        server = _make_server()
        _allocate_owner(server)
        nonce = server._generate_nonce(CLIENT_ADDR)
        req = _sign_request(
            TURN_CREATE_PERMISSION_REQUEST, _create_permission_body(), b"P" * 12,
            "alice", USERS["alice"], REALM, nonce, corrupt_key=True,
        )
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)

        resp = _parse_response(server._sock.sent[0][0])
        assert _error_code(resp) == 401
        assert PEER_ADDR not in server._allocations[CLIENT_ADDR].permissions

    def test_other_user_rejected_441(self):
        server = _make_server()
        _allocate_owner(server, "alice")
        nonce = server._generate_nonce(CLIENT_ADDR)
        req = _sign_request(
            TURN_CREATE_PERMISSION_REQUEST, _create_permission_body(), b"P" * 12,
            "bob", USERS["bob"], REALM, nonce,
        )
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)
        resp = _parse_response(server._sock.sent[0][0])
        assert _error_code(resp) == 441
        assert PEER_ADDR not in server._allocations[CLIENT_ADDR].permissions

    def test_valid_owner_adds_permission(self):
        server = _make_server()
        _allocate_owner(server)
        nonce = server._generate_nonce(CLIENT_ADDR)
        req = _sign_request(
            TURN_CREATE_PERMISSION_REQUEST, _create_permission_body(), b"P" * 12,
            "alice", USERS["alice"], REALM, nonce,
        )
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)

        resp = _parse_response(server._sock.sent[0][0])
        assert resp["msg_type"] == TURN_CREATE_PERMISSION_RESPONSE
        assert PEER_ADDR in server._allocations[CLIENT_ADDR].permissions


# ===========================================================================
# 3. ChannelBind requires authentication (RFC 5766 §4, §11.2)
# ===========================================================================


class TestChannelBindAuth:
    def test_missing_integrity_rejected_401(self):
        server = _make_server()
        _allocate_owner(server)
        body = _channel_bind_body()
        req = _StunProtocol.build_stun_header(
            TURN_CHANNEL_BIND_REQUEST, len(body), b"C" * 12
        ) + body
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)

        resp = _parse_response(server._sock.sent[0][0])
        assert resp["msg_type"] == TURN_CHANNEL_BIND_ERROR
        assert _error_code(resp) == 401
        assert CHANNEL_DATA_MIN not in server._allocations[CLIENT_ADDR].channel_bindings

    def test_wrong_key_rejected_401(self):
        server = _make_server()
        _allocate_owner(server)
        nonce = server._generate_nonce(CLIENT_ADDR)
        req = _sign_request(
            TURN_CHANNEL_BIND_REQUEST, _channel_bind_body(), b"C" * 12,
            "alice", USERS["alice"], REALM, nonce, corrupt_key=True,
        )
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)
        resp = _parse_response(server._sock.sent[0][0])
        assert _error_code(resp) == 401
        assert CHANNEL_DATA_MIN not in server._allocations[CLIENT_ADDR].channel_bindings

    def test_other_user_rejected_441(self):
        server = _make_server()
        _allocate_owner(server, "alice")
        nonce = server._generate_nonce(CLIENT_ADDR)
        req = _sign_request(
            TURN_CHANNEL_BIND_REQUEST, _channel_bind_body(), b"C" * 12,
            "bob", USERS["bob"], REALM, nonce,
        )
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)
        resp = _parse_response(server._sock.sent[0][0])
        assert _error_code(resp) == 441
        assert CHANNEL_DATA_MIN not in server._allocations[CLIENT_ADDR].channel_bindings

    def test_unauthenticated_request_without_allocation_is_437(self):
        """RFC 5766 §4: 5-tuple with no allocation -> 437 Allocation Mismatch
        (checked before authentication, matching the pre-existing behavior
        for unknown addresses)."""
        server = _make_server()
        body = _channel_bind_body()
        req = _StunProtocol.build_stun_header(
            TURN_CHANNEL_BIND_REQUEST, len(body), b"C" * 12
        ) + body
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)
        resp = _parse_response(server._sock.sent[0][0])
        assert resp["msg_type"] == TURN_CHANNEL_BIND_ERROR
        assert _error_code(resp) == 437

    def test_valid_owner_binds_channel(self):
        server = _make_server()
        _allocate_owner(server)
        nonce = server._generate_nonce(CLIENT_ADDR)
        req = _sign_request(
            TURN_CHANNEL_BIND_REQUEST, _channel_bind_body(), b"C" * 12,
            "alice", USERS["alice"], REALM, nonce,
        )
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)
        resp = _parse_response(server._sock.sent[0][0])
        assert resp["msg_type"] == TURN_CHANNEL_BIND_RESPONSE
        assert server._allocations[CLIENT_ADDR].channel_bindings[CHANNEL_DATA_MIN] == PEER_ADDR


# ===========================================================================
# 4. Send indication: never authenticated, but permission required (§10.2)
# ===========================================================================


class TestSendIndicationPermission:
    def test_no_permission_is_discarded(self):
        server = _make_server()
        _allocate_owner(server)
        body = _send_indication_body(PEER_ADDR, b"payload")
        req = _StunProtocol.build_stun_header(
            TURN_SEND_INDICATION, len(body), b"S" * 12
        ) + body
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)
        # No relay and no auto-created permission
        assert server._sock.sent == []
        assert PEER_ADDR not in server._allocations[CLIENT_ADDR].permissions

    def test_with_permission_is_relayed(self):
        server = _make_server()
        _allocate_owner(server)
        # Install permission through the authenticated wire path
        nonce = server._generate_nonce(CLIENT_ADDR)
        perm_req = _sign_request(
            TURN_CREATE_PERMISSION_REQUEST, _create_permission_body(), b"P" * 12,
            "alice", USERS["alice"], REALM, nonce,
        )
        server._handle_message(perm_req, CLIENT_ADDR)
        server._sock.sent.clear()

        body = _send_indication_body(PEER_ADDR, b"payload")
        req = _StunProtocol.build_stun_header(
            TURN_SEND_INDICATION, len(body), b"S" * 12
        ) + body
        server._handle_message(req, CLIENT_ADDR)
        assert server._sock.sent == [(b"payload", PEER_ADDR)]

    def test_without_allocation_is_ignored(self):
        server = _make_server()
        body = _send_indication_body(PEER_ADDR, b"payload")
        req = _StunProtocol.build_stun_header(
            TURN_SEND_INDICATION, len(body), b"S" * 12
        ) + body
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)
        assert server._sock.sent == []


# ===========================================================================
# 5. End-to-end: Allocate challenge + authenticated Allocate
# ===========================================================================


class TestAllocateAuth:
    def test_unauthenticated_allocate_gets_401_challenge_with_realm_nonce(self):
        server = _make_server()
        req = _StunProtocol.build_allocate_request(600, b"X" * 12)
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)
        resp = _parse_response(server._sock.sent[0][0])
        assert resp["msg_type"] == TURN_ALLOCATE_ERROR
        assert _error_code(resp) == 401
        assert resp["attributes"][ATTR_REALM] == REALM.encode()
        assert ATTR_NONCE in resp["attributes"]
        assert CLIENT_ADDR not in server._allocations

    def test_bad_integrity_allocate_gets_401_challenge(self):
        server = _make_server()
        nonce = server._generate_nonce(CLIENT_ADDR)
        body = bytearray()
        _StunProtocol._add_attr(
            body, _ice.ATTR_REQUESTED_TRANSPORT,
            struct.pack("!B", _ice.TRANSPORT_UDP) + b"\x00" * 3,
        )
        req = _sign_request(
            TURN_ALLOCATE_REQUEST, bytes(body), b"X" * 12,
            "alice", USERS["alice"], REALM, nonce, corrupt_key=True,
        )
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)
        resp = _parse_response(server._sock.sent[0][0])
        assert resp["msg_type"] == TURN_ALLOCATE_ERROR
        assert _error_code(resp) == 401
        assert ATTR_REALM in resp["attributes"]
        assert ATTR_NONCE in resp["attributes"]
        assert CLIENT_ADDR not in server._allocations

    def test_authenticated_allocate_creates_allocation(self):
        server = _make_server()
        _allocate_owner(server)
        alloc = server._allocations[CLIENT_ADDR]
        assert alloc.username == "alice"
        assert alloc.realm == REALM

    def test_expired_nonce_rejected(self):
        server = _make_server()
        _allocate_owner(server)
        nonce = server._generate_nonce(CLIENT_ADDR)
        # Force expiry
        server._nonces[nonce] = 0.0
        req = _sign_request(
            TURN_REFRESH_REQUEST, _refresh_body(900), b"R" * 12,
            "alice", USERS["alice"], REALM, nonce,
        )
        server._sock.sent.clear()
        server._handle_message(req, CLIENT_ADDR)
        resp = _parse_response(server._sock.sent[0][0])
        assert _error_code(resp) == 401
