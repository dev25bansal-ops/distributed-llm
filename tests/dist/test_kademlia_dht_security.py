"""Negative security tests for the Kademlia DHT STORE authentication path.

These tests PROVE (or would expose a hole in) the fail-closed contract
documented at ``kademlia_dht.py`` lines 55-87:

1. Default construction (no secret, ``allow_unauthenticated`` unset) rejects
   unauthenticated STOREs: forged/empty tokens never verify and the value is
   never retrievable.
2. With a ``shared_secret``, an HMAC token issued through the proper path
   verifies, and any tampering (value, key, expires, sender, token bytes,
   foreign secret) fails.
3. ``DISTLLM_DHT_REQUIRE_SECRET=1`` with no secret makes the constructor
   refuse with ``ConfigError`` -- even when ``allow_unauthenticated=True``.
4. ``allow_unauthenticated=True`` remains a working, explicit legacy opt-in.

The environment is scrubbed per-test so ambient ``DISTLLM_DHT_SECRET`` /
``DISTLLM_DHT_REQUIRE_SECRET`` values can never mask a fail-open bug.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import sys
import time
from pathlib import Path

# Pin imports to THIS worktree's src/.
#
# On developer machines with several git worktrees, an editable install
# (``__editable__.distributed_llm-*.pth``) can point the ``distllm`` package
# at a sibling checkout, and ``tests/conftest.py`` imports ``distllm.api``
# before any test module runs.  If the cached package resolves outside this
# worktree, load the target module directly from this worktree's file so the
# test always exercises the code under edit (and does not disturb
# ``sys.modules`` for other test modules).
_THIS_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_THIS_SRC) not in sys.path:
    sys.path.insert(0, str(_THIS_SRC))

_KADEMLIA_PATH = _THIS_SRC / "distllm" / "dist" / "p2p" / "kademlia_dht.py"


def _load_kademlia_module():
    try:
        mod = importlib.import_module("distllm.dist.p2p.kademlia_dht")
        mod_file = getattr(mod, "__file__", None)
        if mod_file and Path(mod_file).resolve() == _KADEMLIA_PATH.resolve():
            return mod
    except ImportError:
        pass
    alt = "_worktree_kademlia_dht_under_test"
    spec = importlib.util.spec_from_file_location(alt, _KADEMLIA_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {_KADEMLIA_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alt] = mod
    spec.loader.exec_module(mod)
    return mod


_kademlia = _load_kademlia_module()

import pytest  # noqa: E402

from distllm.errors import ConfigError  # noqa: E402

KademliaDHT = _kademlia.KademliaDHT
DHT_REQUIRE_SECRET_ENV_VAR = _kademlia.DHT_REQUIRE_SECRET_ENV_VAR
DHT_SECRET_ENV_VAR = _kademlia.DHT_SECRET_ENV_VAR
STORE_TOKEN_SKEW = _kademlia.STORE_TOKEN_SKEW

SECRET = "kademlia-security-test-secret"
SENDER_ID = "ab" * 20  # 40 hex chars = 160-bit node id
ATTACKER_ID = "cd" * 20
KEY = "model-shard-0001"
VALUE_HEX = "deadbeef"


@pytest.fixture(autouse=True)
def _scrub_dht_env(monkeypatch):
    """Isolate each test from ambient DHT secrets / kill-switch settings."""
    monkeypatch.delenv(DHT_SECRET_ENV_VAR, raising=False)
    monkeypatch.delenv(DHT_REQUIRE_SECRET_ENV_VAR, raising=False)


def _store_msg(
    key: str = KEY,
    value_hex: str = VALUE_HEX,
    token: object = "",
    expires: object = None,
    sender: str = SENDER_ID,
) -> dict:
    """Build a wire-format STORE request as _RPCProtocol would dispatch it."""
    return {
        "type": "REQUEST",
        "rpc": "STORE",
        "params": {"key": key, "value": value_hex, "token": token, "expires": expires},
        "sender": {"node_id": sender, "ip": "203.0.113.9", "port": 4001},
    }


def _handle_store(dht: KademliaDHT, msg: dict) -> dict:
    return asyncio.run(dht._handle_store(msg, ("203.0.113.9", 4001)))


def _valid_token(dht: KademliaDHT, expires: int, sender: str = SENDER_ID) -> str:
    return dht._make_store_token(sender, KEY, VALUE_HEX, expires)


# ---------------------------------------------------------------------------
# Case 1: default, no secret -> fail-closed
# ---------------------------------------------------------------------------


class TestDefaultFailClosed:
    """KademliaDHT() with no secret and allow_unauthenticated unset."""

    def test_defaults_are_fail_closed(self):
        dht = KademliaDHT()
        assert not dht._shared_secret
        assert dht._allow_unauthenticated is False

    @pytest.mark.parametrize(
        "token",
        [
            "",
            "forged-token",
            "0" * 64,
            "deadbeef" * 8,
            "a" * 64,
        ],
    )
    def test_forged_or_empty_token_never_verifies(self, token):
        dht = KademliaDHT()
        expires = int(time.time()) + 60
        assert (
            dht._verify_store_token(SENDER_ID, KEY, VALUE_HEX, token, expires) is False
        )

    @pytest.mark.parametrize("expires", [None, 0, int(time.time()) + 60, "soon"])
    def test_verify_false_for_any_expires_without_secret(self, expires):
        dht = KademliaDHT()
        assert dht._verify_store_token(SENDER_ID, KEY, VALUE_HEX, "", expires) is False

    def test_store_without_token_rejected_and_not_retrievable(self):
        dht = KademliaDHT()

        async def scenario():
            resp = await dht._handle_store(_store_msg(), ("203.0.113.9", 4001))
            assert resp["stored"] is False
            # The value must not be retrievable afterwards.
            found = await dht.find_value(KEY)
            assert found != bytes.fromhex(VALUE_HEX)
            assert not isinstance(found, bytes)

        asyncio.run(scenario())
        assert dht._check_local_store(KEY) is None

    def test_store_with_forged_token_rejected(self):
        dht = KademliaDHT()
        expires = int(time.time()) + 60
        msg = _store_msg(token="forged-token", expires=expires)
        resp = _handle_store(dht, msg)
        assert resp["stored"] is False
        assert dht._check_local_store(KEY) is None

    def test_forged_token_from_remote_sender_rejected(self):
        dht = KademliaDHT()
        expires = int(time.time()) + 60
        msg = _store_msg(
            token="forged-token", expires=expires, sender=ATTACKER_ID
        )
        resp = _handle_store(dht, msg)
        assert resp["stored"] is False
        assert dht._check_local_store(KEY) is None

    def test_make_store_token_returns_empty_without_secret(self):
        dht = KademliaDHT()
        assert dht._make_store_token(SENDER_ID, KEY, VALUE_HEX, 12345) == ""

    def test_legacy_flag_is_off_unless_explicitly_passed(self):
        # Guards against a future default flip.
        assert KademliaDHT()._allow_unauthenticated is False
        assert KademliaDHT(allow_unauthenticated=False)._allow_unauthenticated is False


# ---------------------------------------------------------------------------
# Case 2: shared secret -> HMAC token round-trip and tamper rejection
# ---------------------------------------------------------------------------


class TestSharedSecretHMAC:
    """With shared_secret set, valid tokens verify and tampered ones fail."""

    def test_valid_token_verifies_and_store_persists(self):
        dht = KademliaDHT(shared_secret=SECRET)
        expires = int(time.time()) + 60
        token = _valid_token(dht, expires)

        assert (
            dht._verify_store_token(SENDER_ID, KEY, VALUE_HEX, token, expires) is True
        )
        resp = _handle_store(dht, _store_msg(token=token, expires=expires))
        assert resp["stored"] is True
        assert dht._check_local_store(KEY) == bytes.fromhex(VALUE_HEX)

    def test_issued_token_survives_across_instances_with_same_secret(self):
        # Token issued by node A must verify on node B sharing the secret.
        issuer = KademliaDHT(shared_secret=SECRET)
        verifier = KademliaDHT(shared_secret=SECRET)
        expires = int(time.time()) + 60
        token = issuer._make_store_token(SENDER_ID, KEY, VALUE_HEX, expires)
        assert (
            verifier._verify_store_token(SENDER_ID, KEY, VALUE_HEX, token, expires)
            is True
        )

    def test_tampered_value_fails(self):
        dht = KademliaDHT(shared_secret=SECRET)
        expires = int(time.time()) + 60
        token = _valid_token(dht, expires)
        assert not dht._verify_store_token(SENDER_ID, KEY, "deadbeee", token, expires)
        resp = _handle_store(
            dht, _store_msg(value_hex="deadbeee", token=token, expires=expires)
        )
        assert resp["stored"] is False
        assert dht._check_local_store(KEY) is None

    def test_tampered_key_fails(self):
        dht = KademliaDHT(shared_secret=SECRET)
        expires = int(time.time()) + 60
        token = _valid_token(dht, expires)
        assert not dht._verify_store_token(SENDER_ID, "other-key", VALUE_HEX, token, expires)

    def test_tampered_expires_fails(self):
        dht = KademliaDHT(shared_secret=SECRET)
        expires = int(time.time()) + 60
        token = _valid_token(dht, expires)
        assert not dht._verify_store_token(
            SENDER_ID, KEY, VALUE_HEX, token, expires + 1
        )

    def test_tampered_sender_id_fails(self):
        dht = KademliaDHT(shared_secret=SECRET)
        expires = int(time.time()) + 60
        token = _valid_token(dht, expires, sender=SENDER_ID)
        assert not dht._verify_store_token(
            ATTACKER_ID, KEY, VALUE_HEX, token, expires
        )
        resp = _handle_store(
            dht,
            _store_msg(token=token, expires=expires, sender=ATTACKER_ID),
        )
        assert resp["stored"] is False

    def test_single_bit_flip_in_token_fails(self):
        dht = KademliaDHT(shared_secret=SECRET)
        expires = int(time.time()) + 60
        token = _valid_token(dht, expires)
        flipped = ("1" if token[0] == "0" else "0") + token[1:]
        assert flipped != token
        assert not dht._verify_store_token(SENDER_ID, KEY, VALUE_HEX, flipped, expires)

    def test_token_from_foreign_secret_fails(self):
        attacker = KademliaDHT(shared_secret="attacker-guess-secret")
        victim = KademliaDHT(shared_secret=SECRET)
        expires = int(time.time()) + 60
        foreign_token = attacker._make_store_token(SENDER_ID, KEY, VALUE_HEX, expires)
        assert not victim._verify_store_token(
            SENDER_ID, KEY, VALUE_HEX, foreign_token, expires
        )

    def test_expired_token_rejected(self):
        dht = KademliaDHT(shared_secret=SECRET)
        stale = int(time.time()) - STORE_TOKEN_SKEW - 60
        token = _valid_token(dht, stale)
        assert not dht._verify_store_token(SENDER_ID, KEY, VALUE_HEX, token, stale)

    def test_far_future_token_rejected(self):
        dht = KademliaDHT(shared_secret=SECRET)
        future = int(time.time()) + STORE_TOKEN_SKEW + 3600
        token = _valid_token(dht, future)
        assert not dht._verify_store_token(SENDER_ID, KEY, VALUE_HEX, token, future)

    def test_secret_from_env_verifies_hmac_tokens(self, monkeypatch):
        monkeypatch.setenv(DHT_SECRET_ENV_VAR, SECRET)
        dht = KademliaDHT()
        expires = int(time.time()) + 60
        token = _valid_token(dht, expires)
        assert (
            dht._verify_store_token(SENDER_ID, KEY, VALUE_HEX, token, expires) is True
        )
        # Missing token is still rejected even with secret from env.
        assert (
            dht._verify_store_token(SENDER_ID, KEY, VALUE_HEX, "", expires) is False
        )


class TestMalformedTokenInputsFailClosed:
    """A hostile JSON datagram can carry any type; verification must return False.

    ``json.loads`` happily produces ints, lists, dicts, bools for ``token`` and
    non-finite floats (via the default ``Infinity``/``NaN`` extensions) for
    ``expires``.  Reaching the RPC handler with such a payload must not store
    the value and must not turn the verifier into an unhandled exception.
    """

    @pytest.mark.parametrize("bad_token", [12345, True, ["x"], {"x": 1}, b"bytes"])
    def test_non_string_token_returns_false_not_raises(self, bad_token):
        dht = KademliaDHT(shared_secret=SECRET)
        expires = int(time.time()) + 60
        assert (
            dht._verify_store_token(SENDER_ID, KEY, VALUE_HEX, bad_token, expires)
            is False
        )

    @pytest.mark.parametrize("bad_token", [12345, ["x"], {"x": 1}])
    def test_handle_store_with_non_string_token_rejects_cleanly(self, bad_token):
        dht = KademliaDHT(shared_secret=SECRET)
        expires = int(time.time()) + 60
        resp = _handle_store(dht, _store_msg(token=bad_token, expires=expires))
        assert resp["stored"] is False
        assert dht._check_local_store(KEY) is None

    @pytest.mark.parametrize("bad_expires", [float("inf"), float("-inf"), "1e999"])
    def test_non_finite_expires_returns_false_not_raises(self, bad_expires):
        dht = KademliaDHT(shared_secret=SECRET)
        expires = int(time.time()) + 60
        token = _valid_token(dht, expires)
        assert (
            dht._verify_store_token(SENDER_ID, KEY, VALUE_HEX, token, bad_expires)
            is False
        )

    def test_handle_store_with_non_finite_expires_rejects_cleanly(self):
        dht = KademliaDHT(shared_secret=SECRET)
        expires = int(time.time()) + 60
        token = _valid_token(dht, expires)
        resp = _handle_store(
            dht, _store_msg(token=token, expires=float("inf"))
        )
        assert resp["stored"] is False
        assert dht._check_local_store(KEY) is None


# ---------------------------------------------------------------------------
# Case 3: DISTLLM_DHT_REQUIRE_SECRET=1 kill-switch
# ---------------------------------------------------------------------------


class TestRequireSecretKillSwitch:
    """DISTLLM_DHT_REQUIRE_SECRET=1 refuses construction without a secret."""

    def test_constructor_refuses_without_secret(self, monkeypatch):
        monkeypatch.setenv(DHT_REQUIRE_SECRET_ENV_VAR, "1")
        with pytest.raises(ConfigError):
            KademliaDHT()

    def test_constructor_refuses_even_with_legacy_opt_in(self, monkeypatch):
        monkeypatch.setenv(DHT_REQUIRE_SECRET_ENV_VAR, "1")
        with pytest.raises(ConfigError):
            KademliaDHT(allow_unauthenticated=True)

    def test_refusal_message_names_env_var(self, monkeypatch):
        monkeypatch.setenv(DHT_REQUIRE_SECRET_ENV_VAR, "1")
        with pytest.raises(ConfigError, match=DHT_REQUIRE_SECRET_ENV_VAR):
            KademliaDHT()

    def test_constructor_proceeds_with_explicit_secret(self, monkeypatch):
        monkeypatch.setenv(DHT_REQUIRE_SECRET_ENV_VAR, "1")
        dht = KademliaDHT(shared_secret=SECRET)
        assert dht._shared_secret == SECRET

    def test_constructor_proceeds_with_env_secret(self, monkeypatch):
        monkeypatch.setenv(DHT_REQUIRE_SECRET_ENV_VAR, "1")
        monkeypatch.setenv(DHT_SECRET_ENV_VAR, SECRET)
        dht = KademliaDHT()
        assert dht._shared_secret == SECRET

    def test_empty_explicit_secret_still_refused(self, monkeypatch):
        # shared_secret="" opts out of env secret; with kill-switch on and no
        # other material the constructor must still refuse.
        monkeypatch.setenv(DHT_REQUIRE_SECRET_ENV_VAR, "1")
        monkeypatch.setenv(DHT_SECRET_ENV_VAR, SECRET)
        with pytest.raises(ConfigError):
            KademliaDHT(shared_secret="")

    def test_non_one_value_does_not_refuse(self, monkeypatch):
        monkeypatch.setenv(DHT_REQUIRE_SECRET_ENV_VAR, "true")
        dht = KademliaDHT()
        assert dht._allow_unauthenticated is False
        # Still fail-closed at the STORE layer regardless.
        assert (
            dht._verify_store_token(SENDER_ID, KEY, VALUE_HEX, "", None) is False
        )


# ---------------------------------------------------------------------------
# Case 4: allow_unauthenticated=True legacy opt-in
# ---------------------------------------------------------------------------


class TestLegacyUnauthenticatedOptIn:
    """Explicit allow_unauthenticated=True restores open STOREs."""

    def test_unsigned_store_accepted_and_retrievable(self):
        dht = KademliaDHT(allow_unauthenticated=True)

        async def scenario():
            resp = await dht._handle_store(_store_msg(), ("203.0.113.9", 4001))
            assert resp["stored"] is True
            found = await dht.find_value(KEY)
            assert found == bytes.fromhex(VALUE_HEX)

        asyncio.run(scenario())
        assert dht._check_local_store(KEY) == bytes.fromhex(VALUE_HEX)

    def test_verify_accepts_any_token_in_legacy_mode(self):
        dht = KademliaDHT(allow_unauthenticated=True)
        assert dht._verify_store_token(SENDER_ID, KEY, VALUE_HEX, "", None) is True
        assert (
            dht._verify_store_token(SENDER_ID, KEY, VALUE_HEX, "anything", 12345)
            is True
        )

    def test_legacy_flag_does_not_override_a_configured_secret(self):
        # A real secret takes precedence: the legacy flag cannot reopen auth.
        dht = KademliaDHT(shared_secret=SECRET, allow_unauthenticated=True)
        expires = int(time.time()) + 60
        assert (
            dht._verify_store_token(SENDER_ID, KEY, VALUE_HEX, "", expires) is False
        )
        resp = _handle_store(dht, _store_msg(expires=expires))
        assert resp["stored"] is False
