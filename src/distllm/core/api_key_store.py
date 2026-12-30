"""Multi-role API key authentication store.

Supports bootstrapping API keys from:
1. ``API_KEYS`` env var — inline JSON string
2. ``API_KEYS_FILE`` env var — path to JSON or YAML file
3. ``API_KEY`` env var — single key (backward compatible, admin role)
4. ``DISTLLM_API_KEY`` env var — the documented v0.4 single-key name
   (admin role); accepted alongside ``API_KEY`` so a client holding
   either name authenticates
5. Auto-generated fallback — single admin key (legacy behavior)

The API singleton persists verification records in a local SQLite database
after first bootstrap. See docs/API_KEYS.md for authority, expiry and recovery.
Each key has one of the six roles in ``VALID_ROLES``.

Usage::

    store = ApiKeyStore()
    result = store.authenticate("sk-admin-abc123")
    if result:
        key_id, role = result  # ("my-key", "admin")
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from hmac import compare_digest
from pathlib import Path
from typing import Any

from loguru import logger

from distllm.core.api_key_database import ApiKeyDatabase

# ── Authentication result cache ─────────────────────────────────────────────
#
# PBKDF2-HMAC-SHA256 at 100 000 iterations costs ~30 ms per stored key per
# authentication (measured on the reference dev machine). Running that for
# every request on the asyncio event loop caps API throughput at roughly
# 34/N req/s (N = number of stored keys). The cache below makes the warm
# path a constant-time dictionary lookup keyed by SHA-256 of the presented
# token — the plaintext token is never stored.
#
# Security invariants:
#   * Every cache MISS still runs the full PBKDF2 + compare_digest path;
#     the cache never weakens verification, it only memoizes its verdict.
#   * Cached results carry the fingerprint (tuple of stored key hashes) of
#     the key table they were computed against. ANY mutation of ``_keys`` —
#     including direct manipulation that bypasses the mutator methods —
#     changes the fingerprint and forces re-verification (fail-safe
#     direction: a stale cache degrades to the slow authoritative path).
#   * Every mutating method additionally clears the cache outright, so
#     rotate/revoke/add take effect immediately, not after the TTL.
#   * A key whose rotation-grace deadline (``expires_at``) has passed can
#     never be served from cache: hits are suppressed once ``now`` reaches
#     the earliest pending deadline in the key table.
#   * Failed authentications are cached too (shorter TTL) to blunt
#     token-spray CPU amplification; the middleware rate limiter remains
#     active above this layer.

_AUTH_CACHE_TTL_S = 60.0          # successful authentications
_AUTH_NEG_CACHE_TTL_S = 10.0      # failed authentications (shorter by design)
_AUTH_CACHE_MAX_ENTRIES = 4096    # bounds memory under token-spray floods


# ── Roles ───────────────────────────────────────────────────────────────────

VALID_ROLES = frozenset({
    "admin",           # Full access to all operations
    "model-admin",     # Manage models (load, unload, configure) but not cluster
    "user-admin",      # Manage users/API keys but not models or cluster
    "inference-only",  # Run inference (chat, completions, embeddings) only
    "read-only",       # Read-only access (health, metrics, list models)
    "auditor",         # Read-only + access to audit logs and security events
})

ROLE_HIERARCHY: dict[str, int] = {
    "admin": 6,
    "user-admin": 5,
    "model-admin": 4,
    "auditor": 3,
    "inference-only": 2,
    "read-only": 1,
}


def role_satisfies(actual: str, required: str) -> bool:
    """Check if *actual* role satisfies *required* role.

    Role hierarchy (highest to lowest):
    - admin: satisfies everything
    - user-admin: satisfies user management + read-only
    - model-admin: satisfies model management + inference + read-only
    - auditor: satisfies read-only + audit access
    - inference-only: satisfies inference + read-only
    - read-only: satisfies read-only only
    """
    if actual == required:
        return True
    if actual == "admin":
        return True

    # user-admin can manage users and read
    if actual == "user-admin" and required in ("read-only",):
        return True

    # model-admin can do inference and read
    if actual == "model-admin" and required in ("inference-only", "read-only"):
        return True

    # auditor can read
    if actual == "auditor" and required in ("read-only",):
        return True

    # inference-only can read
    if actual == "inference-only" and required == "read-only":
        return True

    return False


def hash_api_key(key: str, salt: str | None = None) -> str:
    """Return a salted, non-reversible PBKDF2-HMAC-SHA256 hash of *key*.

    The hash is NOT the plaintext key and includes a fresh per-call salt, so
    two hashes of the same key differ (expensive to brute-force; no rainbow
    tables).  This is the module-level counterpart of ``ApiKeyStore._hash_key``
    used for forged/standalone verifier checks.
    """
    salt = salt or secrets.token_hex(16)
    return salt + ":" + hashlib.pbkdf2_hmac(
        "sha256", key.encode("utf-8"), salt.encode("utf-8"), 100000
    ).hex()


def verify_api_key(key: str, stored: str) -> bool:
    """Verify *key* against a ``hash_api_key``-produced *stored* value.

    Safe against garbage: returns False (never raises) for malformed hashes.
    """
    if not isinstance(stored, str) or ":" not in stored:
        return False
    salt, _, digest = stored.partition(":")
    try:
        candidate = hash_api_key(key, salt)
    except Exception:
        # CQ-08: intentional fail-open: return False on failure; callers treat False as 'not available/enabled'.
        return False
    return _constant_time_eq(candidate, stored)


def _constant_time_eq(a: str, b: str) -> bool:
    if len(a) != len(b):
        return False
    import hmac as _hmac
    return _hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


# ── Key entry ───────────────────────────────────────────────────────────────


@dataclass
class StoredKey:
    """An API key stored in memory (salted hash)."""
    key: str        # hex(PBKDF2-HMAC-SHA256(key, salt, 100k iterations))
    role: str
    label: str
    key_id: str
    salt: str       # hex-encoded 16-byte random salt
    created_at: float
    # Rotation grace deadline. When set, the key stops authenticating once
    # ``time.time()`` passes this instant. ``None`` = never expires.
    expires_at: float | None = None


# ── Key file location ───────────────────────────────────────────────────────
#
# The shared location clients (the CLI) read the auto-generated key from.
# ``DISTLLM_KEY_FILE`` overrides; the default is ``.distllm/api_key`` relative
# to the working directory (matching ``api/middleware.py`` and
# ``cli/http_client.py``).


def _api_key_path() -> str:
    return os.environ.get("DISTLLM_KEY_FILE") or os.path.join(".distllm", "api_key")


def resolve_api_key() -> str | None:
    """Return the API key a local server expects, if one is available.

    Single source of truth for "which key wins" on the client side —
    imported by the CLI, the distributed worker and the framework adapters
    so every consumer of the same server sends the same credential:

    1. ``API_KEY`` env var
    2. ``DISTLLM_API_KEY`` env var (the documented v0.4 name)
    3. the persisted key file (``DISTLLM_KEY_FILE`` or ``.distllm/api_key``)

    ``API_KEY`` wins when both variables are set because it is the name the
    server has always honored (see ``ApiKeyStore._load``); the store also
    accepts ``DISTLLM_API_KEY``, so either value authenticates.
    """
    for name in ("API_KEY", "DISTLLM_API_KEY"):
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()

    try:
        with open(_api_key_path(), encoding="utf-8") as fh:
            key = fh.read().strip()
    except OSError:
        return None
    return key or None


# ── Key store ───────────────────────────────────────────────────────────────


class ApiKeyStore:
    """Thread-safe verification store with optional authoritative persistence.

    Direct construction is in-memory unless a database path (or
    DISTLLM_API_KEYS_DB) is supplied. The API singleton defaults to a local
    database under DISTLLM_DATA_DIR. Use :memory: for an ephemeral store.
    Environment/file credentials bootstrap a database once; they never
    resurrect keys after a revocation or replace existing database state.
    """

    _database: ApiKeyDatabase | None = None

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._keys: list[StoredKey] = []
        self._lock = threading.Lock()  # guards dynamic add/remove during rotation
        # Memoized authentication verdicts: sha256(token).digest() ->
        # (result | None, cached_at, key_table_fingerprint, hard_deadline).
        # See the cache-security notes at the top of this module. Guarded by
        # its own lock; never nested with ``_lock``.
        self._auth_cache: OrderedDict[bytes, tuple] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._database: ApiKeyDatabase | None = None
        path = db_path if db_path is not None else os.environ.get("DISTLLM_API_KEYS_DB")
        if path and str(path) != ":memory:":
            def bootstrap():
                self._load()
                return [asdict(k) for k in self._keys]

            self._database = ApiKeyDatabase(path, bootstrap)
            self._snapshot_keys()
        else:
            self._load()

    @property
    def persistent(self) -> bool:
        return self._database is not None

    def _snapshot_keys(self) -> list[StoredKey]:
        with self._lock:
            if self._database is not None:
                # Refresh BEFORE consulting the cache, so revocations by
                # another API process take effect on its next request.
                self._keys = [StoredKey(**row) for row in self._database.snapshot()]
            return list(self._keys)

    @contextmanager
    def _mutate_keys(self) -> Iterator[list[StoredKey]]:
        with self._lock:
            if self._database is None:
                updated = [replace(key) for key in self._keys]
                yield updated
            else:
                with self._database.transaction() as records:
                    updated = [StoredKey(**row) for row in records]
                    yield updated
                    records[:] = [asdict(key) for key in updated]
            # Publish only after a successful commit. A failed durable write
            # must not create a memory-only key or claim a successful revoke.
            self._keys = updated
            self._invalidate_auth_cache()

    # ── Public API ──────────────────────────────────────────────────────────

    def _hash_key(self, key_str: str, salt: str) -> str:
        """PBKDF2-HMAC-SHA256 with 100 000 iterations, returning hex digest.

        Uses a constant number of iterations per key so the cost is
        proportional for both legitimate clients and brute-force attackers.
        """
        return hashlib.pbkdf2_hmac(
            "sha256",
            key_str.encode("utf-8"),
            salt.encode("utf-8"),
            100000,
        ).hex()

    def _generate_salt(self) -> str:
        """Return a hex-encoded 16-byte random salt."""
        return secrets.token_hex(16)

    def _key_table_fingerprint(self, keys: list[StoredKey] | None = None) -> tuple:
        """Cheap structural fingerprint of the key table.

        Any change to the set/order/content of stored keys — including
        direct ``_keys`` manipulation that bypasses the mutator methods —
        yields a different tuple, which safely voids matching cache entries
        (they simply miss and re-verify).
        """
        return tuple(
            (k.key, k.salt, k.key_id, k.role, k.expires_at)
            for k in (self._keys if keys is None else keys)
        )

    def _invalidate_auth_cache(self) -> None:
        """Drop every memoized authentication verdict.

        Called on every key-table mutation so security-relevant changes
        (rotate, revoke, retire, provision) take effect immediately rather
        than at TTL expiry.
        """
        cache = getattr(self, "_auth_cache", None)
        if cache is not None:
            with self._cache_lock:
                cache.clear()

    @staticmethod
    def _cache_token_digest(token: str) -> bytes:
        """Cache key for *token*: SHA-256 digest — the plaintext is never stored."""
        return hashlib.sha256(token.encode("utf-8")).digest()

    def authenticate(self, token: str) -> tuple[str, str] | None:
        """Validate a bearer token.

        Returns ``(key_id, role)`` on success, ``None`` on failure.
        Uses constant-time comparison to prevent timing attacks.
        Hashes with per-key salt so a leaked DB does not enable
        rainbow-table attacks.

        Successful and failed verdicts are memoized for a short TTL (see
        ``_AUTH_CACHE_TTL_S`` / ``_AUTH_NEG_CACHE_TTL_S``) keyed by
        ``sha256(token)``; every cache miss falls through to the full
        PBKDF2 verification below, and every key-table mutation clears the
        cache outright, so the cache can only ever memoize a verdict the
        authoritative path would have produced.
        """
        keys_snapshot = self._snapshot_keys()
        now = time.time()

        # ── Fast path: memoized verdict lookup (constant-time-safe dict get
        #    on a fixed-length digest; no branch on secret material).
        cache = getattr(self, "_auth_cache", None)
        fingerprint = self._key_table_fingerprint(keys_snapshot)
        if cache is not None:
            digest = self._cache_token_digest(token)
            with self._cache_lock:
                entry = cache.get(digest)
                if entry is not None:
                    result, cached_at, entry_fp, hard_deadline = entry
                    ttl = (
                        _AUTH_CACHE_TTL_S if result is not None
                        else _AUTH_NEG_CACHE_TTL_S
                    )
                    if (
                        entry_fp == fingerprint
                        and now - cached_at < ttl
                        and now < hard_deadline
                    ):
                        cache.move_to_end(digest)
                        return result
                    # Expired or structurally stale — drop and re-verify.
                    cache.pop(digest, None)

        # ── Authoritative path: full PBKDF2 verification.
        # Iterate a shallow copy so concurrent rotations cannot mutate the
        # list mid-loop; per-entry ``expires_at`` writes are atomic under
        # the GIL and additionally bounded by the hard-deadline guard.
        result: tuple[str, str] | None = None
        for k in keys_snapshot:
            # A retired (rotated) key stops authenticating once its grace
            # deadline passes — this is the authoritative retirement boundary.
            if k.expires_at is not None and now >= k.expires_at:
                continue
            token_hash = self._hash_key(token, k.salt)
            if compare_digest(token_hash, k.key):
                result = (k.key_id, k.role)
                break

        if cache is not None:
            # Never serve a hit past the earliest pending grace deadline in
            # the table: retirement must bite even without a mutating call.
            hard_deadline = min(
                (
                    k.expires_at
                    for k in keys_snapshot
                    if k.expires_at is not None and k.expires_at > now
                ),
                default=float("inf"),
            )
            with self._cache_lock:
                cache[digest] = (result, now, fingerprint, hard_deadline)
                cache.move_to_end(digest)
                # Bound memory under token-spray floods (LRU eviction).
                while len(cache) > _AUTH_CACHE_MAX_ENTRIES:
                    cache.popitem(last=False)

        return result

    def add_key(
        self,
        key_str: str,
        role: str = "admin",
        label: str = "",
        key_id: str | None = None,
        expires_at: float | None = None,
    ) -> str:
        """Register a new API key and return its ``key_id``.

        Used by key rotation (and dynamic provisioning).  A new key added with
        an existing ``key_id`` coexists with the old entry so both authenticate
        during a rotation grace period; the old entry can be retired with
        :meth:`retire_key` (or removed with :meth:`remove_key_hash`).
        """
        if not key_str:
            raise ValueError("key cannot be empty")
        if role not in VALID_ROLES:
            raise ValueError(
                f"Invalid API key role '{role}'. Must be one of {VALID_ROLES}"
            )
        if expires_at is not None and (not math.isfinite(expires_at) or expires_at <= time.time()):
            raise ValueError("expires_at must be a finite future timestamp")
        key_id = key_id or f"key-{secrets.token_hex(8)}"
        salt = self._generate_salt()
        with self._mutate_keys() as keys:
            keys.append(StoredKey(
                key=self._hash_key(key_str, salt),
                role=role,
                label=label or key_id,
                key_id=key_id,
                salt=salt,
                created_at=time.time(),
                expires_at=expires_at,
            ))
        return key_id

    def get_key_hash(self, key_id: str) -> str | None:
        """Return the stored hash of the first key with *key_id*, or None."""
        for k in self._snapshot_keys():
            if k.key_id == key_id:
                return k.key
        return None

    def rotate_key(self, key_id: str, replacement: str, retire_at: float) -> str | None:
        """Atomically replace the latest active key and retire its old hash.

        Preserve a configured expiry on the replacement. The transaction
        serializes rotations from different store instances/API processes,
        and rolls back retirement if the replacement cannot be committed.
        """
        if not replacement or not math.isfinite(retire_at):
            raise ValueError("A replacement key and finite retirement deadline are required")
        salt = self._generate_salt()
        digest = self._hash_key(replacement, salt)
        with self._mutate_keys() as keys:
            now = time.time()
            target = next((key for key in reversed(keys) if key.key_id == key_id
                           and (key.expires_at is None or key.expires_at > now)), None)
            if target is None:
                return None
            expiry = target.expires_at
            old_hash = target.key
            target.expires_at = min(expiry, retire_at) if expiry is not None else retire_at
            keys.append(StoredKey(
                key=digest, salt=salt, role=target.role, label=target.label,
                key_id=key_id, created_at=now, expires_at=expiry,
            ))
            return old_hash

    def get_latest_key_hash(self, key_id: str) -> str | None:
        """Return the stored hash of the most recently added key with *key_id*.

        During rotation the current ACTIVE key is the last one added for that
        id (an earlier entry may already be retired from a prior rotation).
        """
        found: str | None = None
        for k in self._snapshot_keys():
            if k.key_id == key_id:
                found = k.key
        return found

    def remove_key_hash(self, key_hash: str) -> bool:
        """Remove the key entry whose stored hash equals *key_hash*."""
        with self._mutate_keys() as keys:
            for i, k in enumerate(keys):
                if k.key == key_hash:
                    del keys[i]
                    return True
        return False

    def retire_key_hash(self, key_hash: str, expires_at: float) -> bool:
        """Mark the entry with *key_hash* as expiring at *expires_at*.

        Precise retirement for rotation: only the specific old key is retired,
        never the replacement (which has a different hash).  Returns True if a
        matching entry was marked.
        """
        if not math.isfinite(expires_at):
            raise ValueError("expires_at must be finite")
        with self._mutate_keys() as keys:
            for k in keys:
                if k.key == key_hash:
                    k.expires_at = min(k.expires_at, expires_at) if k.expires_at is not None else expires_at
                    return True
        return False

    def retire_key(self, key_id: str, expires_at: float) -> int:
        """Mark every key entry with *key_id* as expiring at *expires_at*.

        Used during rotation so the retired key stops authenticating once its
        grace period passes, while the replacement (added separately) stays
        valid.  Returns the number of entries marked.
        """
        if not math.isfinite(expires_at):
            raise ValueError("expires_at must be finite")
        with self._mutate_keys() as keys:
            marked = 0
            for k in keys:
                if k.key_id == key_id:
                    k.expires_at = min(k.expires_at, expires_at) if k.expires_at is not None else expires_at
                    marked += 1
            return marked

    def remove_expired(self, now: float | None = None) -> int:
        """Remove entries whose rotation grace deadline has passed.

        Returns the number of entries removed.
        """
        now = time.time() if now is None else now
        with self._mutate_keys() as keys:
            before = len(keys)
            keys[:] = [
                k for k in keys
                if not (k.expires_at is not None and now >= k.expires_at)
            ]
            removed = before - len(keys)
            return removed

    def remove_key(self, key_id: str, *, preserve_admin: bool = False) -> bool:
        """Remove every key entry with *key_id*."""
        with self._mutate_keys() as keys:
            before = len(keys)
            remaining = [k for k in keys if k.key_id != key_id]
            now = time.time()
            if preserve_admin and any(
                k.key_id == key_id and k.role == "admin"
                and (k.expires_at is None or k.expires_at > now) for k in keys
            ) and not any(
                k.role == "admin" and (k.expires_at is None or k.expires_at > now)
                for k in remaining
            ):
                raise ValueError("Cannot revoke the last active admin API key")
            keys[:] = remaining
            changed = len(keys) < before
            return changed

    def get_key_count(self) -> int:
        return len(self._snapshot_keys())

    def list_keys(self) -> list[dict[str, Any]]:
        """Return metadata for all stored keys (excluding the key value itself)."""
        return [
            {
                "key_id": k.key_id,
                "role": k.role,
                "label": k.label,
                # Real creation timestamp — must be exposed so the /v1/api-keys
                # list route can show genuine created_at values instead of a
                # fabricated epoch-0 fallback. Metadata only: never key material.
                "created_at": k.created_at,
                "expires_at": k.expires_at,
            }
            for k in self._snapshot_keys()
        ]

    def has_role(self, role: str) -> bool:
        """Return True if at least one key has the given role."""
        return any(k.role == role for k in self._snapshot_keys())

    # ── Loading ─────────────────────────────────────────────────────────────

    def _load(self) -> None:
        """Load keys from environment or file."""
        # 1. Try API_KEYS env var (inline JSON)
        raw = os.environ.get("API_KEYS")
        if raw:
            # MD-09: Enforce size limit to prevent memory exhaustion on startup
            if len(raw) > 100_000:
                logger.error(
                    f"API_KEYS env var is {len(raw)} bytes, "
                    f"exceeds 100 KB limit — refusing to parse"
                )
                raise ValueError(
                    "API_KEYS env var exceeds 100 KB size limit"
                )
            try:
                parsed = json.loads(raw)
                self._load_from_dict(parsed)
                if self._keys:
                    logger.info(
                        f"Loaded {len(self._keys)} API key(s) from API_KEYS env var "
                        f"(roles: {sorted(set(k.role for k in self._keys))})"
                    )
                    return
            except (json.JSONDecodeError, TypeError) as e:
                logger.warning(f"Failed to parse API_KEYS env var: {e}")

        # 2. Try API_KEYS_FILE env var
        path = os.environ.get("API_KEYS_FILE")
        if path:
            try:
                with open(path) as f:
                    if path.endswith((".yaml", ".yml")):
                        try:
                            import yaml
                            parsed = yaml.safe_load(f)
                        except ImportError:
                            logger.warning("PyYAML not installed, falling back to JSON parsing")
                            parsed = json.load(f)
                    else:
                        parsed = json.load(f)
                self._load_from_dict(parsed)
                if self._keys:
                    logger.info(
                        f"Loaded {len(self._keys)} API key(s) from {path} "
                        f"(roles: {sorted(set(k.role for k in self._keys))})"
                    )
                    return
            except (FileNotFoundError, json.JSONDecodeError, Exception) as e:
                logger.warning(f"Failed to load API_KEYS_FILE {path}: {e}")

        # 3. Fall back to single-key env vars (backward compatible).
        #
        #    Two names configure an admin key: ``API_KEY`` (the historical
        #    name the server has always read) and ``DISTLLM_API_KEY`` (the
        #    documented v0.4 name every CLI/SDK client prefers).  Only
        #    ``API_KEY`` used to be read, so an operator who followed the
        #    docs — ``export DISTLLM_API_KEY=sk-...`` — got a silently
        #    auto-generated file key instead, and every client sending the
        #    documented value 401'd.  When both names are set to different
        #    values, BOTH authenticate (a half-migrated deployment must not
        #    lock out either generation of clients).
        single_env: list[tuple[str, str, str, str]] = []
        seen_values: set[str] = set()
        for env_name, label, key_id in (
            ("API_KEY", "legacy-api-key", "legacy"),
            ("DISTLLM_API_KEY", "distllm-api-key", "distllm-api-key"),
        ):
            value = os.environ.get(env_name)
            if value and value.strip() and value.strip() not in seen_values:
                seen_values.add(value.strip())
                single_env.append((env_name, value.strip(), label, key_id))
        if single_env:
            for env_name, value, label, key_id in single_env:
                salt = self._generate_salt()
                self._keys.append(StoredKey(
                    key=self._hash_key(value, salt),
                    role="admin",
                    label=label,
                    key_id=key_id,
                    salt=salt,
                    created_at=time.time(),
                ))
            names = ", ".join(entry[0] for entry in single_env)
            logger.info(
                f"Loaded single-key admin credential from {names} "
                f"(backward compatible)"
            )
            return

        # 4. Auto-generated key (legacy behavior) — adopt, never overwrite.
        #
        # The key file is the shared contract between a running server and
        # its clients (the CLI reads it to authenticate).  A second process
        # (e.g. another ``distllm cluster start``) used to generate a fresh
        # key and rewrite the file unconditionally (O_TRUNC), invalidating the
        # already-running server's in-memory key: the file no longer matched
        # any running server's key table, so every client 401'd until restart.
        # Now an existing non-empty file is ADOPTED as-is; only an
        # absent/empty file is (atomically, exclusively) created.
        key_path = _api_key_path()
        existing = self._read_existing_key(key_path)
        if existing:
            self._adopt_auto_key(existing)
            logger.info(
                f"No API keys configured; reusing the existing auto-generated "
                f"API key found in {key_path}. Delete that file or set API_KEY "
                f"(or DISTLLM_API_KEY) in the environment to rotate keys."
            )
            return

        generated = secrets.token_urlsafe(48)
        winner, written_path = self._persist_auto_key(generated)
        if winner:
            # Another process won the creation race — hash ITS key, not ours.
            self._adopt_auto_key(winner)
            logger.info(
                f"No API keys configured; another process created {key_path} "
                f"first — reusing that auto-generated API key. Delete that file "
                f"or set API_KEY (or DISTLLM_API_KEY) in the environment to "
                f"rotate keys."
            )
            return

        self._adopt_auto_key(generated)
        logger.warning(
            "No API keys configured. Generated an admin API key"
            + (f" and wrote it to {written_path}" if written_path else " (in-memory only)")
            + ". Set API_KEYS, API_KEYS_FILE, API_KEY, or DISTLLM_API_KEY in the "
            "environment to pin keys instead. Clients pick the key up from that "
            "file automatically."
        )

    @staticmethod
    def _read_existing_key(path: str) -> str | None:
        """Return the trimmed key stored at *path*, or None if absent/empty."""
        try:
            with open(path, encoding="utf-8") as fh:
                key = fh.read().strip()
        except OSError:
            return None
        return key or None

    @classmethod
    def _read_existing_key_settling(cls, path: str, attempts: int = 5) -> str | None:
        """Read *path*, tolerating a competing writer that created it but has
        not finished writing yet (O_EXCL makes the empty file visible first)."""
        for i in range(attempts):
            key = cls._read_existing_key(path)
            if key:
                return key
            if i + 1 < attempts:
                time.sleep(0.02)
        return None

    def _adopt_auto_key(self, key: str) -> None:
        """Hash *key* into the store as the auto-generated admin key.

        Used both for a freshly minted key and for adopting one already on
        disk, so a second process can never invalidate a running server's key.
        The raw key is kept in process memory so ``get_display_key`` works.
        """
        salt = self._generate_salt()
        self._keys.append(StoredKey(
            key=self._hash_key(key, salt),
            role="admin",
            label="auto-generated",
            key_id="auto",
            salt=salt,
            created_at=time.time(),
        ))
        # Store the raw key so it can be displayed to the user
        self._auto_generated_key = key

    def _persist_auto_key(self, key: str) -> tuple[str | None, str | None]:
        """Create the auto-key file exclusively; never truncate a real key file.

        Without persistence the key existed only in this process, so every
        ``distllm model …`` command returned 401 against a cluster the user had
        just started with ``distllm cluster start`` -- nothing could read the
        key the server had minted.  Owner-only permissions; a failure to write
        is logged (without the key) and ignored (the key stays valid for this
        process).

        Returns ``(race_winner_key, written_path)``:

        * ``(None, path)``  — our key was written; clients can read it.
        * ``(other, None)`` — another process created the file first; the
          caller must adopt ``other`` instead of the generated key.
        * ``(None, None)``  — write failed (logged); the generated key stays
          in memory only.
        """
        path = _api_key_path()
        try:
            directory = os.path.dirname(os.path.abspath(path))
            os.makedirs(directory, exist_ok=True)
            try:
                # Exclusive create: two processes can never both believe they
                # own the file, and an existing non-empty key file is never
                # truncated.
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                winner = self._read_existing_key_settling(path)
                if winner:
                    return winner, None
                # The file exists but is EMPTY — a crashed writer's leftover.
                # Replacing an empty file is safe; a non-empty key file is not.
                fd = self._open_existing_empty(path)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(key + "\n")
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass  # Windows: only toggles the read-only bit
            return None, path
        except FileExistsError:
            # A real key landed between our emptiness check and open — adopt it.
            return self._read_existing_key(path), None
        except OSError as exc:
            logger.error(f"Could not persist the generated API key to {path}: {exc}")
            return None, None

    @staticmethod
    def _open_existing_empty(path: str) -> int:
        """Open *path* for writing only if it contains no key.

        "No key" means zero bytes OR whitespace-only content: a key file that
        holds no key is a degenerate leftover (e.g. ``echo > .distllm/api_key``)
        and is safe to refill. Treating it as a real key would make every
        process mint an ephemeral key that never reaches disk — the same
        client-401 class this module's adoption logic exists to prevent.
        Raises ``FileExistsError`` when real content is present so the caller
        adopts that writer's key instead.
        """
        fd = os.open(path, os.O_RDWR)
        try:
            if os.fstat(fd).st_size != 0 and os.read(fd, 4096).strip():
                raise FileExistsError(path)
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
        except BaseException:
            os.close(fd)
            raise
        return fd

    def _load_from_dict(self, data: dict[str, Any]) -> None:
        """Parse a dict like ``{"keys": [{"key": "...", "role": "...", ...}]}``."""
        raw_keys = data.get("keys", data if isinstance(data, list) else [])
        if isinstance(raw_keys, dict):
            raw_keys = [raw_keys]
        for entry in raw_keys:
            key_str = entry.get("key", "")
            role = entry.get("role", "admin")
            label = entry.get("label", "")
            key_id = entry.get("key_id", entry.get("id", label or key_str[:8]))

            if not key_str:
                continue
            if role not in VALID_ROLES:
                logger.error(f"Invalid role '{role}' for key '{key_id}' — valid roles: {VALID_ROLES}")
                raise ValueError(f"Invalid API key role '{role}'. Must be one of {VALID_ROLES}")

            salt = self._generate_salt()
            self._keys.append(StoredKey(
                key=self._hash_key(key_str, salt),
                role=role,
                label=label or key_id,
                key_id=key_id,
                salt=salt,
                created_at=time.time(),
            ))


    def get_display_key(self) -> str | None:
        """Return the API key for display to the user.

        Returns the raw key if it was auto-generated, or the single-key
        env var value (``API_KEY`` or ``DISTLLM_API_KEY``) if set. Returns
        None if keys were loaded from a file or JSON config.

        .. warning::

            This method exposes the auto-generated admin key in plaintext.
            Callers must not log, persist, or transmit the returned value.
            The auto-generated key persists in process memory for the
            lifetime of the ApiKeyStore object.
        """
        # Auto-generated key — stored in plaintext in process memory.
        # For production, set API_KEY explicitly via env var or config file.
        if hasattr(self, '_auto_generated_key'):
            return self._auto_generated_key

        # Single-key env vars
        for name in ("API_KEY", "DISTLLM_API_KEY"):
            env_key = os.environ.get(name)
            if env_key:
                return env_key

        return None


# ── Module-level singleton ──────────────────────────────────────────────────

_store: ApiKeyStore | None = None
_store_lock = threading.Lock()


def get_api_key_store() -> ApiKeyStore:
    """Get or create the singleton API key store."""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                database = os.environ.get("DISTLLM_API_KEYS_DB") or str(
                    Path(os.environ.get("DISTLLM_DATA_DIR", ".distllm")) / "api-keys.sqlite3"
                )
                _store = ApiKeyStore(db_path=database)
    return _store


def reset_api_key_store() -> None:
    """Reset the singleton store (for testing)."""
    global _store
    _store = None
