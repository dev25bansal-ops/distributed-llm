"""Ed25519 signing helpers for federated adapter submissions.

Pure functions (no server, no CLI framework) so they can be unit-tested
directly and reused by ``model federate train`` and the ``register-key``
command.

The coordinator verifies signatures over the canonical payload

    ``node_id|round_id|adapter_path|loss|dataset_size``

using base64 Ed25519 signatures (``distllm.dist.byzantine._verify_bytes``).
Keys are 32-byte Ed25519 seeds; the env vars / flags carry base64:

* ``DISTLLM_FEDERATED_SIGNING_KEY`` — base64 of the 32-byte private key
  seed (``private_key.private_bytes(Raw, Raw, NoEncryption())``).
* the matching public key is derived from the seed and base64-encoded for
  ``POST /v1/federated/nodes/{node_id}/public-key``.
"""

from __future__ import annotations

import base64

from distllm.dist.byzantine import (
    _encode_public_key,
    _require_cryptography,
    _sign_bytes,
)

ENV_SIGNING_KEY = "DISTLLM_FEDERATED_SIGNING_KEY"


def _load_private_key(signing_key_b64: str):
    """Decode a base64 32-byte Ed25519 seed (or 64-byte expanded key)."""
    _require_cryptography()
    from cryptography.hazmat.primitives.asymmetric import ed25519

    raw = base64.b64decode(signing_key_b64)
    if len(raw) == 32:
        return ed25519.Ed25519PrivateKey.from_private_bytes(raw)
    if len(raw) == 64:
        # PKCS8'd or raw expanded; try raw expanded seed first.
        return ed25519.Ed25519PrivateKey.from_private_bytes(raw[:32])
    raise ValueError(
        f"signing key must be a base64 32-byte Ed25519 seed, got {len(raw)} bytes"
    )


def derive_public_key_b64(signing_key_b64: str) -> str:
    """Return the base64 Ed25519 public key matching the signing key."""
    return _encode_public_key(_load_private_key(signing_key_b64).public_key())


def canonical_payload(
    node_id: str,
    round_id: str,
    adapter_path: str,
    loss: float,
    dataset_size: int,
) -> str:
    """Canonical signed payload shared with the coordinator."""
    return f"{node_id}|{round_id}|{adapter_path}|{loss}|{dataset_size}"


def sign_adapter_submission(
    signing_key_b64: str,
    node_id: str,
    round_id: str,
    adapter_path: str,
    loss: float,
    dataset_size: int,
) -> str:
    """Sign an adapter submission; returns base64 signature text."""
    priv = _load_private_key(signing_key_b64)
    return _sign_bytes(
        priv,
        canonical_payload(node_id, round_id, adapter_path, loss, dataset_size),
    )
