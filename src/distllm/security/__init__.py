"""Security utilities and E2E encryption for tensor transport.

Provides:
  - ``safe_urlopen``, ``validate_http_url``, ``hf_revision`` — SSRF/DNS
    rebinding protection and model revision pinning
  - ``E2EEncryption`` — NaCl/libsodium-based end-to-end encryption for
    tensor bytes with per-session X25519 key exchange
  - ``SessionManager`` — manages per-node-pair encryption sessions
  - Content moderation — ``ToxicityDetector``, ``PIIRedactor``,
    ``JailbreakDetector``, ``TopicFilter``, ``ContentModerationPipeline``

Public names are resolved on first attribute access via PEP 562
``__getattr__`` (the same pattern as :mod:`distllm.core`).  Eagerly
re-exporting the submodules here meant that importing *any* submodule
(``import distllm.security.tee``) executed this package ``__init__`` and
therefore loaded every sibling — including the watermark module and its
torch dependency — even when the caller needed none of them.
"""

from __future__ import annotations

import importlib

# Public name -> (module path, attribute name).
_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    # utils
    "hf_revision": ("distllm.security.utils", "hf_revision"),
    "safe_urlopen": ("distllm.security.utils", "safe_urlopen"),
    "validate_http_url": ("distllm.security.utils", "validate_http_url"),
    # e2e
    "E2EEncryption": ("distllm.security.e2e", "E2EEncryption"),
    "SessionKeys": ("distllm.security.e2e", "SessionKeys"),
    "encrypt_tensor_payload": ("distllm.security.e2e", "encrypt_tensor_payload"),
    "decrypt_tensor_payload": ("distllm.security.e2e", "decrypt_tensor_payload"),
    "HAS_NACL": ("distllm.security.e2e", "HAS_NACL"),
    # watermark
    "ModelWatermark": ("distllm.security.watermark", "ModelWatermark"),
    "WatermarkConfig": ("distllm.security.watermark", "WatermarkConfig"),
    "run_cli": ("distllm.security.watermark", "run_cli"),
    # content moderation
    "ToxicityDetector": ("distllm.security.content_moderation", "ToxicityDetector"),
    "PIIRedactor": ("distllm.security.content_moderation", "PIIRedactor"),
    "JailbreakDetector": ("distllm.security.content_moderation", "JailbreakDetector"),
    "TopicFilter": ("distllm.security.content_moderation", "TopicFilter"),
    "ContentModerationPipeline": ("distllm.security.content_moderation", "ContentModerationPipeline"),
    "ToxicResult": ("distllm.security.content_moderation", "ToxicResult"),
    "PIEEntity": ("distllm.security.content_moderation", "PIEEntity"),
    "PIIResult": ("distllm.security.content_moderation", "PIIResult"),
    "JailbreakResult": ("distllm.security.content_moderation", "JailbreakResult"),
    "TopicFilterResult": ("distllm.security.content_moderation", "TopicFilterResult"),
    "ModerationResult": ("distllm.security.content_moderation", "ModerationResult"),
}

__all__ = list(_LAZY_IMPORTS.keys())


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        module_path, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_path)
        attr = getattr(module, attr_name)
        # Cache on the module so subsequent access is fast.
        globals()[name] = attr
        return attr
    raise AttributeError(f"module 'distllm.security' has no attribute {name!r}")


def __dir__():
    return list(__all__)
