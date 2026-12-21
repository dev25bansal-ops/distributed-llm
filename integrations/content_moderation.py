"""Compatibility shim — canonical module: ``distllm.security.content_moderation``.

This file used to be a standalone, stale copy of the content-moderation
pipeline.  It drifted from the live implementation (missing the async
detector variants and, critically, the PII-offset fix that reports entity
offsets against the original text).  The canonical implementation now lives
in the package ``distllm.security.content_moderation``; this module only
re-exports it so legacy ``from integrations.content_moderation import ...``
imports keep working and get the fixed code.
"""

from __future__ import annotations

from distllm.security.content_moderation import (
    ContentModerationPipeline,
    JailbreakDetector,
    JailbreakResult,
    ModerationResult,
    PIEEntity,
    PIIRedactor,
    PIIResult,
    TopicFilter,
    TopicFilterResult,
    ToxicityDetector,
    ToxicResult,
)
from distllm.security.content_moderation.base import (
    _MISSING,
    _lazy_import,
    _Missing,
)

__all__ = [
    "ToxicityDetector",
    "PIIRedactor",
    "JailbreakDetector",
    "TopicFilter",
    "ContentModerationPipeline",
    "ToxicResult",
    "PIEEntity",
    "PIIResult",
    "JailbreakResult",
    "TopicFilterResult",
    "ModerationResult",
]
