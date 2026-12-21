"""Compatibility shim — canonical module: ``distllm.integrations.ci``.

This file used to be a standalone, stale copy of the GitLab CI and Jenkins
integration connectors.  It drifted from the live implementation (missing the
``__enter__`` / ``__exit__`` context-manager support; it also used ``%s``
loguru formatting, which loguru does not interpolate).  The canonical
implementation now lives in ``distllm.integrations.ci`` (``gitlab.py``,
``jenkins.py``, ``_common.py``); this module only re-exports it so legacy
``from integrations.gitlab_ci import ...`` imports keep working and get the
fixed code.
"""

from __future__ import annotations

from distllm.integrations.ci._common import (
    _BASE_DELAY,
    _DEFAULT_TIMEOUT,
    _MAX_RETRIES,
    BuildInfo,
    EvalResult,
    _retry,
)
from distllm.integrations.ci.gitlab import GitLabCIIntegration
from distllm.integrations.ci.jenkins import JenkinsIntegration

__all__ = [
    "BuildInfo",
    "EvalResult",
    "GitLabCIIntegration",
    "JenkinsIntegration",
]
