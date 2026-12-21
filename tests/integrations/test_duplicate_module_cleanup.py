"""Regression tests for the duplicate-module cleanup (drift classification).

Pins that the stale top-level ``integrations/`` monoliths are shims that
re-export the canonical ``distllm.*`` implementations (no stale code left to
drift), and that the shadowed ``src/distllm/core/dp_inference.py`` monolith
is gone (the ``dp_inference/`` package is the single live module).
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

_REPO = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def test_content_moderation_is_a_shim():
    import distllm.security.content_moderation as canonical
    import integrations.content_moderation as shim

    assert shim.ToxicityDetector is canonical.ToxicityDetector
    assert shim.PIIRedactor is canonical.PIIRedactor
    assert shim.JailbreakDetector is canonical.JailbreakDetector
    assert shim.TopicFilter is canonical.TopicFilter
    assert shim.ContentModerationPipeline is canonical.ContentModerationPipeline
    # The async variants only exist in the canonical package (the stale
    # monolith lacked them).
    assert hasattr(canonical.ContentModerationPipeline, "async_process")


def test_content_moderation_shim_reports_fixed_pii_offsets():
    """The stale monolith reported offsets relative to the already-redacted
    string (phone off by the length delta); the shim must carry the fix."""
    import integrations.content_moderation as shim

    text = "Contact user@example.com or call 555-123-4567 now"
    result = shim.PIIRedactor().redact(text)
    by_type = {e.type: e for e in result.entities_found}
    assert text[by_type["email"].start : by_type["email"].end] == "user@example.com"
    assert text[by_type["phone"].start : by_type["phone"].end] == "555-123-4567"


def test_datadog_monitoring_is_a_shim():
    import distllm.observability.exporter_datadog as canonical
    import integrations.datadog_monitoring as shim

    assert shim.DatadogMetricsExporter is canonical.DatadogMetricsExporter
    # Retry helper exists only on the canonical (drift fix).
    assert hasattr(canonical.DatadogMetricsExporter, "_post_with_retry")


def test_gitlab_ci_is_a_shim():
    import distllm.integrations.ci.gitlab as canonical_gitlab
    import distllm.integrations.ci.jenkins as canonical_jenkins
    import integrations.gitlab_ci as shim

    assert shim.GitLabCIIntegration is canonical_gitlab.GitLabCIIntegration
    assert shim.JenkinsIntegration is canonical_jenkins.JenkinsIntegration
    # Context-manager methods exist only on the canonical classes (drift fix).
    assert hasattr(canonical_gitlab.GitLabCIIntegration, "__enter__")
    assert hasattr(canonical_jenkins.JenkinsIntegration, "__exit__")


def test_dp_inference_has_no_shadowing_monolith():
    """Only the package distllm/core/dp_inference/ may exist.

    Python always resolved the package over the same-named .py file, so the
    old dp_inference.py was dead shadowed code that had drifted from the live
    package.
    """
    core = _REPO / "src" / "distllm" / "core"
    assert (core / "dp_inference").is_dir()
    assert not (core / "dp_inference.py").exists()


def test_dp_inference_live_package_resolves_and_dp_sample_is_1d():
    # Load the package's __init__.py from THIS checkout's tree directly by
    # path: an ambient editable install of distllm from another checkout can
    # already be in sys.modules before this test runs (tests/conftest.py
    # imports distllm.api), so a plain ``import`` may hit a different tree.
    from tests._import_helper import load_module

    _dpi = load_module("distllm/core/dp_inference/__init__.py")
    origin = (getattr(_dpi, "__file__", "") or "").replace("\\", "/")
    assert origin.endswith("dp_inference/__init__.py")

    torch = pytest.importorskip("torch")
    eng = _dpi.DifferentialPrivacyInference(engine=object(), epsilon=4.0)
    logits = torch.randn(1, 50)
    tok = eng._dp_sample(logits, sigma=1.0, temperature=0.7)
    assert tok.dim() == 1 and tok.numel() == 1
    tok0 = eng._dp_sample(logits, sigma=0.0, temperature=0.0)
    assert tok0.numel() == 1


def test_gpu_spot_orchestrator_has_src_drift_fixes():
    """The integrations copy is synced from src: normalize_gpu_name + retry."""
    import integrations.gpu_spot_orchestrator as orch

    assert hasattr(orch, "normalize_gpu_name")
    assert orch.normalize_gpu_name("NVIDIA GeForce RTX 4090") == "NVIDIA RTX 4090"
    assert hasattr(orch, "ProviderProtocol")


def test_gpu_spot_single_price_p75_does_not_crash():
    """The src copy fixed p75() raising StatisticsError with one observation."""
    import integrations.gpu_spot_orchestrator as orch

    tracker = orch._PriceTracker()
    tracker.record_price("NVIDIA RTX 4090", 0.50)
    assert tracker.p75("NVIDIA RTX 4090") == 0.50


def test_vector_db_pack_is_a_shim():
    import distllm.core.vectorstore as canonical
    import integrations.vector_db_pack as shim

    assert shim.VectorDBFactory is canonical.VectorDBFactory
    assert shim.RAGPipeline is canonical.RAGPipeline
    assert shim.VectorDBInterface is canonical.VectorDBInterface
    # The src RAGPipeline exposes `retrieve(metadata_filter=...)` and
    # `store(batch_size=...)`; the stale copy used `filter=` and no
    # batch_size (drift fix).
    import inspect

    sig = inspect.signature(canonical.RAGPipeline.retrieve)
    assert "metadata_filter" in sig.parameters
