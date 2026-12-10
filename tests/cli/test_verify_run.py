"""Regression tests: `distllm benchmark verify run` wiring.

Covers three verified defects:
  * ``_load_distributed`` read ``ref_partitioner.total_layers`` -- an
    attribute ``ModelPartitioner`` never assigns -- so verify crashed with
    AttributeError right after loading the reference model.
  * ``verify()`` built ``per_prompt`` entries without ``"comparison"``,
    which made ``report.summary()`` die with KeyError('comparison') after
    a successful verification.
  * ``verify run`` rejected ``--verbose`` even though the global error
    handler tells users to rerun with it.
"""

from unittest.mock import patch

import torch
from typer.testing import CliRunner


class _FakeConfig:
    num_hidden_layers = 12


class _FakePartitioner:
    """Duck-typed stand-in for ModelPartitioner (no model download)."""

    instances: list["_FakePartitioner"] = []

    def __init__(self, model_name, device="auto", dtype="float16",
                 trust_remote_code=None, **kwargs):
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.config = _FakeConfig()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(1, 1) for _ in range(4)])
        self.assigned_layers = list(range(4))
        self.rotary_emb = None
        self.loaded = None
        self.full_model = torch.nn.Linear(1, 1)
        _FakePartitioner.instances.append(self)

    def load_layer_subset(self, start, end, total, device=None):
        self.loaded = (start, end, total, device)

    def load_full_model(self):
        pass


class TestReferenceTotalLayers:
    def _verifier(self):
        from distllm.verification.runner import AccuracyVerifier

        v = AccuracyVerifier.__new__(AccuracyVerifier)
        v.model_name = "m"
        v.trust_remote_code = None
        return v

    def test_uses_assigned_layers_when_present(self):
        fake = _FakePartitioner("m")
        assert self._verifier()._reference_total_layers(fake) == 4

    def test_falls_back_to_config(self):
        fake = _FakePartitioner("m")
        fake.assigned_layers = []
        fake.layers = torch.nn.ModuleList()
        assert self._verifier()._reference_total_layers(fake) == 12

    def test_raises_honest_error_when_unknown(self):
        fake = _FakePartitioner("m")
        fake.assigned_layers = []
        fake.layers = torch.nn.ModuleList()
        fake.config = None
        with patch(
            "distllm.verification.runner.get_model_info",
            return_value={"num_layers": 0},
        ):
            try:
                self._verifier()._reference_total_layers(fake)
            except RuntimeError as exc:
                assert "layer count" in str(exc)
            else:
                raise AssertionError("expected RuntimeError")


class TestLoadDistributed:
    def test_no_attribute_error_and_splits_layers(self):
        """Old code: AttributeError 'total_layers'. New: real split."""
        from distllm.verification.runner import AccuracyVerifier

        ref = _FakePartitioner("m")
        ref.assigned_layers = list(range(12))
        ref.layers = torch.nn.ModuleList(
            [torch.nn.Linear(1, 1) for _ in range(12)]
        )

        verifier = AccuracyVerifier.__new__(AccuracyVerifier)
        verifier.model_name = "m"
        verifier.dtype = "float16"
        verifier.trust_remote_code = None
        verifier.num_nodes = 2
        verifier.device = "cpu"

        _FakePartitioner.instances.clear()
        with patch("distllm.verification.runner.ModelPartitioner", _FakePartitioner):
            parts = verifier._load_distributed(ref)

        assert len(parts) == 2
        first, second = _FakePartitioner.instances
        # End layers are inclusive: 0-5 and 6-11.
        assert first.loaded[:3] == (0, 5, 12)
        assert second.loaded[:3] == (6, 11, 12)
        # The "auto" placeholder must not reach torch.device() downstream.
        assert first.device not in ("", "auto")


class TestVerifyReportContract:
    def test_verify_report_entries_carry_comparison(self):
        """report.summary() indexes p['comparison']; verify() must supply it."""
        from distllm.verification.comparator import (
            DEFAULT_THRESHOLDS,
            OutputComparison,
        )
        from distllm.verification.hash_registry import GenerationOutput
        from distllm.verification.runner import AccuracyVerifier

        comparison = OutputComparison(
            token_exact_match=1.0,
            token_edit_distance=0.0,
            logit_cosine_sim=1.0,
            logit_kl_div=0.0,
            logit_max_abs_diff=0.0,
            hidden_cosine_sim=1.0,
            hidden_max_abs_diff=0.0,
            hidden_relative_error=0.0,
            pass_threshold=True,
            thresholds=DEFAULT_THRESHOLDS,
        )
        output = GenerationOutput(token_ids=[1], text="x")

        verifier = AccuracyVerifier.__new__(AccuracyVerifier)
        verifier.model_name = "m"
        verifier.dtype = "float16"
        verifier.trust_remote_code = None
        verifier.num_nodes = 2
        verifier.device = "cpu"
        verifier.temperature = 0.0
        verifier.max_new_tokens = 1
        verifier.skip_text_comparison = False
        verifier.grpc_mode = False
        from distllm.verification.hash_registry import OutputHashRegistry

        verifier._hash_registry = OutputHashRegistry()

        fake_ref = _FakePartitioner("m")

        with (
            patch(
                "distllm.verification.runner.ModelPartitioner",
                _FakePartitioner,
            ),
            patch.object(
                AccuracyVerifier, "_load_distributed", return_value=[fake_ref]
            ),
            patch.object(
                AccuracyVerifier,
                "_verify_single",
                return_value={
                    "prompt": "Hello",
                    "comparison": comparison,
                    "reference": output,
                    "candidate": output,
                },
            ),
        ):
            report = AccuracyVerifier.verify(verifier, prompts=["Hello"])

        summary = report.summary()  # used to raise KeyError('comparison')
        assert summary["total"] == 1
        assert summary["passed"] == 1


class TestVerifyRunVerboseFlag:
    def test_verbose_is_accepted(self):
        from distllm.cli.verify import verify_app

        runner = CliRunner()
        with patch("distllm.verification.runner.AccuracyVerifier") as mock_verifier_cls:
            mock_report = type(
                "R", (), {"summary": lambda self: {"total": 1, "passed": 1, "failed": 0}}
            )()
            mock_verifier_cls.return_value.verify.return_value = mock_report
            result = runner.invoke(
                verify_app,
                ["run", "--model", "m", "--prompt", "x", "--verbose"],
                catch_exceptions=False,
            )
        assert result.exit_code == 0, result.output
