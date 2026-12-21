"""Merge-path error-path tests for :class:`FederatedMergeCoordinator`.

Covers what happens when ``merge_adapters`` runs against the files on disk
and a participant's adapter is missing, malformed, or missing from the
submission — plus the inverse-loss weighting guard and the happy path.

Bug history (FIXED in src/distllm/dist/federated_merge.py):

* First adapter missing  -> already failed cleanly.
* Non-first adapter missing -> previously a SILENT PARTIAL MERGE:
  ``_merge_adapter_paths`` logged a warning and completed the round with
  the remaining adapter(s) renormalised to sum to 1.0. Now any participant
  load failure returns ``None`` -> round status ``failed``, reputation
  penalized, nothing recorded.
"""

from __future__ import annotations

import os
import tempfile

import pytest
import torch

from distllm.dist.federated_merge import FederatedMergeCoordinator

MISSING = "/nonexistent/definitely-missing-adapter.pt"


def _adapter_file(tensors: dict[str, torch.Tensor]) -> str:
    f = tempfile.NamedTemporaryFile(suffix=".pt", delete=False)
    torch.save(tensors, f.name)
    f.close()
    return f.name


def _coord(min_nodes: int = 2, **kwargs) -> FederatedMergeCoordinator:
    coord = FederatedMergeCoordinator(min_nodes_per_round=min_nodes, **kwargs)
    coord.register_node("n1", dataset_size=100)
    coord.register_node("n2", dataset_size=300)
    assert coord.start_round() is not None
    return coord


class TestMissingAdapterAtMergeTime:
    """Participants whose adapter file is gone when merge runs."""

    def test_missing_first_adapter_fails_round_and_penalizes_reputation(self):
        """First adapter missing -> merge returns None, round failed, rep down."""
        a2 = _adapter_file({"w": torch.tensor([2.0])})
        try:
            coord = _coord()
            assert coord.submit_node_adapter(
                "n1", MISSING, 0.1, dataset_size=100) is True
            assert coord.submit_node_adapter(
                "n2", a2, 0.1, dataset_size=300) is True
            assert coord.merge_adapters() is None
            round_ = coord.get_current_round()
            assert round_ is not None and round_.status == "failed"
            ledger = coord.get_ledger_balances()
            # Both participants penalized on the failure branch (1.1 -> 1.0).
            assert ledger["n1"]["reputation"] < 1.1
            assert ledger["n2"]["reputation"] < 1.1
            assert coord.get_rounds() == []
            assert coord.get_versions() == []
        finally:
            if os.path.exists(a2):
                os.unlink(a2)

    def test_missing_nonfirst_adapter_fails_round_cleanly(self):
        """Non-first adapter missing -> None, status failed, nothing recorded.

        Previously this was a silent partial merge (renormalised to 0.25).
        """
        a1 = _adapter_file({"w": torch.tensor([1.0])})
        try:
            coord = _coord()
            assert coord.submit_node_adapter(
                "n1", a1, 0.1, dataset_size=100) is True
            assert coord.submit_node_adapter(
                "n2", MISSING, 0.1, dataset_size=300) is True
            assert coord.merge_adapters() is None
            round_ = coord.get_current_round()
            assert round_ is not None and round_.status == "failed"
            assert coord.get_rounds() == []
            assert coord.get_versions() == []
            ledger = coord.get_ledger_balances()
            assert ledger["n1"]["reputation"] < 1.1
            assert ledger["n2"]["reputation"] < 1.1
        finally:
            if os.path.exists(a1):
                os.unlink(a1)

    def test_non_dict_later_adapter_fails_round(self):
        """A malformed (non-dict) participant payload fails the whole merge."""
        a1 = _adapter_file({"w": torch.tensor([2.0])})
        bad = _adapter_file(torch.tensor([9.0]))
        try:
            coord = _coord()
            coord.submit_node_adapter("n1", a1, 0.1, dataset_size=200)
            coord.submit_node_adapter("n2", bad, 0.1, dataset_size=200)
            assert coord.merge_adapters() is None
            round_ = coord.get_current_round()
            assert round_ is not None and round_.status == "failed"
            assert coord.get_versions() == []
        finally:
            for p in (a1, bad):
                if os.path.exists(p):
                    os.unlink(p)

    def test_empty_adapter_path_rejected_at_submit(self):
        """adapter_path='' is rejected at submission time (match convention)."""
        a1 = _adapter_file({"w": torch.tensor([2.0])})
        try:
            coord = _coord()
            assert coord.submit_node_adapter(
                "n1", a1, 0.1, dataset_size=200) is True
            assert coord.submit_node_adapter(
                "n2", "", 0.1, dataset_size=200) is False
            round_ = coord.get_current_round()
            assert round_ is not None
            assert "n2" not in round_.node_weights
            assert round_.status == "collecting"
        finally:
            if os.path.exists(a1):
                os.unlink(a1)


class TestLossValidationAndWeightedGaming:
    """Self-reported loss: rejected when invalid, bounded when gamed."""

    def test_nonpositive_loss_rejected_at_submit(self):
        coord = _coord()
        for bad_loss in (0, 0.0, -1.0, float("nan"), float("inf")):
            assert coord.submit_node_adapter(
                "n1", "/tmp/n1.pt", bad_loss, dataset_size=100) is False
        round_ = coord.get_current_round()
        assert round_ is not None and "n1" not in round_.node_weights

    def test_tiny_loss_cannot_dominate_weighted_merge(self):
        """Claims of loss=0.0001 get clamped to 2x the honest weight."""
        a1 = _adapter_file({"w": torch.tensor([1.0])})
        a2 = _adapter_file({"w": torch.tensor([3.0])})
        try:
            coord = FederatedMergeCoordinator(
                min_nodes_per_round=2, merge_strategy="weighted")
            coord.register_node("n1", dataset_size=100)
            coord.register_node("n2", dataset_size=100)
            assert coord.start_round() is not None
            assert coord.submit_node_adapter("n1", a1, 1.0, dataset_size=100)
            assert coord.submit_node_adapter("n2", a2, 0.0001, dataset_size=100)
            merged = coord.merge_adapters()
            assert merged is not None
            value = torch.load(merged, weights_only=True)["w"]
            os.unlink(merged)
            # Honest n1 weight=1.0; n2's raw weight would be 1000x. With the
            # cap, n2 gets at most 2x n1: expected (1*1 + 3*2)/3 = 2.333..
            expected = (1.0 * 1.0 + 3.0 * 2.0) / 3.0
            assert torch.allclose(value, torch.tensor([expected]), atol=1e-4)
            # And it certainly must not be ~2.998 (raw gaming result).
            assert float(value) < 2.5
        finally:
            for p in (a1, a2):
                if os.path.exists(p):
                    os.unlink(p)


class TestValidRoundStillMerges:
    """Regression: all-valid participants merge exactly as before."""

    def test_all_valid_adapters_merge_with_unchanged_math(self):
        a1 = _adapter_file({"w": torch.tensor([1.0, 2.0, 3.0])})
        a2 = _adapter_file({"w": torch.tensor([4.0, 5.0, 6.0])})
        try:
            coord = FederatedMergeCoordinator(min_nodes_per_round=2)
            coord.register_node("n1", dataset_size=100)
            coord.register_node("n2", dataset_size=300)
            assert coord.start_round() is not None
            assert coord.submit_node_adapter("n1", a1, 0.2, dataset_size=100)
            assert coord.submit_node_adapter("n2", a2, 0.1, dataset_size=300)
            merged = coord.merge_adapters()
            assert merged is not None
            out = torch.load(merged, weights_only=True)["w"]
            os.unlink(merged)
            # Same expectation as the pre-existing fedavg test: weights 100/300.
            assert torch.allclose(
                out, torch.tensor([3.25, 4.25, 5.25]), atol=1e-5)
            assert coord.get_rounds()[-1].status == "completed"
        finally:
            for p in (a1, a2):
                if os.path.exists(p):
                    os.unlink(p)
