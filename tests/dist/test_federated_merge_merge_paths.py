"""Merge-path error-path tests for :class:`FederatedMergeCoordinator`.

Covers what happens when ``merge_adapters`` runs against the files on disk
and a participant's adapter is missing — an error path untested elsewhere
(existing tests only cover the all-files-present and empty-adapter cases).

Findings (probed against current code):

* First adapter missing  -> ``torch.load`` raises -> clean failure: merge
  returns ``None``, round status ``failed``, both participants' reputation
  penalized. Pinned green below.
* Non-first adapter missing -> SILENT PARTIAL MERGE: ``_merge_adapter_paths``
  catches the load error, logs a warning, and completes the round with the
  remaining adapter(s) renormalised to sum to 1.0 (e.g. n1 weight 100 vs n2
  weight 300 -> merged tensor 0.25 instead of failing). Pinned with
  ``xfail(strict=True)`` so fixing the defect flips the marker deliberately.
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


def _coord() -> FederatedMergeCoordinator:
    coord = FederatedMergeCoordinator(min_nodes_per_round=2)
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

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "KNOWN DEFECT: a non-first participant whose adapter file is "
            "missing is silently dropped by _merge_adapter_paths (logs "
            "'Failed to load adapter ...' and continues). Round completes "
            "with the first adapter renormalised: weights n1=100/n2=300 "
            "produce w=0.25 (only n1's share) instead of a failure."
        ),
    )
    def test_missing_nonfirst_adapter_must_not_silently_partial_merge(self):
        a1 = _adapter_file({"w": torch.tensor([1.0])})
        try:
            coord = _coord()
            assert coord.submit_node_adapter(
                "n1", a1, 0.1, dataset_size=100) is True
            assert coord.submit_node_adapter(
                "n2", MISSING, 0.1, dataset_size=300) is True
            merged = coord.merge_adapters()
            if merged is not None:
                tensor = torch.load(merged, weights_only=True)["w"]
                os.unlink(merged)
                # A completed merge must reflect both participants; the
                # observed 0.25 is n1's weight share with n2 silently gone.
                assert torch.allclose(tensor, torch.tensor([1.0]))
        finally:
            if os.path.exists(a1):
                os.unlink(a1)
