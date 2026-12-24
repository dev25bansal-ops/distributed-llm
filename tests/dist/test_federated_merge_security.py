"""Security test net for :class:`FederatedMergeCoordinator` submissions.

Pins the guarantees the coordinator actually provides today (SEC-3):

1. A node with a registered Ed25519 public key MUST sign its submission
   (``node_id|round_id|adapter_path|loss|dataset_size``, base64) — missing
   or invalid signatures are rejected fail-closed.
2. ``dataset_size`` above ``max_dataset_size`` is clamped in node state,
   round weights, AND credit-ledger weighting.
3. A node WITHOUT a registered key can still submit unsigned — known
   SEC-3 remainder, pinned as current behaviour (see
   :class:`TestUnkeyedNodeCurrentBehaviour`).
4. One credit/reputation award per node per round: re-submitting within a
   round must not mint additional credit (regression net for the
   duplicate-submit farming gap found while writing this file).

The signature helpers mirror ``distllm.dist.byzantine``: public keys are
registered in base64 form (``_encode_public_key``) and signatures are
produced with ``_sign_bytes``.
"""

from __future__ import annotations

import pytest
from cryptography.hazmat.primitives.asymmetric import ed25519

from distllm.dist.byzantine import _encode_public_key, _sign_bytes
from distllm.dist.federated_merge import FederatedMergeCoordinator

ADAPTER = "/tmp/security-adapter.pt"
LOSS = 0.1


def _signed(priv: ed25519.Ed25519PrivateKey, node_id: str, round_id: str,
            adapter_path: str, loss: float, dataset_size: int) -> str:
    """Canonical signed payload, exactly as submit_node_adapter verifies."""
    return _sign_bytes(
        priv, f"{node_id}|{round_id}|{adapter_path}|{loss}|{dataset_size}"
    )


@pytest.fixture()
def keyed_coordinator():
    """Coordinator with a keyed ``n1`` and an unkeyed ``n2`` in a live round."""
    coord = FederatedMergeCoordinator(min_nodes_per_round=2,
                                      max_dataset_size=1_000)
    priv = ed25519.Ed25519PrivateKey.generate()
    coord.register_node("n1", dataset_size=10)
    coord.register_node("n2", dataset_size=10)
    coord.register_node_public_key("n1", _encode_public_key(priv.public_key()))
    round_ = coord.start_round()
    assert round_ is not None
    return coord, priv, round_.round_id


class TestKeyedSubmissions:
    """Fail-closed signature enforcement for keyed nodes."""

    def test_missing_signature_rejected(self, keyed_coordinator):
        coord, _priv, _rid = keyed_coordinator
        assert coord.submit_node_adapter(
            "n1", ADAPTER, LOSS, dataset_size=100) is False
        # Rejection must be side-effect free: no weight, no credit.
        round_ = coord.get_current_round()
        assert round_ is not None and "n1" not in round_.node_weights
        assert coord.get_ledger_balances().get("n1", {}).get("balance", 0.0) == 0.0
        assert coord.get_node_states()["n1"].adapter_path == ""

    def test_invalid_signature_rejected(self, keyed_coordinator):
        coord, _priv, rid = keyed_coordinator
        impostor = ed25519.Ed25519PrivateKey.generate()
        sig = _signed(impostor, "n1", rid, ADAPTER, LOSS, 100)
        assert coord.submit_node_adapter(
            "n1", ADAPTER, LOSS, dataset_size=100, signature=sig) is False
        round_ = coord.get_current_round()
        assert round_ is not None and "n1" not in round_.node_weights
        assert coord.get_ledger_balances().get("n1", {}).get("balance", 0.0) == 0.0

    def test_signature_for_other_round_rejected(self, keyed_coordinator):
        coord, priv, _rid = keyed_coordinator
        sig = _signed(priv, "n1", "federated-round-00000000", ADAPTER, LOSS, 100)
        assert coord.submit_node_adapter(
            "n1", ADAPTER, LOSS, dataset_size=100, signature=sig) is False

    def test_valid_signature_accepted(self, keyed_coordinator):
        coord, priv, rid = keyed_coordinator
        sig = _signed(priv, "n1", rid, ADAPTER, LOSS, 100)
        assert coord.submit_node_adapter(
            "n1", ADAPTER, LOSS, dataset_size=100, signature=sig) is True
        state = coord.get_node_states()["n1"]
        assert state.adapter_path == ADAPTER
        assert state.dataset_size == 100
        round_ = coord.get_current_round()
        assert round_ is not None
        assert round_.node_weights["n1"] == 100
        # Credit weight equals the (capped) dataset size, per _DEFAULT_CREDIT_PER_UNIT=1.0.
        assert coord.get_ledger_balances()["n1"]["balance"] == 100.0


class TestDatasetSizeCap:
    """Self-reported dataset_size is clamped before it becomes weight/credit."""

    @pytest.fixture()
    def coord(self):
        c = FederatedMergeCoordinator(min_nodes_per_round=2,
                                      max_dataset_size=1_000)
        c.register_node("n1", dataset_size=10)
        c.register_node("n2", dataset_size=10)
        assert c.start_round() is not None
        return c

    def test_submitted_size_clamped_in_state_weights_and_credit(self, coord):
        assert coord.submit_node_adapter(
            "n1", ADAPTER, LOSS, dataset_size=10**15) is True
        assert coord.get_node_states()["n1"].dataset_size == 1_000
        round_ = coord.get_current_round()
        assert round_ is not None
        assert round_.node_weights["n1"] == 1_000
        # Credit-ledger weighting uses the capped size, not the claim.
        assert coord.get_ledger_balances()["n1"]["balance"] == 1_000.0

    def test_registration_size_cannot_bypass_cap_via_zero_submit(self, coord):
        # GAP FOUND (pre-fix): register_node stored the raw size and a
        # dataset_size=0 submit skipped the clamp, flowing 10**15 into
        # weights + credit. Fixed in federated_merge.py; pinned here.
        coord2 = FederatedMergeCoordinator(min_nodes_per_round=2,
                                           max_dataset_size=1_000)
        coord2.register_node("whale", dataset_size=10**15)
        coord2.register_node("peer", dataset_size=10)
        assert coord2.start_round() is not None
        assert coord2.submit_node_adapter(
            "whale", ADAPTER, LOSS, dataset_size=0) is True
        assert coord2.get_node_states()["whale"].dataset_size == 1_000
        round_ = coord2.get_current_round()
        assert round_ is not None
        assert round_.node_weights["whale"] == 1_000
        assert coord2.get_ledger_balances()["whale"]["balance"] == 1_000.0


class TestDuplicateSubmissionCredit:
    """One award per node per round — resubmission must not farm credit."""

    def test_duplicate_submit_awards_credit_once(self):
        # GAP FOUND (pre-fix): every accepted submit called
        # record_contribution + apply_reputation, so N identical submits
        # minted N x credit (and N reputation bumps) within one round.
        # Fixed in federated_merge.py; pinned here.
        coord = FederatedMergeCoordinator(min_nodes_per_round=2,
                                          max_dataset_size=1_000)
        coord.register_node("n1", dataset_size=10)
        coord.register_node("n2", dataset_size=10)
        assert coord.start_round() is not None
        for _ in range(3):
            assert coord.submit_node_adapter(
                "n1", ADAPTER, LOSS, dataset_size=1_000) is True
        snap = coord.get_ledger_balances()["n1"]
        assert snap["balance"] == 1_000.0
        assert snap["contributions"] == 1

    def test_duplicate_keyed_submit_awards_credit_once(self, keyed_coordinator):
        coord, priv, rid = keyed_coordinator
        sig = _signed(priv, "n1", rid, ADAPTER, LOSS, 1_000)
        for _ in range(3):
            assert coord.submit_node_adapter(
                "n1", ADAPTER, LOSS, dataset_size=1_000, signature=sig) is True
        snap = coord.get_ledger_balances()["n1"]
        assert snap["balance"] == 1_000.0
        assert snap["contributions"] == 1


class TestUnkeyedNodeCurrentBehaviour:
    """SEC-3 remainder — documents TODAY's behaviour, not a desirable end state."""

    def test_unkeyed_node_submits_unsigned_today(self):
        # SEC-3 REMAINDER (known gap, deliberately NOT flipped here):
        # a node with no registered public key is accepted unsigned.
        # This asserts current behaviour only, so that when the default
        # flips to fail-closed this test fails and must be updated
        # deliberately alongside the change.
        coord = FederatedMergeCoordinator(min_nodes_per_round=2)
        coord.register_node("n1", dataset_size=100)
        coord.register_node("n2", dataset_size=100)
        assert coord.start_round() is not None
        assert coord.submit_node_adapter(
            "n1", ADAPTER, LOSS, dataset_size=100) is True

    def test_keyed_and_unkeyed_coexist_in_one_round(self, keyed_coordinator):
        coord, priv, rid = keyed_coordinator
        sig = _signed(priv, "n1", rid, ADAPTER, LOSS, 100)
        assert coord.submit_node_adapter(
            "n1", ADAPTER, LOSS, dataset_size=100, signature=sig) is True
        # n2 has no registered key: unsigned submit accepted today (SEC-3).
        assert coord.submit_node_adapter(
            "n2", "/tmp/n2.pt", 0.2, dataset_size=100) is True
        round_ = coord.get_current_round()
        assert round_ is not None
        assert set(round_.node_weights) == {"n1", "n2"}
