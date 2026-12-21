"""Federated LoRA Merging — distributed adapter training and merging.

Coordinates training rounds where each node trains a LoRA adapter locally
(externally — this module does not run training) and submits the adapter
path; the coordinator then merges adapters across nodes using federated
averaging.

Implemented features:
- Node registration (dataset-size-weighted FedAvg; the self-reported
  dataset size is capped at ``max_dataset_size``)
- FedAvg adapter-weight merging with optional Ed25519-signed submissions
- Alternative merge strategies: ``weighted`` (inverse-loss weighting) and
  ``reputation`` (currently a documented alias of FedAvg)
- Round bookkeeping and asset version records

Not implemented (despite earlier claims):
- Per-node local LoRA training (the caller trains; ``NodeTrainingState``
  ``local_epochs`` / ``local_batch_size`` / ``learning_rate`` are stored
  metadata only)
- Checkpoint creation / rollback (the checkpoint interval only logs)
- Adapter lineage tracking (``AdapterVersion.parent_versions`` is never
  populated)

Privacy note: federated merging of adapter weights is NOT secure
aggregation — the coordinator sees each node's adapter weights in
plaintext.  For mask-based secure gradient aggregation see
:class:`SecureAggregator` in this module.
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from distllm._optional_deps import optional_import
from distllm.core.federated_incentives import CreditLedger

torch = optional_import("torch")
from loguru import logger

from distllm.dist.byzantine import _decode_public_key, _verify_bytes


@dataclass
class FederatedRound:
    """A single federated training round."""
    round_id: str
    round_number: int
    started_at: float = 0.0
    completed_at: float = 0.0
    participating_nodes: list[str] = field(default_factory=list)
    node_weights: dict[str, int] = field(default_factory=dict)  # node_id -> dataset_size
    merged_adapter_path: str = ""
    status: str = "pending"  # pending, collecting, merging, completed, failed
    loss_values: dict[str, float] = field(default_factory=dict)  # node_id -> loss


@dataclass
class AdapterVersion:
    """A versioned adapter checkpoint."""
    version_id: str
    adapter_id: str
    round_number: int
    created_at: float = field(default_factory=time.time)
    path: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    parent_versions: list[str] = field(default_factory=list)  # Lineage


@dataclass
class NodeTrainingState:
    """Training state for a single node."""
    node_id: str
    current_round: int = 0
    local_epochs: int = 3
    local_batch_size: int = 4
    learning_rate: float = 2e-4
    adapter_path: str = ""
    dataset_size: int = 0
    last_loss: float = 0.0
    last_sync: float = 0.0
    status: str = "idle"  # idle, training, uploading, completed


class FederatedMergeCoordinator:
    """Coordinates federated LoRA adapter submission and merging across nodes.

    Orchestrates rounds where each node trains locally (outside this class)
    and submits its adapter file; the coordinator validates stamps and merges
    adapter weights using the configured strategy:

    - ``fedavg`` (default): dataset-size-weighted average of adapter weights
    - ``weighted``: inverse-loss weighted average
    - ``reputation``: currently falls back to ``fedavg`` (documented alias)
    - unknown strategy names also fall back to ``fedavg``

    Submissions from a node with a registered Ed25519 public key must carry
    a valid signature over ``node_id|round_id|adapter_path|loss|dataset_size``
    (fail closed).  Rounds only merge once every participating node has
    submitted.  Note: the coordinator reads raw adapter weights — this path
    is NOT secure aggregation.
    """

    def __init__(
        self,
        adapter_manager: Any | None = None,
        merge_strategy: str = "fedavg",  # fedavg, weighted, reputation (alias of fedavg)
        min_nodes_per_round: int = 2,
        rounds_per_checkpoint: int = 5,
        max_dataset_size: int = 1_000_000,
        credit_ledger: CreditLedger | None = None,
        require_signed_submissions: bool | None = None,
    ):
        if merge_strategy not in ("fedavg", "weighted", "reputation"):
            logger.warning(
                f"Unknown merge_strategy {merge_strategy!r}; "
                f"falling back to 'fedavg'"
            )
        self._adapter_mgr = adapter_manager
        # Federated incentive ledger (M14): credited on adapter submit,
        # penalized on merge failure. Defaults to a fresh in-memory ledger.
        self._ledger = credit_ledger if credit_ledger is not None else CreditLedger()
        self._merge_strategy = merge_strategy
        self._min_nodes = min_nodes_per_round
        self._checkpoint_interval = rounds_per_checkpoint
        # Upper bound on a node's self-reported dataset size so a single node
        # cannot dominate the federated average.
        self._max_dataset_size = max_dataset_size

        # SECURITY (SEC-3): opt-in fail-closed signing mode. Resolution order:
        # constructor arg -> DISTLLM_FEDERATED_REQUIRE_SIGNED env var -> False.
        # When True, a submission from a node WITHOUT a registered public key
        # is rejected (unkeyed nodes cannot submit unsigned). Default stays
        # False for backward compatibility; it will flip in a future release.
        if require_signed_submissions is None:
            env_val = os.environ.get("DISTLLM_FEDERATED_REQUIRE_SIGNED", "").strip().lower()
            require_signed_submissions = env_val in ("1", "true", "yes", "on")
        self.require_signed_submissions = bool(require_signed_submissions)
        if not self.require_signed_submissions:
            logger.warning(
                "FederatedMergeCoordinator: require_signed_submissions is "
                "disabled (default). Unkeyed nodes may submit unsigned; this "
                "default will flip to fail-closed in a future release. Set "
                "require_signed_submissions=True or "
                "DISTLLM_FEDERATED_REQUIRE_SIGNED=1 to opt in now."
            )

        # SECURITY/FIX: in the inverse-loss ("weighted") merge strategy, a
        # node's weight is 1/loss with loss self-reported. Cap each node's
        # weight at this multiple of the lowest-weighted participant so a
        # tiny claimed loss cannot dominate the average.
        self._max_inverse_loss_weight_ratio = 2.0

        self._nodes: dict[str, NodeTrainingState] = {}
        self._rounds: list[FederatedRound] = []
        self._versions: dict[str, AdapterVersion] = {}
        self._current_round: FederatedRound | None = None
        self._node_public_keys: dict[str, Any] = {}
        self._lock = __import__("threading").Lock()

    # ── Node Registration ───────────────────────────────────────────────

    def register_node(
        self,
        node_id: str,
        dataset_size: int = 0,
        local_epochs: int = 3,
        learning_rate: float = 2e-4,
    ) -> NodeTrainingState:
        """Register a node for federated training."""
        with self._lock:
            # SECURITY (follow-up): cap the self-reported size at
            # registration too. Previously a node registered with an
            # inflated dataset_size and then submitted with
            # dataset_size=0 (skipping the submit-time clamp) flowed the
            # uncapped value into round weights and credit weighting.
            state = NodeTrainingState(
                node_id=node_id,
                dataset_size=max(0, min(dataset_size, self._max_dataset_size)),
                local_epochs=local_epochs,
                learning_rate=learning_rate,
            )
            self._nodes[node_id] = state
            logger.info(f"Registered federated node: {node_id} (dataset_size={dataset_size})")
            return state

    def unregister_node(self, node_id: str) -> None:
        """Remove a node from federated training.

        SECURITY: also drop the node's registered public key so a removed
        (or later re-registered) node does not silently retain its old
        credential.
        """
        with self._lock:
            self._nodes.pop(node_id, None)
            self._node_public_keys.pop(node_id, None)

    def register_node_public_key(self, node_id: str, public_key: Any) -> bool:
        """Register a node's Ed25519 public key for submission verification.

        Once a key is registered, ``submit_node_adapter`` REQUIRES a valid
        signature from that node (fail closed), so a submission cannot be
        forged or tampered with.  Accepts an Ed25519 key object, raw bytes, or
        the base64 string produced by ``distllm.dist.byzantine``.

        Re-registering replaces the stored key cleanly (rotation): the old
        key stops verifying immediately.  Returns True if an existing key
        was replaced, False if this is the node's first key.
        """
        with self._lock:
            replaced = node_id in self._node_public_keys
            self._node_public_keys[node_id] = _decode_public_key(public_key)
            if replaced:
                logger.warning(
                    f"Node {node_id}: public key replaced (rotation) — "
                    "previous key no longer verifies submissions"
                )
            return replaced

    # ── Round Management ────────────────────────────────────────────────

    def start_round(self) -> FederatedRound | None:
        """Start a new federated training round.

        Checks that enough nodes are available, then creates a round record
        and marks every active node's status as ``"training"`` (no message
        is sent to nodes — they train locally out of band and submit via
        :meth:`submit_node_adapter`).
        """
        with self._lock:
            active_nodes = [
                nid for nid, state in self._nodes.items()
                if state.status in ("idle", "completed")
            ]
            if len(active_nodes) < self._min_nodes:
                logger.warning(
                    f"Not enough nodes for federated round: "
                    f"{len(active_nodes)} < {self._min_nodes}"
                )
                return None

            round_number = len(self._rounds) + 1
            round_id = f"federated-round-{uuid.uuid4().hex[:8]}"

            self._current_round = FederatedRound(
                round_id=round_id,
                round_number=round_number,
                started_at=time.time(),
                participating_nodes=active_nodes,
                status="collecting",
            )

            # Mark nodes as training
            for nid in active_nodes:
                self._nodes[nid].status = "training"

            logger.info(
                f"Started federated round {round_number} "
                f"with {len(active_nodes)} nodes"
            )
            return self._current_round

    def submit_node_adapter(
        self,
        node_id: str,
        adapter_path: str,
        loss: float,
        dataset_size: int = 0,
        signature: str = "",
    ) -> bool:
        """Submit a node's locally trained adapter for merging.

        Args:
            node_id: The submitting node.
            adapter_path: Path to the node's LoRA adapter weights.
            loss: Final training loss from this node.
            dataset_size: Size of the node's local dataset (capped at
                ``max_dataset_size`` so one node cannot dominate the average).
            signature: Base64 Ed25519 signature over
                ``node_id|round_id|adapter_path|loss|dataset_size``.  Required
                (fail closed) once the node's public key is registered.

        Returns:
            True if accepted, False if node not in current round or the
            submission is not authenticated.
        """
        with self._lock:
            if not self._current_round or self._current_round.status != "collecting":
                return False
            if node_id not in self._current_round.participating_nodes:
                return False

            state = self._nodes.get(node_id)
            if not state:
                return False

            # SECURITY/FIX: reject malformed submissions up front so a
            # participant can never enter a round with values the merge step
            # would previously drop silently (empty adapter_path) or that
            # unbalance the inverse-loss merge math (non-positive / non-finite
            # loss).  Same fail-soft convention as the other rejections.
            if not isinstance(adapter_path, str) or not adapter_path:
                logger.warning(
                    f"Node {node_id}: adapter submission rejected — "
                    "adapter_path must be a non-empty string"
                )
                return False
            if not isinstance(loss, (int, float)) or not math.isfinite(loss) or loss <= 0:
                logger.warning(
                    f"Node {node_id}: adapter submission rejected — "
                    f"loss must be a finite positive number (got {loss!r})"
                )
                return False

            # SECURITY: authenticate the submission when the node has a
            # registered public key.  The signature binds node_id, the round,
            # and the submitted values so they cannot be forged or tampered.
            public_key = self._node_public_keys.get(node_id)
            if public_key is not None:
                if not signature:
                    logger.warning(
                        f"Node {node_id}: signed adapter required but no signature supplied"
                    )
                    return False
                message = (
                    f"{node_id}|{self._current_round.round_id}|"
                    f"{adapter_path}|{loss}|{dataset_size}"
                )
                if not _verify_bytes(public_key, message, signature):
                    logger.warning(f"Node {node_id}: invalid adapter submission signature")
                    return False
            elif self.require_signed_submissions:
                # SECURITY (SEC-3 opt-in): fail closed. With
                # require_signed_submissions=True a node without a registered
                # public key cannot submit unsigned either.
                logger.warning(
                    f"Node {node_id}: signed adapter required "
                    "(require_signed_submissions=True) but no public key "
                    "registered; register a key via register_node_public_key() "
                    "or opt out with require_signed_submissions=False / "
                    "DISTLLM_FEDERATED_REQUIRE_SIGNED=0"
                )
                return False

            already_submitted = node_id in self._current_round.node_weights

            state.adapter_path = adapter_path
            state.last_loss = loss
            state.last_sync = time.time()
            state.status = "completed"
            if dataset_size > 0:
                # Cap self-reported dataset size to prevent weight dominance.
                state.dataset_size = min(dataset_size, self._max_dataset_size)
            else:
                # Defence in depth: never let a previously stored
                # (registration-time) value exceed the cap.
                state.dataset_size = min(
                    max(state.dataset_size, 0), self._max_dataset_size
                )

            self._current_round.node_weights[node_id] = state.dataset_size
            self._current_round.loss_values[node_id] = loss

            if not already_submitted:
                # M14: credit the contribution (weight = capped dataset
                # size) exactly once per node per round. SECURITY
                # (follow-up): re-submitting within a round previously
                # re-awarded credit and reputation each time, letting a
                # node farm balance by resubmitting the same adapter;
                # repeat submits still refresh state (adapter/loss) above
                # but must not mint additional credit.
                self._ledger.record_contribution(
                    self._current_round.round_id, node_id,
                    weight_metric=float(state.dataset_size),
                )
                self._ledger.apply_reputation(node_id, success=True)

            logger.info(
                f"Node {node_id} submitted adapter (loss={loss:.4f}, "
                f"dataset_size={state.dataset_size})"
            )

            # Check if all nodes have submitted
            submitted = len(self._current_round.node_weights)
            total = len(self._current_round.participating_nodes)
            if submitted >= total:
                logger.info(f"All {total} nodes submitted, starting merge")
                self._current_round.status = "merging"

            return True

    def merge_adapters(self) -> str | None:
        """Merge all submitted adapters using the configured strategy.

        Returns:
            Path to the merged adapter, or None on failure.
        """
        with self._lock:
            if not self._current_round or self._current_round.status != "merging":
                return None

            try:
                if self._merge_strategy == "fedavg":
                    merged = self._federated_average()
                elif self._merge_strategy == "weighted":
                    merged = self._weighted_merge()
                elif self._merge_strategy == "reputation":
                    merged = self._reputation_weighted_merge()
                else:
                    merged = self._federated_average()

                if merged:
                    self._current_round.merged_adapter_path = merged
                    self._current_round.status = "completed"
                    self._current_round.completed_at = time.time()

                    # Create version
                    version = AdapterVersion(
                        version_id=f"v-{uuid.uuid4().hex[:8]}",
                        adapter_id="federated",
                        round_number=self._current_round.round_number,
                        path=merged,
                        metrics={
                            "avg_loss": sum(self._current_round.loss_values.values())
                            / max(len(self._current_round.loss_values), 1),
                            "num_nodes": len(self._current_round.participating_nodes),
                        },
                    )
                    self._versions[version.version_id] = version

                    # Checkpoint if interval reached (LOGGED ONLY: no
                    # checkpoint file is written; rollback is not implemented)
                    if self._current_round.round_number % self._checkpoint_interval == 0:
                        logger.info(
                            f"Checkpoint at round {self._current_round.round_number} "
                            f"(note: checkpoint files are not written)"
                        )

                    self._rounds.append(self._current_round)
                    self._current_round = None
                    return merged

                # Merge produced nothing (missing/corrupt adapter files):
                # same failure branch as an exception — penalize participants.
                logger.error("Merge failed: no merged adapter produced")
                if self._ledger is not None:
                    for nid in self._current_round.participating_nodes:
                        self._ledger.apply_reputation(nid, success=False)
                self._current_round.status = "failed"
                return None

            except Exception as e:
                logger.error(f"Merge failed: {e}")
                # M14: failed merge lowers every participant's reputation.
                if self._ledger is not None and self._current_round is not None:
                    for nid in self._current_round.participating_nodes:
                        self._ledger.apply_reputation(nid, success=False)
                if self._current_round:
                    self._current_round.status = "failed"
                return None

        return None

    def get_ledger_balances(self) -> dict[str, dict[str, Any]]:
        """Read-only per-node ledger snapshot (balance/reputation/count)."""
        return self._ledger.snapshot()

    def _federated_average(self) -> str | None:
        """FedAvg: average adapter weights proportional to dataset size."""
        adapters = {}
        for nid in self._current_round.participating_nodes:
            state = self._nodes.get(nid)
            # SECURITY/FIX: every participant in the round must contribute;
            # a missing adapter_path fails the whole merge (return None)
            # instead of silently dropping that node from the average.
            if not state or not state.adapter_path:
                logger.error(
                    f"Participant {nid} has no adapter_path; refusing to "
                    "merge a partial participant set"
                )
                return None
            adapters[nid] = state.adapter_path

        if not adapters:
            return None

        return self._merge_adapter_paths(
            adapters,
            weights={nid: self._nodes[nid].dataset_size or 1 for nid in adapters},
        )

    def _weighted_merge(self) -> str | None:
        """Merge with inverse-loss weighting (better nodes get more weight)."""
        adapters = {}
        weights = {}
        for nid in self._current_round.participating_nodes:
            state = self._nodes.get(nid)
            if not state or not state.adapter_path:
                logger.error(
                    f"Participant {nid} has no adapter_path; refusing to "
                    "merge a partial participant set"
                )
                return None
            adapters[nid] = state.adapter_path
            loss = self._current_round.loss_values.get(nid, 1.0)
            try:
                loss_val = float(loss)
            except (TypeError, ValueError):
                loss_val = 1.0
            if not math.isfinite(loss_val) or loss_val <= 0:
                loss_val = 1.0
            weights[nid] = 1.0 / max(loss_val, 0.001)

        if not adapters:
            return None
        # SECURITY/FIX: loss is self-reported, so raw 1/loss lets a node
        # claim loss=0.0001 and take ~1000x the weight of an honest node.
        # Cap each node's weight at max_ratio x the smallest participant
        # weight: relative ranking within a sane band is preserved without
        # letting a single claimed loss dominate the merge.
        if weights:
            min_w = min(weights.values())
            cap = min_w * self._max_inverse_loss_weight_ratio
            weights = {nid: min(w, cap) for nid, w in weights.items()}
        return self._merge_adapter_paths(adapters, weights)

    def _reputation_weighted_merge(self) -> str | None:
        """Merge weighted by node reputation.

        NOT IMPLEMENTED: currently an alias of :meth:`_federated_average`
        (dataset-size-weighted FedAvg).  Reputation integration requires the
        ReputationSystem from dist/reputation.py and is not wired.
        """
        return self._federated_average()

    def _merge_adapter_paths(
        self,
        adapter_paths: dict[str, str],
        weights: dict[str, float],
    ) -> str | None:
        """Merge multiple adapter weight files into one.

        Loads each adapter's state dict, computes weighted average
        of all parameters, and saves the result.
        """
        import os
        import tempfile

        if not adapter_paths:
            return None

        # Normalize weights
        total_weight = sum(weights.values())
        if total_weight == 0:
            return None
        norm_weights = {k: v / total_weight for k, v in weights.items()}

        # Load first adapter as base
        first_path = next(iter(adapter_paths.values()))
        try:
            base_state = torch.load(first_path, map_location="cpu", weights_only=True)
        except Exception as e:
            logger.error(f"Failed to load adapter {first_path}: {e}")
            return None

        if not isinstance(base_state, dict):
            logger.error("Adapter state is not a dict")
            return None

        # Initialize merged state with weighted first adapter
        first_nid = next(iter(adapter_paths.keys()))
        merged = {}
        for key, tensor in base_state.items():
            if isinstance(tensor, torch.Tensor):
                merged[key] = tensor.float() * norm_weights[first_nid]
            else:
                merged[key] = tensor

        # Accumulate weighted contributions from remaining adapters
        for nid, path in list(adapter_paths.items())[1:]:
            # SECURITY/FIX: any participant load failure fails the WHOLE
            # merge.  Previously a missing/corrupt adapter (or a non-dict
            # payload) logged a warning and was skipped, producing a
            # completed round whose weights were renormalised over the
            # surviving subset (silent partial merge).
            try:
                state = torch.load(path, map_location="cpu", weights_only=True)
            except Exception as e:
                logger.error(f"Failed to load adapter from node {nid}: {e}")
                return None
            if not isinstance(state, dict):
                logger.error(
                    f"Adapter from node {nid} is not a state dict; "
                    "refusing partial merge"
                )
                return None
            w = norm_weights.get(nid, 0)
            for key, tensor in state.items():
                if key in merged and isinstance(tensor, torch.Tensor):
                    merged[key] = merged[key] + tensor.float() * w

        # Save merged adapter
        output_dir = os.path.join(tempfile.gettempdir(), "distllm-federated")
        os.makedirs(output_dir, exist_ok=True)
        round_num = self._current_round.round_number if self._current_round else 0
        output_path = os.path.join(output_dir, f"federated-adapter-round{round_num}.pt")

        # Convert back to original dtype
        for key in merged:
            if isinstance(merged[key], torch.Tensor):
                orig = base_state.get(key)
                if isinstance(orig, torch.Tensor):
                    merged[key] = merged[key].to(orig.dtype)

        torch.save(merged, output_path)
        logger.info(f"Merged adapter saved to {output_path}")
        return output_path

    # ── Status ──────────────────────────────────────────────────────────

    def get_current_round(self) -> FederatedRound | None:
        return self._current_round

    def get_rounds(self) -> list[FederatedRound]:
        return list(self._rounds)

    def get_versions(self) -> list[AdapterVersion]:
        return sorted(
            self._versions.values(),
            key=lambda v: v.round_number,
            reverse=True,
        )

    def get_node_states(self) -> dict[str, NodeTrainingState]:
        return dict(self._nodes)

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_rounds": len(self._rounds),
                "registered_nodes": len(self._nodes),
                "active_nodes": sum(
                    1 for s in self._nodes.values() if s.status != "idle"
                ),
                "total_versions": len(self._versions),
                "merge_strategy": self._merge_strategy,
                "current_round": (
                    self._current_round.round_number
                    if self._current_round else None
                ),
                # Additive: lets a client (CLI) sign the canonical
                # node_id|round_id|... submission payload.
                "current_round_id": (
                    self._current_round.round_id
                    if self._current_round else None
                ),
                "current_round_status": (
                    self._current_round.status
                    if self._current_round else None
                ),
                "avg_loss_last_round": (
                    sum(self._rounds[-1].loss_values.values())
                    / max(len(self._rounds[-1].loss_values), 1)
                    if self._rounds else None
                ),
            }


class SecureAggregator:
    """Secure aggregation for federated learning via pairwise-cancelling masks.

    Protocol (simplified SecAgg, Bonawitz et al. 2017, mask phase only):

    Every unordered pair of parties (i, j) shares a symmetric 32-byte key.
    For a given round nonce, party i derives ``m_ij = PRF(key_ij, nonce)``
    as an integer-valued float tensor and adds

        mask_i = Σ_{j>i} m_ij − Σ_{j<i} m_ij

    to its gradient before sending it anywhere.  Because each pairwise mask
    appears exactly once with a + sign and exactly once with a − sign across
    the whole party set, the masks cancel **by construction**:

        Σ_i (g_i + mask_i) = Σ_i g_i

    Any party that collects every participant's masked vector — including
    its own masked vector, which ``aggregate_received_shares`` recomputes —
    recovers the exact global sum (and hence the mean).  No individual
    gradient is revealed: what leaves a party is its gradient plus a
    deterministic pseudorandom mask that no single peer can strip alone.

    Trust model / documented limitations (read before shipping):
      * Full participation is required for exactness.  If a peer drops out,
        the dead edge's mask terms cannot cancel and every survivor computes
        the same residual-shifted sum.  A WARNING naming the missing peer is
        logged.  Recovering exactness under dropout requires the Shamir
        seed-recovery phase of full SecAgg (not implemented here).
      * Masks are integer-valued floats bounded by ``mask_bound`` so they
        cancel bit-exact on the float32 mantissa; arbitrary float gradients
        aggregate within fp rounding tolerance.  True finite-field arithmetic
        (exact for any magnitude) is future work.  Default ``mask_bound``
        (2**17) overflows float16 (max 65504); float16 gradients are
        rejected with ValueError unless ``mask_bound <= 32767`` is
        configured (use ``mask_bound <= 8`` for float16).
      * Integer-dtype gradients are rejected: they need modular arithmetic.
      * Non-finite gradient tensors (NaN/Inf) are rejected with ValueError
        both in ``split_gradients`` and on every tensor supplied to
        ``aggregate_received_shares`` (local gradients and received shares).
      * Configuration is validated at construction: duplicate ``peer_ids``
        and pairwise key values that are not 32-byte bytes-like objects
        raise ValueError; so do received share ids outside ``peer_ids``
        (mismatched party sets) and share lists shorter than the local
        gradient list.
      * Keys must come from an authenticated channel (e.g. X25519-derived);
        this class consumes key material, it does not establish it.
      * The coordinator/aggregator sees masked vectors only; it must not
        learn any party's pairwise keys.

    Usage::

        # Once per pair, over an authenticated channel:
        keys = {("node-1", "node-2"): shared_secret_32_bytes, ...}

        aggregator = SecureAggregator(
            node_id="node-1",
            peer_ids=["node-2", "node-3"],
            pairwise_keys=keys,
            round_nonce=b"round-17",
        )
        masked = aggregator.split_gradients(local_gradients)
        # Send masked[peer] to that peer (or to the collector) ...
        aggregate = aggregator.aggregate_received_shares(
            local_gradients, received_masked_vectors
        )
        mean = [t / num_parties for t in aggregate]
    """

    #: Per-element upper bound for mask magnitude.  Masks are integer-valued
    #: floats in (-bound, bound); float32 represents integers exactly up to
    #: 2**24, so a pair of cancelling masks plus typical gradient values stay
    #: exactly representable and cancel bit-exact.
    _MASK_BOUND = 1 << 17

    #: float16 max is 65504; a mask_bound above this threshold can overflow
    #: float16 as soon as masks are added, so float16 gradients are
    #: rejected above it (see _validate_tensor).
    _FP16_MAX_MASK_BOUND = 32767

    def __init__(
        self,
        node_id: str,
        peer_ids: list[str],
        pairwise_keys: dict[tuple[str, str], bytes] | None = None,
        round_nonce: bytes = b"",
        mask_bound: int | None = None,
    ):
        self._node_id = node_id
        self._peer_ids = list(peer_ids)

        if node_id in self._peer_ids:
            raise ValueError(
                f"peer list for node {node_id!r} contains the node itself"
            )
        duplicates = sorted(
            {p for p in self._peer_ids if self._peer_ids.count(p) > 1}
        )
        if duplicates:
            raise ValueError(
                f"peer_ids for node {node_id!r} contains duplicate id(s): "
                f"{duplicates}"
            )

        if self._peer_ids:
            if not pairwise_keys:
                raise ValueError(
                    f"SecureAggregator for {node_id!r} requires a pairwise key "
                    f"for every peer; got no key material. Refusing to run "
                    f"mask-less 'secure' aggregation (fail closed)."
                )
            normalized: dict[tuple[str, str], bytes] = {}
            for pair, key in pairwise_keys.items():
                a, b = sorted(pair[:2])
                if a == b:
                    raise ValueError(
                        f"pairwise key entry {pair!r} pairs a node with itself"
                    )
                if not isinstance(key, (bytes, bytearray)):
                    raise ValueError(
                        f"pairwise key for {pair!r} must be bytes (bytes or "
                        f"bytearray), got {type(key).__name__}"
                    )
                if len(key) != 32:
                    raise ValueError(
                        f"pairwise key for {pair!r} must be exactly 32 bytes, "
                        f"got {len(key)}"
                    )
                normalized[(a, b)] = bytes(key)
            self._pair_keys = normalized

            missing = [
                p for p in self._peer_ids
                if tuple(sorted((node_id, p))) not in self._pair_keys
            ]
            if missing:
                raise ValueError(
                    f"missing pairwise key(s) between {node_id!r} and "
                    f"{missing}: secure aggregation cannot run without them"
                )
        else:
            self._pair_keys = {}

        self._round_nonce = bytes(round_nonce)
        self._mask_bound = (
            mask_bound if mask_bound is not None else self._MASK_BOUND
        )
        if self._mask_bound <= 0 or self._mask_bound > (1 << 23):
            raise ValueError(
                f"mask_bound must be in (0, 2**23], got {self._mask_bound}"
            )

    # ── Mask derivation ─────────────────────────────────────────────────

    def _validate_tensor(self, tensor: torch.Tensor, label: str) -> None:
        """Validate a gradient / share tensor (fail closed).

        Integer dtypes raise NotImplementedError (they need modular
        arithmetic); non-finite values (NaN/Inf) raise ValueError naming
        the offending tensor; float16 tensors raise ValueError when the
        configured mask_bound would overflow the float16 range.
        """
        if not tensor.dtype.is_floating_point:
            raise NotImplementedError(
                f"SecureAggregator supports floating-point tensors only; "
                f"got {tensor.dtype}. Integer gradients require modular "
                f"(finite-field) arithmetic, which is not implemented."
            )
        if (
            tensor.dtype == torch.float16
            and self._mask_bound > self._FP16_MAX_MASK_BOUND
        ):
            raise ValueError(
                f"SecureAggregator[{self._node_id}]: {label}: float16 "
                f"gradients overflow with mask_bound={self._mask_bound} "
                f"(float16 max 65504); pass mask_bound <= 8 for float16 "
                f"tensors"
            )
        if not bool(torch.isfinite(tensor).all()):
            n_bad = int((~torch.isfinite(tensor)).sum().item())
            raise ValueError(
                f"SecureAggregator[{self._node_id}]: {label}: contains "
                f"{n_bad} non-finite value(s) (NaN/Inf); refusing to mask "
                f"or aggregate non-finite gradients"
            )

    def _pairwise_mask(self, other_id: str, like: torch.Tensor) -> torch.Tensor:
        """Derive this node's signed pairwise mask toward ``other_id``.

        Sign convention: positive when ``self._node_id < other_id``,
        negative otherwise — this is what makes Σ_i mask_i ≡ 0: the edge
        (i, j) contributes +m_ij to party i's total and −m_ij to party j's.
        """
        pair = tuple(sorted((self._node_id, other_id)))
        key = self._pair_keys[pair]
        material = (
            key + len(self._round_nonce).to_bytes(4, "big") + self._round_nonce
        )
        digest = hashlib.sha256(material).digest()

        # Expand the digest into enough uniform bytes to cover the tensor
        # (SHA-256 in counter mode).
        need = like.numel() * 4
        stream = bytearray()
        counter = 0
        while len(stream) < need:
            stream.extend(
                hashlib.sha256(digest + counter.to_bytes(4, "big")).digest()
            )
            counter += 1

        words = np.frombuffer(bytes(stream[:need]), dtype="<u4").reshape(
            like.shape
        )

        bound = self._mask_bound
        vals = (words.astype(np.int64) % (2 * bound)) - bound
        mask = torch.from_numpy(vals.astype(np.float32)).reshape(like.shape).to(
            like.dtype
        )
        if other_id < self._node_id:
            mask = -mask
        return mask

    def _own_mask_sum(self, like: torch.Tensor) -> torch.Tensor:
        """Total mask this node adds to every gradient tensor."""
        total = torch.zeros_like(like)
        for peer in self._peer_ids:
            total = total + self._pairwise_mask(peer, like)
        return total

    # ── Public API ──────────────────────────────────────────────────────

    def split_gradients(
        self, gradients: list[torch.Tensor]
    ) -> dict[str, list[torch.Tensor]]:
        """Return each peer's copy of this node's masked gradients.

        With pairwise cancelling masks every participant sends the SAME
        masked vector to all peers (the mask is the node's own), so the
        returned lists are independent clones of one masked vector — one
        entry per peer, never shared storage.
        """
        if not self._peer_ids:
            return {}

        for i, grad in enumerate(gradients):
            self._validate_tensor(grad, f"split_gradients: gradients[{i}]")

        masked_vecs = [grad + self._own_mask_sum(grad) for grad in gradients]

        out: dict[str, list[torch.Tensor]] = {}
        for peer_id in self._peer_ids:
            out[peer_id] = [m.clone() for m in masked_vecs]
        return out

    def aggregate_received_shares(
        self,
        self_gradients: list[torch.Tensor],
        received_shares: dict[str, list[torch.Tensor]],
    ) -> list[torch.Tensor]:
        """Combine own masked gradient with peers' masked vectors.

        Args:
            self_gradients: Own raw gradients (one tensor per slot).
            received_shares: Dict of peer_id -> list of that peer's masked
                gradient tensors (same slot order and shapes).

        Returns:
            Aggregated tensors — the exact SUM over all participants'
            gradients when every configured peer contributed (full
            participation).  Divide by the participant count for the mean.

        Dropout behavior (documented): a missing peer's dead-edge mask terms
        cannot cancel, so the result shifts by a residual shared by all
        survivors; a WARNING names each dropped peer.  A contribution from
        an id outside the configured peer list (mismatched party set) raises
        ValueError, as does a share list with fewer slots than
        ``self_gradients`` or any non-finite tensor.
        """
        expected_peers = set(self._peer_ids)
        unknown = sorted(set(received_shares) - expected_peers)
        if unknown:
            raise ValueError(
                f"SecureAggregator[{self._node_id}]: received share(s) from "
                f"unknown peer id(s) {unknown} not in peer_ids "
                f"{sorted(expected_peers)}; party sets do not match"
            )
        delivered = dict(received_shares)

        dropped = sorted(p for p in expected_peers if p not in delivered)
        if dropped:
            logger.warning(
                f"SecureAggregator[{self._node_id}]: dropout detected — no "
                f"masked vector from peer(s) {dropped}; the aggregate is "
                f"shifted by their dead-edge mask residual and will NOT "
                f"equal the sum over delivered participants."
            )

        n_slots = len(self_gradients)
        for pid, shares in delivered.items():
            if len(shares) < n_slots:
                raise ValueError(
                    f"SecureAggregator[{self._node_id}]: short share list "
                    f"from peer {pid!r}: got {len(shares)} slot(s), expected "
                    f"{n_slots} (one per local gradient tensor)"
                )

        aggregated: list[torch.Tensor] = []
        for i, grad in enumerate(self_gradients):
            self._validate_tensor(
                grad, f"aggregate_received_shares: self_gradients[{i}]"
            )
            # Self term must be this node's MASKED vector (grad + own mask) —
            # the same vector split_gradients distributes — so all N masks
            # enter the sum and cancel to zero:
            #   Σ_i (g_i + mask_i) = Σ_i g_i + Σ_i mask_i = Σ_i g_i.
            total = grad + self._own_mask_sum(grad)
            for pid, shares in delivered.items():
                share = shares[i]
                if share.shape != grad.shape:
                    raise ValueError(
                        f"shape mismatch from peer {pid!r} at slot {i}: "
                        f"{tuple(share.shape)} vs {tuple(grad.shape)}"
                    )
                if share.dtype != grad.dtype:
                    raise ValueError(
                        f"dtype mismatch from peer {pid!r} at slot {i}: "
                        f"{share.dtype} vs {grad.dtype}"
                    )
                if not bool(torch.isfinite(share).all()):
                    raise ValueError(
                        f"SecureAggregator[{self._node_id}]: share from peer "
                        f"{pid!r} slot {i} contains non-finite value(s) "
                        f"(NaN/Inf); refusing to aggregate"
                    )
                total = total + share
            aggregated.append(total)
        return aggregated
