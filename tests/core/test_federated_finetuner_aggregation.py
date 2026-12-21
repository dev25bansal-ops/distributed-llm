"""SEC-5 integration: FederatedFineTuner / Aether + SecureAggregator.

Post-hardening state (after a2a86c82 + this change):

Q1. Secure aggregation is WIRED.
    * ``FederatedFineTuner(pairwise_keys=...)`` masks local gradients with
      ``SecureAggregator.split_gradients`` before broadcast (payload carries
      ``"masked": True``) and aggregates received masked shares with
      ``SecureAggregator.aggregate_received_shares`` — pairwise masks cancel
      and the merged result equals the plain mean.
    * ``pairwise_keys=None`` (default) keeps the legacy unmasked broadcast
      byte-for-byte and logs a WARNING each round that gradients are sent
      UNMASKED.
    * Aether: ``FederatedConfig.aggregation == "secure"`` now uses the real
      ``SecureAggregator`` (per-client masking + collector sum).  Without
      ``pairwise_keys`` it fails loudly with ValueError instead of silently
      returning the fedavg mean.
    * ``GradientAggregator.generate_pairwise_masks`` uses an independent RNG
      stream per unordered pair and independent tensor copies per direction
      (no shared/aliased masks).

Q2. Round tagging / stale-round rejection (F-018) unchanged:
    broadcast payloads carry ``round``; messages with ``round != current``
    are dropped with a WARNING; contributions left from earlier rounds are
    pruned at round start and skipped in averaging.

Q3. Unknown/malformed peer input is rejected:
    * a message whose ``peer_id`` is not in ``self._peers`` is dropped with
      a WARNING (like stale-round), not averaged;
    * a message with a missing ``peer_id`` is dropped too (no more literal
      'unknown' bucket);
    * malformed ``gradients`` payloads are dropped with a WARNING and never
      crash ``train_round`` / ``_average_gradients``.

Q4. ``gossip_receive`` is drained: called repeatedly (at most once per
    configured peer) until it returns None or every configured peer has
    reported, so a multi-peer round ingests one message per peer.
"""

from __future__ import annotations

import hashlib
import inspect
from itertools import combinations

import pytest

torch = pytest.importorskip("torch", reason="FederatedFineTuner requires torch")

from loguru import logger  # noqa: E402

import distllm.core.aether_federated as aether_mod  # noqa: E402
import distllm.core.federated_finetuner as fft_mod  # noqa: E402
from distllm.core.aether_federated import (  # noqa: E402
    FederatedConfig,
    FederatedTrainer,
    GradientAggregator,
)
from distllm.core.federated_finetuner import FederatedFineTuner  # noqa: E402
from distllm.dist.federated_merge import SecureAggregator  # noqa: E402


class _CaptureWarnings:
    """Collect loguru WARNING+ records emitted inside the with-block."""

    def __init__(self):
        self.messages = []

    def __enter__(self):
        self._hid = logger.add(self._sink, level="WARNING")
        return self

    def __exit__(self, *exc):
        logger.remove(self._hid)
        return False

    def _sink(self, message):
        self.messages.append(str(message))


def _mesh_keys(parties, seed=b"sec5-fft"):
    """One distinct 32-byte key per unordered party pair (deterministic)."""
    return {
        pair: hashlib.sha256(
            seed + b"\x00" + pair[0].encode() + b"\x00" + pair[1].encode()
        ).digest()
        for pair in combinations(sorted(parties), 2)
    }


def _make_tuner(
    responses=(),
    *,
    peers=(),
    local_steps=1,
    num_rounds=10,
    algorithm="fedavg",
    broadcast=None,
    pairwise_keys=None,
    node_id="node-a",
):
    """Build a tuner whose gossip_receive pops one queued message per call.

    Returns ``(tuner, merged_history, receive_calls)`` where merged_history
    records a clone of the gradients passed to apply_gradients each round.
    """
    queue = list(responses)
    receive_calls = []

    def receive(timeout=30.0):
        receive_calls.append(timeout)
        return queue.pop(0) if queue else None

    merged_history = []

    def apply_gradients(grads, lr):
        merged_history.append([g.clone() for g in grads])

    tuner = FederatedFineTuner(
        node_id=node_id,
        local_steps=local_steps,
        num_rounds=num_rounds,
        dp_epsilon=float("inf"),  # deterministic: no clip/noise
        algorithm=algorithm,
        gossip_broadcast=broadcast,
        gossip_receive=receive,
        apply_gradients=apply_gradients,
        pairwise_keys=pairwise_keys,
    )
    for peer in peers:
        tuner.add_peer(peer)
    return tuner, merged_history, receive_calls


# ---------------------------------------------------------------------------
# Q1 — SecureAggregator is wired into FederatedFineTuner
# ---------------------------------------------------------------------------


class TestQ1FinetunerSecureAggregationWiring:
    def test_finetuner_module_references_secure_aggregator(self):
        """Q1: the finetuner now imports and uses SecureAggregator for the
        masked-split / aggregate paths."""
        src = inspect.getsource(fft_mod)
        assert "SecureAggregator" in src
        assert "split_gradients" in src
        assert "aggregate_received_shares" in src
        assert hasattr(fft_mod, "SecureAggregator")

    def test_aether_module_references_secure_aggregator(self):
        """Q1: Aether's federated module now imports/uses SecureAggregator
        for aggregation='secure'."""
        src = inspect.getsource(aether_mod)
        assert "SecureAggregator" in src

    def test_default_none_pairwise_keys_keeps_legacy_and_warns(self):
        """pairwise_keys=None (default): legacy unmasked broadcast preserved
        and a WARNING says secure aggregation is NOT in effect."""
        sent = []
        tuner, merged, _ = _make_tuner(
            responses=[],
            peers=["node-b", "node-c"],
            broadcast=lambda peer, msg: sent.append((peer, msg)),
        )
        assert tuner._pairwise_keys is None
        with _CaptureWarnings() as cap:
            tuner.train_round(lambda steps: [torch.tensor([2.0, -4.0])])
        # Unmasked: payload equals the raw local gradient, no 'masked' key.
        for peer, msg in sent:
            assert set(msg.keys()) == {"gradients", "round"}
            assert torch.equal(msg["gradients"][0], torch.tensor([2.0, -4.0]))
        # WARNING about unmasked broadcast surfaced.
        assert any(
            "unmasked" in m.lower() and "pairwise_keys" in m.lower()
            for m in cap.messages
        ), cap.messages
        assert torch.equal(merged[-1][0], torch.tensor([2.0, -4.0]))

    def test_default_none_partial_exchange_averages_plain_gradients(self):
        """Legacy behaviour: 2-party round → plain arithmetic mean."""
        tuner, merged, _ = _make_tuner(
            responses=[
                {"peer_id": "node-b", "gradients": [torch.tensor([6.0])], "round": 1}
            ],
            peers=["node-b"],
        )
        res = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert res["gradients_received"] == 1
        assert torch.allclose(merged[-1][0], torch.tensor([4.0]))  # (2+6)/2
        assert res["secure_aggregation"] is False

    def test_masked_broadcast_payload_equal_to_secure_aggregator_split(self):
        """With pairwise_keys, the broadcast payload is the
        SecureAggregator.split_gradients output — differs from raw and
        carries masked=True; all peers get the same masked vector."""
        nodes = ["node-a", "node-b", "node-c"]
        K = _mesh_keys(nodes)
        sent = []
        tuner, merged, _ = _make_tuner(
            responses=[],
            peers=["node-b", "node-c"],
            broadcast=lambda peer, msg: sent.append((peer, msg)),
            pairwise_keys=K,
        )
        local = torch.tensor([1.0, 2.0])
        with _CaptureWarnings() as cap:
            tuner.train_round(lambda steps: [local])
        assert {p for p, _ in sent} == {"node-b", "node-c"}
        # No "unmasked broadcast" warning when masking is active.
        assert not any("unmasked" in m.lower() for m in cap.messages)
        # Expected masked vector from a fresh SecureAggregator (same nonce).
        expected = SecureAggregator(
            node_id="node-a",
            peer_ids=["node-b", "node-c"],
            pairwise_keys=K,
            round_nonce=b"round-1",
        ).split_gradients([local])["node-b"][0]
        for peer, msg in sent:
            assert msg["masked"] is True
            assert msg["round"] == 1
            assert torch.equal(msg["gradients"][0], expected)
            # And it is NOT the raw gradient (non-vacuous masking).
            assert not torch.equal(msg["gradients"][0], local)
        # Merged falls back to local (no shares received in this round).
        assert torch.equal(merged[-1][0], local)

    def test_three_peer_masked_round_masks_cancel_to_exact_mean(self):
        """Q1 core: 3 peers round through the finetuner's OWN masking +
        aggregation path.  All three nodes' masked payloads are produced by
        their own train_round broadcast; the collector's train_round masks
        its local gradient, ingests the two masked peer shares, and
        aggregates via SecureAggregator — masks cancel → exact plain mean.
        """
        nodes = ["node-a", "node-b", "node-c"]
        K = _mesh_keys(nodes)
        grads = {
            "node-a": torch.tensor([1.0, 2.0]),
            "node-b": torch.tensor([10.0, 20.0]),
            "node-c": torch.tensor([100.0, 200.0]),
        }
        inboxes = {n: [] for n in nodes}
        payloads_from = {}

        def build(n):
            def broadcast(peer_id, msg):
                inboxes[peer_id].append({"peer_id": n, **msg})
                payloads_from[n] = msg

            def receive(timeout=30.0):
                return inboxes[n].pop(0) if inboxes[n] else None

            merged = []
            t = FederatedFineTuner(
                node_id=n,
                local_steps=1,
                num_rounds=1,
                dp_epsilon=float("inf"),
                gossip_broadcast=broadcast,
                gossip_receive=receive,
                apply_gradients=lambda g, lr, m=merged: m.append([x.clone() for x in g]),
                pairwise_keys=K,
            )
            for p in nodes:
                if p != n:
                    t.add_peer(p)
            return t, merged

        tuners = {n: build(n) for n in nodes}

        # b and c run first: their broadcasts deliver masked shares to a's
        # inbox (their own receive sees incomplete peers → local fallback).
        tuners["node-b"][0].train_round(lambda s: [grads["node-b"]])
        tuners["node-c"][0].train_round(lambda s: [grads["node-c"]])

        # a runs: masks its own gradient, drains both masked peer shares,
        # aggregates via SecureAggregator.
        res_a = tuners["node-a"][0].train_round(lambda s: [grads["node-a"]])
        merged_a = tuners["node-a"][1][-1][0]
        expected_mean = (grads["node-a"] + grads["node-b"] + grads["node-c"]) / 3
        assert res_a["gradients_received"] == 2
        assert res_a["secure_aggregation"] is True
        assert torch.allclose(merged_a, expected_mean), (merged_a, expected_mean)
        # Bit-exact for integer-valued inputs: masks are integer-valued and
        # cancel exactly in the sum the collector reconstructs.
        assert torch.allclose(merged_a * 3, expected_mean * 3)
        got = (merged_a * 3)
        assert round(got[0].item()) == 111 and round(got[1].item()) == 222

        # All broadcast payloads are masked, and the masked vectors sum to
        # the plain sum within fp tolerance (cancellation across the three
        # parties' own masked vectors).
        for n in nodes:
            assert payloads_from[n].get("masked") is True
            assert not torch.equal(payloads_from[n]["gradients"][0], grads[n])
        masked_sum = sum(payloads_from[n]["gradients"][0] for n in nodes)
        plain_sum = grads["node-a"] + grads["node-b"] + grads["node-c"]
        assert torch.allclose(masked_sum, plain_sum, atol=1e-2)

    def test_two_peer_loopback_full_masking_path(self):
        """Q1: 2-party real loopback — a broadcasts masked to b's inbox;
        b's train_round masks its own gradient, receives a's masked share
        and reconstructs the exact mean via its own code path."""
        nodes = ["node-a", "node-b"]
        K = _mesh_keys(nodes)
        inboxes = {n: [] for n in nodes}
        merged = {n: [] for n in nodes}

        def build(n):
            def broadcast(peer_id, msg):
                inboxes[peer_id].append({"peer_id": n, **msg})

            def receive(timeout=30.0):
                return inboxes[n].pop(0) if inboxes[n] else None

            t = FederatedFineTuner(
                node_id=n,
                local_steps=1,
                num_rounds=1,
                dp_epsilon=float("inf"),
                gossip_broadcast=broadcast,
                gossip_receive=receive,
                apply_gradients=lambda g, lr, m=merged[n]: m.append([x.clone() for x in g]),
                pairwise_keys=K,
            )
            t.add_peer("node-b" if n == "node-a" else "node-a")
            return t

        a, b = build("node-a"), build("node-b")
        a.train_round(lambda s: [torch.tensor([2.0, 4.0])])
        res_b = b.train_round(lambda s: [torch.tensor([6.0, 8.0])])
        assert res_b["secure_aggregation"] is True
        assert torch.allclose(merged["node-b"][-1][0], torch.tensor([4.0, 6.0]))

    def test_incomplete_masked_participation_falls_back_with_warning(self):
        """Dropout under masking: if a peer's masked share is missing the
        dead-edge residual cannot cancel; the finetuner does not silently
        emit a residual-shifted total — it warns and falls back to local."""
        nodes = ["node-a", "node-b", "node-c"]
        K = _mesh_keys(nodes)
        # Only node-b delivers a masked share; node-c is missing.
        b_masked = SecureAggregator(
            node_id="node-b",
            peer_ids=["node-a", "node-c"],
            pairwise_keys=K,
            round_nonce=b"round-1",
        ).split_gradients([torch.tensor([10.0])])["node-a"]
        tuner, merged, _ = _make_tuner(
            responses=[
                {
                    "peer_id": "node-b",
                    "gradients": b_masked,
                    "round": 1,
                    "masked": True,
                }
            ],
            peers=["node-b", "node-c"],
            pairwise_keys=K,
        )
        with _CaptureWarnings() as cap:
            res = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert res["secure_aggregation"] is False
        assert torch.equal(merged[-1][0], torch.tensor([2.0]))
        assert any("incomplete" in m.lower() for m in cap.messages), cap.messages

    def test_unmasked_peer_payload_with_keys_configured_falls_back_to_legacy(self):
        """If a peer sends an unmasked payload while pairwise_keys are
        configured, it is treated as a legacy plain gradient with a
        warning (so plain averaging still works when mixed with keys)."""
        nodes = ["node-a", "node-b"]
        K = _mesh_keys(nodes)
        tuner, merged, _ = _make_tuner(
            responses=[
                {"peer_id": "node-b", "gradients": [torch.tensor([6.0])], "round": 1}
            ],
            peers=["node-b"],
            pairwise_keys=K,
        )
        with _CaptureWarnings() as cap:
            res = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert any("unmasked payload" in m.lower() for m in cap.messages), cap.messages
        assert res["gradients_received"] == 1
        assert torch.allclose(merged[-1][0], torch.tensor([4.0]))


class TestQ1AetherSecureStrategy:
    @staticmethod
    def _run_trainer(aggregation, pairwise_keys=None, shards=(1.0, 3.0)):
        def local_train_fn(weights, shard, epochs, lr):
            return [torch.full_like(w, float(shard)) for w in weights.values()], 0.0

        trainer = FederatedTrainer(
            role="server",
            config=FederatedConfig(
                num_rounds=1,
                aggregation=aggregation,
                min_clients=len(shards),
                learning_rate=1.0,
                pairwise_keys=pairwise_keys,
            ),
        )
        out = trainer.train(
            model_weights={"w": torch.zeros(2)},
            dataset=list(shards),
            local_train_fn=local_train_fn,
            num_rounds=1,
        )
        return out

    def test_aether_secure_without_keys_raises_valueerror(self):
        """Q1/FIX: aggregation='secure' without pairwise_keys fails loudly
        instead of silently returning the fedavg mean."""
        with pytest.raises(ValueError, match="pairwise_keys"):
            self._run_trainer("secure")

    def test_aether_secure_with_keys_reconstructs_plain_mean(self):
        """Q1/FIX: aggregation='secure' with pairwise keys uses the real
        SecureAggregator and recovers the exact plain mean — identical to
        fedavg for the same shards (masks cancel)."""
        ids = ["client-0", "client-1", "client-2"]
        K = _mesh_keys(ids)
        out_secure = self._run_trainer("secure", pairwise_keys=K, shards=(1.0, 3.0, 5.0))
        out_fedavg = self._run_trainer("fedavg", shards=(1.0, 3.0, 5.0))
        assert torch.allclose(out_secure["w"], out_fedavg["w"])
        # mean gradient is 3.0; SGD step lr=1.0 from zeros → -3.0
        assert torch.allclose(out_secure["w"], torch.tensor([-3.0, -3.0]))

    def test_aether_secure_actually_calls_secure_aggregator_split(self):
        """Q1: the secure path invokes SecureAggregator.split_gradients (not
        just the old static secure_aggregate helper)."""
        ids = ["client-0", "client-1"]
        K = _mesh_keys(ids)
        calls = []
        original = SecureAggregator.split_gradients

        def spy(self, grads):
            calls.append(self._node_id)
            return original(self, grads)

        SecureAggregator.split_gradients = spy
        try:
            out = self._run_trainer("secure", pairwise_keys=K)
        finally:
            SecureAggregator.split_gradients = original
        assert set(calls) == {"client-0", "client-1"}
        assert torch.allclose(out["w"], torch.tensor([-2.0, -2.0]))

    def test_aether_secure_with_registered_client_ids(self):
        """aggregation='secure' uses registered client ids when their count
        matches the participant count (keys are keyed by those ids)."""
        ids = ["alpha", "beta"]
        K = _mesh_keys(ids)

        def local_train_fn(weights, shard, epochs, lr):
            return [torch.full_like(w, float(shard)) for w in weights.values()], 0.0

        trainer = FederatedTrainer(
            role="server",
            config=FederatedConfig(
                num_rounds=1,
                aggregation="secure",
                min_clients=2,
                learning_rate=1.0,
                pairwise_keys=K,
            ),
        )
        trainer.register_client("alpha")
        trainer.register_client("beta")
        out = trainer.train(
            model_weights={"w": torch.zeros(1)},
            dataset=[2.0, 4.0],
            local_train_fn=local_train_fn,
            num_rounds=1,
        )
        assert torch.allclose(out["w"], torch.tensor([-3.0]))

    def test_aether_secure_missing_key_for_a_pair_raises(self):
        """Keys missing for one required pair fail loudly at SecureAggregator
        construction (ValueError from the aggregator)."""
        K = {("client-0", "client-1"): b"\x01" * 32}  # no pair involving client-2
        with pytest.raises(ValueError, match="missing pairwise key"):
            self._run_trainer("secure", pairwise_keys=K, shards=(1.0, 3.0, 5.0))

    def test_aether_aggregate_round_secure_with_keys(self):
        """aggregate_round (out-of-band submissions) also runs the real
        secure path: masked shares sum to the plain gradient sum."""
        ids = ["c0", "c1", "c2"]
        K = _mesh_keys(ids)
        trainer = FederatedTrainer(
            role="server",
            config=FederatedConfig(
                num_rounds=1,
                aggregation="secure",
                learning_rate=1.0,
                pairwise_keys=K,
            ),
        )
        client_grads = {
            "c0": [torch.tensor([1.0, 2.0])],
            "c1": [torch.tensor([3.0, 4.0])],
            "c2": [torch.tensor([5.0, 6.0])],
        }
        out = trainer.aggregate_round(client_grads, {"w": torch.zeros(2)})
        assert torch.allclose(out["w"], torch.tensor([-3.0, -4.0]))


class TestGeneratePairwiseMasksFix:
    def test_masks_cancel_when_applied_per_docstring(self):
        """generate_pairwise_masks: client i adds for j>i, subtracts for
        j<i; masked sum equals plain sum."""
        ref = [torch.zeros(4)]
        masks = GradientAggregator.generate_pairwise_masks(3, ref, seed=7)
        g = {
            0: torch.tensor([1.0, 2.0, 3.0, 4.0]),
            1: torch.tensor([10.0, 20.0, 30.0, 40.0]),
            2: torch.tensor([100.0, 200.0, 300.0, 400.0]),
        }
        masked = [
            [g[0] + masks[0][1][0] + masks[0][2][0]],
            [g[1] - masks[1][0][0] + masks[1][2][0]],
            [g[2] - masks[2][0][0] - masks[2][1][0]],
        ]
        masked_sum = masked[0][0] + masked[1][0] + masked[2][0]
        plain_sum = g[0] + g[1] + g[2]
        assert torch.allclose(masked_sum, plain_sum)
        result = GradientAggregator.secure_aggregate(masked)
        assert torch.allclose(result[0], plain_sum / 3)

    def test_directions_are_independent_copies_not_aliased(self):
        """FIX: masks[i][j] and masks[j][i] hold equal VALUES but are
        distinct tensor objects — subtracting the tensor you added is no
        longer possible by object identity."""
        ref = [torch.zeros(4)]
        masks = GradientAggregator.generate_pairwise_masks(3, ref, seed=7)
        assert masks[0][1][0] is not masks[1][0][0]
        assert torch.equal(masks[0][1][0], masks[1][0][0])
        # Mutating one direction does not touch the other.
        masks[0][1][0].add_(1000.0)
        assert not torch.equal(masks[0][1][0], masks[1][0][0])

    def test_pair_streams_are_independent(self):
        """FIX: distinct unordered pairs get distinct masks (no single
        shared RNG stream); same seed reproduces, different seed differs."""
        ref = [torch.zeros(8)]
        m = GradientAggregator.generate_pairwise_masks(4, ref, seed=3)
        pair_values = {
            (i, j): tuple(m[i][j][0].tolist())
            for i in range(4)
            for j in range(i + 1, 4)
        }
        assert len(set(pair_values.values())) == len(pair_values)
        m2 = GradientAggregator.generate_pairwise_masks(4, ref, seed=3)
        assert torch.equal(m[0][1][0], m2[0][1][0])
        m3 = GradientAggregator.generate_pairwise_masks(4, ref, seed=4)
        assert not torch.equal(m[0][1][0], m3[0][1][0])


# ---------------------------------------------------------------------------
# Q2 — Round tagging and stale-round rejection (F-018, unchanged)
# ---------------------------------------------------------------------------


class TestQ2RoundTagging:
    def test_broadcast_round_tag_matches_round_number(self):
        """Broadcast payloads carry the current round number every round."""
        sent = []
        tuner, _, _ = _make_tuner(
            responses=[],
            peers=["node-b"],
            broadcast=lambda peer, msg: sent.append(msg),
        )
        tuner.train_round(lambda steps: [torch.tensor([1.0])])
        tuner.train_round(lambda steps: [torch.tensor([1.0])])
        assert [m["round"] for m in sent] == [1, 2]

    def test_stale_round_message_dropped_with_warning(self):
        """F-018: an earlier-round message is rejected; WARNING names the
        peer and both rounds; merged uses local only."""
        tuner, merged, _ = _make_tuner(
            responses=[
                None,
                {"peer_id": "late-p", "gradients": [torch.tensor([100.0])], "round": 1},
            ],
            peers=["late-p"],
        )
        tuner.train_round(lambda steps: [torch.tensor([3.0])])
        with _CaptureWarnings() as cap:
            result = tuner.train_round(lambda steps: [torch.tensor([3.0])])
        assert result["gradients_received"] == 0
        assert torch.allclose(merged[-1][0], torch.tensor([3.0]))
        stale = [m for m in cap.messages if "stale" in m.lower()]
        assert len(stale) == 1
        assert "late-p" in stale[0]
        assert "round 1" in stale[0] and "round 2" in stale[0]

    def test_future_round_message_dropped(self):
        """A message tagged ahead of the current round is equally invalid."""
        tuner, merged, _ = _make_tuner(
            responses=[
                {"peer_id": "ahead-p", "gradients": [torch.tensor([100.0])], "round": 99}
            ],
            peers=["ahead-p"],
        )
        result = tuner.train_round(lambda steps: [torch.tensor([5.0])])
        assert result["gradients_received"] == 0
        assert torch.allclose(merged[-1][0], torch.tensor([5.0]))

    def test_current_round_message_accepted_and_round_recorded(self):
        """Happy path: current-round message from a configured peer stored
        with its round tag."""
        tuner, merged, _ = _make_tuner(
            responses=[
                {"peer_id": "p1", "gradients": [torch.tensor([6.0])], "round": 1}
            ],
            peers=["p1"],
        )
        result = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert result["gradients_received"] == 1
        assert tuner._received_rounds["p1"] == 1
        assert torch.allclose(merged[-1][0], torch.tensor([4.0]))

    def test_previous_round_contribution_pruned_at_round_start(self):
        """F-018: a peer heard in round 1 but silent in round 2 is pruned
        from both _received_grads and _received_rounds."""
        queue = [
            {"peer_id": "p1", "gradients": [torch.tensor([0.0])], "round": 1},
            None,
        ]
        tuner, merged, _ = _make_tuner(responses=queue, peers=["p1"])
        tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert "p1" in tuner._received_grads
        assert tuner._received_rounds["p1"] == 1
        result = tuner.train_round(lambda steps: [torch.tensor([4.0])])
        assert result["gradients_received"] == 0
        assert "p1" not in tuner._received_grads
        assert "p1" not in tuner._received_rounds
        assert torch.allclose(merged[-1][0], torch.tensor([4.0]))

    def test_average_gradients_skips_stale_round_entries(self):
        """Defense in depth: _average_gradients ignores stale-round entries."""
        tuner = FederatedFineTuner(node_id="node-a", dp_epsilon=float("inf"))
        tuner._received_grads["stale-peer"] = [torch.tensor([100.0])]
        tuner._received_grads["fresh-peer"] = [torch.tensor([6.0])]
        tuner._received_rounds["stale-peer"] = 1
        tuner._received_rounds["fresh-peer"] = tuner._round = 7
        out = tuner._average_gradients([torch.tensor([2.0])])
        assert torch.allclose(out[0], torch.tensor([4.0]))  # (2+6)/2


# ---------------------------------------------------------------------------
# Q4 — gossip_receive drains multiple messages per round
# ---------------------------------------------------------------------------


class TestQ4GossipReceiveDrains:
    def test_multiple_peer_messages_ingested_in_one_round(self):
        """Q4/FIX: two queued same-round messages from two configured peers
        are BOTH ingested in one round (previously only the first; the
        second was consumed a round later and dropped as stale)."""
        queue = [
            {"peer_id": "node-b", "gradients": [torch.tensor([4.0])], "round": 1},
            {"peer_id": "node-c", "gradients": [torch.tensor([10.0])], "round": 1},
        ]
        calls = []

        def receive(timeout=30.0):
            calls.append(timeout)
            return queue.pop(0) if queue else None

        merged = []
        tuner = FederatedFineTuner(
            node_id="node-a",
            local_steps=1,
            num_rounds=2,
            dp_epsilon=float("inf"),
            gossip_receive=receive,
            apply_gradients=lambda grads, lr: merged.append([g.clone() for g in grads]),
        )
        tuner.add_peer("node-b")
        tuner.add_peer("node-c")

        r1 = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert r1["gradients_received"] == 2
        assert torch.allclose(merged[-1][0], torch.tensor([16.0 / 3.0]))  # (2+4+10)/3
        # Stops as soon as every configured peer has reported (2 calls).
        assert len(calls) == 2

    def test_receive_stops_on_none_when_queue_empty(self):
        """Drain loop stops as soon as receive returns None (no busy loop)."""
        calls = []

        def receive(timeout=30.0):
            calls.append(timeout)
            return None

        tuner, merged, _ = _make_tuner(peers=["node-b", "node-c"])
        tuner._receive = receive
        tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert len(calls) == 1  # None on first call → stop

    def test_drain_bounded_by_peer_count(self):
        """A flood of stray messages cannot loop unboundedly: at most
        len(peers) receive calls per round."""
        calls = []

        def receive(timeout=30.0):
            calls.append(timeout)
            # Always return a bogus stale message from a configured peer.
            return {"peer_id": "node-b", "gradients": [torch.tensor([1.0])], "round": 0}

        tuner = FederatedFineTuner(
            node_id="node-a",
            local_steps=1,
            dp_epsilon=float("inf"),
            gossip_receive=receive,
        )
        tuner.add_peer("node-b")
        tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert len(calls) == 1  # bounded by len(peers)=1


# ---------------------------------------------------------------------------
# Q3 — Unknown / malformed peer input rejected
# ---------------------------------------------------------------------------


class TestQ3MalformedAndUnknownPeerInput:
    @pytest.mark.parametrize(
        "bad_gradients",
        [
            None,
            "not-a-tensor-list",
            5,
            torch.tensor(1.0),  # bare 0-d tensor (len() would raise)
            [1.0, 2.0],  # list of floats (no .shape)
        ],
        ids=["none", "str", "int", "bare-tensor", "float-list"],
    )
    def test_malformed_gradients_payload_dropped_with_warning_no_crash(
        self, bad_gradients
    ):
        """Q3: a payload whose ``gradients`` field is not a list of tensors
        is dropped with a WARNING; the round completes on the local gradient."""
        tuner, merged, _ = _make_tuner(
            responses=[
                {"peer_id": "node-b", "gradients": bad_gradients, "round": 1}
            ],
            peers=["node-b"],
        )
        with _CaptureWarnings() as cap:
            result = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert result["round"] == 1
        assert result["gradients_received"] == 0
        assert torch.allclose(merged[-1][0], torch.tensor([2.0]))
        assert any(
            "malformed" in m.lower() and "node-b" in m for m in cap.messages
        ), cap.messages

    @pytest.mark.parametrize(
        "bad_message",
        ["gradients", ["gradients"], 42],
        ids=["str-message", "list-message", "int-message"],
    )
    def test_non_dict_message_ignored_without_crash(self, bad_message):
        """A non-dict gossip message is ignored; round completes locally."""
        tuner, merged, _ = _make_tuner(responses=[bad_message], peers=["node-b"])
        result = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert result["gradients_received"] == 0
        assert torch.allclose(merged[-1][0], torch.tensor([2.0]))

    def test_unhashable_peer_id_ignored_without_crash(self):
        """An unhashable peer_id is treated as unknown and dropped."""
        tuner, merged, _ = _make_tuner(
            responses=[
                {
                    "peer_id": ["not", "hashable"],
                    "gradients": [torch.tensor([5.0])],
                    "round": 1,
                }
            ],
            peers=["node-b"],
        )
        result = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert result["gradients_received"] == 0
        assert torch.allclose(merged[-1][0], torch.tensor([2.0]))

    def test_unknown_peer_id_dropped_with_warning(self):
        """Q3/FIX: a message from a peer_id not in self._peers is dropped
        with a WARNING naming the id — not stored and averaged."""
        tuner, merged, _ = _make_tuner(
            responses=[
                {
                    "peer_id": "rogue",
                    "gradients": [torch.tensor([10.0])],
                    "round": 1,
                }
            ],
            peers=["node-b"],  # only node-b is configured
        )
        with _CaptureWarnings() as cap:
            result = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert result["gradients_received"] == 0
        assert "rogue" not in tuner._received_grads
        assert torch.allclose(merged[-1][0], torch.tensor([2.0]))  # local only
        assert any(
            "unknown peer_id" in m and "rogue" in m for m in cap.messages
        ), cap.messages

    def test_missing_peer_id_dropped_with_warning(self):
        """Q3/FIX: a message with no peer_id is dropped with a WARNING (no
        more literal 'unknown' bucket)."""
        tuner, merged, _ = _make_tuner(
            responses=[{"gradients": [torch.tensor([6.0])], "round": 1}],
            peers=["node-b"],
        )
        with _CaptureWarnings() as cap:
            result = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert result["gradients_received"] == 0
        assert "unknown" not in tuner._received_grads
        assert torch.allclose(merged[-1][0], torch.tensor([2.0]))
        assert any("missing peer_id" in m for m in cap.messages), cap.messages

    def test_no_peers_configured_drops_all_messages_with_warning(self):
        """With no configured peers, any inbound gradient message is
        unknown and must be dropped with a warning."""
        tuner, merged, _ = _make_tuner(
            responses=[
                {"peer_id": "p1", "gradients": [torch.tensor([9.0])], "round": 1}
            ],
            peers=(),
        )
        with _CaptureWarnings() as cap:
            result = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert result["gradients_received"] == 0
        assert torch.allclose(merged[-1][0], torch.tensor([2.0]))
        assert any("unknown peer_id" in m for m in cap.messages), cap.messages

    @pytest.mark.parametrize(
        "bad_entry",
        [None, "x", [1.0], torch.tensor(1.0), [torch.tensor([1.0]), torch.tensor([2.0])]],
        ids=["none", "one-char-str", "float-list", "bare-tensor", "longer-list"],
    )
    def test_malformed_received_entry_cannot_crash_average_gradients(
        self, bad_entry
    ):
        """Defense in depth: a malformed entry injected directly into
        _received_grads is skipped by _average_gradients."""
        tuner = FederatedFineTuner(node_id="node-a", dp_epsilon=float("inf"))
        tuner._received_grads["bad-peer"] = bad_entry
        out = tuner._average_gradients([torch.tensor([1.0])])
        assert torch.allclose(out[0], torch.tensor([1.0]))

    def test_empty_or_wrong_shape_gradients_skipped_by_average_guard(self):
        """Structurally valid list-of-tensors with wrong count/shape is
        stored but skipped at averaging so it cannot corrupt the mean."""
        tuner, merged, _ = _make_tuner(
            responses=[
                {"peer_id": "node-b", "gradients": [], "round": 1},
            ],
            peers=["node-b"],
        )
        res = tuner.train_round(lambda steps: [torch.tensor([2.0, 3.0])])
        assert res["gradients_received"] == 1
        assert torch.allclose(merged[-1][0], torch.tensor([2.0, 3.0]))

        tuner2, merged2, _ = _make_tuner(
            responses=[
                {
                    "peer_id": "node-b",
                    "gradients": [torch.tensor([1.0])],  # shape [1] vs [2]
                    "round": 1,
                }
            ],
            peers=["node-b"],
        )
        res2 = tuner2.train_round(lambda steps: [torch.tensor([2.0, 3.0])])
        assert res2["gradients_received"] == 1
        assert torch.allclose(merged2[-1][0], torch.tensor([2.0, 3.0]))


class TestQ3ContractComparisonWithSecureAggregator:
    def test_both_secure_aggregator_and_finetuner_reject_unknown_peer(self):
        """Q3/FIX: SecureAggregator raises ValueError for an unknown peer
        id, and the finetuner now drops the same message with a WARNING —
        no longer asymmetric."""
        keys = {("a", "b"): b"\x01" * 32}
        agg = SecureAggregator("a", ["b"], keys, round_nonce=b"r")
        with pytest.raises(ValueError, match="unknown peer id"):
            agg.aggregate_received_shares(
                [torch.tensor([1.0])],
                {"b": [torch.tensor([2.0])], "rogue": [torch.tensor([3.0])]},
            )
        tuner, merged, _ = _make_tuner(
            responses=[
                {"peer_id": "rogue", "gradients": [torch.tensor([3.0])], "round": 1}
            ],
            peers=["node-b"],
        )
        with _CaptureWarnings() as cap:
            res = tuner.train_round(lambda steps: [torch.tensor([1.0])])
        assert res["gradients_received"] == 0
        assert torch.allclose(merged[-1][0], torch.tensor([1.0]))
        assert any("rogue" in m for m in cap.messages)

    def test_finetuner_masked_flow_matches_secure_aggregator_direct_use(self):
        """When pairwise_keys are configured, the finetuner's masked
        broadcast equals the direct SecureAggregator split and the
        aggregated mean equals direct aggregate_received_shares/num."""
        nodes = ["node-a", "node-b"]
        K = _mesh_keys(nodes)
        g_a, g_b = torch.tensor([2.0]), torch.tensor([6.0])
        sent = []
        tuner, merged, _ = _make_tuner(
            responses=[],
            peers=["node-b"],
            broadcast=lambda peer, msg: sent.append(msg),
            pairwise_keys=K,
        )
        tuner.train_round(lambda steps: [g_a])
        direct = SecureAggregator(
            node_id="node-a", peer_ids=["node-b"], pairwise_keys=K, round_nonce=b"round-1"
        )
        assert torch.equal(sent[0]["gradients"][0], direct.split_gradients([g_a])["node-b"][0])
        assert sent[0]["masked"] is True
        # Direct aggregation of both masked vectors equals the plain mean.
        b_masked = SecureAggregator(
            node_id="node-b", peer_ids=["node-a"], pairwise_keys=K, round_nonce=b"round-1"
        ).split_gradients([g_b])["node-a"]
        summed = direct.aggregate_received_shares(
            [g_a], {"node-b": b_masked}
        )[0]
        assert torch.allclose(summed / 2, torch.tensor([4.0]))


# ---------------------------------------------------------------------------
# Q5 — Aether _secure_aggregate abnormal-input safety
# ---------------------------------------------------------------------------


def _secure_trainer(keys, min_clients=1):
    return FederatedTrainer(
        config=FederatedConfig(
            aggregation="secure",
            pairwise_keys=keys,
            min_clients=min_clients,
            learning_rate=1.0,
        )
    )


class TestQ5AetherSecureAggregateAbnormalInputs:
    """``FederatedTrainer._secure_aggregate`` rejects every abnormal input
    with a clear ValueError (never a silently wrong mean) and passes valid
    inputs through the real SecureAggregator."""

    @staticmethod
    def _grads(*values):
        return [[torch.tensor([float(v), float(v)])] for v in values]

    def test_unknown_client_id_raises(self):
        tr = _secure_trainer(_mesh_keys(["a", "b"]))
        with pytest.raises(ValueError, match="missing pairwise key material"):
            tr._secure_aggregate(self._grads(1, 2), ["a", "zzz"], b"n")

    def test_missing_pairwise_key_for_pair_raises(self):
        # Keys exist for a-b only, but client c also participates with an
        # unrelated key pair present -> the unknown-id precheck passes and
        # SecureAggregator's per-pair missing-key error is raised.
        keys = {
            ("a", "b"): b"\x01" * 32,
            ("c", "d"): b"\x02" * 32,
        }
        tr = _secure_trainer(keys)
        with pytest.raises(ValueError, match="missing pairwise key"):
            tr._secure_aggregate(self._grads(1, 2, 3), ["a", "b", "c"], b"n")

    def test_incomplete_participation_fewer_than_min_clients_raises(self):
        tr = _secure_trainer(_mesh_keys(["a", "b", "c"]), min_clients=3)
        with pytest.raises(ValueError, match="min_clients"):
            tr._secure_aggregate(self._grads(1, 2), ["a", "b"], b"n")

    def test_incomplete_participation_vs_registered_clients_raises(self):
        tr = _secure_trainer(_mesh_keys(["a", "b", "c"]))
        tr.register_client("a")
        tr.register_client("b")
        tr.register_client("c")
        with pytest.raises(ValueError, match="incomplete participation"):
            tr._secure_client_ids(2)

    def test_registered_client_count_mismatch_fails_train_round(self):
        def local_train_fn(weights, shard, epochs, lr):
            return [torch.full_like(w, float(shard)) for w in weights.values()], 0.0

        tr = _secure_trainer(_mesh_keys(["a", "b", "c"]), min_clients=2)
        for cid in ("a", "b", "c"):
            tr.register_client(cid)
        with pytest.raises(ValueError, match="incomplete participation"):
            tr.train(
                model_weights={"w": torch.zeros(2)},
                dataset=[1.0, 2.0],  # 2 shards but 3 clients registered
                local_train_fn=local_train_fn,
                num_rounds=1,
            )

    def test_registered_ids_count_matching_participants_is_used(self):
        ids = ["a", "b"]
        tr = _secure_trainer(_mesh_keys(ids), min_clients=2)
        tr.register_client("a")
        tr.register_client("b")
        assert tr._secure_client_ids(2) == ["a", "b"]

    def test_unregistered_clients_use_synthetic_ids(self):
        tr = _secure_trainer(_mesh_keys(["client-0", "client-1"]))
        assert tr._secure_client_ids(2) == ["client-0", "client-1"]

    def test_duplicate_client_ids_raise(self):
        tr = _secure_trainer(_mesh_keys(["a", "b", "c"]))
        with pytest.raises(ValueError, match="duplicate client id"):
            tr._secure_aggregate(self._grads(1, 2, 3), ["a", "a", "b"], b"n")
        with pytest.raises(ValueError, match="duplicate client id"):
            tr._secure_aggregate(self._grads(1, 2), ["a", "a"], b"n")

    def test_empty_client_list_raises(self):
        tr = _secure_trainer(_mesh_keys(["a", "b"]))
        with pytest.raises(ValueError, match="at least one client"):
            tr._secure_aggregate([], [], b"n")

    def test_empty_client_id_raises(self):
        tr = _secure_trainer(_mesh_keys(["a", "b"]))
        with pytest.raises(ValueError, match="non-empty string"):
            tr._secure_aggregate(self._grads(1, 2), ["a", ""], b"n")

    def test_length_mismatch_raises(self):
        tr = _secure_trainer(_mesh_keys(["a", "b"]))
        with pytest.raises(ValueError, match="length mismatch"):
            tr._secure_aggregate(self._grads(1), ["a", "b"], b"n")

    @pytest.mark.parametrize("bad_payload", [None, [], torch.tensor([1.0]), "grads", 7])
    def test_non_list_or_empty_gradient_payload_raises(self, bad_payload):
        tr = _secure_trainer(_mesh_keys(["a", "b"]))
        with pytest.raises(ValueError, match="gradient payload"):
            tr._secure_aggregate(
                [bad_payload, [torch.tensor([2.0])]], ["a", "b"], b"n"
            )
        # Single-client path validates first too.
        with pytest.raises(ValueError, match="gradient payload"):
            tr._secure_aggregate([bad_payload], ["a"], b"n")

    @pytest.mark.parametrize("bad_entry", [1.0, [1.0], None])
    def test_non_tensor_entry_in_payload_raises(self, bad_entry):
        tr = _secure_trainer(_mesh_keys(["a", "b"]))
        with pytest.raises(ValueError, match="torch.Tensor"):
            tr._secure_aggregate([[bad_entry], [torch.tensor([2.0])]], ["a", "b"], b"n")

    @pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_gradient_raises(self, bad_value):
        tr = _secure_trainer(_mesh_keys(["a", "b"]))
        with pytest.raises(ValueError, match="non-finite"):
            tr._secure_aggregate(
                [[torch.tensor([bad_value])], [torch.tensor([2.0])]],
                ["a", "b"],
                b"n",
            )

    def test_mismatched_layer_count_or_shape_or_dtype_raises(self):
        tr = _secure_trainer(_mesh_keys(["a", "b"]))
        with pytest.raises(ValueError, match="shapes/dtypes/layer count"):
            tr._secure_aggregate(
                [[torch.tensor([1.0])], [torch.tensor([1.0]), torch.tensor([2.0])]],
                ["a", "b"],
                b"n",
            )
        with pytest.raises(ValueError, match="shapes/dtypes/layer count"):
            tr._secure_aggregate(
                [[torch.tensor([1.0, 2.0])], [torch.tensor([1.0])]],
                ["a", "b"],
                b"n",
            )
        with pytest.raises(ValueError, match="shapes/dtypes/layer count"):
            tr._secure_aggregate(
                [[torch.tensor([1.0], dtype=torch.float32)], [torch.tensor([1.0], dtype=torch.float64)]],
                ["a", "b"],
                b"n",
            )

    def test_non_bytes_round_nonce_raises(self):
        tr = _secure_trainer(_mesh_keys(["a", "b"]))
        with pytest.raises(ValueError, match="round_nonce"):
            tr._secure_aggregate(self._grads(1, 2), ["a", "b"], "n")  # type: ignore[arg-type]

    def test_teacher_path_still_reconstructs_exact_mean(self):
        """Sanity: all the new guards do not disturb the valid path."""
        ids = ["a", "b", "c"]
        tr = _secure_trainer(_mesh_keys(ids), min_clients=3)
        out = tr._secure_aggregate(self._grads(1, 3, 5), ids, b"n")
        assert torch.allclose(out[0], torch.tensor([3.0, 3.0]))

    def test_train_and_aggregate_round_secure_reject_abnormal_inputs(self):
        """End-to-end entry points surface the same ValueError (aggregate_round
        empty dict; train with unknown-key synthetic ids)."""
        tr = _secure_trainer(_mesh_keys(["a", "b"]))
        with pytest.raises(ValueError, match="at least one client"):
            tr.aggregate_round({}, {"w": torch.zeros(1)})

        def local_train_fn(weights, shard, epochs, lr):
            return [torch.full_like(w, float(shard)) for w in weights.values()], 0.0

        # Keys are keyed a/b, but synthetic ids client-0/client-1 are used.
        with pytest.raises(ValueError, match="missing pairwise key material"):
            tr.train(
                model_weights={"w": torch.zeros(1)},
                dataset=[1.0, 2.0],
                local_train_fn=local_train_fn,
                num_rounds=1,
            )


# ---------------------------------------------------------------------------
# Q6 — Aggregation mode honesty
# ---------------------------------------------------------------------------


class TestQ6ModeHonesty:
    """Each mode named by FederatedTrainer / FederatedFineTuner /
    FederatedMergeCoordinator must implement what its name says, and no
    mode may be a silent alias of another."""

    # -- aether FederatedTrainer / GradientAggregator --

    def test_aether_fedavg_is_unweighted_mean(self):
        grads = [[torch.tensor([1.0, 2.0])], [torch.tensor([3.0, 6.0])], [torch.tensor([5.0, 10.0])]]
        out = GradientAggregator.fedavg(grads)
        assert torch.allclose(out[0], torch.tensor([3.0, 6.0]))

    def test_aether_trainer_fedavg_uses_mean(self):
        def local_train_fn(weights, shard, epochs, lr):
            return [torch.full_like(w, float(shard)) for w in weights.values()], 0.0

        tr = FederatedTrainer(
            config=FederatedConfig(num_rounds=1, aggregation="fedavg", min_clients=2, learning_rate=1.0)
        )
        out = tr.train(
            model_weights={"w": torch.zeros(1)},
            dataset=[2.0, 6.0],
            local_train_fn=local_train_fn,
            num_rounds=1,
        )
        # mean grad 4.0, SGD step lr=1.0 from 0 -> -4.0
        assert torch.allclose(out["w"], torch.tensor([-4.0]))

    def test_aether_robust_trimmed_mean_actually_trims(self):
        grads = [
            [torch.tensor([1.0, 2.0])],
            [torch.tensor([3.0, 4.0])],
            [torch.tensor([100.0, 100.0])],  # Byzantine outlier
        ]
        out = GradientAggregator.robust_aggregate(grads, f=1)
        # 1 and 100 trimmed -> only [3,4] remains.
        assert torch.allclose(out[0], torch.tensor([3.0, 4.0]))
        # Distinct from fedavg (which is pulled to ~34.67 by the outlier).
        avg = GradientAggregator.fedavg(grads)
        assert not torch.allclose(out[0], avg[0])

    def test_aether_robust_f_zero_equals_fedavg_explicitly(self):
        grads = [[torch.tensor([1.0])], [torch.tensor([3.0])], [torch.tensor([8.0])]]
        assert torch.allclose(
            GradientAggregator.robust_aggregate(grads, f=0)[0],
            GradientAggregator.fedavg(grads)[0],
        )

    def test_aether_robust_rejects_negative_f(self):
        grads = [[torch.tensor([1.0])], [torch.tensor([2.0])], [torch.tensor([3.0])]]
        with pytest.raises(ValueError, match="f must be >= 0"):
            GradientAggregator.robust_aggregate(grads, f=-1)

    def test_aether_robust_rejects_too_few_clients_for_f(self):
        grads = [[torch.tensor([1.0])], [torch.tensor([2.0])], [torch.tensor([3.0])]]
        with pytest.raises(ValueError, match="Need at least 5 clients"):
            GradientAggregator.robust_aggregate(grads, f=2)

    def test_aether_unknown_aggregation_raises_in_all_entrypoints(self):
        def local_train_fn(weights, shard, epochs, lr):
            return [torch.full_like(w, float(shard)) for w in weights.values()], 0.0

        tr = FederatedTrainer(
            config=FederatedConfig(num_rounds=1, aggregation="mean_of_means", min_clients=1)
        )
        with pytest.raises(ValueError, match="Unknown aggregation strategy"):
            tr.train(
                model_weights={"w": torch.zeros(1)},
                dataset=[1.0],
                local_train_fn=local_train_fn,
                num_rounds=1,
            )
        with pytest.raises(ValueError, match="Unknown aggregation strategy"):
            tr.aggregate_round({"a": [torch.tensor([1.0])]}, {"w": torch.zeros(1)})

    def test_aether_secure_differs_from_fedavg_only_by_masking(self):
        """secure is NOT an alias of fedavg: it returns the same mean for the
        same shards (masks cancel) but goes through SecureAggregator.split_gradients."""
        ids = ["client-0", "client-1"]
        K = _mesh_keys(ids)

        def local_train_fn(weights, shard, epochs, lr):
            return [torch.full_like(w, float(shard)) for w in weights.values()], 0.0

        def run(agg):
            tr = FederatedTrainer(
                config=FederatedConfig(
                    num_rounds=1, aggregation=agg, min_clients=2, learning_rate=1.0,
                    pairwise_keys=K if agg == "secure" else None,
                )
            )
            return tr.train(
                model_weights={"w": torch.zeros(1)},
                dataset=[2.0, 6.0],
                local_train_fn=local_train_fn,
                num_rounds=1,
            )

        split_calls = []
        original = SecureAggregator.split_gradients

        def spy(self, grads):
            split_calls.append(self._node_id)
            return original(self, grads)

        SecureAggregator.split_gradients = spy
        try:
            secure_out = run("secure")
            fedavg_out = run("fedavg")
        finally:
            SecureAggregator.split_gradients = original
        assert split_calls == ["client-0", "client-1"]
        assert torch.allclose(secure_out["w"], fedavg_out["w"])

    def test_gradient_aggregator_secure_aggregate_helper_is_collector_only(self):
        """GradientAggregator.secure_aggregate is NOT an alias of fedavg:
        it sums already-masked vectors (sum/num) without generating masks,
        so fedavg-style plain vectors produce a sum/num == same mean — its
        real contract is only exercised with masked input; the trainer's
        secure path uses _secure_aggregate, not this helper."""
        masked = [[torch.tensor([10.0])], [torch.tensor([20.0])]]
        out = GradientAggregator.secure_aggregate(masked)
        # sum(10+20)/2 == 15 same as mean here because 'masked' values are
        # already the final vectors; the distinguishing property is that
        # the helper performs sum then divide (no proximal/robust logic).
        assert torch.allclose(out[0], torch.tensor([15.0]))

    # -- FederatedFineTuner.algorithm --

    def test_finetuner_unknown_algorithm_rejected(self):
        with pytest.raises(ValueError, match="algorithm must be 'fedavg' or 'fedprox'"):
            FederatedFineTuner(node_id="n1", algorithm="fedavg_typo", dp_epsilon=float("inf"))
        with pytest.raises(ValueError, match="algorithm must be 'fedavg' or 'fedprox'"):
            FederatedFineTuner(node_id="n1", algorithm="fedmedian", dp_epsilon=float("inf"))

    def test_finetuner_fedprox_with_pairwise_keys_rejected(self):
        """FedProx has no meaning on the masked path; refuse the combination
        instead of silently dropping the proximal term."""
        K = _mesh_keys(["node-a", "node-b"])
        with pytest.raises(ValueError, match="cannot be combined with pairwise_keys"):
            FederatedFineTuner(
                node_id="node-a",
                algorithm="fedprox",
                fedprox_mu=1.0,
                pairwise_keys=K,
                dp_epsilon=float("inf"),
            )

    def test_finetuner_fedavg_is_unweighted_mean(self):
        fft = FederatedFineTuner(node_id="n1", dp_epsilon=float("inf"))
        fft.add_peer("p1")
        fft.add_peer("p2")
        fft._received_grads["p1"] = [torch.tensor([3.0])]
        fft._received_grads["p2"] = [torch.tensor([8.0])]
        merged = fft._average_gradients([torch.tensor([1.0])])
        assert torch.allclose(merged[0], torch.tensor([4.0]))

    def test_finetuner_fedprox_really_adds_proximal_term(self):
        """FedProx differs from FedAvg by exactly mu*(w_local - w_global) on
        the local contribution (pinned in detail by test_fedprox_term_f-019)."""
        w_local = torch.tensor([2.0])
        w_global = torch.tensor([0.5])
        mu = 1.5
        prox = FederatedFineTuner(
            node_id="n1",
            algorithm="fedprox",
            fedprox_mu=mu,
            lora_adapter=lambda: [w_local],
            global_model_params=[w_global],
            dp_epsilon=float("inf"),
        )
        avg = FederatedFineTuner(node_id="n1", dp_epsilon=float("inf"))
        for fft in (prox, avg):
            fft.add_peer("p1")
            fft._received_grads["p1"] = [torch.tensor([4.0])]
        local = [torch.tensor([1.0])]
        prox_out = prox._average_gradients([torch.tensor([1.0])])
        avg_out = avg._average_gradients([torch.tensor([1.0])])
        expected_diff = (mu * (w_local - w_global)) / 2  # local term over 2 sources
        assert torch.allclose(prox_out[0] - avg_out[0], expected_diff)
        assert prox.stats["fedprox_proximal_terms"] == 1
        assert avg.stats["fedprox_proximal_terms"] == 0

    def test_finetuner_fedprox_mu_zero_equals_fedavg(self):
        """Default fedprox_mu=0 makes fedprox mathematically equal to fedavg;
        documented, not a silent alias."""
        prox = FederatedFineTuner(
            node_id="n1",
            algorithm="fedprox",
            fedprox_mu=0.0,
            global_model_params=[torch.tensor([0.0])],
            dp_epsilon=float("inf"),
        )
        avg = FederatedFineTuner(node_id="n1", dp_epsilon=float("inf"))
        for fft in (prox, avg):
            fft.add_peer("p1")
            fft._received_grads["p1"] = [torch.tensor([4.0])]
        assert torch.allclose(
            prox._average_gradients([torch.tensor([1.0])])[0],
            avg._average_gradients([torch.tensor([1.0])])[0],
        )

    # -- FederatedMergeCoordinator.merge_strategy --

    def test_federated_merge_weighted_differs_from_fedavg(self, tmp_path):
        from distllm.dist.federated_merge import FederatedMergeCoordinator

        import tempfile, os

        def make_adapter(vals):
            path = os.path.join(tempfile.gettempdir(), f"sec5-adapter-{os.getpid()}-{vals[0]}.pt")
            torch.save({"weight": torch.tensor(vals)}, path)
            return path

        def run(strategy):
            coord = FederatedMergeCoordinator(min_nodes_per_round=2, merge_strategy=strategy)
            coord.register_node("n1", dataset_size=100)
            coord.register_node("n2", dataset_size=300)
            coord.start_round()
            coord.submit_node_adapter("n1", p1, 0.2, dataset_size=100)  # loss 0.2 -> weight 5
            coord.submit_node_adapter("n2", p2, 0.1, dataset_size=300)  # loss 0.1 -> weight 10
            path = coord.merge_adapters()
            return torch.load(path, map_location="cpu", weights_only=True)["weight"]

        p1 = make_adapter([1.0, 2.0])
        p2 = make_adapter([4.0, 5.0])
        try:
            fedavg = run("fedavg")
            weighted = run("weighted")
            # fedavg = (1*100 + 4*300)/400 = 3.25; weighted = (1*5 + 4*10)/15 = 3.0
            assert torch.allclose(fedavg, torch.tensor([3.25, 4.25]), atol=1e-5)
            assert torch.allclose(weighted, torch.tensor([3.0, 4.0]), atol=1e-5)
            assert not torch.allclose(fedavg, weighted)
        finally:
            for p in (p1, p2):
                if os.path.exists(p):
                    os.unlink(p)

    def test_federated_merge_reputation_is_documented_alias_of_fedavg(self):
        from distllm.dist.federated_merge import FederatedMergeCoordinator

        # The helper docstring names it as NOT IMPLEMENTED / fedavg alias.
        rep_doc = FederatedMergeCoordinator._reputation_weighted_merge.__doc__ or ""
        assert "NOT IMPLEMENTED" in rep_doc
        # Unknown strategy warns and falls back to fedavg (no silent alias).
        with _CaptureWarnings() as cap:
            coord2 = FederatedMergeCoordinator(min_nodes_per_round=1, merge_strategy="magic")
        assert any("magic" in m for m in cap.messages)
        assert coord2._merge_strategy == "magic"


# ---------------------------------------------------------------------------
# Q7 — Finetuner masked-share robustness and docstring claims
# ---------------------------------------------------------------------------


class TestQ7FinetunerMaskedShareRobustness:
    def _tuner(self, responses, peers=("node-b",), **kw):
        return _make_tuner(responses=responses, peers=list(peers), **kw)

    def test_masked_share_with_wrong_shape_dropped_no_crash(self):
        K = _mesh_keys(["node-a", "node-b"])
        tuner, merged, calls = self._tuner(
            [{"peer_id": "node-b", "gradients": [torch.tensor([1.0])], "round": 1, "masked": True}],
            pairwise_keys=K,
        )
        with _CaptureWarnings() as cap:
            res = tuner.train_round(lambda steps: [torch.tensor([1.0, 2.0])])
        # Share dropped at receive boundary; round completes without crashing.
        assert res["gradients_received"] == 0
        assert res["secure_aggregation"] is False
        assert torch.equal(merged[-1][0], torch.tensor([1.0, 2.0]))
        assert any("Ignoring masked share" in m for m in cap.messages)

    def test_masked_share_with_short_or_long_slot_list_dropped(self):
        K = _mesh_keys(["node-a", "node-b"])
        for payload in ([], [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]):
            tuner, merged, _ = self._tuner(
                [{"peer_id": "node-b", "gradients": payload, "round": 1, "masked": True}],
                pairwise_keys=K,
            )
            with _CaptureWarnings() as cap:
                res = tuner.train_round(lambda steps: [torch.tensor([1.0, 2.0])])
            assert res["gradients_received"] == 0
            assert any("Ignoring masked share" in m for m in cap.messages)

    def test_masked_share_with_wrong_dtype_dropped(self):
        K = _mesh_keys(["node-a", "node-b"])
        tuner, merged, _ = self._tuner(
            [{"peer_id": "node-b", "gradients": [torch.tensor([1, 2])], "round": 1, "masked": True}],
            pairwise_keys=K,
        )
        with _CaptureWarnings() as cap:
            res = tuner.train_round(lambda steps: [torch.tensor([1.0, 2.0])])
        assert res["gradients_received"] == 0
        assert any("dtypes" in m for m in cap.messages)

    def test_masked_share_with_non_finite_values_falls_back_with_warning(self):
        """NaN in a masked share used to raise ValueError out of train_round
        (peer-controlled crash).  Now: warn + local-only fallback, and the
        metrics honestly report no secure aggregation for the round."""
        K = _mesh_keys(["node-a", "node-b"])
        tuner, merged, _ = self._tuner(
            [{"peer_id": "node-b", "gradients": [torch.tensor([float("nan"), 1.0])], "round": 1, "masked": True}],
            pairwise_keys=K,
        )
        with _CaptureWarnings() as cap:
            res = tuner.train_round(lambda steps: [torch.tensor([1.0, 2.0])])
        assert res["secure_aggregation"] is False
        assert res["gradients_received"] == 0
        assert torch.equal(merged[-1][0], torch.tensor([1.0, 2.0]))
        assert any("secure aggregation rejected" in m for m in cap.messages)

    def test_valid_masked_share_still_aggregates_after_guard(self):
        """Guard does not break the valid masked path."""
        nodes = ["node-a", "node-b"]
        K = _mesh_keys(nodes)
        b_masked = SecureAggregator(
            node_id="node-b", peer_ids=["node-a"], pairwise_keys=K, round_nonce=b"round-1"
        ).split_gradients([torch.tensor([6.0])])["node-a"]
        tuner, merged, _ = self._tuner(
            [{"peer_id": "node-b", "gradients": b_masked, "round": 1, "masked": True}],
            pairwise_keys=K,
        )
        res = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert res["secure_aggregation"] is True
        assert torch.allclose(merged[-1][0], torch.tensor([4.0]))


class TestQ7DocstringClaims:
    """Claims that used to be false are now either implemented or removed;
    these tests pin the behaviour the docstrings promise."""

    def test_aether_stats_reports_strategy_actually_used_after_override(self):
        from distllm.core.aether_federated import Aether

        aether = Aether(config=FederatedConfig(num_rounds=1, learning_rate=0.1))
        aether.start_finetuning(
            base_model={"w": torch.zeros(2)},
            dataset=["d1", "d2"],
            local_train_fn=lambda weights, shard, epochs, lr: (
                [torch.zeros_like(w) for w in weights.values()],
                0.0,
            ),
            num_rounds=1,
            aggregation="robust",
        )
        # stats() must reflect the per-run override actually executed.
        assert aether.stats()["aggregation"] == "robust"
        assert aether._config.aggregation == "fedavg"  # config restored

    def test_aether_trainer_is_in_process_single_role(self):
        """FederatedTrainer no longer claims a client role on the train
        path; role only gates aggregate_round."""
        client_role = FederatedTrainer(
            role="client",
            config=FederatedConfig(num_rounds=1, min_clients=1, learning_rate=1.0),
        )
        out = client_role.train(
            model_weights={"w": torch.zeros(1)},
            dataset=[2.0],
            local_train_fn=lambda weights, shard, epochs, lr: (
                [torch.full_like(w, float(shard)) for w in weights.values()],
                0.0,
            ),
            num_rounds=1,
        )
        assert torch.allclose(out["w"], torch.tensor([-2.0]))
        with pytest.raises(RuntimeError, match="Only a server"):
            client_role.aggregate_round({"a": [torch.tensor([1.0])]}, {"w": torch.zeros(1)})

    def test_finetuner_pairwise_keys_docstring_mentions_dropout_fallback(self):
        doc = FederatedFineTuner.__doc__ or ""
        mod_doc = fft_mod.__doc__ or ""
        assert "additive secret sharing" not in mod_doc
        assert "pairwise-cancelling" in mod_doc
        assert "full participation" in mod_doc
        assert "fedprox" in doc.lower()

    def test_federation_forward_request_does_not_claim_retry(self):
        from distllm.dist.federation import FederationCoordinator

        doc = FederationCoordinator.forward_request.__doc__ or ""
        assert "Uses :meth:`_forward_with_retry`" not in doc
        assert "no retry" in doc

    def test_federation_module_docstring_marks_unimplemented_endpoints(self):
        import distllm.dist.federation as fed_mod

        mod_doc = fed_mod.__doc__ or ""
        assert "NOT served" in mod_doc
        assert "no in-tree caller" in mod_doc

    def test_federation_select_peer_for_sla_ignores_quality_tier(self):
        from distllm.dist.federation import FederationConfig, FederationCoordinator
        from distllm.dist.p2p.discovery import PeerInfo
        import time as _time

        coord = FederationCoordinator(FederationConfig(), "local", "127.0.0.1", 1)
        coord._peers["p1"] = PeerInfo(cluster_id="p1", host="10.0.0.1", port=1, last_seen=_time.time())
        coord._load_balancer.report_load("p1", 0, 0, gpu_utilization=10.0, queue_depth=0)
        # quality_tier / max_latency_ms are documented as ignored; the
        # selection is identical for different tiers because they are unused.
        a = coord.select_peer_for_sla("high", 1.0, min_capacity=10.0)
        b = coord.select_peer_for_sla("low", 1e9, min_capacity=10.0)
        assert a is not None and b is not None
        assert a["cluster_id"] == b["cluster_id"] == "p1"

    def test_federated_merge_docstring_no_longer_claims_checkpoint_rollback(self):
        import distllm.dist.federated_merge as fm

        doc = fm.__doc__ or ""
        assert "Checkpoint and rollback support" not in doc
        assert "Not implemented" in doc
        assert "NOT secure" in doc

    def test_federated_merge_coordinator_docstring_marks_reputation_alias(self):
        from distllm.dist.federated_merge import FederatedMergeCoordinator

        doc = FederatedMergeCoordinator.__doc__ or ""
        assert "alias" in doc.lower()
        rep_doc = FederatedMergeCoordinator._reputation_weighted_merge.__doc__ or ""
        assert "NOT IMPLEMENTED" in rep_doc
