"""SEC-5 integration audit: FederatedFineTuner / Aether vs SecureAggregator.

Audit questions answered by this file:

Q1. Does the finetuner actually instantiate/use ``SecureAggregator``
    (``split_gradients`` / ``aggregate_received_shares``) with real pairwise
    keys — or is the mask path dead/partial code?
    NO.  ``federated_finetuner.py`` never imports or instantiates
    ``SecureAggregator``; its docstring line 25 points at federated_merge.py
    but nothing wires it.  ``train_round`` broadcasts RAW local gradients
    ``{"gradients": local_grads, "round": N}`` and ``_average_gradients``
    computes a plain arithmetic mean.  Aether's ``GradientAggregator`` has
    its own unrelated ``secure_aggregate`` (assumes caller-masked input,
    computes the mean) and ``generate_pairwise_masks`` (a single seeded RNG
    helper with no production caller).  ``FederatedTrainer``'s
    ``aggregation="secure"`` passes raw client gradients straight to
    ``secure_aggregate`` and is numerically identical to fedavg — a no-op
    security claim.

Q2. Round tagging / stale-round rejection (audit F-018).
    Broadcast payloads carry ``round`` (``federated_finetuner.py:404``);
    the receive path drops any message whose round != the current round
    with a WARNING (``:414-428``); ``_received_rounds`` is pruned at round
    start (``:380-387``) and ``_average_gradients`` skips stale entries
    (``:476-478``).  Verified below.

Q3. Unknown/malformed peer input.
    There is NO path from finetuner peer ids into the hardened
    ``SecureAggregator`` (it is never constructed here), so its new
    ``ValueError`` paths are unreachable from this module.  In the
    finetuner's own receive path the peer-supplied ``peer_id`` is NOT
    checked against ``self._peers``: an unknown id is accepted and
    averaged (GAP — differs from SecureAggregator's reject-unknown rule).
    Malformed ``gradients`` payloads used to crash ``train_round`` in
    ``_average_gradients`` (TypeError / AttributeError raised outside the
    receive try-block); they are now dropped with a WARNING at the receive
    boundary and the averaging guard is type-safe (minimal crash fix).
"""

from __future__ import annotations

import inspect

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


def _make_tuner(
    responses=(),
    *,
    peers=(),
    local_steps=1,
    num_rounds=10,
    algorithm="fedavg",
    broadcast=None,
):
    """Build a tuner whose gossip_receive pops one queued message per round.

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
        node_id="node-a",
        local_steps=local_steps,
        num_rounds=num_rounds,
        dp_epsilon=float("inf"),  # deterministic: no clip/noise
        algorithm=algorithm,
        gossip_broadcast=broadcast,
        gossip_receive=receive,
        apply_gradients=apply_gradients,
    )
    for peer in peers:
        tuner.add_peer(peer)
    return tuner, merged_history, receive_calls


# ---------------------------------------------------------------------------
# Q1 — Does the finetuner use SecureAggregator? (No: mask path dead/partial)
# ---------------------------------------------------------------------------


class TestQ1FinetunerDoesNotUseSecureAggregator:
    def test_finetuner_module_never_references_secure_aggregator(self):
        """Q1: the finetuner does not import/instantiate SecureAggregator.

        Its docstring line 25 mentions 'Secure aggregation via additive
        secret sharing (see federated_merge.py)', but no code path imports
        federated_merge or calls split_gradients/aggregate_received_shares.
        """
        src = inspect.getsource(fft_mod)
        assert "SecureAggregator" not in src
        assert "split_gradients" not in src
        assert "aggregate_received_shares" not in src
        assert "from distllm.dist.federated_merge" not in src
        assert "import federated_merge" not in src
        assert not hasattr(fft_mod, "SecureAggregator")

    def test_aether_module_never_references_secure_aggregator(self):
        """Q1: Aether's federated module has its own secure_aggregate helper
        but never imports SecureAggregator or federated_merge."""
        src = inspect.getsource(aether_mod)
        assert "SecureAggregator" not in src
        assert "federated_merge" not in src

    def test_broadcast_payload_is_raw_gradients_with_round_tag(self):
        """Q1: what leaves the node is the raw local gradient — there is no
        mask.  Payload has exactly {'gradients', 'round'} and gradient
        values equal the local gradient bit-for-bit."""
        sent = []
        tuner, merged, _ = _make_tuner(
            responses=[],
            peers=["node-b", "node-c"],
            broadcast=lambda peer, msg: sent.append((peer, msg)),
        )
        local = torch.tensor([2.0, -4.0])
        tuner.train_round(lambda steps: [local])
        assert {peer for peer, _ in sent} == {"node-b", "node-c"}
        for peer, msg in sent:
            assert set(msg.keys()) == {"gradients", "round"}
            assert msg["round"] == 1
            # Raw, unmasked: identical to the local gradient.
            assert torch.equal(msg["gradients"][0], torch.tensor([2.0, -4.0]))
        # Merged (applied) gradient is the plain local gradient too.
        assert torch.equal(merged[-1][0], local)

    def test_single_peer_round_averages_plain_gradients(self):
        """Q1: 2-party round → plain arithmetic mean of raw gradients."""
        tuner, merged, _ = _make_tuner(
            responses=[
                {"peer_id": "node-b", "gradients": [torch.tensor([6.0])], "round": 1}
            ],
            peers=["node-b"],
        )
        res = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert res["gradients_received"] == 1
        assert torch.allclose(merged[-1][0], torch.tensor([4.0]))  # (2+6)/2

    def test_three_party_round_averages_plain_gradients(self):
        """Q1: 3-party round (local + 2 peers) → plain mean (2+4+10)/3.

        gossip_receive delivers one message per round, so the second peer's
        contribution is seeded into the F-018 bookkeeping for the current
        round (stored round == 1) to exercise the 3-way averaging path.
        """
        tuner, merged, _ = _make_tuner(
            responses=[
                {"peer_id": "node-b", "gradients": [torch.tensor([4.0])], "round": 1}
            ],
            peers=["node-b", "node-c"],
        )
        tuner._received_grads["node-c"] = [torch.tensor([10.0])]
        tuner._received_rounds["node-c"] = 1  # current round after increment
        res = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert res["gradients_received"] == 2
        assert torch.allclose(merged[-1][0], torch.tensor([16.0 / 3.0]))

    def test_gossip_receive_is_called_once_per_round_gap(self):
        """GAP (fan-in): gossip_receive is invoked exactly once per round
        (single ``self._receive(timeout=30.0)`` call), so with 2+ peers only
        ONE peer message is ingested per round through the public callback.
        A second queued same-round message is consumed a round later and
        dropped as stale by the F-018 guard — its contribution is lost.
        No crash; pinned as the current receive contract."""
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
        assert len(calls) == 1  # exactly one receive call for the round
        assert r1["gradients_received"] == 1
        assert torch.allclose(merged[-1][0], torch.tensor([3.0]))  # (2+4)/2; no c

        with _CaptureWarnings() as cap:
            r2 = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert len(calls) == 2
        assert r2["gradients_received"] == 0
        assert torch.allclose(merged[-1][0], torch.tensor([2.0]))  # local only
        assert any("stale" in m.lower() and "node-c" in m for m in cap.messages)


class TestQ1AetherSecureStrategy:
    @staticmethod
    def _run_trainer(aggregation: str):
        seen_grads = []

        def local_train_fn(weights, shard, epochs, lr):
            grads = [torch.full_like(w, float(shard)) for w in weights.values()]
            seen_grads.append(grads)
            return grads, 0.0

        trainer = FederatedTrainer(
            role="server",
            config=FederatedConfig(
                num_rounds=1,
                aggregation=aggregation,
                min_clients=2,
                learning_rate=1.0,
            ),
        )
        out = trainer.train(
            model_weights={"w": torch.zeros(2)},
            dataset=[1.0, 3.0],
            local_train_fn=local_train_fn,
            num_rounds=1,
        )
        return out, len(seen_grads)

    def test_aether_secure_strategy_is_identical_to_fedavg(self):
        """Q1/GAP: FederatedTrainer(aggregation='secure') passes RAW client
        gradients to GradientAggregator.secure_aggregate, which just returns
        the mean — numerically identical to fedavg.  No masking happens."""
        out_secure, n_secure = self._run_trainer("secure")
        out_fedavg, _ = self._run_trainer("fedavg")
        assert torch.equal(out_secure["w"], out_fedavg["w"])
        assert torch.allclose(out_secure["w"], torch.tensor([-2.0, -2.0]))
        assert n_secure == 2  # both clients' raw grads handed to aggregator

    def test_aether_secure_strategy_never_calls_generate_pairwise_masks(self):
        """Q1/GAP: generate_pairwise_masks has no production caller; the
        'secure' strategy completes without ever invoking it."""
        calls = []
        original = GradientAggregator.__dict__["generate_pairwise_masks"]

        def spy(*args, **kwargs):
            calls.append((args, kwargs))
            return original.__func__(*args, **kwargs)

        GradientAggregator.generate_pairwise_masks = staticmethod(spy)
        try:
            out, _ = self._run_trainer("secure")
        finally:
            GradientAggregator.generate_pairwise_masks = original
        assert calls == []
        assert torch.allclose(out["w"], torch.tensor([-2.0, -2.0]))

    def test_generate_pairwise_masks_cancel_when_applied_per_docstring(self):
        """The dead helper's own contract: masks[i][j] is shared (aliased)
        with masks[j][i]; client i adds for j>i, subtracts for j<i; the sum
        of masked gradients equals the sum of plain gradients."""
        ref = [torch.zeros(4)]
        masks = GradientAggregator.generate_pairwise_masks(3, ref, seed=7)
        assert masks[0][1] is masks[1][0]  # shared tensor list (aliased)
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

    def test_generate_pairwise_masks_use_public_seed_gap(self):
        """GAP (security): masks come from one torch.Generator seeded with the
        public ``seed`` argument (default 0), so any party can regenerate
        every 'secret' pairwise mask; the helper is also unused by the
        trainer.  Pinned: same default seed → bit-identical masks."""
        ref = [torch.zeros(2)]
        a = GradientAggregator.generate_pairwise_masks(3, ref)
        b = GradientAggregator.generate_pairwise_masks(3, ref)
        assert torch.equal(a[0][1][0], b[0][1][0])


# ---------------------------------------------------------------------------
# Q2 — Round tagging and stale-round rejection (F-018)
# ---------------------------------------------------------------------------


class TestQ2RoundTagging:
    def test_broadcast_round_tag_matches_round_number(self):
        """Broadcast payloads carry the current round number on every round."""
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
        """Q2/F-018: a message tagged with an earlier round is rejected; a
        WARNING names the peer and both rounds; merged uses local only."""
        tuner, merged, _ = _make_tuner(
            responses=[
                None,
                {"peer_id": "late-p", "gradients": [torch.tensor([100.0])], "round": 1},
            ],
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
            ]
        )
        result = tuner.train_round(lambda steps: [torch.tensor([5.0])])
        assert result["gradients_received"] == 0
        assert torch.allclose(merged[-1][0], torch.tensor([5.0]))

    def test_current_round_message_accepted_and_round_recorded(self):
        """Happy path: current-round message is stored with its round tag."""
        tuner, merged, _ = _make_tuner(
            responses=[
                {"peer_id": "p1", "gradients": [torch.tensor([6.0])], "round": 1}
            ]
        )
        result = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert result["gradients_received"] == 1
        assert tuner._received_rounds["p1"] == 1
        assert torch.allclose(merged[-1][0], torch.tensor([4.0]))

    def test_previous_round_contribution_pruned_at_round_start(self):
        """Q2/F-018: a peer heard in round 1 but silent in round 2 is pruned
        from both _received_grads and _received_rounds; round 2 uses local."""
        queue = [
            {"peer_id": "p1", "gradients": [torch.tensor([0.0])], "round": 1},
            None,
        ]
        tuner, merged, _ = _make_tuner(responses=queue)
        tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert "p1" in tuner._received_grads
        assert tuner._received_rounds["p1"] == 1
        result = tuner.train_round(lambda steps: [torch.tensor([4.0])])
        assert result["gradients_received"] == 0
        assert "p1" not in tuner._received_grads
        assert "p1" not in tuner._received_rounds
        assert torch.allclose(merged[-1][0], torch.tensor([4.0]))

    def test_average_gradients_skips_stale_round_entries(self):
        """Defense in depth: _average_gradients ignores entries whose stored
        round != current round even if they linger in _received_grads."""
        tuner = FederatedFineTuner(node_id="node-a", dp_epsilon=float("inf"))
        tuner._received_grads["stale-peer"] = [torch.tensor([100.0])]
        tuner._received_grads["fresh-peer"] = [torch.tensor([6.0])]
        tuner._received_rounds["stale-peer"] = 1
        tuner._received_rounds["fresh-peer"] = tuner._round = 7
        out = tuner._average_gradients([torch.tensor([2.0])])
        assert torch.allclose(out[0], torch.tensor([4.0]))  # (2+6)/2


# ---------------------------------------------------------------------------
# Q3 — Unknown/malformed peer input (no crash; unknown id GAP)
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
        """Q3 CRASH BUG (fixed): a peer message whose ``gradients`` field is
        not a list of tensors used to crash train_round in _average_gradients
        (raised outside the receive try-block).  Now dropped with a WARNING,
        the round completes with the local gradient only."""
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
        """Q3: a non-dict gossip message is ignored (existing try/except)
        and the round completes on local gradients."""
        tuner, merged, _ = _make_tuner(responses=[bad_message], peers=["node-b"])
        result = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert result["gradients_received"] == 0
        assert torch.allclose(merged[-1][0], torch.tensor([2.0]))

    def test_unhashable_peer_id_ignored_without_crash(self):
        """Q3: an unhashable peer_id cannot be stored; the exception is
        swallowed by the receive try-block and the round completes."""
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

    def test_unknown_peer_id_accepted_and_averaged_is_gap(self):
        """Q3 GAP: unlike SecureAggregator.aggregate_received_shares (which
        now rejects ids outside peer_ids with ValueError), the finetuner
        never checks the peer-supplied id against self._peers: a message
        from 'rogue' is stored and averaged in.  No crash; documented gap."""
        tuner, merged, _ = _make_tuner(
            responses=[
                {
                    "peer_id": "rogue",
                    "gradients": [torch.tensor([10.0])],
                    "round": 1,
                }
            ],
            peers=["node-b"],  # only node-b is a configured peer
        )
        result = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert result["gradients_received"] == 1
        assert "rogue" in tuner._received_grads
        assert torch.allclose(merged[-1][0], torch.tensor([6.0]))  # (2+10)/2

    def test_legacy_message_without_peer_id_falls_back_to_unknown(self):
        """Q3: missing peer_id is stored under the literal 'unknown' key
        (no crash, accepted as current-round when untagged)."""
        tuner, merged, _ = _make_tuner(
            responses=[{"gradients": [torch.tensor([6.0])], "round": 1}],
            peers=["node-b"],
        )
        result = tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert result["gradients_received"] == 1
        assert "unknown" in tuner._received_grads
        assert torch.allclose(merged[-1][0], torch.tensor([4.0]))

    @pytest.mark.parametrize(
        "bad_entry",
        [None, "x", [1.0], torch.tensor(1.0), [torch.tensor([1.0]), torch.tensor([2.0])]],
        ids=["none", "one-char-str", "float-list", "bare-tensor", "longer-list"],
    )
    def test_malformed_received_entry_cannot_crash_average_gradients(
        self, bad_entry
    ):
        """Q3 CRASH BUG (fixed, defense in depth): a malformed entry sitting
        in _received_grads (injected directly) must be skipped by
        _average_gradients instead of raising TypeError/AttributeError."""
        tuner = FederatedFineTuner(node_id="node-a", dp_epsilon=float("inf"))
        tuner._received_grads["bad-peer"] = bad_entry
        out = tuner._average_gradients([torch.tensor([1.0])])
        assert torch.allclose(out[0], torch.tensor([1.0]))

    def test_empty_or_wrong_shape_gradients_skipped_by_average_guard(self):
        """Q3: structurally valid list-of-tensors with wrong count/shape is
        stored (counted in gradients_received) but skipped at averaging, so
        it cannot broadcast-corrupt the mean.  Existing guard preserved."""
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
    def test_hardened_secure_aggregator_rejects_unknown_peer_but_finetuner_does_not(
        self,
    ):
        """Q3: the hardened SecureAggregator raises ValueError for an unknown
        peer id; the finetuner's receive path has no equivalent check and
        averages the unknown peer.  There is no code path from the finetuner
        into SecureAggregator, so the aggregator's ValueError never fires
        during a training round."""
        keys = {("a", "b"): b"\x01" * 32}
        agg = SecureAggregator("a", ["b"], keys, round_nonce=b"r")
        with pytest.raises(ValueError, match="unknown peer id"):
            agg.aggregate_received_shares(
                [torch.tensor([1.0])],
                {"b": [torch.tensor([2.0])], "rogue": [torch.tensor([3.0])]},
            )
        # The finetuner accepts the same unknown-peer shape without error.
        tuner, merged, _ = _make_tuner(
            responses=[
                {"peer_id": "rogue", "gradients": [torch.tensor([3.0])], "round": 1}
            ],
            peers=["node-b"],
        )
        res = tuner.train_round(lambda steps: [torch.tensor([1.0])])
        assert res["gradients_received"] == 1
        assert torch.allclose(merged[-1][0], torch.tensor([2.0]))  # (1+3)/2

    def test_finetuner_broadcast_never_uses_secure_aggregator_masking(self):
        """Q3/Q1: a round with a real hardened SecureAggregator available in
        process does not change the broadcast/aggregation path — payload is
        still raw gradients and the merged result equals plain FedAvg."""
        keys = {("node-a", "node-b"): b"\x02" * 32}
        agg = SecureAggregator("node-a", ["node-b"], keys, round_nonce=b"round-1")
        masked = agg.split_gradients([torch.tensor([2.0])])["node-b"]
        assert not torch.equal(masked[0], torch.tensor([2.0]))  # mask is real

        sent = []
        tuner, merged, _ = _make_tuner(
            responses=[
                {"peer_id": "node-b", "gradients": [torch.tensor([6.0])], "round": 1}
            ],
            peers=["node-b"],
            broadcast=lambda peer, msg: sent.append(msg),
        )
        tuner.train_round(lambda steps: [torch.tensor([2.0])])
        assert torch.equal(sent[0]["gradients"][0], torch.tensor([2.0]))  # unmasked
        assert torch.allclose(merged[-1][0], torch.tensor([4.0]))  # plain avg
        # (SecureAggregator itself produces the masked vector; the finetuner
        # never calls it.)
        assert torch.equal(masked[0], agg.split_gradients([torch.tensor([2.0])])["node-b"][0])
