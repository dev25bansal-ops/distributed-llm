"""SEC-5: independent property tests for SecureAggregator mask cancellation.

The register claims the pairwise masks in
``distllm.dist.federated_merge.SecureAggregator`` "actually cancel"::

    sum_i (gradient_i + mask_i) == sum_i gradient_i

These tests verify that claim black-box, through the public API documented
in the class docstring (``split_gradients`` / ``aggregate_received_shares``),
with deterministic pairwise keys and a fixed round nonce so any failure is
reproducible.  Complementary to the scenario tests already in
``test_federated_merge.py``: here the emphasis is on the algebraic property
itself (exact cancellation for integer-valued inputs, tolerance for floats,
analytic dropout residual, determinism), swept over party counts and seeds.

Dropout expectations follow the class docstring's trust-model section:
full participation is required for exactness; when a peer drops out the
dead-edge mask terms cannot cancel, every survivor computes the same
residual-shifted sum, and a WARNING naming the missing peer is logged.
This file pins that documented behavior; it does not change the semantics.
"""

from __future__ import annotations

import hashlib
from itertools import combinations

import pytest

torch = pytest.importorskip("torch", reason="SecureAggregator requires torch")

from loguru import logger  # noqa: E402

from distllm.dist.federated_merge import SecureAggregator  # noqa: E402

NONCE = b"round-17"  # same nonce shape as the docstring usage example


# ---------------------------------------------------------------------------
# Deterministic fixtures / helpers (seeded, so failures reproduce)
# ---------------------------------------------------------------------------


def _mesh_keys(parties, seed=b"sec5"):
    """One distinct 32-byte symmetric key per unordered party pair."""
    keys = {}
    for a, b in combinations(sorted(parties), 2):
        keys[(a, b)] = hashlib.sha256(
            seed + b"\x00" + a.encode() + b"\x00" + b.encode()
        ).digest()
    assert len(set(keys.values())) == len(keys)  # distinct pairwise keys
    assert all(len(k) == 32 for k in keys.values())
    return keys


def _aggregators(parties, nonce=NONCE, seed=b"sec5", mask_bound=None):
    """One SecureAggregator per party over a full mesh (docstring usage)."""
    keys = _mesh_keys(parties, seed=seed)
    return {
        p: SecureAggregator(
            node_id=p,
            peer_ids=[q for q in parties if q != p],
            pairwise_keys=keys,
            round_nonce=nonce,
            mask_bound=mask_bound,
        )
        for p in parties
    }


def _exchange(aggs, grads):
    """Everyone calls split_gradients; returns (sent, masked_by_party).

    Asserts the documented property that every peer receives a copy of the
    *same* masked vector (per-peer clones, equal values).
    """
    parties = list(aggs)
    sent = {p: aggs[p].split_gradients(grads[p]) for p in parties}
    masked = {}
    for p in parties:
        copies = [sent[p][q] for q in parties if q != p]
        for other in copies[1:]:
            for a, b in zip(copies[0], other):
                assert torch.equal(a, b), f"{p}: peer copies of masked vector differ"
        masked[p] = copies[0]
    return sent, masked


def _view(party, aggs, grads, sent, delivered=None):
    """Aggregate as ``party`` sees it, from the delivered peers' shares."""
    received = {
        q: sent[q][party]
        for q in aggs
        if q != party and (delivered is None or q in delivered)
    }
    return aggs[party].aggregate_received_shares(grads[party], received)


def _sum_plain(grads, parties):
    totals = [torch.zeros_like(grads[parties[0]][i]) for i in range(len(grads[parties[0]]))]
    for p in parties:
        for i, t in enumerate(grads[p]):
            totals[i] = totals[i] + t
    return totals


def _assert_exact_lists(actual, expected, context=""):
    assert len(actual) == len(expected)
    for i, (a, e) in enumerate(zip(actual, expected)):
        assert torch.equal(a, e), f"{context} slot {i}: got {a}, want exact {e}"


def _inferred_masks(masked, grads, parties):
    """mask_i recovered black-box as masked_i - gradient_i."""
    return {
        p: [m - g for m, g in zip(masked[p], grads[p])] for p in parties
    }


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


# ---------------------------------------------------------------------------
# (a) n=3 exact cancellation
# ---------------------------------------------------------------------------


def test_n3_exact_cancellation_integer_gradients():
    """(a) n=3: sum(grad_i + mask_i) == sum(grad_i) exactly, masks sum to 0,
    and every party's aggregate equals the plain sum bit-for-bit."""
    parties = ["alpha", "beta", "gamma"]
    aggs = _aggregators(parties)
    grads = {
        "alpha": [torch.tensor([1.0, -2.0, 3.0]), torch.tensor([[4.0, 5.0], [-6.0, 7.0]])],
        "beta": [torch.tensor([10.0, 20.0, -30.0]), torch.tensor([[-1.0, 2.0], [3.0, -4.0]])],
        "gamma": [torch.tensor([100.0, -200.0, 300.0]), torch.tensor([[10.0, -10.0], [20.0, -20.0]])],
    }
    sent, masked = _exchange(aggs, grads)
    expected = _sum_plain(grads, parties)

    # Black-box inferred masks: integer-valued and sum to exactly zero.
    masks = _inferred_masks(masked, grads, parties)
    for p in parties:
        for m in masks[p]:
            assert torch.equal(m, m.round()), f"{p}: mask not integer-valued"
        # Non-vacuous: masking actually changed the vectors.
        assert any(not torch.equal(m, torch.zeros_like(m)) for m in masks[p])
    for i in range(len(expected)):
        mask_total = masks[parties[0]][i].clone()
        for p in parties[1:]:
            mask_total = mask_total + masks[p][i]
        assert torch.equal(mask_total, torch.zeros_like(mask_total)), (
            f"slot {i}: masks do not cancel exactly, residual {mask_total}"
        )

    # Sum of masked vectors == sum of plain gradients, exactly.
    masked_total = [torch.zeros_like(t) for t in expected]
    for p in parties:
        for i, t in enumerate(masked[p]):
            masked_total[i] = masked_total[i] + t
    _assert_exact_lists(masked_total, expected, "sum(masked) vs sum(plain)")

    # Every party independently recovers the exact sum via the public API.
    for p in parties:
        _assert_exact_lists(_view(p, aggs, grads, sent), expected, f"view of {p}")


def test_n3_hand_computed_values():
    """(a) Hand anchor: [1,2] + [10,20] + [100,200] == [111,222] exactly."""
    parties = ["a", "b", "c"]
    aggs = _aggregators(parties, nonce=b"round-17")
    grads = {
        "a": [torch.tensor([1.0, 2.0])],
        "b": [torch.tensor([10.0, 20.0])],
        "c": [torch.tensor([100.0, 200.0])],
    }
    sent, _masked = _exchange(aggs, grads)
    for p in parties:
        result = _view(p, aggs, grads, sent)
        assert torch.equal(result[0], torch.tensor([111.0, 222.0])), p


# ---------------------------------------------------------------------------
# Property sweep: n >= 3, several seeds (deterministic)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_parties", [3, 4, 5])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_property_exact_cancellation_sweep(num_parties, seed):
    """Randomised integer gradients: masks cancel exactly for every party
    count / seed, from every party's point of view."""
    parties = [f"party-{i}" for i in range(num_parties)]
    aggs = _aggregators(parties, nonce=f"sec5-sweep-{seed}".encode(), seed=f"s{seed}".encode())
    gen = torch.Generator().manual_seed(1000 * seed + num_parties)
    grads = {
        p: [
            torch.randint(-1000, 1001, (4,), generator=gen).float(),
            torch.randint(-1000, 1001, (2, 3), generator=gen).float(),
        ]
        for p in parties
    }
    sent, masked = _exchange(aggs, grads)
    expected = _sum_plain(grads, parties)

    masks = _inferred_masks(masked, grads, parties)
    for i in range(len(expected)):
        mask_total = masks[parties[0]][i].clone()
        for p in parties[1:]:
            mask_total = mask_total + masks[p][i]
        assert torch.equal(mask_total, torch.zeros_like(mask_total))

    for p in parties:
        _assert_exact_lists(_view(p, aggs, grads, sent), expected, f"n={num_parties} view {p}")


# ---------------------------------------------------------------------------
# (b) n=4 with varied gradient magnitudes
# ---------------------------------------------------------------------------


def test_n4_varied_magnitudes_exact_for_integer_valued():
    """(b) n=4, magnitudes from 1 to 10^6 (integer-valued): cancellation is
    still bit-exact — all partial sums stay far below 2**24, the float32
    exact-integer range the docstring relies on."""
    parties = ["n0", "n1", "n2", "n3"]
    aggs = _aggregators(parties)
    grads = {
        "n0": [torch.tensor([1.0, -2.0, 3.0, 0.0])],
        "n1": [torch.tensor([-1000.0, 2000.0, -3000.0, 4000.0])],
        "n2": [torch.tensor([123456.0, -654321.0, 1000000.0, -999999.0])],
        "n3": [torch.tensor([7.0, -7.0, 70.0, -7000.0])],
    }
    sent, masked = _exchange(aggs, grads)
    expected = _sum_plain(grads, parties)

    masks = _inferred_masks(masked, grads, parties)
    mask_total = masks["n0"][0].clone()
    for p in parties[1:]:
        mask_total = mask_total + masks[p][0]
    assert torch.equal(mask_total, torch.zeros_like(mask_total))

    for p in parties:
        _assert_exact_lists(_view(p, aggs, grads, sent), expected, f"view of {p}")


def test_n4_varied_magnitudes_float_within_tolerance():
    """(b) n=4, non-integer floats across magnitudes: sum of masked vectors
    matches the float64 plain sum within fp tolerance (small mask_bound
    keeps rounding at ulp(mask) scale, per the docstring trade-off)."""
    parties = ["n0", "n1", "n2", "n3"]
    aggs = _aggregators(parties, nonce=b"float-sweep", mask_bound=64)
    grads = {
        "n0": [torch.tensor([0.001, -12.5, 100.25, 3.14159])],
        "n1": [torch.tensor([-0.0025, 7.75, -50.5, -2.71828])],
        "n2": [torch.tensor([4.2, 0.3333, 999.9, -0.0007])],
        "n3": [torch.tensor([-1.1, -4.4, -49.65, 0.4242])],
    }
    sent, _masked = _exchange(aggs, grads)
    expected64 = _sum_plain(
        {p: [t.double() for t in grads[p]] for p in parties}, parties
    )
    for p in parties:
        result = _view(p, aggs, grads, sent)
        assert torch.allclose(result[0].double(), expected64[0], rtol=1e-4, atol=2e-4), (
            f"{p}: got {result[0]}, want {expected64[0]} (float64)"
        )


# ---------------------------------------------------------------------------
# Mechanism (white-box supplement): pairwise antisymmetry + distinctness
# ---------------------------------------------------------------------------


def test_pairwise_masks_antisymmetric_distinct_and_bounded():
    """The cancellation mechanism itself: for each unordered pair, the mask
    party i derives toward j is exactly the negation of what j derives
    toward i; distinct pairs give distinct streams; values are
    integer-valued and within mask_bound."""
    parties = ["a", "b", "c", "d"]
    aggs = _aggregators(parties)
    like = torch.zeros(16)
    derived = {}
    for x, y in combinations(parties, 2):
        m_xy = aggs[x]._pairwise_mask(y, like)
        m_yx = aggs[y]._pairwise_mask(x, like)
        assert torch.equal(m_xy, -m_yx), f"pair ({x},{y}) not antisymmetric"
        assert torch.equal(m_xy, m_xy.round()), f"pair ({x},{y}) not integer-valued"
        assert m_xy.abs().max().item() <= aggs[x]._mask_bound
        derived[(x, y)] = tuple(m_xy.tolist())
    # Distinct pairwise keys => distinct mask streams for distinct pairs.
    assert len(set(derived.values())) == len(derived)


# ---------------------------------------------------------------------------
# (c) Dropout: documented WARNING + residual behavior
# ---------------------------------------------------------------------------


def test_dropout_n3_residual_shared_warned_and_independent_of_dropped_grad():
    """(c) n=3, party c never delivers.  Documented promises (class
    docstring, trust model):
      * every survivor computes the SAME residual-shifted sum;
      * the result is neither the survivors' plain sum nor the full sum;
      * the shift is exactly the dead-edge residual
        sum over survivors of their signed pairwise mask toward c;
      * a WARNING names the dropped peer;
      * the dropped party's gradient value has no influence (it never
        enters any survivor's computation).
    Exactness under dropout would require the (unimplemented) Shamir
    seed-recovery phase, so none is asserted here.
    """
    parties = ["a", "b", "c"]
    aggs = _aggregators(parties)
    grads = {
        "a": [torch.tensor([1.0])],
        "b": [torch.tensor([10.0])],
        "c": [torch.tensor([100.0])],  # c drops: sends nothing
    }
    # a and b split; c is simply absent from the exchange.
    sent_ab = {p: aggs[p].split_gradients(grads[p]) for p in ("a", "b")}

    with _CaptureWarnings() as cap:
        out_a = aggs["a"].aggregate_received_shares(grads["a"], {"b": sent_ab["b"]["a"]})
        out_b = aggs["b"].aggregate_received_shares(grads["b"], {"a": sent_ab["a"]["b"]})

    # Both survivors agree on the identical residual-shifted total...
    assert torch.equal(out_a[0], out_b[0])
    # ...which is neither the delivered-participants sum nor the full sum.
    assert not torch.equal(out_a[0], torch.tensor([11.0]))
    assert not torch.equal(out_a[0], torch.tensor([111.0]))

    # The shift is exactly the analytic dead-edge residual.
    residual = out_a[0] - torch.tensor([11.0])
    analytic = aggs["a"]._pairwise_mask("c", grads["a"][0]) + aggs["b"]._pairwise_mask(
        "c", grads["b"][0]
    )
    assert torch.equal(residual, analytic), (
        f"residual {residual} != analytic dead-edge residual {analytic}"
    )
    assert torch.any(residual != 0), "dropout residual unexpectedly zero (vacuous)"

    # WARNING naming the dropped peer was emitted (once per survivor).
    dropout_msgs = [m for m in cap.messages if "dropout" in m.lower()]
    assert len(dropout_msgs) == 2
    assert all("'c'" in m for m in dropout_msgs), dropout_msgs

    # The dropped gradient's value cannot influence the outcome: a and b's
    # computation never receives any function of grads["c"], so re-deriving
    # it under a different c-gradient (c still absent) reproduces the total.
    grads_c_alt = [torch.tensor([-55555.0])]
    assert grads_c_alt[0].item() != grads["c"][0].item()
    out_a_alt = aggs["a"].aggregate_received_shares(
        grads["a"], {"b": sent_ab["b"]["a"]}
    )
    assert torch.equal(out_a_alt[0], out_a[0])


def test_dropout_n4_three_survivors_agree_on_residual():
    """(c) n=4, party z drops: the three survivors agree exactly, the total
    is shifted by precisely sum of survivors' masks toward z, and each
    survivor logs a dropout WARNING naming z."""
    parties = ["w", "x", "y", "z"]
    aggs = _aggregators(parties)
    grads = {
        "w": [torch.tensor([1.0, -10.0])],
        "x": [torch.tensor([200.0, 3.0])],
        "y": [torch.tensor([-30.0, 4000.0])],
        "z": [torch.tensor([50000.0, -60000.0])],  # z drops
    }
    survivors = ["w", "x", "y"]
    sent = {p: aggs[p].split_gradients(grads[p]) for p in survivors}

    with _CaptureWarnings() as cap:
        outs = {}
        for p in survivors:
            received = {q: sent[q][p] for q in survivors if q != p}
            outs[p] = aggs[p].aggregate_received_shares(grads[p], received)

    for p in survivors[1:]:
        assert torch.equal(outs[p][0], outs[survivors[0]][0]), f"{p} disagrees"

    plain_survivors = _sum_plain(grads, survivors)[0]
    full_plain = _sum_plain(grads, parties)[0]
    assert not torch.equal(outs["w"][0], plain_survivors)
    assert not torch.equal(outs["w"][0], full_plain)

    analytic = torch.zeros_like(grads["w"][0])
    for p in survivors:
        analytic = analytic + aggs[p]._pairwise_mask("z", grads[p][0])
    assert torch.equal(outs["w"][0] - plain_survivors, analytic)

    dropout_msgs = [m for m in cap.messages if "dropout" in m.lower()]
    assert len(dropout_msgs) == 3
    assert all("'z'" in m for m in dropout_msgs), dropout_msgs


def test_full_participation_emits_no_dropout_warning():
    """Control for (c): with everyone present, no dropout WARNING fires."""
    parties = ["a", "b", "c"]
    aggs = _aggregators(parties)
    grads = {p: [torch.tensor([float(i + 1)])] for i, p in enumerate(parties)}
    sent, _masked = _exchange(aggs, grads)
    with _CaptureWarnings() as cap:
        _view("a", aggs, grads, sent)
    assert not any("dropout" in m.lower() for m in cap.messages)


# ---------------------------------------------------------------------------
# (d) Determinism
# ---------------------------------------------------------------------------


def test_determinism_same_keys_and_nonce_same_masks():
    """(d) Fresh aggregator instances built from the same keys + nonce
    reproduce identical masks / masked vectors, bit-for-bit, including on
    repeated calls to the same instance."""
    parties = ["a", "b", "c"]
    grads = {
        "a": [torch.tensor([1.5, -2.25, 3.0])],
        "b": [torch.tensor([10.0, 20.0, -30.0])],
        "c": [torch.tensor([100.0, -200.0, 300.0])],
    }
    aggs1 = _aggregators(parties, nonce=b"round-17", seed=b"det-seed")
    aggs2 = _aggregators(parties, nonce=b"round-17", seed=b"det-seed")
    _sent1, masked1 = _exchange(aggs1, grads)
    _sent2, masked2 = _exchange(aggs2, grads)
    for p in parties:
        _assert_exact_lists(masked2[p], masked1[p], f"masked[{p}] across instances")
        # Repeated call on the same instance is stable too.
        again = aggs1[p].split_gradients(grads[p])[parties[0] if p != parties[0] else parties[1]]
        _assert_exact_lists(again, masked1[p], f"masked[{p}] repeated call")
        # And the underlying pairwise derivation is a pure function.
        like = grads[p][0]
        peer = [q for q in parties if q != p][0]
        assert torch.equal(
            aggs1[p]._pairwise_mask(peer, like), aggs2[p]._pairwise_mask(peer, like)
        )


def test_different_nonce_or_key_changes_masks():
    """Negative control for (d): determinism is keyed — a different nonce
    or different key material yields different masks (same gradients)."""
    parties = ["a", "b", "c"]
    grad = [torch.ones(32)]
    base = _aggregators(parties, nonce=b"round-17", seed=b"det-seed")["a"].split_gradients(grad)["b"][0]
    other_nonce = _aggregators(parties, nonce=b"round-18", seed=b"det-seed")["a"].split_gradients(grad)["b"][0]
    other_keys = _aggregators(parties, nonce=b"round-17", seed=b"other-seed")["a"].split_gradients(grad)["b"][0]
    assert not torch.equal(base, other_nonce)
    assert not torch.equal(base, other_keys)
