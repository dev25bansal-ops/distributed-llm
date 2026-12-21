"""SEC-5 follow-up: adversarial-input hardening tests for SecureAggregator.

Probes boundary behavior that the class docstring promises or leaves
undefined.  Each section states the documented promise (quoting the
docstring / inline document) and either pins it with a test or records a
GAP: a behavior that is silent, lossy, or undefined without changing the
source (tests only).

Sections map to the follow-up brief:
  (1) integer-dtype gradients are rejected
  (2) NaN/Inf gradients: silent propagation?
  (3) shape mismatch / mismatched party sets
  (4) magnitude beyond mask_bound and float32 exact-integer range
  (5) mask_bound small relative to gradient magnitude
  (6) aggregator called twice / duplicate peer vectors
  (7) malformed pairwise_keys

Two GAP tests are intentionally RED (they assert the *desired* behavior
and currently fail: NaN/Inf propagate silently, and mismatched party
sets / duplicate peer_ids silently corrupt the aggregate).  They are
marked xfail(strict=False) so the suite reports them as expected
failures with the frozen failure reason, and they flip to XPASS if the
source is ever hardened.  Every other test pins current, documented
behavior and must pass.
"""

from __future__ import annotations

import hashlib
from itertools import combinations

import pytest

torch = pytest.importorskip("torch", reason="SecureAggregator requires torch")

from loguru import logger  # noqa: E402

from distllm.dist.federated_merge import SecureAggregator  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers (seeded, deterministic)
# ---------------------------------------------------------------------------


def _mesh_keys(parties, seed=b"adv"):
    """Distinct 32-byte key per unordered party pair."""
    return {
        pair: hashlib.sha256(seed + b"\x00" + pair[0].encode() + b"\x00" + pair[1].encode()).digest()
        for pair in combinations(sorted(parties), 2)
    }


def _aggs(parties, nonce=b"round-17", seed=b"adv", mask_bound=None):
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


def _full_round(parties, grads, **kw):
    """Everyone splits; everyone aggregates the full delivery; return views."""
    A = _aggs(parties, **kw)
    sent = {p: A[p].split_gradients(grads[p]) for p in parties}
    views = {
        p: A[p].aggregate_received_shares(
            grads[p], {q: sent[q][p] for q in parties if q != p}
        )
        for p in parties
    }
    return A, sent, views


def _plain_sum(grads, parties):
    total = torch.zeros_like(grads[parties[0]][0])
    for p in parties:
        total = total + grads[p][0]
    return total


class _CaptureWarnings:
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


P = ["a", "b", "c"]  # canonical n=3 party set


# ---------------------------------------------------------------------------
# (1) Integer-dtype gradients rejected — DOCUMENTED
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.int8, torch.int32, torch.int64, torch.uint8])
def test_integer_dtype_gradients_rejected_split(dtype):
    """Docstring: 'Integer-dtype gradients are rejected: they need modular
    arithmetic.'  split_gradients raises NotImplementedError."""
    A = _aggs(P)
    with pytest.raises(NotImplementedError, match="[Ii]nteger"):
        A["a"].split_gradients([torch.tensor([1, 2], dtype=dtype)])


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_integer_dtype_gradients_rejected_aggregate(dtype):
    """Integer gradients are also rejected on the aggregate path, not just split."""
    A = _aggs(P)
    bad = {"b": [torch.tensor([1.0])], "c": [torch.tensor([2.0])]}
    with pytest.raises(NotImplementedError, match="[Ii]nteger"):
        A["a"].aggregate_received_shares([torch.tensor([1, 2], dtype=dtype)], bad)


# ---------------------------------------------------------------------------
# (2) NaN / Inf gradients — GAP (silent propagation)
# ---------------------------------------------------------------------------


def test_nan_inf_propagate_silently_is_a_gap():
    """What happens with NaN/Inf? (characterization of CURRENT behavior)

    The docstring says float gradients 'aggregate within fp rounding
    tolerance' but is silent on non-finite inputs.  Current behavior:
    a NaN gradient poisons the whole aggregate at every party (b's view
    becomes NaN), with NO warning and NO exception — indistinguishable
    from a real gradient unless the caller checks torch.isfinite.  There
    is no input validation layer.

    This test pins the observed silent propagation (it passes today);
    the two following xfail tests record the desired hardened behavior.
    """
    grads = {
        "a": [torch.tensor([float("nan"), 1.0])],
        "b": [torch.tensor([1.0, 2.0])],
        "c": [torch.tensor([2.0, 3.0])],
    }
    with _CaptureWarnings() as cap:
        _A, _sent, views = _full_round(P, grads)
    # NaN propagated to every party's aggregate...
    assert all(torch.isnan(v[0]).any() for v in views.values())
    # ...including parties that never touched a NaN themselves.
    assert torch.isnan(views["b"][0][0])
    # ...and nothing warned about it.
    assert not any("nan" in m.lower() or "finite" in m.lower() for m in cap.messages)
    # Finite slot aggregates normally.
    assert views["b"][0][1].item() == 6.0


@pytest.mark.xfail(strict=False, reason="GAP: NaN propagates silently, no validation")
def test_nan_does_not_poison_aggregate_or_warns():
    """Desired behavior for NaN: either reject or warn.  Currently RED."""
    grads = {
        "a": [torch.tensor([float("nan"), 1.0])],
        "b": [torch.tensor([1.0, 2.0])],
        "c": [torch.tensor([2.0, 3.0])],
    }
    with _CaptureWarnings() as cap:
        _A, _sent, views = _full_round(P, grads)
    assert not torch.isnan(views["b"][0]).any(), (
        f"party b's aggregate is NaN because party a sent a NaN gradient"
    )
    assert any("nan" in m.lower() or "finite" in m.lower() for m in cap.messages)


@pytest.mark.xfail(strict=False, reason="GAP: +Inf/-Inf -> NaN silently, no validation")
def test_pos_inf_plus_neg_inf_does_not_silently_produce_nan():
    """Inf inputs: inf + (-inf) = NaN silently, no warning.  Currently RED."""
    grads = {
        "a": [torch.tensor([float("inf")])],
        "b": [torch.tensor([float("-inf")])],
        "c": [torch.tensor([2.0])],
    }
    with _CaptureWarnings() as cap:
        _A, _sent, views = _full_round(P, grads)
    assert not torch.isnan(views["a"][0]).any()
    assert any("inf" in m.lower() or "finite" in m.lower() for m in cap.messages)


def test_inf_gradient_propagates_as_inf_current_behavior():
    """Characterization of current behavior: a lone +Inf gradient yields a
    +Inf aggregate at every party (not NaN), with no exception.  Pins the
    non-crashing surface while the GAP tests above track hardening."""
    grads = {
        "a": [torch.tensor([float("inf"), 1.0])],
        "b": [torch.tensor([1.0, 2.0])],
        "c": [torch.tensor([2.0, 3.0])],
    }
    _A, _sent, views = _full_round(P, grads)
    assert torch.isinf(views["a"][0][0]) and views["a"][0][0] > 0
    assert views["a"][0][1].item() == 6.0  # finite slot unaffected


# ---------------------------------------------------------------------------
# (3) Shape mismatch / mismatched party sets
# ---------------------------------------------------------------------------


def test_shape_mismatch_between_parties_rejected():
    """Docstring: aggregate_received_shares raises ValueError on shape
    mismatch ('shape mismatch from peer ...').  Verified."""
    A = _aggs(P)
    grads = {"a": [torch.tensor([1.0, 2.0])], "b": [torch.tensor([1.0, 2.0])]}
    sent_b = A["b"].split_gradients(grads["b"])
    bad = {"b": [torch.tensor([[1.0, 2.0]])], "c": sent_b["a"]}  # wrong rank
    with pytest.raises(ValueError, match="shape mismatch"):
        A["a"].aggregate_received_shares(grads["a"], bad)


def test_dtype_mismatch_between_parties_rejected():
    """Docstring: aggregate_received_shares raises ValueError on dtype
    mismatch ('dtype mismatch from peer ...').  Verified."""
    A = _aggs(P)
    bad = {
        "b": [torch.tensor([1.0], dtype=torch.float64)],
        "c": [torch.tensor([1.0], dtype=torch.float32)],
    }
    with pytest.raises(ValueError, match="dtype mismatch"):
        A["a"].aggregate_received_shares([torch.tensor([1.0])], bad)


def test_short_share_list_silently_drops_slot_gap():
    """GAP (caller-contract, undocumented): peer b sends 2 slots, peer c
    only 1.  Docstring says received_shares carry 'same slot order and
    shapes', and aggregate silently skips missing slots with no warning.
    The missing slot therefore corrupts the aggregate silently — a
    validation gap, not a crash."""
    A = _aggs(P)
    grads = {
        "a": [torch.tensor([1.0]), torch.tensor([10.0])],
        "b": [torch.tensor([100.0]), torch.tensor([1000.0])],
        "c": [torch.tensor([5.0]), torch.tensor([50.0])],
    }
    sent = {p: A[p].split_gradients(grads[p]) for p in P}
    with _CaptureWarnings() as cap:
        out = A["a"].aggregate_received_shares(
            grads["a"], {"b": sent["b"]["a"][:1], "c": sent["c"]["a"]}
        )
    # Slot 0: all parties present -> exact.
    assert torch.equal(out[0], torch.tensor([106.0]))
    # Slot 1: b's share was truncated; aggregate is NOT the plain sum.
    assert not torch.equal(out[1], torch.tensor([1060.0]))
    # Silent: no warning about the missing slot.
    assert not any("slot" in m.lower() or "dropout" in m.lower() for m in cap.messages)


def test_extra_received_slots_ignored_silently():
    """Per-slot extras are ignored without warning (only the first len(self
    gradients) slots are read).  Documented via code, not docstring; pins
    the asymmetric counterpart to the short-list gap above."""
    A = _aggs(P)
    grads = {"a": [torch.tensor([1.0])], "b": [torch.tensor([2.0])], "c": [torch.tensor([3.0])]}
    sent = {p: A[p].split_gradients(grads[p]) for p in P}
    with _CaptureWarnings() as cap:
        out = A["a"].aggregate_received_shares(
            grads["a"],
            {"b": sent["b"]["a"] + [torch.tensor([999.0])], "c": sent["c"]["a"]},
        )
    assert torch.equal(out[0], torch.tensor([6.0]))
    assert len(out) == 1
    assert not any("slot" in m.lower() for m in cap.messages)


@pytest.mark.xfail(strict=False, reason="GAP: asymmetric peer sets silently corrupt aggregate")
def test_mismatched_party_sets_rejected_or_warned():
    """Party c constructs with peer_ids=['a'] only (its view of the mesh
    differs from a/b).  Then c's masked vector carries only the mask for
    the (a,c) edge; the (b,c) mask never enters.  Observed: party a
    computes a WRONG total (-23805, not the plain sum 111) with NO warning
    (it never expected c's contribution to b's edge); party b computes a
    different wrong total (101332) and logs a dropout warning only because
    c's share was never delivered to it.  Survivors disagree with each
    other and with the plain sum, yet nobody raises an error.  There is no
    membership handshake — a mismatched party set is undetectable.

    Asserting the desired behavior (reject/warn) is RED; xfail non-strict.
    """
    ks = _mesh_keys(P)
    A2 = {
        "a": SecureAggregator("a", ["b", "c"], ks, round_nonce=b"r"),
        "b": SecureAggregator("b", ["a", "c"], ks, round_nonce=b"r"),
        "c": SecureAggregator("c", ["a"], ks, round_nonce=b"r"),  # omits b
    }
    g = {"a": [torch.tensor([1.0])], "b": [torch.tensor([10.0])], "c": [torch.tensor([100.0])]}
    sent = {p: A2[p].split_gradients(g[p]) for p in P}
    with _CaptureWarnings() as cap:
        out_a = A2["a"].aggregate_received_shares(g["a"], {"b": sent["b"]["a"], "c": sent["c"]["a"]})
        out_b = A2["b"].aggregate_received_shares(g["b"], {"a": sent["a"]["b"]})
    assert torch.equal(out_a[0], torch.tensor([111.0])), (
        f"mismatched party set silently yielded {out_a[0]} (not the plain sum 111)"
    )
    assert any("mismatch" in m.lower() or "party" in m.lower() for m in cap.messages)


def test_unknown_peer_id_excluded_with_warning():
    """A contribution from an id outside the configured peer list is
    excluded (not summed) and a WARNING is logged.  Documented in
    aggregate_received_shares' dropout paragraph."""
    A = _aggs(P)
    grads = {p: [torch.tensor([float(i + 1)])] for i, p in enumerate(P)}
    sent = {p: A[p].split_gradients(grads[p]) for p in P}
    stranger = [torch.tensor([99999.0])]
    with _CaptureWarnings() as cap:
        out = A["a"].aggregate_received_shares(
            grads["a"], {"b": sent["b"]["a"], "c": sent["c"]["a"], "zz": stranger}
        )
    assert torch.equal(out[0], torch.tensor([6.0]))
    assert any("zz" in m for m in cap.messages)


@pytest.mark.xfail(strict=False, reason="GAP: duplicate peer_ids accepted, double-counts mask")
def test_duplicate_peer_ids_rejected():
    """peer_ids listing the same peer twice is accepted today and double-
    counts that peer's mask, corrupting both parties' totals (a: 115613,
    b: 115613, plain sum 11).  Desired behavior: reject duplicate
    peer_ids.  RED today; xfail non-strict."""
    ks = {("a", "b"): b"\x01" * 32}
    with pytest.raises(ValueError, match="duplicate|peer"):
        SecureAggregator("a", ["b", "b"], ks)


# ---------------------------------------------------------------------------
# (4) Magnitude beyond mask_bound / float32 exact-integer range
# ---------------------------------------------------------------------------


def test_default_mask_bound_documented_tradeoff_small_bound_below_2_24():
    """Docstring: masks are integer-valued in (-mask_bound, mask_bound)
    and 'float32 represents integers exactly up to 2**24'.  With the
    default mask_bound 2**17 and integer gradients up to ~2**23 (so
    partial sums stay under 2**24), cancellation stays bit-exact."""
    A = _aggs(P)
    grads = {
        "a": [torch.tensor([2.0 ** 23, -2.0 ** 23])],
        "b": [torch.tensor([1.0, 2.0])],
        "c": [torch.tensor([2.0, 3.0])],
    }
    _A, _sent, views = _full_round(P, grads)
    expected = grads["a"][0] + grads["b"][0] + grads["c"][0]
    assert torch.equal(views["a"][0], expected)


def test_magnitude_beyond_float32_exact_range_breaks_bit_exactness():
    """Beyond 2**24 integer granularity is lost: float32 ulp(magnitude) > 1,
    so gradient+mask rounds.  The docstring only promises 'within fp
    rounding tolerance' for arbitrary floats; it never claims bit-exact
    beyond the 2**24 boundary.  Pins that exactness degrades as documented
    (a failure here would mean the docstring boundary is wrong)."""
    parties = P
    # At 2**24 the float32 spacing is 2, so odd values cannot be represented.
    grads = {
        "a": [torch.tensor([float(2 ** 24), 1.0])],
        "b": [torch.tensor([1.0, 2.0])],
        "c": [torch.tensor([2.0, 3.0])],
    }
    _A, _sent, views = _full_round(parties, grads)
    expected = grads["a"][0] + grads["b"][0] + grads["c"][0]
    # The docstring does NOT promise exactness here: relative error is tiny.
    assert torch.allclose(views["a"][0], expected, rtol=1e-6, atol=4.0)


def test_float64_gradients_exact_even_at_large_magnitude():
    """float64 carries >2**53 exact integers, so with mask_bound small the
    same code path is bit-exact far beyond the float32 limit — the
    limitation is float32 precision, not the protocol."""
    A = _aggs(P, mask_bound=1)
    grads = {
        "a": [torch.tensor([1e15, 1e15 + 12345.0], dtype=torch.float64)],
        "b": [torch.tensor([1.0, 2.0], dtype=torch.float64)],
        "c": [torch.tensor([2.0, 3.0], dtype=torch.float64)],
    }
    sent = {p: A[p].split_gradients(grads[p]) for p in P}
    out = A["a"].aggregate_received_shares(
        grads["a"], {q: sent[q]["a"] for q in ("b", "c")}
    )
    expected = grads["a"][0] + grads["b"][0] + grads["c"][0]
    assert torch.equal(out[0], expected)


# ---------------------------------------------------------------------------
# (5) mask_bound too small relative to gradient magnitude
# ---------------------------------------------------------------------------


def test_mask_bound_bounds_validation():
    """mask_bound is validated to (0, 2**23]; 0, negative, and >2**23 are
    rejected with ValueError."""
    ks = {("a", "b"): b"\x01" * 32}
    for bad in (0, -1, -100, (1 << 23) + 1):
        with pytest.raises(ValueError, match="mask_bound"):
            SecureAggregator("a", ["b"], ks, mask_bound=bad)
    # Boundary values accepted.
    SecureAggregator("a", ["b"], ks, mask_bound=1)
    SecureAggregator("a", ["b"], ks, mask_bound=1 << 23)


def test_small_mask_bound_with_large_gradient_within_tolerance():
    """mask_bound=8 (tiny masks) with ~1e6 gradients: masks are negligible
    noise and the sum recovers the plain sum within fp tolerance — the
    mask never has to dominate the gradient."""
    grads = {
        "a": [torch.tensor([1e6 + 0.1, -2e6 + 0.25])],
        "b": [torch.tensor([1e6 + 0.2, 2e6 + 0.5])],
        "c": [torch.tensor([1e6 + 0.3, -1e6 + 0.75])],
    }
    _A, _sent, views = _full_round(P, grads, mask_bound=8)
    exp64 = sum((grads[p][0].double() for p in P), torch.zeros(2, dtype=torch.float64))
    assert torch.allclose(views["a"][0].double(), exp64, rtol=1e-6, atol=1e-3)


def test_default_bound_with_tiny_gradients_loses_precision():
    """Conversely, with the DEFAULT mask_bound 2**17 and gradients ~1e-5,
    the mask (~1e5) dwarfs the gradient; float32 rounds the gradient away
    and the aggregate collapses to ~0 (observed 0.0 vs expected 3e-5).
    Docstring only promises tolerance for 'typical gradient values' — this
    pins the precision collapse so the trade-off is explicit."""
    grads = {
        "a": [torch.tensor([1e-5, -2e-5])],
        "b": [torch.tensor([3e-5, 4e-5])],
        "c": [torch.tensor([-1e-5, 6e-5])],
    }
    _A, _sent, views = _full_round(P, grads)
    expected = grads["a"][0] + grads["b"][0] + grads["c"][0]
    # Relative error is catastrophic (O(1)) because the mask overwhelms the
    # gradient; this is the documented mask_bound trade-off, not a bug.
    assert (views["a"][0] - expected).abs().max().item() > 0.5 * expected.abs().max().item()
    # Reducing mask_bound restores accuracy.
    _A2, _sent2, views2 = _full_round(P, grads, mask_bound=1)
    assert torch.allclose(views2["a"][0], expected, atol=1e-7)


def test_low_precision_float16_default_bound_overflows_to_nan():
    """float16 max is 65504, far below the default mask_bound 2**17; a
    default-bound masked value overflows float16 to inf/nan.  The docstring
    says nothing about dtypes beyond 'floating-point', so this is a GAP for
    float16 callers.  A small mask_bound makes float16 exact, showing the
    fix is parameter choice, not protocol."""
    grads = {
        "a": [torch.tensor([1.0, 2.0], dtype=torch.float16)],
        "b": [torch.tensor([3.0, 4.0], dtype=torch.float16)],
        "c": [torch.tensor([5.0, 6.0], dtype=torch.float16)],
    }
    _A, _sent, views = _full_round(P, grads)
    # Default bound overflows float16 (observed NaN).
    assert torch.isnan(views["a"][0]).any(), (
        f"expected float16 overflow with default mask_bound, got {views['a'][0]}"
    )
    # Small bound works.
    _A2, _sent2, views2 = _full_round(P, grads, mask_bound=8)
    assert torch.equal(views2["a"][0], torch.tensor([9.0, 12.0], dtype=torch.float16))


# ---------------------------------------------------------------------------
# (6) Aggregator called twice / duplicate peer vectors
# ---------------------------------------------------------------------------


def test_aggregate_called_twice_is_idempotent():
    """Calling aggregate_received_shares twice with the same inputs yields
    identical output — the aggregator holds no per-round mutable state."""
    A = _aggs(P)
    grads = {"a": [torch.tensor([1.0, 2.0])], "b": [torch.tensor([3.0, 4.0])], "c": [torch.tensor([5.0, 6.0])]}
    sent = {p: A[p].split_gradients(grads[p]) for p in P}
    recv = {q: sent[q]["a"] for q in ("b", "c")}
    r1 = A["a"].aggregate_received_shares(grads["a"], recv)
    r2 = A["a"].aggregate_received_shares(grads["a"], recv)
    assert torch.equal(r1[0], r2[0])
    assert torch.equal(r1[0], torch.tensor([9.0, 12.0]))
    # split_gradients is likewise idempotent (pure function of keys+nonce).
    s1 = A["a"].split_gradients(grads["a"])["b"]
    s2 = A["a"].split_gradients(grads["a"])["b"]
    assert torch.equal(s1[0], s2[0])


def test_duplicate_peer_vector_replay_corrupts_without_warning():
    """Security GAP: aggregate_received_shares trusts the caller's
    received_shares keys.  A malicious collector can replay party b's
    masked vector under party c's id; mask bookkeeping is keyed only by
    id, so the replay is summed in place of c's real share with NO warning
    and produces -179708 instead of the plain sum 111.  There is no
    per-share authentication, so the guarantee 'the coordinator sees
    masked vectors only' relies on an honest collector.  Pins current
    behavior so the gap is recorded; fix would be to bind shares to sender
    identity (signatures) — flagged in the report."""
    A = _aggs(P)
    grads = {
        "a": [torch.tensor([1.0])],
        "b": [torch.tensor([10.0])],
        "c": [torch.tensor([100.0])],
    }
    sent = {p: A[p].split_gradients(grads[p]) for p in P}
    with _CaptureWarnings() as cap:
        out = A["a"].aggregate_received_shares(
            grads["a"], {"b": sent["b"]["a"], "c": sent["b"]["a"]}
        )
    assert torch.equal(out[0], torch.tensor([111.0])) is False  # corrupted
    assert not any("replay" in m.lower() or "duplicate" in m.lower() for m in cap.messages)


def test_aliased_peer_list_is_not_detected():
    """Companion observation: passing the same list object under two peer
    ids is undetectable by value (they are just equal tensors).  Records
    that aliasing identity is not checked; keeps the GAP auditable."""
    A = _aggs(P)
    grads = {"a": [torch.tensor([1.0])], "b": [torch.tensor([10.0])], "c": [torch.tensor([100.0])]}
    sent_b = A["b"].split_gradients(grads["b"])["a"]
    out_aliased = A["a"].aggregate_received_shares(grads["a"], {"b": sent_b, "c": sent_b})
    out_distinct = A["a"].aggregate_received_shares(
        grads["a"],
        {"b": sent_b, "c": A["c"].split_gradients(grads["c"])["a"]},
    )
    # Aliased replay and honest delivery visibly differ — no check catches it.
    assert not torch.equal(out_aliased[0], out_distinct[0])


# ---------------------------------------------------------------------------
# (7) Malformed pairwise_keys
# ---------------------------------------------------------------------------


def test_missing_pairwise_key_for_a_peer_rejected():
    """Docstring/code: 'missing pairwise key(s) between ...' — fail closed."""
    keys = {("a", "b"): b"\x01" * 32}  # no (a,c)
    with pytest.raises(ValueError, match="missing pairwise key"):
        SecureAggregator("a", ["b", "c"], keys)


def test_wrong_key_length_rejected():
    with pytest.raises(ValueError, match="32 bytes"):
        SecureAggregator("a", ["b"], {("a", "b"): b"short"})


def test_self_pair_key_rejected():
    with pytest.raises(ValueError, match="itself"):
        SecureAggregator("a", ["b"], {("a", "b"): b"\x01" * 32, ("a", "a"): b"\x02" * 32})


def test_node_in_own_peer_list_rejected():
    ks = _mesh_keys(P)
    with pytest.raises(ValueError, match="contains the node itself"):
        SecureAggregator("a", ["a", "b", "c"], ks)


def test_extra_unrelated_pairwise_key_accepted():
    """An extra pairwise key for an unrelated pair ('x','y') is validated
    for length/shape and then ignored (stored in _pair_keys but never used
    by party a's derivation).  Current behavior: accepted; harmless."""
    ks = _mesh_keys(P)
    ks[("x", "y")] = b"\x02" * 32
    a = SecureAggregator("a", ["b", "c"], ks)
    # The unrelated key is retained in the normalized map.
    assert ("x", "y") in a._pair_keys
    # And it does not affect masking: same aggregate as without it.
    b_with = SecureAggregator("b", ["a", "c"], ks)
    b_without = SecureAggregator("b", ["a", "c"], _mesh_keys(P))
    g = [torch.tensor([1.0, 2.0])]
    sent_b = b_with.split_gradients(g)["a"]
    c_agg = SecureAggregator("c", ["a", "b"], ks)
    sent_c = c_agg.split_gradients(g)["a"]
    out = a.aggregate_received_shares(g, {"b": sent_b, "c": sent_c})
    # Exact plain sum [1,2]*3 with the extra unrelated key present.
    assert torch.equal(out[0], torch.tensor([3.0, 6.0]))


def test_extra_unrelated_pairwise_key_does_not_change_masks():
    """Stronger form: with vs without the unrelated ('x','y') key, the
    masked vector a sends to b is bit-identical."""
    ks_plain = _mesh_keys(P)
    ks_extra = dict(ks_plain)
    ks_extra[("x", "y")] = b"\x02" * 32
    g = [torch.tensor([1.0, 2.0])]
    m_plain = SecureAggregator("a", ["b", "c"], ks_plain).split_gradients(g)["b"][0]
    m_extra = SecureAggregator("a", ["b", "c"], ks_extra).split_gradients(g)["b"][0]
    assert torch.equal(m_plain, m_extra)


def test_extra_pair_wrong_length_still_validated():
    """Even an unrelated pair's key is length-checked: a 5-byte key for
    ('x','y') raises 'must be exactly 32 bytes' at construction."""
    ks = _mesh_keys(P)
    ks[("x", "y")] = b"short"
    with pytest.raises(ValueError, match="32 bytes"):
        SecureAggregator("a", ["b", "c"], ks)


def test_non_bytes_key_str_accepted_at_construction_then_typeerror_on_use():
    """GAP: a str key of length 32 passes the len(key)==32 check at
    construction (str has len 32), then crashes later inside
    _pairwise_mask with 'TypeError: can only concatenate str (not "bytes")
    to str'.  Failure is delayed and the error message is cryptic; desired
    behavior is to reject non-bytes at construction.  Pins current
    behavior; flagged in report."""
    ks = _mesh_keys(P)
    ks[("a", "b")] = "x" * 32  # str of length 32 passes len check
    a = SecureAggregator("a", ["b", "c"], ks)  # accepted today
    with pytest.raises(TypeError):
        a.split_gradients([torch.tensor([1.0])])


def test_bytearray_key_accepted_and_works():
    """A bytearray of length 32 works (bytearray + bytes concatenation is
    valid).  Non-bytes sequence keys are accepted; records the
    inconsistency with the str case above."""
    ks = _mesh_keys(P)
    ks[("a", "b")] = bytearray(b"\x03" * 32)
    a = SecureAggregator("a", ["b", "c"], ks)
    a.split_gradients([torch.tensor([1.0])])  # does not raise


def test_missing_keys_with_no_peers_is_allowed():
    """Single-party degenerate config needs no keys at all."""
    agg = SecureAggregator("solo", [])
    out = agg.aggregate_received_shares([torch.tensor([7.0, 8.0])], {})
    assert torch.equal(out[0], torch.tensor([7.0, 8.0]))
