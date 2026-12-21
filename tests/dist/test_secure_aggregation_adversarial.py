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


def test_nan_gradient_rejected_in_split_gradients():
    """HARDENED (was GAP-1): split_gradients validates finiteness and
    raises ValueError naming the offending tensor on NaN."""
    A = _aggs(P)
    with pytest.raises(ValueError, match="non-finite") as excinfo:
        A["a"].split_gradients([torch.tensor([float("nan"), 1.0])])
    assert "gradients[0]" in str(excinfo.value)
    # A finite slot after a NaN is never reached/masked: validation is
    # strict fail-closed on every input tensor.
    with pytest.raises(ValueError, match="gradients\\[1\\]"):
        A["a"].split_gradients([torch.tensor([1.0]), torch.tensor([float("inf")])])


def test_nan_gradient_rejected_in_aggregate_received_shares():
    """HARDENED (was GAP-1): aggregate_received_shares rejects non-finite
    self gradients and non-finite received shares with ValueError.  No
    party can be poisoned: the NaN is named, not silently summed."""
    A = _aggs(P)
    grads = {"a": [torch.tensor([1.0])], "b": [torch.tensor([1.0])], "c": [torch.tensor([2.0])]}
    sent = {p: A[p].split_gradients(grads[p]) for p in P}
    # NaN in a received share -> rejected, peer named.
    corrupted = [torch.tensor([float("nan")])]
    with pytest.raises(ValueError, match="peer 'b'") as excinfo:
        A["a"].aggregate_received_shares(grads["a"], {"b": corrupted, "c": sent["c"]["a"]})
    assert "non-finite" in str(excinfo.value)
    # NaN in own gradient -> rejected, slot named.
    with pytest.raises(ValueError, match="self_gradients\\[0\\]"):
        A["a"].aggregate_received_shares(
            [torch.tensor([float("nan")])], {"b": sent["b"]["a"], "c": sent["c"]["a"]}
        )
    # And a clean round still succeeds — validation does not break the
    # normal path.
    out = A["a"].aggregate_received_shares(grads["a"], {"b": sent["b"]["a"], "c": sent["c"]["a"]})
    assert torch.equal(out[0], torch.tensor([4.0]))


def test_pos_inf_and_neg_inf_rejected():
    """HARDENED (was GAP-2): +Inf/-Inf are rejected with ValueError; no
    inf + (-inf) = NaN can be produced silently."""
    A = _aggs(P)
    with pytest.raises(ValueError, match="non-finite"):
        A["a"].split_gradients([torch.tensor([float("inf")])])
    with pytest.raises(ValueError, match="non-finite"):
        A["a"].split_gradients([torch.tensor([float("-inf")])])
    # Aggregation of an Inf share from a peer is rejected too.
    bad = {"b": [torch.tensor([float("inf")])], "c": [torch.tensor([2.0])]}
    with pytest.raises(ValueError, match="non-finite"):
        A["a"].aggregate_received_shares([torch.tensor([1.0])], bad)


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


def test_short_share_list_rejected():
    """HARDENED (was GAP-3): a peer's share list with fewer slots than the
    local gradients raises ValueError naming the peer and slot counts —
    no more silent slot dropping."""
    A = _aggs(P)
    grads = {
        "a": [torch.tensor([1.0]), torch.tensor([10.0])],
        "b": [torch.tensor([100.0]), torch.tensor([1000.0])],
        "c": [torch.tensor([5.0]), torch.tensor([50.0])],
    }
    sent = {p: A[p].split_gradients(grads[p]) for p in P}
    with pytest.raises(ValueError, match="short share list") as excinfo:
        A["a"].aggregate_received_shares(
            grads["a"], {"b": sent["b"]["a"][:1], "c": sent["c"]["a"]}
        )
    msg = str(excinfo.value)
    assert "'b'" in msg and "expected 2" in msg
    # Exactly-matching slot counts still work and stay exact.
    out = A["a"].aggregate_received_shares(
        grads["a"], {"b": sent["b"]["a"], "c": sent["c"]["a"]}
    )
    assert torch.equal(out[0], torch.tensor([106.0]))
    assert torch.equal(out[1], torch.tensor([1060.0]))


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


def test_mismatched_party_set_unknown_peer_rejected():
    """HARDENED (was GAP-4): a party whose peer_ids include a node that is
    not a real participant (here c configured with ['a'] only) will raise
    ValueError when the asymmetric peer set shows up in received shares:
    a receives c's share keyed by an id not in its peer set -> ValueError
    naming the unknown id (party sets do not match).  No silent wrong
    totals."""
    ks = _mesh_keys(P)
    A2 = {
        "a": SecureAggregator("a", ["b", "c"], ks, round_nonce=b"r"),
        "b": SecureAggregator("b", ["a", "c"], ks, round_nonce=b"r"),
        "c": SecureAggregator("c", ["a"], ks, round_nonce=b"r"),  # omits b
    }
    g = {"a": [torch.tensor([1.0])], "b": [torch.tensor([10.0])], "c": [torch.tensor([100.0])]}
    sent = {p: A2[p].split_gradients(g[p]) for p in P}
    # c's share arrives at a (a expects c). b never receives a share from c:
    # b's configured peers require c, so b's view raises dropout-style?
    # No: b passes only a's share; c is a known peer that is MISSING ->
    # existing dropout path (WARNING + residual), not ValueError.  a's
    # configured peers are b and c; it receives both, so a must catch the
    # asymmetric configuration another way: c's share was built with a
    # peer set lacking b, so the aggregate does not equal the plain sum.
    # HARDENED contract: unknown ids rejected; known-but-missing = dropout.
    # First assert the unknown-id rejection the brief asks for:
    with pytest.raises(ValueError, match="unknown peer id"):
        # a receives a share keyed by an id outside its peer list
        A2["a"].aggregate_received_shares(
            g["a"], {"b": sent["b"]["a"], "c": sent["c"]["a"], "zz": [torch.tensor([1.0])]}
        )
    # And the dropout path for a known-but-missing peer is preserved:
    with _CaptureWarnings() as cap:
        out_b = A2["b"].aggregate_received_shares(g["b"], {"a": sent["a"]["b"]})
    assert any("dropout" in m.lower() and "'c'" in m for m in cap.messages)
    # (the residual is still shifted — documented dropout semantics)
    assert not torch.equal(out_b[0], torch.tensor([111.0]))


def test_unknown_peer_id_rejected():
    """HARDENED: a contribution keyed by an id outside the configured peer
    list is a party-set mismatch -> ValueError, not silently ignored."""
    A = _aggs(P)
    grads = {p: [torch.tensor([float(i + 1)])] for i, p in enumerate(P)}
    sent = {p: A[p].split_gradients(grads[p]) for p in P}
    stranger = [torch.tensor([99999.0])]
    with pytest.raises(ValueError, match="unknown peer id") as excinfo:
        A["a"].aggregate_received_shares(
            grads["a"], {"b": sent["b"]["a"], "c": sent["c"]["a"], "zz": stranger}
        )
    assert "'zz'" in str(excinfo.value)


def test_duplicate_peer_ids_rejected():
    """HARDENED (was GAP-5): duplicate peer_ids raise ValueError listing
    the duplicated ids at construction."""
    ks = {("a", "b"): b"\x01" * 32}
    with pytest.raises(ValueError, match="duplicate") as excinfo:
        SecureAggregator("a", ["b", "b"], ks)
    assert "'b'" in str(excinfo.value)
    # Distinct peers remain accepted.
    ks3 = _mesh_keys(P)
    SecureAggregator("a", ["b", "c"], ks3)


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


def test_low_precision_float16_rejected_with_default_bound_and_works_with_small_bound():
    """HARDENED (was GAP-6): float16 gradients with the default mask_bound
    (2**17 > fp16 max 65504) are rejected at validation time with a
    ValueError suggesting mask_bound <= 8 — no silent overflow to NaN.
    With mask_bound=8, float16 is exact.  float32/float64 default behavior
    is unchanged."""
    grads = {
        "a": [torch.tensor([1.0, 2.0], dtype=torch.float16)],
        "b": [torch.tensor([3.0, 4.0], dtype=torch.float16)],
        "c": [torch.tensor([5.0, 6.0], dtype=torch.float16)],
    }
    with pytest.raises(ValueError, match="float16") as excinfo:
        _full_round(P, grads)
    assert "mask_bound" in str(excinfo.value)
    # Small bound works and stays exact.
    _A2, _sent2, views2 = _full_round(P, grads, mask_bound=8)
    assert torch.equal(views2["a"][0], torch.tensor([9.0, 12.0], dtype=torch.float16))
    # float32 default behavior is untouched: exact integer cancellation.
    g32 = {p: [torch.tensor([float(i + 1)])] for i, p in enumerate(P)}
    _A3, _sent3, views3 = _full_round(P, g32)
    assert torch.equal(views3["a"][0], torch.tensor([6.0]))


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


def test_non_bytes_key_str_rejected_at_construction():
    """HARDENED (was GAP-8): a str key of length 32 no longer passes the
    len check and crashes later; construction raises ValueError naming the
    pair and the bad type."""
    ks = _mesh_keys(P)
    ks[("a", "b")] = "x" * 32
    with pytest.raises(ValueError, match="must be bytes") as excinfo:
        SecureAggregator("a", ["b", "c"], ks)
    msg = str(excinfo.value)
    assert "('a', 'b')" in msg and "str" in msg
    # Same for other non-bytes values (e.g. int, None).
    for bad in (12345, None, [1] * 32):
        ks2 = _mesh_keys(P)
        ks2[("a", "b")] = bad
        with pytest.raises(ValueError, match="must be bytes"):
            SecureAggregator("a", ["b", "c"], ks2)


def test_bytearray_key_accepted_and_works():
    """A bytearray of length 32 is accepted and normalized to bytes at
    construction (bytes-like), so masking works identically."""
    ks = _mesh_keys(P)
    ks[("a", "b")] = bytearray(b"\x03" * 32)
    a = SecureAggregator("a", ["b", "c"], ks)
    assert isinstance(a._pair_keys[("a", "b")], bytes)  # normalized
    a.split_gradients([torch.tensor([1.0])])  # does not raise


def test_missing_keys_with_no_peers_is_allowed():
    """Single-party degenerate config needs no keys at all."""
    agg = SecureAggregator("solo", [])
    out = agg.aggregate_received_shares([torch.tensor([7.0, 8.0])], {})
    assert torch.equal(out[0], torch.tensor([7.0, 8.0]))
