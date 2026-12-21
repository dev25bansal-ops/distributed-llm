"""Shared speculative-decoding verification primitives.

This module is the single source of truth for the draft-token
``prefix_len`` indexing and the acceptance decision used across the
speculative-decoding family:

* ``distributed_speculative.DistributedSpeculative._verify_tokens``
* ``speculative_decoder.SpeculativeDecoder._verify_tokens``
* ``multi_draft_verifier.MultiDraftVerifier`` (flat chains)
* ``draft_tree.DraftTree.verify_tree`` (tree paths)

Previously each module re-implemented the causal-LM logits indexing and
rejection-sampling loop independently.  That duplication is exactly how
the C3 off-by-one bug (verifying draft token *i* against the wrong logits
row) propagated to some modules and not others.  Everything now funnels
through :func:`prefix_len` and :func:`accept_token`, so a fix lands once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


# torch / torch.nn.functional are [self-hosted]-extra dependencies. This module
# is imported by core/inference_engine.py (and therefore by
# core/coordinator.py) on the coordinator startup path, so calling
# ``optional_import("torch")`` at module scope made every such import pay
# torch's ~500 MB import cost. Both are used inside functions only (annotations
# are deferred by the future import above), so resolution is deferred via the
# helpers below.
def _get_torch():
    """Resolve torch on first use so module import stays torch-free."""
    cached = globals().get("torch")
    if cached is not None:
        return cached
    from distllm._optional_deps import optional_import

    _t = optional_import("torch")
    if type(_t).__name__ != "MissingOptionalDependency":
        globals()["torch"] = _t
    return _t


def _get_functional():
    """Resolve torch.nn.functional on first use."""
    cached = globals().get("F")
    if cached is not None:
        return cached
    from distllm._optional_deps import optional_import

    _f = optional_import("torch.nn.functional")
    if type(_f).__name__ != "MissingOptionalDependency":
        globals()["F"] = _f
    return _f


def __getattr__(name: str):
    if name == "torch":
        return _get_torch()
    if name == "F":
        return _get_functional()
    raise AttributeError(f"module 'distllm.core.spec_verify' has no attribute {name!r}")


def prefix_len(prefix: torch.Tensor) -> int:
    """Causal-LM draft index for a ``prefix`` tensor of shape ``(1, L)``.

    ``target_logits[:, j, :]`` predicts the token at absolute position
    ``j + 1``.  A draft token sitting at absolute prefix position
    ``(L + i)`` is therefore verified against logits row ``(L - 1 + i)``.

    Returns ``L - 1``.
    """
    return prefix.shape[1] - 1


def accept_token(
    target_logits: torch.Tensor,
    pos: int,
    token_id: int,
    *,
    draft_prob: float | None = None,
    temperature: float = 1.0,
    vocab_size: int | None = None,
    rng: torch.Generator | None = None,
) -> bool:
    """Decide whether a single draft ``token_id`` is accepted at logits row ``pos``.

    Greedy (``temperature == 0``): accept iff the token equals the target
    argmax.

    Sampled (``temperature > 0``): proper rejection sampling with
    ``min(1, p / q)`` where ``p`` is the target probability of the token and
    ``q`` is the draft probability.  When ``draft_prob`` (``q``) is ``None``,
    falls back to the uniform-draft approximation ``p * vocab_size``.

    Args:
        target_logits: ``(1, seq_len, vocab)`` target distribution.
        pos: Logits row index (already corrected for the causal shift).
        token_id: Candidate draft token id.
        draft_prob: Draft probability ``q`` for this position, or ``None``.
        temperature: Sampling temperature (0 = greedy).
        vocab_size: Vocabulary size (only needed for the uniform fallback).
        rng: Optional generator for reproducible sampling.

    Returns:
        ``True`` if the token should be accepted.
    """
    if temperature == 0:
        return int(target_logits[:, pos, :].argmax(dim=-1).item()) == int(token_id)

    torch = _get_torch()
    functional = _get_functional()
    target_probs = functional.softmax(target_logits[:, pos, :] / temperature, dim=-1)
    p = float(target_probs[0, int(token_id)].item())

    if draft_prob is not None:
        q = float(draft_prob)
        if q <= 0:
            return False
        acceptance = min(1.0, p / q)
    else:
        if vocab_size is None:
            vocab_size = target_logits.shape[-1]
        acceptance = min(1.0, p * vocab_size)

    if rng is not None:
        return torch.rand(1, generator=rng).item() < acceptance
    return torch.rand(1).item() < acceptance


def accept_tokens_batched(
    target_logits: torch.Tensor,
    first_pos: int,
    draft_tokens: torch.Tensor,
    *,
    draft_probs: torch.Tensor | list[float] | None = None,
    temperature: float = 1.0,
    vocab_size: int | None = None,
    rng: torch.Generator | None = None,
) -> int:
    """Vectorized chain acceptance — 2 GPU syncs total instead of 2N.

    Enhancement #1: decides acceptance for a contiguous draft chain in one
    batched gather + one uniform draw. Mathematically identical to calling
    :func:`accept_token` for each position (greedy argmax match, or
    rejection sampling with ``min(1, p/q)`` / the uniform fallback), but
    the per-token ``.item()`` host round-trips collapse from ``2N`` to
    ``2``.

    Args:
        target_logits: ``(1, seq_len, vocab)`` target logits.
        first_pos: Logits row verifying draft token 0 (already causally
            shifted, i.e. ``prefix_len(prefix)``); row ``first_pos + i``
            verifies draft ``i``.
        draft_tokens: ``(1, N)`` candidate token ids.
        draft_probs: Optional per-draft probabilities ``q`` (tensor or
            list of N floats). ``None`` selects the uniform fallback.
        temperature: 0 = greedy argmax match; > 0 = rejection sampling.
        vocab_size: Only needed for the uniform fallback.
        rng: Optional generator for reproducible sampling.

    Returns:
        Number of leading draft tokens accepted: the first rejection (or
        logits-row exhaustion — C-02 semantics) terminates the count.
    """
    torch = _get_torch()
    functional = _get_functional()
    n = draft_tokens.shape[1]
    rows = torch.arange(first_pos, first_pos + n, device=target_logits.device)
    usable = int(min(n, max(0, target_logits.shape[1] - first_pos)))
    if usable <= 0:
        return 0

    ids = draft_tokens[0, :usable].to(device=target_logits.device, dtype=torch.long)
    # (usable, vocab) slice in ONE gather
    logits_rows = target_logits[0, rows[:usable], :]

    if temperature == 0:
        argmaxes = logits_rows.argmax(dim=-1)
        matches = argmaxes == ids
    else:
        probs = functional.softmax(logits_rows / temperature, dim=-1)
        p = probs.gather(1, ids.unsqueeze(1)).squeeze(1)

        if draft_probs is not None:
            q = (
                draft_probs[:usable]
                if isinstance(draft_probs, torch.Tensor)
                else torch.tensor(draft_probs[:usable], dtype=p.dtype, device=p.device)
            )
            q = q.to(p.device)
            # q <= 0 rejects (per spec-decoding theory)
            safe_q = torch.where(q > 0, q, torch.ones_like(q))
            acceptance = torch.where(q > 0, torch.clamp(p / safe_q, max=1.0), torch.zeros_like(p))
        else:
            vs = vocab_size if vocab_size is not None else target_logits.shape[-1]
            acceptance = torch.clamp(p * vs, max=1.0)

        # ONE uniform draw for the whole chain
        if rng is not None:
            draws = torch.rand(usable, generator=rng, device=p.device)
        else:
            draws = torch.rand(usable, device=p.device)
        matches = draws < acceptance

    # First False terminates (rejection or bounds exhaustion)
    all_matches = torch.cat(
        [matches, torch.zeros(n - usable, dtype=torch.bool, device=matches.device)]
    )
    false_idx = (all_matches == False).nonzero(as_tuple=True)[0]  # noqa: E712
    if false_idx.numel() > 0:
        return int(false_idx[0].item())
    return n


def eos_cutoff(tokens: list[int] | torch.Tensor, eos_token_id: int | None) -> int:
    """Length of the leading span of *tokens* that may be emitted before EOS.

    C14 shared kernel: returns the number of tokens up to and including the
    first ``eos_token_id`` occurrence, or ``len(tokens)`` when no EOS is
    configured (``None``) or absent.  Decoders truncate each round's newly
    produced tokens with this and end generation when it cuts anything off,
    so post-EOS hallucinations never reach the output.

    Accepts a list of ints or a 1-D/2-D token tensor (2-D uses row 0).
    """
    if eos_token_id is None:
        return len(tokens)
    if isinstance(tokens, _get_torch().Tensor):
        flat = tokens.reshape(-1).tolist()
    else:
        flat = list(tokens)
    for i, t in enumerate(flat):
        if int(t) == int(eos_token_id):
            return i + 1  # include EOS itself
    return len(flat)


def verify_chain(
    prefix: torch.Tensor,
    draft_tokens: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    draft_probs: list[float] | None = None,
    temperature: float = 1.0,
    vocab_size: int | None = None,
    rng: torch.Generator | None = None,
) -> int:
    """Verify a flat chain of draft tokens and return how many are accepted.

    Iterates over ``draft_tokens[:, 0..num-1]``, using :func:`prefix_len` for
    the causal shift and :func:`accept_token` for each decision.  Stops at the
    first rejected token (standard speculative-decoding semantics: a rejected
    token and everything after it are discarded).

    Args:
        prefix: ``(1, L)`` prefix tokens.
        draft_tokens: ``(1, num_draft)`` candidate tokens.
        target_logits: ``(1, seq_len, vocab)`` target distribution.
        draft_probs: Optional per-position draft probabilities ``q``
            (probabilities, not log-probabilities).  ``None`` entries fall
            back to the uniform-draft approximation for that position.
        temperature: Sampling temperature.
        vocab_size: Vocabulary size (uniform fallback only).
        rng: Optional generator for reproducible sampling.

    Returns:
        Number of leading draft tokens accepted (``0 <= n <= num_draft``).
    """
    num = draft_tokens.shape[1]
    L = prefix_len(prefix)
    # Enhancement #1: route through the vectorized kernel — identical
    # semantics (C-02 bounds, min(1,p/q), uniform fallback, rng threading)
    # but 2 GPU syncs total instead of 2N.
    return accept_tokens_batched(
        target_logits,
        L,
        draft_tokens,
        draft_probs=draft_probs,
        temperature=temperature,
        vocab_size=vocab_size,
        rng=rng,
    )


def verify_draft_acceptance(
    draft_ids: list[int],
    target_ids: list[int],
    draft_probs: list[float] | None = None,
    target_probs: list[float] | None = None,
    *,
    rng: torch.Generator | None = None,
) -> list[bool]:
    """Pure, token-id-level facade over the canonical acceptance decision.

    This is a *thin* wrapper around the same per-position logic used by the
    runtime decoder (see :func:`accept_token` / :func:`verify_chain`).  It is
    provided so the draft-acceptance invariant can be verified with pure
    property/symbolic tests **without** touching the runtime engine.  It does
    **not** change decoder behavior.

    The function answers the core speculative-decoding invariant directly:

        accepted_ids == target_ids over the accepted span, and
        accepted positions form a *leading prefix* of the draft positions
        (the chain stops at the first rejected token — standard
        speculative-decoding semantics).

    Args:
        draft_ids: Draft token ids proposed by the draft model.
        target_ids: The *verified* target token ids over the same span — i.e.
            ``target_ids[j]`` is the target model's argmax (greedy) at the
            j-th draft position.  Truncated/empty here means the draft ran past
            the target span (those positions are rejected).
        draft_probs: Optional per-position draft probabilities ``q``
            (sampled/ rejection-sampling mode).  When ``None`` the function
            runs in **greedy** mode (accept iff ``draft_ids[j] == target_ids[j]``).
        target_probs: Optional per-position target probabilities ``p`` of the
            draft token (sampled mode only; required when ``draft_probs`` is
            given).
        rng: Optional generator for reproducible sampled-mode decisions.

    Returns:
        ``accepted_mask`` — a boolean list of length ``len(draft_ids)`` where
        ``accepted_mask[j]`` is ``True`` iff the j-th draft token is accepted.
        It is always a *leading prefix*: ``True`` for ``j < k`` and ``False``
        for ``j >= k`` for some ``k`` (the number of accepted tokens).
    """
    n = len(draft_ids)
    mask: list[bool] = []

    # Greedy mode: accept iff the draft token equals the target argmax.
    if draft_probs is None:
        for j in range(n):
            if j < len(target_ids) and int(draft_ids[j]) == int(target_ids[j]):
                mask.append(True)
            else:
                # First mismatch (or draft ran past the target span): stop.
                mask.append(False)
                break
        # Any draft positions beyond the (broken) loop are already omitted;
        # pad the remainder with False so the mask is a full leading prefix.
        mask.extend([False] * (n - len(mask)))
        return mask

    # Sampled mode: proper rejection sampling min(1, p/q) per position.
    if target_probs is None:
        raise ValueError("target_probs is required when draft_probs is given")
    torch = _get_torch()
    for j in range(n):
        if j >= len(target_ids):
            # Draft ran past the target span -> rejected.
            mask.append(False)
            break
        q = float(draft_probs[j]) if j < len(draft_probs) else 0.0
        p = float(target_probs[j])
        if q <= 0.0:
            mask.append(False)
            break
        acceptance = min(1.0, p / q)
        if rng is not None:
            draw = torch.rand(1, generator=rng).item()
        else:
            draw = torch.rand(1).item()
        if draw < acceptance:
            mask.append(True)
        else:
            mask.append(False)
            break
    mask.extend([False] * (n - len(mask)))
    return mask
