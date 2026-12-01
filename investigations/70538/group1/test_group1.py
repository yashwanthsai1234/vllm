# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Investigation tests for issue #70538, Group 1 (Problems 1 and 2).

Each test asserts the behavior we want to find out about. Its docstring says
what a PASS and a FAIL mean. See SPEC.md for the `group1` contract.
"""

import group1
import pytest
import torch

VOCAB, RANK, S, K = 16, 4, 3, 3
NAN = float("nan")
SENTINEL = 99
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _drafter_inputs(dtype=torch.float32):
    """One request, unique candidate ids 1..9, anchor 0, small random values."""
    g = torch.Generator().manual_seed(0)
    pred = (torch.randn(VOCAB, RANK, generator=g) * 0.5).to(dtype)
    succ = (torch.randn(VOCAB, RANK, generator=g) * 0.5).to(dtype)
    cand = torch.arange(1, 10, dtype=torch.int64).view(1, S, K)
    unary = torch.randn(1, S, K, generator=g).to(dtype)
    hidden = torch.randn(1, S, RANK, generator=g).to(dtype)
    anchors = torch.tensor([0], dtype=torch.int64)
    return pred, succ, cand, unary, hidden, anchors


def _score(pred, succ, cand, unary, hidden, anchors):
    return group1.score_rows(pred, succ, cand, unary, hidden, anchors, K)


def _step_mask(step):
    """Broken-row mask `[1, S, K]` with every row of one step set."""
    mask = torch.zeros(1, S, K, dtype=torch.bool)
    mask[0, step, :] = True
    return mask


# ---------------------------------------------------------------- Problem 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_p1_finite_inputs_give_no_broken_rows(dtype):
    """Normal finite tables and hidden states give finite scores.

    PASS: the selector math is clean on normal inputs (fp32 and bf16).
    FAIL: the drafter breaks rows even on healthy inputs (Problem 1 real).
    """
    scores = _score(*_drafter_inputs(dtype))
    assert group1.selector_report(scores)["broken"] == 0


def test_p1_nan_in_hidden_breaks_exactly_that_step():
    """One NaN in `hidden[0, 1]` breaks all K rows of step 1, nothing else.

    `hidden[b, l]` multiplies every (previous, candidate) edge of step l.
    PASS: a NaN hidden state stays inside its own step.
    FAIL: it spreads further (or less) than the einsum structure predicts.
    """
    pred, succ, cand, unary, hidden, anchors = _drafter_inputs()
    hidden[0, 1, 0] = NAN
    scores = _score(pred, succ, cand, unary, hidden, anchors)
    assert torch.equal(group1.broken_rows(scores), _step_mask(1))


def test_p1_nan_in_unary_breaks_every_row_of_that_step():
    """One NaN in `unary[0, 1, 2]` breaks all K rows of step 1, nothing else.

    Unary is added to column `c` of every previous-pick row of the step.
    PASS: one NaN unary logit poisons each row of its step, and only that step.
    FAIL: the spread differs from the broadcast `unary[:, :, None]`.
    """
    pred, succ, cand, unary, hidden, anchors = _drafter_inputs()
    unary[0, 1, 2] = NAN
    scores = _score(pred, succ, cand, unary, hidden, anchors)
    assert torch.equal(group1.broken_rows(scores), _step_mask(1))


def test_p1_nan_predecessor_row_breaks_one_row_of_next_step():
    """A NaN predecessor codebook row for token 6 breaks only row (0, 2, 2).

    Token 6 is `cand[0, 1, 2]`, so it is the predecessor of previous-pick 2
    at step 2 and nowhere else. PASS: one bad codebook row breaks exactly one
    selector row. FAIL: the NaN reaches other rows or steps.
    """
    pred, succ, cand, unary, hidden, anchors = _drafter_inputs()
    pred[6] = NAN
    scores = _score(pred, succ, cand, unary, hidden, anchors)
    expected = torch.zeros(1, S, K, dtype=torch.bool)
    expected[0, 2, 2] = True
    assert torch.equal(group1.broken_rows(scores), expected)


def test_p1_all_neginf_unary_passes_through_as_all_neginf_rows():
    """All `-inf` unary logits at step 1 make every row of step 1 all `-inf`.

    PASS: the selector has no guard; an all `-inf` input becomes an all `-inf`
    proposal row (the input to Problem 4), with no NaN created.
    FAIL: the selector repairs or changes such rows.
    """
    pred, succ, cand, unary, hidden, anchors = _drafter_inputs()
    unary[0, 1, :] = float("-inf")
    scores = _score(pred, succ, cand, unary, hidden, anchors)
    assert torch.equal(group1.broken_rows(scores), _step_mask(1))
    assert group1.selector_report(scores)["nan"] == 0


def test_p1_large_fp16_values_stay_finite():
    """fp16 tables and hidden of 64 give edges of 64**3 * 4 = 1,048,576.

    That is finite in fp32 but above the fp16 max (65504).
    PASS: the CPU path upcasts before the edge sum.
    FAIL: the CPU reference sums in fp16 and overflows to +inf, a real
    Problem 1 source for fp16 weights (the Triton path accumulates in fp32).
    """
    pred, succ, cand, unary, hidden, anchors = _drafter_inputs(torch.float16)
    table = torch.full((VOCAB, RANK), 64.0, dtype=torch.float16)
    hidden = torch.full((1, S, RANK), 64.0, dtype=torch.float16)
    scores = _score(table, table, cand, unary, hidden, anchors)
    assert group1.selector_report(scores)["broken"] == 0


@pytest.mark.parametrize("anchor", [-3, VOCAB + 5])
def test_p1_out_of_range_anchor_stays_finite(anchor):
    """An anchor outside the draft vocabulary still gives finite scores.

    PASS: the anchor clamp keeps the codebook lookup in range.
    FAIL: an out-of-range anchor (chunked prefill) yields broken rows.
    """
    pred, succ, cand, unary, hidden, _ = _drafter_inputs()
    anchors = torch.tensor([anchor], dtype=torch.int64)
    scores = _score(pred, succ, cand, unary, hidden, anchors)
    assert group1.selector_report(scores)["broken"] == 0


# ---------------------------------------------------------------- Problem 2


def _walk_inputs(idx_mapping, rows=2):
    """Finite selector scores `[R, S, K, K]` and unique candidate ids."""
    g = torch.Generator().manual_seed(0)
    scores = torch.randn(rows, S, K, K, generator=g).cuda()
    cand = torch.arange(1, rows * S * K + 1, dtype=torch.int64).view(rows, S, K)
    mapping = torch.tensor(idx_mapping, dtype=torch.int32)
    return scores, cand.cuda(), mapping.cuda()


@needs_cuda
def test_p2_all_valid_slots_no_leak_and_no_sentinel():
    """Every slot maps to its request: no poison in the cache, all tokens drawn.

    PASS: the baseline is clean, so later leaks come from the slot mismatch.
    FAIL: poison reaches the cache or a token is left stale even here.
    """
    out = group1.walk_and_cache(*_walk_inputs([0, 0, 0, 1, 1, 1]))
    assert not group1.leaked(out["draft_logits"])
    assert not (out["tokens"] == SENTINEL).any()


@needs_cuda
def test_p2_step0_invalid_later_steps_valid_does_not_leak():
    """Row 0 has step 0 = -1 but steps 1-2 map to request 0.

    The walk skips the whole row (step-0 check); the cache copies steps 1-2.
    PASS: the two kernels agree and no leftover memory is copied.
    FAIL: leftover memory (NaN poison) reaches the draft logits cache.
    """
    out = group1.walk_and_cache(*_walk_inputs([-1, 0, 0, 1, 1, 1]))
    assert not group1.leaked(out["draft_logits"])


@needs_cuda
def test_p2_later_invalid_step_gets_placeholder_token():
    """Row 0 has step 2 = -1 while step 0 maps to request 0.

    PASS: the invalid step holds the -1 "no guess" placeholder.
    FAIL with 99: the slot keeps a stale token from an earlier batch.
    FAIL with a candidate id: the walk ignores per-step validity and drafts.
    """
    out = group1.walk_and_cache(*_walk_inputs([0, 0, -1, 1, 1, 1]))
    assert out["tokens"][0, 2].item() == -1


@needs_cuda
def test_p2_greedy_mode_writes_no_draft_logits():
    """Greedy drafting uses no draft logits cache.

    PASS: greedy mode cannot leak into draft logits (why greedy is safe).
    FAIL: greedy mode also fills a draft logits cache.
    """
    scores, cand, mapping = _walk_inputs([-1, 0, 0, 1, 1, 1])
    out = group1.walk_and_cache(scores, cand, mapping, probabilistic=False)
    assert out["draft_logits"] is None


@needs_cuda
def test_p2_nan_selector_row_does_not_reach_draft_logits():
    """One NaN in the walked step-0 row of request 0, all slots valid.

    Poison is -7.0, so any NaN found comes from the selector, not leftovers.
    PASS: the walk or cache keeps the NaN out of the draft logits.
    FAIL: a Problem 1 NaN is copied straight into the draft logits cache.
    """
    scores, cand, mapping = _walk_inputs([0, 0, 0, 1, 1, 1])
    scores[0, 0, 0, 1] = NAN
    out = group1.walk_and_cache(scores, cand, mapping, poison=-7.0)
    assert not group1.leaked(out["draft_logits"], NAN)
