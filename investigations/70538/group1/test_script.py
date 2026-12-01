# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import group1
import pytest
import torch

from vllm.model_executor.models.qwen3_dflash2 import _score_edges_reference

NAN = math.nan
INF = math.inf


def test_nonfinite_counts_exact():
    """Each element lands in exactly one of nan/posinf/neginf/finite."""
    t = torch.tensor([[NAN, INF, -INF], [1.0, -INF, 0.0]])
    counts = group1.nonfinite_counts(t)
    assert counts == {"nan": 1, "posinf": 1, "neginf": 2, "finite": 2}
    assert sum(counts.values()) == t.numel()


def test_broken_rows_flags_nan_posinf_and_all_neginf():
    """NaN, +inf and all -inf rows are broken; partial -inf and finite are not."""
    scores = torch.tensor(
        [
            [NAN, 0.0, 1.0],
            [INF, 0.0, 1.0],
            [-INF, -INF, -INF],
            [-INF, 2.0, 3.0],
            [0.0, 1.0, 2.0],
        ]
    )
    out = group1.broken_rows(scores)
    assert out.tolist() == [True, True, True, False, False]


def test_broken_rows_ignores_padding_past_top_k():
    """Entries past top_k neither break a row nor rescue an all -inf row."""
    scores = torch.tensor([[0.0, 1.0, NAN], [-INF, -INF, 5.0]])
    out = group1.broken_rows(scores, top_k=2)
    assert out.tolist() == [False, True]


@pytest.mark.parametrize("top_k", [0, -1, 4])
def test_broken_rows_rejects_top_k_out_of_range(top_k):
    """top_k outside 1..K raises ValueError."""
    with pytest.raises(ValueError):
        group1.broken_rows(torch.zeros(2, 3), top_k=top_k)


def test_broken_rows_output_shape_and_dtype():
    """Output drops the last dim and is a bool tensor."""
    out = group1.broken_rows(torch.zeros(2, 3, 4, 5))
    assert out.shape == (2, 3, 4)
    assert out.dtype == torch.bool
    assert not out.any()


def test_selector_report_counts_real_entries_only():
    """Report counts rows and broken rows, and nonfinite values within top_k."""
    scores = torch.tensor([[NAN, 1.0, INF], [-INF, -INF, NAN]])
    report = group1.selector_report(scores, top_k=2)
    assert report == {"rows": 2, "broken": 2, "nan": 1, "posinf": 0, "neginf": 2}


def test_leaked_nan_poison_and_none():
    """NaN poison is found by any NaN; None means no leak."""
    clean = torch.tensor([[-INF, 0.5], [2.0, -INF]])
    dirty = torch.tensor([[-INF, NAN], [2.0, -INF]])
    assert group1.leaked(clean) is False
    assert group1.leaked(dirty) is True
    assert group1.leaked(None) is False


def test_leaked_non_nan_poison_uses_exact_equality():
    """A finite poison matches only by exact equality, not NaN-ness."""
    poison = -12345.0
    with_poison = torch.tensor([0.0, poison, -INF])
    only_nan = torch.tensor([0.0, NAN, -12345.5])
    assert group1.leaked(with_poison, poison=poison) is True
    assert group1.leaked(only_nan, poison=poison) is False


def test_score_rows_matches_vllm_reference_on_cpu():
    """score_rows returns vLLM's CPU reference scores unchanged."""
    gen = torch.Generator().manual_seed(0)
    vocab, rank, b, s, k = 10, 4, 2, 3, 3
    pred = torch.randn(vocab, rank, generator=gen)
    succ = torch.randn(vocab, rank, generator=gen)
    cand = torch.randint(0, vocab, (b, s, k), generator=gen)
    unary = torch.randn(b, s, k, generator=gen)
    hidden = torch.randn(b, s, rank, generator=gen)
    anchors = torch.randint(0, vocab, (b,), generator=gen)
    args = (pred, succ, cand, unary, hidden, anchors, k)
    out = group1.score_rows(*args)
    assert out.shape == (b, s, k, k)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _score_edges_reference(*args))


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the no-CUDA path")
def test_walk_and_cache_requires_cuda():
    """walk_and_cache raises RuntimeError when CUDA is unavailable."""
    scores = torch.zeros(1, 1, 2, 2)
    candidate_ids = torch.zeros(1, 1, 2, dtype=torch.int64)
    idx_mapping = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(RuntimeError):
        group1.walk_and_cache(scores, candidate_ids, idx_mapping)
