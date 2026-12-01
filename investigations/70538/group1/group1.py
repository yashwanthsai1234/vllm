# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Group 1 helpers for issue #70538: where do broken selector scores come from?

See SPEC.md in this folder for the contract.
"""

from types import SimpleNamespace

import torch

from vllm.model_executor.models.qwen3_dflash2 import _score_edges


def nonfinite_counts(t: torch.Tensor) -> dict[str, int]:
    nan = int(torch.isnan(t).sum())
    posinf = int(torch.isposinf(t).sum())
    neginf = int(torch.isneginf(t).sum())
    return {
        "nan": nan,
        "posinf": posinf,
        "neginf": neginf,
        "finite": t.numel() - nan - posinf - neginf,
    }


def _real(scores: torch.Tensor, top_k: int | None) -> torch.Tensor:
    k = scores.shape[-1]
    if top_k is None:
        top_k = k
    if not 1 <= top_k <= k:
        raise ValueError(f"top_k must be in 1..{k}, got {top_k}")
    return scores[..., :top_k]


def broken_rows(scores: torch.Tensor, top_k: int | None = None) -> torch.Tensor:
    real = _real(scores, top_k)
    has_nan = torch.isnan(real).any(dim=-1)
    has_posinf = torch.isposinf(real).any(dim=-1)
    all_neginf = torch.isneginf(real).all(dim=-1)
    return has_nan | has_posinf | all_neginf


def score_rows(predecessors, successors, candidate_ids, unary, hidden, anchors, top_k):
    return _score_edges(
        predecessors, successors, candidate_ids, unary, hidden, anchors, top_k
    )


def selector_report(scores: torch.Tensor, top_k: int | None = None) -> dict[str, int]:
    counts = nonfinite_counts(_real(scores, top_k))
    return {
        "rows": scores.numel() // scores.shape[-1],
        "broken": int(broken_rows(scores, top_k).sum()),
        "nan": counts["nan"],
        "posinf": counts["posinf"],
        "neginf": counts["neginf"],
    }


def walk_and_cache(
    scores,
    candidate_ids,
    idx_mapping,
    *,
    probabilistic=True,
    poison=float("nan"),
    sentinel_token=99,
    vocab_size=64,
):
    if not torch.cuda.is_available():
        raise RuntimeError("walk_and_cache needs CUDA (the kernels are Triton)")
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import CandidateSampler

    device = torch.device("cuda")
    num_reqs, num_steps, top_k, _ = scores.shape
    idx_mapping = idx_mapping.to(device)
    num_states = max(num_reqs, int(idx_mapping.max()) + 1)

    sampler = CandidateSampler(num_reqs, num_steps, top_k, device)
    sampler.scores.fill_(poison)
    tokens = torch.full(
        (num_reqs, num_steps), sentinel_token, dtype=torch.int64, device=device
    )
    draft_logits = None
    if probabilistic:
        draft_logits = SimpleNamespace(
            values=torch.full(
                (num_reqs, num_steps, vocab_size), float("-inf"), device=device
            ),
            row_mapping=None,
        )

    sampler.sample(
        candidate_ids.to(device),
        scores.to(device, torch.float32),
        num_reqs,
        torch.ones(num_reqs * num_steps, dtype=torch.int64, device=device),
        idx_mapping,
        torch.ones(num_states, dtype=torch.float32, device=device),
        torch.zeros(num_states, dtype=torch.int64, device=device),
        tokens,
        draft_logits,
        False,
    )
    torch.accelerator.synchronize()
    return {
        "tokens": tokens,
        "realized": sampler.scores,
        "draft_logits": None if draft_logits is None else draft_logits.values,
    }


def leaked(draft_logits: torch.Tensor | None, poison: float = float("nan")) -> bool:
    if draft_logits is None:
        return False
    if poison != poison:
        return bool(torch.isnan(draft_logits).any())
    return bool((draft_logits == poison).any())
