# Group 1 test script: contract

Issue #70538 (DFlash2 probabilistic drafting emits token 0 "!!!!"). Group 1 asks **where broken
numbers come from**:

- **Problem 1:** the drafter's own scoring math produces nonfinite candidate scores (NaN, +inf, or a
  row that is all -inf).
- **Problem 2:** leftover / uninitialized numbers in `CandidateSampler.scores` (allocated with
  `torch.empty`) leak into the draft logits cache, because `_selector_walk_kernel` judges slot validity
  from the row's step-0 `req_state` only, while `_cache_draft_logits_kernel` judges each flat slot by
  its own `req_state`.

Real code under test (main @ c6dbe55260baa2195983184e4287ff7da3a003d6):

- `vllm/model_executor/models/qwen3_dflash2.py`: `_score_edges`, `_score_edges_reference`
  (CPU path; CUDA dispatches to a Triton kernel).
- `vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py`: `CandidateSampler`,
  `_selector_walk_kernel`, `_cache_draft_logits_kernel` (Triton only, CUDA required).

Module: `group1.py` in this folder. Tests import it as `import group1` (a `conftest.py` here puts
the folder on `sys.path`). Run: `.venv/bin/python -m pytest investigations/70538/group1 -v` from the
repo root. The Mac has **no Triton and no CUDA**; GPU-only tests must use
`@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")`.

## Functions

### `nonfinite_counts(t: torch.Tensor) -> dict[str, int]`

Counts over every element of `t` (any shape, any float dtype). Returns exactly the keys
`"nan"`, `"posinf"`, `"neginf"`, `"finite"`. The four values add up to `t.numel()`.

### `broken_rows(scores: torch.Tensor, top_k: int | None = None) -> torch.Tensor`

`scores` has shape `[..., K]`; the last dimension is the candidates of one row. Only the first
`top_k` entries of each row are real candidates (`None` means all `K`); entries past `top_k` are
padding and are ignored. A row is **broken** if, among its real entries, any is NaN, or any is
+inf, or all are -inf. Returns a bool tensor of shape `scores.shape[:-1]`.
Raises `ValueError` if `top_k` is not in `1..K`.

### `score_rows(predecessors, successors, candidate_ids, unary, hidden, anchors, top_k) -> torch.Tensor`

Thin wrapper over vLLM's `_score_edges` with the same argument order and meaning
(shapes: `predecessors`/`successors` `[vocab, rank]`, `candidate_ids` `[B, S, K]` int64,
`unary` `[B, S, K]`, `hidden` `[B, S, rank]`, `anchors` `[B]` int64). Returns the real function's
output unchanged: float32 scores of shape `[B, S, K, K]`
(`[b, step, previous_pick, candidate]`).

### `selector_report(scores: torch.Tensor, top_k: int | None = None) -> dict[str, int]`

Summary of a scores tensor whose last dimension is the candidates. Keys exactly:
`"rows"` (number of rows = `scores.numel() // scores.shape[-1]`), `"broken"` (count of
`broken_rows(scores, top_k)`), and `"nan"`, `"posinf"`, `"neginf"` from `nonfinite_counts` over the
real entries only (first `top_k` of each row).

### `walk_and_cache(scores, candidate_ids, idx_mapping, *, probabilistic=True, poison=float("nan"), sentinel_token=99, vocab_size=64) -> dict[str, torch.Tensor]`

CUDA only (raise `RuntimeError` if CUDA is unavailable). Runs the real `CandidateSampler.sample` once:

- `scores`: float32 `[R, S, K, K]` selector scores; `candidate_ids`: int64 `[R, S, K]` (ids `< vocab_size`);
- `idx_mapping`: int32 or int64 `[R * S]`, the request-state index of each flat slot (`-1` = no request);
- before the call, `CandidateSampler.scores` is filled with `poison` (simulates leftover memory), and
  the draft token buffer is filled with `sentinel_token`;
- draft logits cache: a replicated cache of shape `[R, S, vocab_size]` filled with -inf
  (`row_mapping=None`), used only when `probabilistic=True` (otherwise no cache, greedy drafting);
- temperature 1.0 and seed 0 for every request; `sample_pos` all ones; `use_fp64=False`.
Returns `{"tokens": [R, S] int64, "realized": [R, S, K] float32 (CandidateSampler.scores after the
call), "draft_logits": [R, S, vocab_size] float32 or None}`.

### `leaked(draft_logits: torch.Tensor | None, poison: float = float("nan")) -> bool`

True if any value of `draft_logits` matches `poison` (for NaN poison: any NaN; otherwise exact
equality). `None` returns False.
