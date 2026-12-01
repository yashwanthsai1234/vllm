# #70538: DFlash2 probabilistic drafting emits runs of token 0 ("!!!!")

Issue: <https://github.com/vllm-project/vllm/issues/70538> (filed 2026-11-28, 0 comments, 0 PRs at
the time of writing). Status: chosen as next issue, not claimed yet.

## Report

- vLLM 0.34.0, 1x RTX PRO 6000 Blackwell (SM120), target Qwen3.8-27B (NVFP4 KV cache),
  drafter Qwen3.8-27B-DFlash2.
- `--speculative-config '{"method":"dflash", ..., "num_speculative_tokens":7,
  "draft_sample_method":"probabilistic"}'`, prefix caching on, sampled and greedy requests mixed.
- Symptom: a sampled request's reasoning text stops mid-word ("... She") and continues with
  several hundred `!` (token id 0 in the Qwen vocab).
- Two months of greedy drafting on the same build: never seen. Within a day of switching to
  probabilistic drafting: seen. Mitigation: back to greedy drafting.
- No deterministic repro yet. The reporter offers to test a patch.

## Where the code is

`vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py` (main @ c6dbe55260baa2195983184e4287ff7da3a003d6):

- `_selector_walk_kernel` (line 20): one program per request row, walks `num_steps` steps.
  At each step it loads the `top_k` candidate scores that follow the previous pick
  (`score_base = (flat * top_k + previous) * top_k`), picks one with `gumbel_noised_argmax`
  (temperature 0 for greedy drafting, the request temperature for probabilistic drafting),
  stores the realized scores and the drafted token.
- `_cache_draft_logits_kernel` (line 83): writes the realized scores of the K candidates into the
  vocab-sized draft logits row (all other entries stay `-inf`, see `draft_logits_spec`, line 208).
  Rejection sampling reads this row as the proposal distribution q.
- `SAMPLE_PROBABILISTIC=draft_logits is not None` (line 159): only probabilistic drafting writes
  the cache.

## The four gaps (all confirmed on main)

| # | Line | Gap |
| --- | --- | --- |
| 1 | 46-50, 61 | No guard against nonfinite scores. NaN or all `-inf` scores go straight into the pick and into the cached proposal. |
| 2 | 38-39 | `valid` comes from the step-0 `req_state` only. Later steps are never re-checked. |
| 3 | 77-78 | `tl.load(..., mask=valid, other=0)` then `tl.store(..., mask=valid)`: the masked store writes nothing, so an invalid slot keeps a stale token from an earlier batch (the `other=0` never reaches memory). The report says "token id 0"; the real effect is a stale token. Never an explicit placeholder. |
| 4 | 97-101 | `_cache_draft_logits_kernel` checks `row >= 0` but not that the step belongs to the same request as step 0. |

## Likely mechanism (matches the code; not yet proven on a GPU)

The draft logits row holds `-inf` everywhere except the K candidate scores. If those K scores are
all `-inf`, or **any one of them is NaN**:

1. `draft_lse = logsumexp(row)` is `-inf` (all `-inf`) or NaN (one NaN).
2. `draft_log_probs = draft_logits - draft_lse` is NaN for every token (`-inf - -inf = NaN`).
3. Accept test (`rejection_sampler_utils.py:716`): `target_logprob > log(u) + NaN` is False, so the
   draft is rejected.
4. Resample (`rejection_sampler_utils.py:986-991`): `ratio = exp(NaN - target) = NaN`,
   `NaN < 1.0` is False, so `residual_logits` is `-inf` for every token.
5. Gumbel argmax over an all `-inf` row returns index 0, which is token id 0, `!`.

Steps 1-5 were checked with torch on CPU (`logsumexp` of all `-inf` = `-inf`; with one NaN = NaN;
`argmax` of all `-inf` = 0). The Triton tie-break on an all `-inf` row still has to be confirmed on a GPU.

Greedy drafting never writes the cache, and greedy verification compares against the target argmax,
so this path is closed there. That matches "only with probabilistic drafting".

Note: rejection sampling already understands a `-1` placeholder draft token
(`rejection_sampler_utils.py:601-609`: "-1 is used for placeholder draft token ids that should be
rejected"). The drafter never emits one today.

## Reference fix: commit 31840cf (unmerged)

`31840cf3ead3632f3c99db4a24e4aba39ad54ef6`, "Patches for probabilistic drafting safety", by a
maintainer on the #52816 branch. #52816 merged on 2026-08-21 without it. It changed
`speculator.py` +35/-19 and `tests/v1/spec_decode/test_dflash2.py` +76/-3. It was written against
the old file layout, so it has to be ported to today's `CandidateSampler`:

- Per-step check: `valid &= tl.load(req_state_ptr + flat) == req_state` (gap 2).
- Nonfinite guard before the pick (gap 1): NaN becomes `-inf`; if any `+inf`, one-hot on the first
  `+inf`; if all `-inf`, one-hot on index 0 (score 0.0, others `-inf`).
- Realized scores: store `tl.where(valid, scores, -inf)` for every slot (gap 3).
- Drafted token: `other=-1` and an unmasked store, so an invalid slot is always `-1` (gap 3).
- Cache kernel: also require `req_state == row_req_state` (gap 4).
- Tests: `test_selector_invalid_step_emits_placeholder`,
  `test_selector_nonfinite_scores_fall_back_to_one_hot` (3 cases), both CUDA-only.

## Open questions

- Where do nonfinite scores come from? The reporter asks for the source, not only a mask, because
  the one-hot fallback slightly changes the proposal distribution (the original review concern).
  Candidates to check: the candidate selector's edge scores, the YaRN 2x drafter config, fp32
  overflow at high scores divided by a low temperature.
- Does gap 2 ever happen? Input prep (`dflash/speculator.py:937-943`) marks every query offset of a
  request as a sample slot, so the per-step mismatch may be purely defensive. Find out before
  claiming it as a cause.
- `LiLiCorr` shares `CandidateSampler`; the fix covers it too. Check its tests.

## Plan

1. Mac: port the guards to `CandidateSampler`, port the two tests, add a test that runs rejection
   sampling with an all `-inf` / one-NaN proposal and asserts the output is never token 0 by
   accident.
2. One rented NVIDIA GPU, 1-2 h: run `tests/v1/spec_decode/test_dflash2.py` and the rejection
   sampler tests before and after the patch. A "before" failure proves the mechanism.
3. Ask the reporter to run the patch on their setup.
4. Then look for the source of the nonfinite scores.

## New findings (2026-11-30)

- **Possible source that is not the drafter model:** `CandidateSampler.scores` is `torch.empty`
  (speculator.py:123), so it starts as uninitialized memory. The walk writes it only for slots where
  the step-0 `valid` holds (`mask & valid`). The cache kernel copies `self.scores` for every flat
  slot whose own `req_state >= 0` (gap 4). If those two validity views ever disagree, the cache
  copies leftover or uninitialized numbers (possibly NaN) into the draft logits row. Test on GPU by
  filling `self.scores` with NaN before the walk and checking whether any NaN reaches draft logits.
  Adaptive verification also reads `candidate_sampler.scores` (line 246).
- **A remedy with no bias:** a `-1` placeholder already makes rejection stop and resample straight
  from the target logits (`rejection_sampler_utils.py:945-948`: "-1 placeholder token ... directly
  use the target logits"). So for a nonfinite row the walk can emit `-1` instead of the one-hot
  fallback. The output is then exactly the target distribution at that position, which answers the
  reviewer's bias concern on 31840cf. Cost: no draft gain at that position.
