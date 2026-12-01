# #70538: all problems to tackle

Issue: <https://github.com/vllm-project/vllm/issues/70538> — DFlash2 probabilistic drafting emits runs
of token 0 ("!!!!"). Code refs are main @ c6dbe55260baa2195983184e4287ff7da3a003d6. Related docs in this folder (`docs/`):
`bug-report.md` (bug write-up), `bug-explained.md` (plain-words walkthrough).

Status key: **Confirmed** = read in code and/or checked with math. **Suspected** = fits the code,
not proven. **Unknown** = needs data we do not have.

## Summary table

| # | Group | Problem | Status | First test |
| --- | --- | --- | --- | --- |
| 1 | Source | Drafter math produces nonfinite scores | Unknown | Needs reporter's model/text |
| 2 | Source | Uninitialized / stale scores leak into the draft logits cache | Suspected | GPU: poison `self.scores` with NaN |
| 3 | Chain | Check and repair have no defense against a nonfinite proposal | Confirmed (CPU math) | GPU: inject a broken proposal row |
| 4 | Chain | An all `-inf` residual silently resolves to token 0 | Confirmed on CPU, GPU tie TBD | Same GPU test as 3 |
| 5 | Side | Slot validity: per-step check missing, no `-1` placeholder written | Confirmed in code | GPU: unit test on the walk kernel |
| 6 | Side | Why "!" repeats for hundreds of tokens | Unknown | Falls out of tests 2 and 3 |
| 7 | Side | No deterministic reproduction | Confirmed | Build synthetic tests (1-5) |

---

## Group 1: Where the broken numbers come from

### Problem 1: the drafter's math produces nonfinite scores

- **What:** the candidate selector (`model.model.candidate_selector`, called from
  `_score_candidates`, speculator.py:267-279) returns NaN or all `-inf` scores for some inputs.
- **Suspects:**
    - the drafter runs with a "YaRN 2x config copy", i.e. stretched past its trained length;
    - overflow in the selector's edge scores (bf16 or fp32);
    - extreme scores divided by a low request temperature in `gumbel_noised_argmax` (gumbel.py:189-192).
- **Status:** unknown. The reporter has one captured case and no scores.
- **How to find:** add a debug check for nonfinite scores right after `_prepare_candidates`; ask the
  reporter to run with it, or replay their prompt if they can share it.
- **Fix:** depends on the cause. Do this only if problem 2 does not explain the symptom.

### Problem 2: uninitialized or stale scores leak into the draft logits cache (new)

- **What:** `CandidateSampler.scores` is `torch.empty` (speculator.py:123), so it starts as
  uninitialized memory. Two kernels judge slot validity differently:
    - `_selector_walk_kernel` writes `self.scores` only where the **step-0** `req_state >= 0`
    (lines 38-39, store masked by `mask & valid`, lines 72-76);
    - `_cache_draft_logits_kernel` copies `self.scores` for every flat slot whose **own**
    `req_state >= 0` (lines 97-111).
- **Risk:** if the two views ever disagree for a slot, the cache copies leftover numbers from an
  earlier batch, or uninitialized memory (possibly NaN), into the draft logits row. That would
  produce problem 3 with no fault in the drafter model, and could repeat every round (problem 6).
- **Also:** adaptive verification reads `candidate_sampler.scores[:num_reqs]` (line 246), so
  garbage there could also skew the acceptance prediction.
- **Open question:** input prep (`dflash/speculator.py:937-943`) seems to mark all `num_steps` slots
  of a request together. Can the views disagree at all? Check padding rows, CUDA graph replay with
  fewer requests, and requests that finish mid-batch.
- **How to test (GPU):** fill `self.scores` with NaN before the walk; run the walk + cache kernels
  with a mixed `idx_mapping` (some `-1` slots); assert no NaN reaches `draft_logits.values`.
- **Fix:** make both kernels use the same validity rule (per-step `req_state` equal to the row's
  step-0 `req_state`); have the walk write `-inf` realized scores for invalid slots (31840cf does
  this); optionally initialize `self.scores` to `-inf`.

## Group 2: How broken numbers turn into "!"

### Problem 3: check and repair have no defense against a nonfinite proposal

- **Chain (checked with torch on CPU):**
  1. The draft logits row is `-inf` except the K candidate scores (`draft_logits_spec`, line 208).
  2. One NaN, or all `-inf`, makes the row's logsumexp NaN / `-inf`, so every draft log prob is NaN.
  3. Accept test `target_logprob > log(u) + draft_logprob` (rejection_sampler_utils.py:716) is
     always False: reject.
  4. Residual `ratio = exp(draft - target)` is NaN; `NaN < 1.0` is False, so `residual_logits` is
     `-inf` everywhere (lines 986-991).
- **Why greedy drafting is safe:** no draft logits are written; the one-hot branch (lines 993-1003)
  uses only target logits.
- **Fix options:**
    - **A. August patch (31840cf):** sanitize nonfinite scores, fall back to one-hot on index 0.
    Stops "!" but biases the proposal (reviewer concern).
    - **B. Recommended: emit the `-1` placeholder for a nonfinite row.** Rejection already handles it:
    verification stops (lines 601-609) and resample uses the target logits directly
    (lines 945-948, "-1 placeholder token ... directly use the target logits"). Output follows the
    target distribution exactly; cost is no draft gain at that position.
    - **C. Defense in the rejection sampler:** if the draft log-sum-exp is nonfinite, treat the
    position like a `-1` placeholder. Covers every speculator, not just DFlash2. Larger change;
    propose to maintainers, do not do it alone.

### Problem 4: an all `-inf` residual silently resolves to token 0

- **What:** Gumbel argmax over a row that is `-inf` everywhere returns index 0 (token id 0, "!" in
  Qwen) instead of failing. A broken state looks like valid text.
- **Status:** `torch.max` returns index 0 on CPU (checked). The Triton `tl.max(...,
  return_indices=True)` tie-break across vocab blocks still has to be confirmed on a GPU.
- **Fix:** covered by fixing problem 3 (B or C). Optional: a debug-only assert when the residual mass
  is zero.

## Group 3: Side problems

### Problem 5: slot validity

- **Gap 2:** `valid` comes from step 0 only (lines 38-39); later steps are never re-checked.
- **Gap 3:** `tl.store(tokens_ptr + flat, token, mask=valid)` (line 78) writes nothing for an
  invalid slot, so it keeps a stale token from an earlier batch. The `other=0` on line 77 never
  reaches memory. The `-1` "no guess here" placeholder is never written, though rejection supports it.
- **Gap 4:** the cache kernel lacks the `req_state == row_req_state` check (see problem 2).
- **Fix (from 31840cf, ported to `CandidateSampler`):**
  `valid &= tl.load(req_state_ptr + flat) == req_state`; `other=-1` and an unmasked token store;
  realized scores stored as `tl.where(valid, scores, -inf)`; cache mask adds
  `req_state == row_req_state`.
- **Tests:** port `test_selector_invalid_step_emits_placeholder`.

### Problem 6: why "!" repeats for hundreds of tokens

- **Status:** unknown. One "!" needs one broken row; hundreds need the broken state to persist.
- **Leads:** problem 2 fits well (the same stale memory copied every round); a persistent NaN in the
  request's drafter state would also fit.
- **How to find:** in the GPU tests for problems 2 and 3, run several rounds and watch whether the
  broken row persists.

### Problem 7: no deterministic reproduction

- **Status:** confirmed. The reporter has one occurrence, no scores, no prompt.
- **Plan:** synthetic kernel-level tests (no 27B model needed):
  1. walk kernel with NaN / all `-inf` scores (port the two 31840cf tests);
  2. walk + cache with poisoned `self.scores` and mixed `idx_mapping` (problem 2);
  3. rejection sampler with a broken draft logits row: assert the output is never token 0 by
     accident, and with fix B, matches target-only sampling.
- Then ask the reporter to run the patch on their setup (they offered).

---

## Order of work

1. **Mac:** port the guards (problem 5), implement fix B for problem 3, write the three synthetic
   tests (problem 7).
2. **One GPU, 1-2 h:** run the tests on main first (expect failures that prove problems 2-4), then
   with the patch.
3. **Comment on the issue** with the evidence, propose fix B vs the 31840cf one-hot, and ask the
   reporter to test.
4. **Only if problem 2 does not explain it:** chase problem 1 with the reporter.
