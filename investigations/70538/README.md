# Investigation: vLLM issue #70538 ("!!!!" from DFlash2 probabilistic drafting)

Our own investigation of [vllm-project/vllm#70538](https://github.com/vllm-project/vllm/issues/70538),
kept on this fork. It is **not** meant for an upstream PR: upstream already has a fix PR,
[#70561](https://github.com/vllm-project/vllm/pull/70561), which ports the unmerged safety patch
`31840cf`. Our goal is to pinpoint the cause ourselves, group by group, with tests.

## The bug in short

- **Setup:** Qwen3.8-27B with a DFlash2 drafter, 7 guesses per round,
  `draft_sample_method: "probabilistic"` ("lucky mode").
- **Symptom:** an answer stops at "... She" and continues with hundreds of `!`, which is token id 0.
- **Greedy drafting** ("top-guess mode") never showed it in two months of use.
- **Likely chain:** one NaN, or a row that is all -inf, in the drafter's saved candidate scores
  makes every proposal probability NaN. Rejection sampling then rejects the draft, the residual is
  -inf for every token, and the resample falls back to index 0, which is `!`.

Details: [`docs/bug-report.md`](docs/bug-report.md). Plain-words walkthrough:
[`docs/bug-explained.md`](docs/bug-explained.md).

## The plan: 3 groups, one test script each

From [`docs/problems.md`](docs/problems.md):

| Group | Question | Problems |
| --- | --- | --- |
| **1** | Where do the broken numbers come from? | 1: the drafter's math produces nonfinite scores. 2: uninitialized or stale `CandidateSampler.scores` leaks into the draft logits cache. |
| 2 | How do broken numbers become "!"? | 3: check and repair have no defense. 4: an all -inf residual resolves to token 0. |
| 3 | Side problems | 5: slot validity. 6: why "!" repeats. 7: no reproduction. |

For each group: write a minimal script, validate the script with its own tests, write 10-15 tests
for the group, then have fresh agents review the tests to remove author bias.

## Group 1 (this branch)

Folder [`group1/`](group1/):

| File | What it is |
| --- | --- |
| `SPEC.md` | Contract of the helper script, written first |
| `group1.py` | Minimal helper script: `nonfinite_counts`, `broken_rows`, `score_rows`, `selector_report`, `walk_and_cache`, `leaked` |
| `test_script.py` | 10 tests that validate the helper against the contract (written from `SPEC.md` only) |
| `test_group1.py` | 12 investigation tests for Problems 1 and 2. Each docstring says what a pass and a fail mean. |
| `conftest.py` | Puts this folder on `sys.path` |

### How to run

From the repo root, with the project venv:

```bash
.venv/bin/python -m pytest investigations/70538/group1 -v
```

- **Mac / no CUDA:** the CPU tests run; the 5 Problem 2 tests skip (the kernels are Triton).
- **One NVIDIA GPU:** everything runs.

### Results so far (Mac, no CUDA)

`1 failed, 20 passed, 5 skipped`.

- **Script validation:** `test_script.py` 12/12 runs pass (10 tests, one with 3 parameters).
- **Problem 1, CPU path:**
    - healthy inputs never give broken rows (fp32 and bf16);
    - one NaN in `hidden` or `unary` breaks exactly the 3 rows of its step;
    - one NaN codebook row breaks exactly one row;
    - an all -inf row passes straight through, so the selector has no guard.
- **One failure,** `test_p1_large_fp16_values_stay_finite`: the CPU reference does the einsum in
  fp16 and overflows to +inf. The Triton kernel multiplies in fp32 and accumulates in fp32, so this
  case is a CPU/GPU difference, not the reporter's cause.
- **Problem 2:** not run yet (needs a GPU). From the code, the mismatch case
  (step 0 = -1, later steps valid) should leak poison into the draft logits cache. It is still
  unknown whether real input prep can produce that mismatch.

### Review findings to fix before a GPU run

A fresh reviewer marked the tests **not ready for a GPU run yet**:

1. **High.** The Problem 1 tests use CPU tensors, so they never exercise the production Triton
   kernel `_dflash2_score_edges_kernel`. Parametrize over cpu and cuda.
2. **High.** Label the fp16 failure as a CPU-path difference. Add a CUDA fp16 test where
   `|pred * hidden| > 65504`, because the Triton kernel casts `weighted` back to the table dtype
   before `tl.dot`.
3. **Medium.** `test_p2_later_invalid_step_gets_placeholder_token` expects `-1`, which no kernel on
   main writes. Assert what we want to learn instead.
4. **Medium.** `test_p2_greedy_mode_writes_no_draft_logits` cannot fail. Replace it with the new
   lead: greedy mode reads `candidate_sampler.scores` through `_maybe_predict_acceptance`.
5. **Medium.** In `group1.py`, `walk_and_cache` sizes `cached_candidate_ids` and `draft_logits` by
   request count, but they are indexed by request state.

Lower items: `leaked` with a -inf poison matches the cache fill; two tests are documentation only
and cannot fail.

## Next steps

1. Fix review items 1-5, re-run on the Mac, fresh re-review.
2. One GPU session (1-2 h): run Group 1 fully.
3. Groups 2 and 3 with the same method.
