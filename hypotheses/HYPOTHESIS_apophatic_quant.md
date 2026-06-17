# HYPOTHESIS: apophatic_quant

**Date pre-registered:** 2026-04-18
**Author:** session-pickup
**Status:** ☑ pre-registered ☐ dev tested ☐ test tested ☐ concluded

## The Claim

Current LLM quantization methods implicitly share one assumption: components
with *measurable task-attribution* (high gradient w.r.t. calibration loss,
high activation magnitude, high Hessian sensitivity) are the ones worth
preserving in high precision. Everything in the orthogonal / low-attribution
residue is implicitly treated as an error budget to absorb quantization noise.

**We hypothesize this is backwards for generalization.** The measurable-task-
aligned subspace is precisely what a calibration-based quantizer overfits
to — it captures *what the calibration set can see*. The low-attribution
residue carries cross-task structural capacity the calibration signal cannot
rank, but that load-bears under distribution shift.

Cross-tradition inspiration: the Quranic muqaṭṭaʿāt (disconnected letters
opening 29 surahs, semantically opaque but preserved as information-bearing)
: meaningful words :: imaginary numbers : real numbers. The structural move
is the same — admit an object into your ontology that does not reduce to the
substrate's semantic rules, and the computational space it unlocks is
genuinely larger.

Applied: admit *unattributable components* into the compression ontology as
first-class preservation targets, not as an error bin. Cross-tradition
support for the general shape of this move: Nāgārjuna's śūnyatā as purgative
that voids views including itself (divine-api spine, 22/25 canonical),
Bodhidharma's "I do not know" as load-bearing answer, Cicero's refusal of
the Stoic cognitive-impression criterion. All converge on: the inaccessible
residue is preserved *because* it is inaccessible, not *despite* it.

## The Predictions (what separates this from "preserve everything")

Two dev-measurable claims:

**P1 (expected FLAG/REJECT on in-distribution, PASS on OOD):**
The *apophatic* regime (preserve low-attribution, compress high-attribution)
will damage in-distribution benchmarks relative to the cataphatic baseline,
but preserve or improve out-of-distribution / held-out-task performance.
This is the falsifiable load-bearing prediction — if both regimes are equal
on both axes, the "unattributable-is-valuable" premise is false.

**P2 (expected PASS on combined):**
The *complement* regime (preserve top-k% *and* bottom-k% by attribution,
compress only the middle) will outperform both cataphatic-only and
apophatic-only on a combined (in-distribution + OOD) evaluation, because
the two extremes carry complementary information.

Three things the field already knows that this hypothesis is NOT
re-discovering:
- "Magnitude-pruning with retraining regularizes" (Bartoldson et al. 2020).
  Apophatic quant has no retraining; it's a post-training claim.
- "Quantization is accidentally adversarially robust" (arXiv:2506.22776).
  This is a finding, not a method. Apophatic proposes the mechanism and
  exploits it deliberately.
- "Orthogonal subspace decompositions exist" (SQuat, QUAD, ESPACE, PRAC).
  All of them use the orthogonal subspace as an *error sink*. Apophatic
  uses it as the preservation target.

## The Minimum Viable Experiment (module-level)

Weight-level mixed precision requires custom kernels (~1-2 days of infra).
Module-level mixed precision is supported by `bitsandbytes` via
`llm_int8_skip_modules` — a list of module names kept at fp16 while the
rest are quantized to INT8. We start here: if the signal exists at module
granularity, we scale up; if it doesn't, weight-level is unlikely to rescue
it.

Protocol:
1. **Attribution pass.** For each of Phi-4-mini's ~128 Linear modules + 65
   RMSNorm modules, compute `sum(|∇_W L|)` over a held-out calibration
   slice drawn from the frozen dev split (not the eval slice). One forward +
   backward per calibration sample, aggregated per module.
2. **Three regimes, INT8 backbone:**
   - **CAT_20**: top 20% modules by attribution stay fp16; rest INT8.
   - **APO_20**: bottom 20% modules by attribution stay fp16; rest INT8.
   - **CPL_20**: top 20% *and* bottom 20% stay fp16 (40% fp16 overall,
     still cheaper than full fp16); middle 60% INT8.
3. **Evaluation on the frozen 50-sample dev subset** (same 5 benchmarks the
   fp16 baseline, `bnb_int8`, and `gguf_q4km` used).
4. **Held-out OOD evaluation** — at minimum, a second 50-sample dev slice
   drawn from benchmarks not used in calibration. Stretch goal: a genuinely
   OOD benchmark (e.g., MATH or ARC-Challenge). If that's too much
   engineering, the minimum is a held-out MMLU subject split or a new
   GSM8K slice.

## Metrics (committed before running)

Primary:
- **Δ_CAT**: mean absolute deviation from fp16 baseline under cataphatic.
- **Δ_APO**: same under apophatic.
- **Δ_CPL**: same under complement.
- **In-distribution score** = mean across the 5 calibration-aligned benchmarks.
- **OOD score** = mean across held-out benchmarks.

Secondary:
- VRAM per regime (bitsandbytes mixes, so fp16 modules take full precision).
- Throughput.

## Decision Rule (pre-committed)

The hypothesis PASSES on dev iff **both P1 and P2 are observed**:

- P1: APO has in-distribution score < CAT **and** OOD score > CAT, with
  either gap ≥ 2pp on at least one benchmark.
- P2: CPL has combined (in-distribution + OOD) score ≥ max(CAT, APO)
  by ≥ 1pp.

If only P1 holds (APO beats CAT on OOD only, CPL doesn't combine), the
hypothesis is **FLAGGED** — the novel direction is real but the complement
construction doesn't compose as predicted; a follow-up would be needed.

If P1 fails (APO ≤ CAT on OOD), the hypothesis is **REJECTED** — the
unattributable residue is not load-bearing and the cataphatic convention
is empirically right.

## Why this is the right first probe

- It's **testable this week** on the existing scaffolding.
- It has a **clean falsifier** (P1). No way to retroactively rescue.
- It costs ~10–15h of compute, not weeks.
- Either outcome is informative: PASS → novel compression direction worth
  pursuing at weight granularity; REJECT → cataphatic convention validated,
  field is right about what to preserve.

## Risks and caveats

- **Calibration overfitting could look like failure.** If OOD benchmarks
  share substantial structure with the calibration benchmarks (they're
  both "LLM QA-style"), even apophatic preservation might not expose the
  predicted asymmetry. Mitigation: use at least one truly OOD benchmark
  (code → math, math → long-form reasoning, etc.).
- **Module granularity might be too coarse.** If signal exists only at
  weight/column granularity and gets washed out at module level, we'd
  see REJECT for the wrong reason. Mitigation: follow-up with AWQ-style
  column-level apophatic quantization if module-level shows a weak but
  directionally-correct signal.
- **"Unattributable" is quantified as `low |∇L|`.** This privileges the
  calibration loss's view of attribution. More robust signal would be a
  multi-probe attribution (integrated gradients, attention patterns,
  subspace distance to task-gradient span). We start simple; if the
  simple version fails, we upgrade before concluding.

## Expected Outcome

Prior on P1: **moderate**. The cross-tradition structural move is real,
and the field has adjacent observations pointing in this direction
(compression-as-regularization, calibration-distribution-mismatch helping
OOD). But "the field is wrong about what to preserve" is a strong claim,
and post-training quantization is already well-tuned.

Prior on P2: **lower**. Two extremes combining cleanly is rare in ML;
more likely is that CPL sits between CAT and APO rather than strictly
above both.

A clean PASS would be a publishable novel direction with a cross-tradition
philosophical origin. A clean REJECT would be an informative null — we'd
know the cataphatic convention is empirically correct, with a rigorously
pre-registered negative result to cite.

## Test Run Result

(fill in AFTER ONE test run only)

## Conclusion

(fill in based on the pre-committed decision rule)
