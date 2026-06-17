# HYPOTHESIS: rsqrt_lowp

**Date pre-registered:** 2026-04-17
**Author:** (fill in)
**Status:** ☑ pre-registered ☐ dev tested ☐ test tested ☐ concluded

## The Claim

Dropping RMSNorm's rsqrt precision from FP32 to FP16 (no Newton correction) will cause a **measurable but bounded regression** on reasoning-heavy benchmarks (GSM8K, HumanEval) and **no measurable regression** on log-likelihood benchmarks (MMLU, HellaSwag). Adding one Newton refinement step will recover baseline scores to within noise.

The motivation is the Bakhshali / Heron lineage of iterative refinement: the ancient math result from /home/mk/apps/AncientMath showed 1 Bakhshali step ≈ 2 Newton steps on rsqrt, with cubic convergence. Here we test the *other* direction — how much does the final Newton step matter when the initial estimate is already coarse?

## The Modification

Two variants, tested against the same baseline:

**`rsqrt_lowp`** — FP16 rsqrt, no correction:
```python
variance = x.pow(2).mean(-1, keepdim=True) + eps
y = torch.rsqrt(variance.to(float16)).to(float32)  # ~10 bits precision
return weight * (x * y)
```

**`rsqrt_lowp_1newton`** — FP16 estimate + 1 Newton step in FP32:
```python
variance = x.pow(2).mean(-1, keepdim=True) + eps
y = torch.rsqrt(variance.to(float16)).to(float32)
y = y * (3.0 - variance * y * y) * 0.5              # ~20 bits precision
return weight * (x * y)
```

Both are applied to all RMSNorm modules uniformly (no per-layer schedule).

## Metrics (committed before running)

Primary metric:
- **Mean KL divergence** of next-token logits across 5 reference prompts:
  - `rsqrt_lowp`: expected **1e-3 to 1e-2** (measurable, not catastrophic)
  - `rsqrt_lowp_1newton`: expected **≤ 1e-4** (within fp16 rounding of baseline)

Secondary metrics (per benchmark, vs. frozen noise-floor 95% CI):

| Benchmark    | rsqrt_lowp          | rsqrt_lowp_1newton |
|--------------|---------------------|--------------------|
| MMLU         | within CI           | within CI          |
| HellaSwag    | within CI           | within CI          |
| GSM8K        | **below CI** (-1 to -3 pp) | within CI          |
| HumanEval    | **below CI** (-1 to -4 pp) | within CI          |
| IFEval       | within CI           | within CI          |

Rationale for the asymmetry: generation benchmarks compound per-token error over long trajectories; log-likelihood benchmarks compare exactly 4 (MMLU) or 4 (HellaSwag) pre-specified continuations, so small logit drift rarely flips the argmax.

## Decision Rule

Ordered test — run `rsqrt_lowp` first, then `rsqrt_lowp_1newton`:

**`rsqrt_lowp` interpretation:**
- ACCEPT: at least one of {GSM8K, HumanEval} drops below noise CI AND at least one of {MMLU, HellaSwag} stays within CI. This confirms the asymmetry.
- REJECT: all five stay within CI (precision doesn't matter as hypothesized).
- REJECT (other direction): MMLU or HellaSwag drops out of CI (precision matters *more* than hypothesized — the asymmetry story is wrong).
- FLAG: all five drop out of CI (catastrophic, likely a bug — fp16 eps underflow?).

**`rsqrt_lowp_1newton` interpretation:**
- ACCEPT: all benchmarks within CI AND KL ≤ 1e-4. Confirms that one Newton step recovers the precision.
- REJECT: any benchmark outside CI. Would mean 1 Newton step is insufficient — interesting finding either way.

## Expected Outcome

GSM8K and HumanEval drop by 1–4 percentage points under `rsqrt_lowp`; MMLU and HellaSwag are unchanged. One Newton step fully recovers all five. This would validate two things at once:

1. The noise-floor methodology is sensitive enough to detect a ~1pp change (and the CI isn't so wide it catches everything).
2. Newton iteration really does recover precision exponentially — one step is enough for this model size.

If MMLU also drops, we've learned that even log-likelihood scoring is fragile to norm precision, which would surprise me.

## Test Run Result

(fill in AFTER ONE test run only — per variant)

### rsqrt_lowp
- KL divergence: <value>
- MMLU: <score> (baseline <m>±<ci>) → <in-CI / out>
- HellaSwag: <score> → <in-CI / out>
- GSM8K: <score> → <in-CI / out>
- HumanEval: <score> → <in-CI / out>
- IFEval: <score> → <in-CI / out>

### rsqrt_lowp_1newton
(same structure)

## Conclusion

(fill in based on the pre-committed decision rule)
