# HYPOTHESIS: bakhshali_rsqrt

**Date pre-registered:** 2026-04-17
**Author:** (fill in)
**Status:** ☑ pre-registered ☑ dev tested ☐ test tested ☐ concluded

## The Claim

Replacing the rsqrt in Phi-4-mini's RMSNorm with the Bakhshali Manuscript's closed-form 2-step Newton expression (~3rd–7th century CE) will produce **no measurable change** in benchmark scores, because it's algebraically equivalent in infinite precision and differs only in floating-point rounding.

## The Modification

Current RMSNorm in Phi-4-mini (pseudocode):
```
def rms_norm(x, weight, eps):
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return weight * x
```

Modified version:
```
def rms_norm_bakhshali(x, weight, eps):
    variance = x.pow(2).mean(-1, keepdim=True) + eps
    # Bakhshali: A + P1 − P2 = 1 step ≡ 2 Newton steps on 1/√v
    # For y = 1/√v, Newton step is y' = y * (3 − v * y²) / 2
    # Applying twice in closed form: the Bakhshali arrangement
    y = torch.rsqrt(variance)                 # 1st-order hardware estimate
    vy2 = variance * y * y                    # v * y²
    y = y * (3.0 - vy2) * 0.5                 # 1st Newton correction
    vy2 = variance * y * y
    y = y * (3.0 - vy2) * 0.5                 # 2nd Newton correction (= Bakhshali form applied)
    return weight * (x * y)
```

## Metrics (committed before running)

Primary metric:
- **KL divergence of next-token logit distributions** on a held-out prompt set: **expected ≤ 1e-4** (within FP16 rounding noise)

Secondary metrics:
- MMLU-mini accuracy: expected **no change (within ±0.5pp of baseline 95% CI)**
- GSM8K-mini exact match: expected **no change**
- HumanEval-mini pass@1: expected **no change**
- HellaSwag-mini accuracy: expected **no change**
- IFEval-mini strict compliance: expected **no change**
- Wall-clock latency per token: expected **slightly slower** (extra compute per step, no algorithmic gain)

## Decision Rule

- **PASS (null-confirmed)**: all 5 benchmark scores within noise floor 95% CI of baseline; KL divergence ≤ 1e-4. This is the EXPECTED outcome and confirms the infrastructure works.
- **REJECT (unexpected effect)**: any benchmark score outside CI, OR KL divergence > 1e-2. This would indicate an implementation bug, not a discovery.
- **FLAG**: intermediate results (small but detectable drift) → investigate numerical precision.

## Expected Outcome

This modification should produce identical model outputs up to FP16 rounding. Any visible effect on benchmarks would mean:
- (a) we introduced a bug in the modification
- (b) the rsqrt precision mode differs between hardware rsqrt and our software version
- (c) there's a subtle issue in how eps is combined with the Newton iterations

The scientific value is **negative**: confirm the infrastructure works by testing a modification where we know the answer. Once this passes, subsequent hypotheses have credibility.

## Dev Run Result (2026-04-18)

Apples-to-apples dev run at `--limit 50` (same first-50 subset the noise floor measured),
bakhshali vs. baseline:

| Bench | Baseline | Bakhshali | Δ |
|---|---|---|---|
| mmlu | 0.6400 | 0.6400 | 0 |
| gsm8k | 0.8600 | 0.8600 | 0 |
| humaneval | 0.7000 | 0.7000 | 0 |
| hellaswag | 0.7600 | 0.7600 | 0 |
| ifeval | 0.9600 | 0.9600 | 0 |

Equivalence check: max_abs_logit_diff = 6.25e-2, max KL = 5.42e-5 (below the 1e-4 threshold).
Raw log at [results/bakhshali_rsqrt/dev_run/bakhshali/20260418_013145.json](../results/bakhshali_rsqrt/dev_run/bakhshali/20260418_013145.json).

A prior `--limit 20` run flagged MIXED because the noise floor was measured on 50 samples
and the bakhshali slice on 20 — the first 20 dev samples differ from the first 50. Matching
the sample set removes the apparent drift.

Per the decision rule: **PASS (null-confirmed)** on dev. Safe to proceed to the one-shot test-split run.

## Test Run Result

(fill in AFTER ONE test run only)

## Conclusion

(fill in based on the pre-committed decision rule)
