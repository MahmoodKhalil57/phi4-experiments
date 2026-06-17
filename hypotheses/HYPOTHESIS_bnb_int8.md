# HYPOTHESIS: bnb_int8

**Date pre-registered:** 2026-04-18
**Author:** session-pickup
**Status:** ☑ pre-registered ☑ dev tested ☐ test tested ☑ concluded (REJECT on dev — not escalated to test)

## The Claim

Loading Phi-4-mini-instruct with `bitsandbytes` 8-bit Linear quantization
(`load_in_8bit=True`, equivalent to `LLM.int8()` — per-column FP16 outlier path
+ INT8 vector-wise for the rest) produces **no meaningful change** in benchmark
scores vs. the fp16 baseline, at roughly **half the VRAM**.

This is the cheapest lever for "same intelligence, cheaper machine" —
if it holds, INT8 is a drop-in for deployment on 4 GiB GPUs and lower-cost cloud tiers.

## The Modification

No code change to the model. Only the load path:

```python
from transformers import BitsAndBytesConfig
bnb = BitsAndBytesConfig(load_in_8bit=True)
model = AutoModelForCausalLM.from_pretrained(
    "microsoft/Phi-4-mini-instruct",
    quantization_config=bnb,
    device_map={"": 0},
)
```

Effect: all 128 `nn.Linear` modules become `Linear8bitLt`. RMSNorm, Embedding,
and LM head stay fp16.

VRAM observed on the smoke test: **4.15 GiB** (vs 7.15 GiB fp16). Load time
similar to fp16 after cache warm.

## Metrics (committed before running)

Primary metric (benchmark-level, because INT8 introduces genuine quantization
noise and we don't expect logit-level KL to be tiny):

- **Per-benchmark score deviation from fp16 baseline ≤ 0.02 (2pp) absolute, on all 5 benchmarks at the same 50-sample dev subset the baseline used.**

Secondary metrics:

- VRAM footprint: expected ≤ 4.5 GiB (actual smoke: 4.15 GiB).
- Greedy-decoding determinism: expected — same prompt, same output, across re-runs of the int8 model.
- Wall-clock: bitsandbytes on Ada is typically slightly slower than fp16 for batch=1 autoregressive decoding (INT8 matmul kernels are less optimized than fp16 on this arch). Acceptable if ≤ 1.5× fp16 per-sample time.

## Decision Rule

- **PASS (deployment-ready)**: every benchmark within 2pp of baseline AND no benchmark drops more than 1pp.
- **FLAG (use with caveats)**: 1-2 benchmarks drop 1-3pp, others match. Worth deploying for some use cases, not a universal replacement.
- **REJECT**: any benchmark drops ≥3pp, OR >2 benchmarks drop ≥1pp.

## Expected Outcome

`LLM.int8()` on a 3.8B-param instruction-tuned model at this scale has been
extensively validated by the bitsandbytes team and the broader community. The
expected outcome is **PASS** — deviations ≤ 1pp on standard benchmarks at this
model scale are the norm in published results. A REJECT result would indicate
something unusual about Phi-4-mini's activations (wider outliers than the INT8
path handles, or an RMSNorm/rope interaction).

## Dev Run Result (2026-04-18, RTX 4070 Laptop 8 GiB)

Apples-to-apples against the fp16 baseline at the same 50-sample dev subset:

| Bench | fp16 baseline | bnb INT8 | Δ |
|---|---|---|---|
| mmlu | 0.6400 | 0.6600 | +0.0200 |
| gsm8k | 0.8600 | 0.8400 | −0.0200 |
| humaneval | 0.7000 | 0.6400 | **−0.0600** |
| hellaswag | 0.7600 | 0.7600 | 0.0000 |
| ifeval | 0.9600 | 0.9400 | −0.0200 |

VRAM: **4.15 GiB** (vs 7.15 GiB fp16). Load time: 9.9s. Raw log:
[results/bnb_int8/dev_run/int8/20260418_104606.json](../results/bnb_int8/dev_run/int8/20260418_104606.json).

Per the pre-committed rule: **REJECT**. Three benchmarks drop ≥1pp, and HumanEval
drops ≥3pp. Not escalated to the one-shot test split.

## Conclusion

`bitsandbytes.LLM.int8()` is **not a universal drop-in** for Phi-4-mini-instruct at
this model scale. It's likely fine for non-code deployments (MMLU, HellaSwag, IFEval
all within 2pp; GSM8K at 2pp is borderline) but it **sacrifices ~6pp on HumanEval**,
which is unacceptable for the stated product goal of "cheaper machines, same
intelligence".

Why HumanEval specifically: `LLM.int8()`'s per-column FP16 outlier path uses an
online threshold (default 6.0) to decide which columns to keep in FP16. Code-token
distributions presumably have either more, or differently-located, outliers than
the threshold catches cleanly — so the fallback INT8 path perturbs exactly the
high-precision decisions pass@1 depends on. Offline-calibrated methods
(AWQ, GPTQ) that fit channel scales to activation statistics should do better.

**Next hypothesis to test:** AWQ-4bit (~2 GiB, calibration-based). Expected to match
or beat INT8 on intelligence despite being half the size, because the calibration
step handles activation outliers better than bitsandbytes's runtime threshold.

