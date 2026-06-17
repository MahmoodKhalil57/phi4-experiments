# HYPOTHESIS: bnb_nf4

**Date pre-registered:** 2026-04-18
**Author:** session-pickup
**Status:** ☑ pre-registered ☑ dev tested (partial) ☐ test tested ☑ concluded (REJECT on MMLU alone — aborted)

## The Claim

`bitsandbytes` 4-bit NF4 (NormalFloat-4, designed to match the Normal(0, 1)
weight distribution characteristic of post-layernorm transformers) quantization
of Phi-4-mini-instruct will match fp16 benchmark scores within the same 2pp
tolerance the INT8 hypothesis used, at **~2 GiB VRAM** (half of INT8, quarter
of fp16).

Motivation: the `bnb_int8` hypothesis REJECTed on a −6pp HumanEval drop,
suggesting bitsandbytes's threshold-based INT8 outlier handling misses
Phi-4-mini's code-token activation outliers. NF4 is a different encoding
(non-uniform, per-tensor-normalized) and may or may not exhibit the same
weakness. This hypothesis cleanly tests whether the issue is **bitsandbytes
the library** or specifically **the INT8 outlier path**.

## The Modification

```python
bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)
```

Already supported by `src/quant_eval.py` via `--quantize int4_nf4`.

## Metrics (committed before running)

Primary metric: same as `bnb_int8` — per-benchmark score deviation from fp16
baseline ≤ 2pp; no benchmark drops more than 1pp.

Secondary: VRAM footprint ≤ 2.5 GiB.

## Decision Rule

Identical to `bnb_int8`:
- **PASS**: every benchmark within 2pp, no benchmark drops ≥1pp.
- **FLAG**: 1–2 benchmarks drop 1–3pp.
- **REJECT**: any benchmark drops ≥3pp, OR >2 benchmarks drop ≥1pp.

## Expected Outcome

Prior on PASS: modest. NF4 is well-studied on Llama-scale models but
Phi-4-mini's HumanEval sensitivity to the INT8 path is a warning sign.
If NF4 also REJECTs (likely on HumanEval again), that's evidence the
weakness is architectural and the fix needs to be calibration-based
(AWQ, GPTQ) or a different runtime entirely (GGUF via llama.cpp).

## Dev Run Result (2026-04-18, RTX 4070 Laptop 8 GiB)

Aborted after first benchmark because the pre-committed REJECT threshold was
already crossed:

| Bench | fp16 baseline | bnb NF4 | Δ |
|---|---|---|---|
| mmlu | 0.6400 | 0.6000 | **−0.0400** |
| (gsm8k onward aborted) | | | |

VRAM: **2.83 GiB** (vs 4.15 INT8, vs 7.15 fp16). Load time: 6.7s.

Per the pre-committed rule: **REJECT** (any benchmark drops ≥3pp). MMLU
(multiple-choice log-likelihood, where INT8 had been +0.02) dropped 4pp,
indicating NF4 damages even "easy" token distributions for Phi-4-mini.

## Conclusion

Naive post-training 4-bit NF4 via bitsandbytes is not viable for Phi-4-mini
at this scale. Combined with the `bnb_int8` REJECT on HumanEval, this is
convergent evidence that **bitsandbytes's runtime-threshold outlier handling
is structurally inadequate for Phi-4-mini's weight/activation distributions**.
The fix must be calibration-based — either:

- **GGUF K-quants** (llama.cpp's mixed-precision per-weight importance): pre-built
  community checkpoints exist and are well-tested (combined ~120k downloads).
- **AWQ** (activation-aware channel scaling): requires running calibration
  ourselves (no pre-built checkpoint for Phi-4-mini on HF).
- **GPTQ** (Hessian-aware weight error minimization): same calibration requirement.

Next hypothesis: `gguf_q4km` — load a community Q4_K_M checkpoint via
transformers' native GGUF loader and evaluate on the same 50-sample dev subset.

