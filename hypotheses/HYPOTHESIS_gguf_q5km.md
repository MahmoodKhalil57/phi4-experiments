# HYPOTHESIS: gguf_q5km

**Date pre-registered:** 2026-04-18
**Author:** session-pickup
**Status:** ☑ pre-registered ☑ dev tested ☐ test tested ☑ concluded (REJECT on HumanEval)

## The Claim

Phi-4-mini-instruct quantized to **Q5_K_M** (llama.cpp K-quants, ~5.5-bit
average with mixed-precision importance preservation) and run via
`llama-cpp-python` will match fp16 benchmark scores within **2pp per
benchmark** on all 5 dev benchmarks — **including HumanEval**, where the
Q4_K_M hypothesis REJECTed at −8pp.

Motivation: `bnb_int8` (−6pp HumanEval), `bnb_nf4` (aborted on MMLU), and
`gguf_q4km` (−8pp HumanEval) all failed the HumanEval threshold. K-quants
scale their extra precision with the bit budget, so Q5_K_M should retain
roughly twice as many fp16 outlier columns as Q4_K_M. If Phi-4-mini's
code-token damage is driven by a small number of critical Linear columns
being crushed at 4-bit, one extra bit of average precision should recover
most of it.

## The Modification

Same `src/gguf_eval.py` pipeline, different file:
```python
--gguf-file Phi-4-mini-instruct.Q5_K_M.gguf --variant-tag q5_k_m
```

File size expected ~2.85 GiB. VRAM expected ~3.9 GiB (llama.cpp CUDA).

## Decision Rule

- **PASS (ship)**: every benchmark within 2pp of baseline AND no benchmark
  drops ≥1pp. If held, this is the deployable variant.
- **FLAG**: HumanEval within 2pp but 1-2 other benchmarks drift 1-3pp —
  acceptable for deployment if the drift is on non-critical tasks.
- **REJECT**: HumanEval still drops ≥3pp OR any other benchmark drops
  ≥3pp. Escalate to Q6_K.

## Expected Outcome

Prior on PASS: **high**. Q5_K_M is known in the llama.cpp community as the
sweet spot for accuracy/size on small instruct models. The progression is
well-characterized: Q4 loses code, Q5 usually recovers code, Q6 usually
recovers everything. Phi-4-mini would have to be unusually precision-
sensitive for Q5_K_M to also fail.

## Dev Run Result (2026-04-18)

| Bench | fp16 baseline | Q5_K_M | Δ |
|---|---|---|---|
| mmlu | 0.6400 | 0.6200 | −0.0200 |
| gsm8k | 0.8600 | 0.9000 | +0.0400 |
| humaneval | 0.7000 | 0.6400 | **−0.0600** |
| hellaswag | 0.7600 | 0.7600 | 0.0000 |
| ifeval | 0.9600 | 0.9800 | +0.0200 |

File size: **2.65 GiB**. Raw log:
[results/gguf_q5km/dev_run/q5_k_m/20260418_123518.json](../results/gguf_q5km/dev_run/q5_k_m/20260418_123518.json).

Per the pre-committed rule: **REJECT** (HumanEval drops 6pp).

## Conclusion

Q5_K_M recovers 2pp of HumanEval vs Q4_K_M (−6 vs −8) but still fails the
3pp threshold. 4 of 5 benchmarks are within 2pp — three of them match or
beat baseline. Non-code deployments could ship Q5_K_M; code-capable
deployments need Q6_K (next hypothesis) or higher.

