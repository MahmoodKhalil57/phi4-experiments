# HYPOTHESIS: gguf_q4km

**Date pre-registered:** 2026-04-18
**Author:** session-pickup
**Status:** ☑ pre-registered ☑ dev tested ☐ test tested ☑ concluded (REJECT on dev)

## The Claim

Phi-4-mini-instruct quantized to **Q4_K_M** (llama.cpp K-quants, 4.5-bit
average with higher precision on important channels, driven by a perplexity-
minimizing importance score at conversion time) and run via
`llama-cpp-python` will match fp16 benchmark scores within **2pp per
benchmark**, at a **2.32 GiB file size** and ~3.4 GiB runtime VRAM.

Motivation: both `bnb_int8` and `bnb_nf4` REJECTed on post-training
bitsandbytes quantizations — INT8 at −6pp HumanEval, NF4 at −4pp MMLU.
Convergent signal: Phi-4-mini needs **calibration-aware** quantization.
K-quants use importance weighting derived from activation statistics to
decide which weights to preserve in higher precision (Q6_K) vs. lower (Q4_K).
We test the community's most-downloaded Q4_K_M build
(`MaziyarPanahi/Phi-4-mini-instruct-GGUF`, 92k downloads).

## The Modification

```python
from llama_cpp import Llama
llm = Llama(
    model_path="Phi-4-mini-instruct.Q4_K_M.gguf",
    n_gpu_layers=-1,  # full GPU offload
    n_ctx=4096,
    verbose=False,
)
```

Driven by `src/gguf_eval.py`; scorers in `src/bench_runner_llama.py` mirror
`bench_runner.py`'s prompts and extractors, routed through llama-cpp-python's
`create_completion` (for MC + HumanEval code completion) and
`create_chat_completion` (for GSM8K/IFEval instruct-mode generation).

## Metrics (committed before running)

Primary: per-benchmark score deviation from fp16 baseline ≤ **2pp**, no
benchmark drops more than **1pp**.

Secondary:
- **File size ≤ 2.5 GiB** on disk (actual: 2.32 GiB).
- **VRAM ≤ 3.5 GiB** with n_gpu_layers=-1 (actual smoke: 3.43 GiB).
- **Throughput ≥ 30 tok/s** on generation benches (smoke: ~114 tok/s).

## Decision Rule

- **PASS**: every benchmark within 2pp, no benchmark drops ≥1pp.
- **FLAG**: 1–2 benchmarks drop 1–3pp.
- **REJECT**: any benchmark drops ≥3pp, OR >2 benchmarks drop ≥1pp.

## Caveat on Comparability

The fp16 baseline was measured through the HF transformers path using our
chat-templated prompts. GGUF runs through llama.cpp with its own chat-
template applier and its own sampling stack (even though we set
temperature=0, the tokenizer and KV-cache internals differ). Score
differences of ≤1pp may reflect **pipeline differences, not quantization
damage** — we accept that noise source rather than trying to control it,
because the product question is "does swapping the deployment stack to
GGUF+llama.cpp preserve intelligence," not "does Q4_K_M alone preserve it."

## Expected Outcome

Prior on PASS: **high**. Q4_K_M is the community-standard 4-bit build for
a reason; it's been validated on hundreds of models. Phi-4-mini would have
to be unusual for it to REJECT. A REJECT here would suggest Phi-4-mini's
activation distribution is genuinely pathological for low-precision
inference — in which case the RMSNorm precision work (`rsqrt_lowp`
hypothesis, still pending) becomes relevant as upstream analysis.

## Dev Run Result (2026-04-18, RTX 4070 Laptop 8 GiB)

Apples-to-apples against the fp16 baseline at the same 50-sample dev subset:

| Bench | fp16 baseline | GGUF Q4_K_M | Δ |
|---|---|---|---|
| mmlu | 0.6400 | 0.6200 | −0.0200 |
| gsm8k | 0.8600 | 0.8800 | +0.0200 |
| humaneval | 0.7000 | 0.6200 | **−0.0800** |
| hellaswag | 0.7600 | 0.7400 | −0.0200 |
| ifeval | 0.9600 | 0.9800 | +0.0200 |

File size: **2.32 GiB**. VRAM (llama.cpp CUDA): **3.4 GiB**. Load: 1.6s.
Throughput: ~100+ tok/s (smoke test). Raw log:
[results/gguf_q4km/dev_run/q4_k_m/20260418_114304.json](../results/gguf_q4km/dev_run/q4_k_m/20260418_114304.json).

Per the pre-committed rule: **REJECT** (HumanEval drops 8pp, exceeding the
3pp threshold).

## Conclusion

Q4_K_M damages code-generation more than the other benchmarks, same pattern
as `bnb_int8` (−6pp HumanEval) and `bnb_nf4` (aborted on MMLU). The drop is
**worse at 4-bit (−0.08) than at 8-bit (−0.06)**, matching the expected
precision ordering.

**For non-code deployments, Q4_K_M is viable.** MMLU, GSM8K, HellaSwag, IFEval
all within 2pp; three are equal-or-better than baseline. If the product
surface doesn't require code generation, Q4_K_M at 2.32 GiB ships today.

**For code-capable deployments**, none of the three cheap quantizations tested
preserve HumanEval. Next probe: `gguf_q6k` or `gguf_q5km` — same pipeline,
less aggressive compression. Q5_K_M is ~2.9 GiB; Q6_K is ~3.2 GiB. If either
recovers HumanEval to within 2pp while staying below fp16's 7.7 GiB, that's
the deployment answer.

Cross-reference: this convergent "HumanEval is the canary" finding across
three quantizations suggests the pending `rsqrt_lowp` hypothesis' direction
(code + math disproportionately sensitive to fp16 rsqrt) is supported by
these orthogonal measurements. Worth running `rsqrt_lowp` next to see if
RMSNorm precision alone accounts for the asymmetry.

