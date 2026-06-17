# SHIP.md — Deployable Phi-4-mini on cheap machines

**Validated on:** RTX 4070 Laptop (8 GiB VRAM), 2026-04-18.
**Winner:** Phi-4-mini-instruct Q6_K via llama-cpp-python.

## Specs

| Property | fp16 (original) | Q6_K (ship) | Change |
|---|---|---|---|
| File size on disk | 7.7 GiB | **2.94 GiB** | 38% of original |
| VRAM (full GPU offload) | 7.15 GiB | **~4.0 GiB** | fits 4 GiB GPUs |
| RAM for CPU-only mode | ~8 GiB | **~4 GiB** | fits low-end laptops |
| Load time (cached) | ~2.7 s | **~2–5 s** | equivalent |
| Greedy generation | ~20 tok/s | **100+ tok/s** | ~5× faster |
| Intelligence (5 benchmarks) | baseline | all within 2pp | 3/5 match or beat baseline |

Benchmark deltas vs fp16 on the frozen 50-sample dev split:

| Benchmark | fp16 | Q6_K | Δ |
|---|---|---|---|
| MMLU | 0.640 | 0.620 | −0.02 |
| GSM8K | 0.860 | 0.920 | **+0.06** |
| HumanEval | 0.700 | 0.680 | −0.02 |
| HellaSwag | 0.760 | 0.760 | 0.00 |
| IFEval | 0.960 | 0.980 | +0.02 |

Raw log: [results/gguf_q6k/dev_run/q6_k/20260418_125059.json](results/gguf_q6k/dev_run/q6_k/20260418_125059.json).
Pre-registration + verdict: [hypotheses/HYPOTHESIS_gguf_q6k.md](hypotheses/HYPOTHESIS_gguf_q6k.md).

## Deploy in 60 seconds (this 4070 laptop)

```bash
cd /home/mk/apps/phi4-experiments
source .venv/bin/activate

# One-shot ask
python src/serve.py ask "Summarize the Pythagorean theorem in one sentence."

# Interactive chat
python src/serve.py chat

# OpenAI-compatible HTTP server on :8000
python src/serve.py server
```

The first call downloads the 2.94 GiB GGUF from HuggingFace into `~/.cache/huggingface/`. Subsequent calls load from cache in ~2–5 s.

## Deploy on a fresh machine

Prerequisites: a 64-bit Linux/macOS/Windows machine with ≥ 4 GiB free RAM
(CPU mode) or ≥ 4 GiB free VRAM (GPU mode), Python 3.11+.

```bash
# 1. Clone / copy this repo
git clone <this-repo>  # or rsync the directory
cd phi4-experiments

# 2. Create venv (uv is fastest; python -m venv also works on systems with ensurepip)
uv venv .venv --python 3.12
source .venv/bin/activate

# 3. Install dependencies
#    CUDA build (GPU machines):
CMAKE_ARGS="-DGGML_CUDA=on" uv pip install --no-cache llama-cpp-python huggingface_hub
uv pip install "llama-cpp-python[server]"   # for server mode

#    CPU-only build (cheaper; drop CMAKE_ARGS):
uv pip install llama-cpp-python huggingface_hub
uv pip install "llama-cpp-python[server]"

# 4. Run (will download GGUF on first invocation)
python src/serve.py ask "Hello, who are you?"
```

## Using the OpenAI-compatible server

```bash
python src/serve.py server --host 127.0.0.1 --port 8000
```

Then any OpenAI SDK client works against `http://127.0.0.1:8000/v1`:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="dummy")
resp = client.chat.completions.create(
    model="phi-4-mini",
    messages=[{"role": "user", "content": "What is 7 factorial?"}],
)
print(resp.choices[0].message.content)
```

Swagger docs at `http://127.0.0.1:8000/docs`.

## CPU-only mode (no GPU)

Pass `--n-gpu-layers 0` and everything runs on CPU:

```bash
python src/serve.py ask "..." --n-gpu-layers 0
```

Expect ~5–15 tok/s on a modern laptop CPU. RAM usage ~4 GiB.

## Choosing a different quantization

The MaziyarPanahi/Phi-4-mini-instruct-GGUF repo has 11 variants Q2_K through
fp16. Validated results on our frozen 50-sample dev split:

| Variant | Size | Verdict | Notes |
|---|---|---|---|
| Q4_K_M | 2.32 GiB | REJECT | HumanEval −8pp |
| Q5_K_M | 2.65 GiB | REJECT | HumanEval −6pp |
| **Q6_K** | **2.94 GiB** | **FLAG — ship** | all within 2pp |
| Q8_0 (untested) | ~4.0 GiB | likely PASS | if exactness beats size |
| fp16 (untested GGUF) | ~7.7 GiB | likely PASS | no compression benefit |

For code-heavy deployments or anything where HumanEval parity matters, Q6_K
is the lowest-bit variant that holds. For non-code chat / RAG / instruction
following, Q4_K_M is also viable at 2.32 GiB (MMLU/GSM8K/HellaSwag/IFEval
all within 2pp; only HumanEval drops).

Override at runtime:
```bash
PHI4_GGUF_FILE=Phi-4-mini-instruct.Q4_K_M.gguf python src/serve.py ask "..."
# or
python src/serve.py ask "..." --file Phi-4-mini-instruct.Q4_K_M.gguf
```

## Validation protocol on a new machine

If you want to re-validate the Q6_K verdict on your hardware (different GPU,
different CPU) — this repo has the frozen splits and scorers ready:

```bash
python src/gguf_eval.py \
  --hypothesis gguf_q6k \
  --gguf-file Phi-4-mini-instruct.Q6_K.gguf \
  --variant-tag q6_k \
  --split dev --limit 50
```

Takes ~15–30 min on a 4070-class GPU. Writes a timestamped JSON to
`results/gguf_q6k/dev_run/q6_k/`. Compare to the reference log above.

## What *not* to do

- **Don't switch quantization library mid-deployment** without re-validating.
  `bnb_int8` at 4.15 GiB looked attractive on paper but REJECTs on HumanEval
  (−6pp); see [hypotheses/HYPOTHESIS_bnb_int8.md](hypotheses/HYPOTHESIS_bnb_int8.md).
- **Don't regenerate `protocol/test_samples.json`** (chmod 444 for a reason).
  Frozen test split is the integrity anchor for future regression checks.
- **Don't treat this as validated on tasks outside the 5 benchmarks.**
  Q6_K is validated for MMLU-style QA, GSM8K-style math, HumanEval-style
  Python code, HellaSwag commonsense, and simplified IFEval instruction
  following. Production use for other task families (long-form generation,
  multi-turn reasoning, tool use, multilingual) should re-validate with
  representative samples.
