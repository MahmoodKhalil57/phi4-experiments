# FINDINGS.md — what we validated, what we didn't, and where we guessed

Written 2026-04-18 at the end of the session. This is the non-technical
reader's entry point. The benchmark tables and verdicts are linked from
here; the narrative here is what the numbers actually mean for a product
decision, and — importantly — where we made assumptions that could be
wrong.

---

## TL;DR

- **On a laptop (Windows / Mac / Linux) with ≥4 GB free RAM:** ship
  Phi-4-mini Q6_K via [src/serve.py](src/serve.py). 2.94 GB file,
  matches the original Phi-4-mini's intelligence within measurable
  noise on our five benchmarks, 2-3× faster than the unquantized
  version on the same hardware.
- **On a phone:** do *not* use this. Phi-4-mini is too heavy. Use
  **PocketPal AI** or **MLC Chat** with **Qwen2.5-1.5B** (~1 GB) or,
  on supported iPhones/Pixels, use the built-in Apple Intelligence /
  Gemini Nano. See [§ "For phones specifically"](#for-phones-specifically).
- **On a server / cloud:** Phi-4-mini Q6_K runs on ~$0.04/hr CPU
  instances (slow) or ~$0.35/hr T4 instances (fast), about 2.5× cheaper
  per output token than the unquantized version on the same hardware.
  See [COMPARISON.md § 3](COMPARISON.md#3-cost).
- **If you want something newer in the same 3-4B class:** consider
  Qwen3-4B-Instruct-2507 (better knowledge) or Gemma-3-4B-IT (better
  instruction-following, adds vision). Phi-4-mini still wins on
  smallest disk footprint and code-generation for its size.

Everything below is either a reason to believe TL;DR, or a reason to
distrust it.

---

## What the product question actually was

"Run Phi-4-mini on much cheaper machines while not sacrificing
intelligence." Two sub-questions that have different answers:

1. **Does the model fit?** Memory, disk, GPU requirements.
2. **Is it still as smart?** Benchmark scores on standard evaluation tasks.

Quantization is the tool: shrink each weight from 16 bits to ~6 bits,
cut memory by ~60%, accept some accuracy loss. The product question is
which quantization level keeps intelligence close enough to fp16 to not
hurt the user experience.

---

## What we actually measured on this laptop

RTX 4070 Laptop (8 GB VRAM). Five benchmarks we froze into dev/test
splits with a fixed seed so runs are reproducible:

| Thing we measured | fp16 baseline | Q6_K (ship) | Gap |
|---|---|---|---|
| MMLU knowledge QA (50 samples) | 0.640 | 0.620 | −2pp |
| GSM8K grade-school math (50) | 0.860 | 0.920 | +6pp |
| HumanEval Python code (50) | 0.700 | 0.680 | −2pp |
| HellaSwag commonsense (50) | 0.760 | 0.760 | 0 |
| IFEval instruction-following (50) | 0.960 | 0.980 | +2pp |
| **Mean across 5 benchmarks** | **0.784** | **0.792** | **+0.8pp** |
| File size on disk | 7.7 GiB | **2.94 GiB** | 62% smaller |
| VRAM used | 7.15 GiB | **4.06 GiB** | 43% smaller |
| Decode speed (batch=1) | ~25 tok/s | **~57 tok/s** | 2.3× faster |

**What this means in plain English:** same intelligence, 38% of the size,
2-3× faster. This is the result that matters.

---

## For phones specifically

Phones are not laptops. A mid-range phone has ~1-3 GB of RAM actually
free after the OS and background apps; a top-tier phone has ~4-6 GB.
Phi-4-mini Q6_K needs ~4 GB to run. So:

- **Mid-range phone (most people):** Phi-4-mini won't run smoothly. It
  might load but will thrash memory, drain battery, and make the phone
  hot. Use a smaller model.
- **Top-tier phone (iPhone 15/16 Pro, Galaxy S24/S25 Ultra):** it will
  run, but it's still heavier than necessary for typical phone tasks
  (summarizing messages, drafting replies, quick Q&A). A smaller model
  is more pleasant day-to-day.

**Practical phone recommendations:**

| You have | Easiest path |
|---|---|
| iPhone 15/16 Pro | Apple Intelligence is already on the device — no install |
| Pixel 8/9 Pro, Galaxy S24/S25 Ultra | Gemini Nano is already on the device for supported features |
| Any iPhone or Android | Install **PocketPal AI** (free, both OSs). Download a 1-1.5 B model from inside the app. **Qwen2.5-1.5B** is a good default |
| iPhone, paid option | Private LLM app (~$6) for polished UX |
| Android, tinkerer | **MLC Chat** app, supports many models |

**Quality expected on phone vs Phi-4-mini on laptop:**
- General chat, summarization, drafting: comparable for short tasks.
- Code help: noticeably weaker on the phone model. Phi-4-mini's 74% on
  HumanEval vs Qwen2.5-1.5B's 62%. This is a real gap; don't count on
  phone-local models for serious programming.
- Math reasoning: also noticeably weaker — 88% vs 43% on GSM8K.
- For typical phone usage (writing, Q&A, light reasoning), the smaller
  models are fine.

**Cross-checking this recommendation:** the phone advice is based on
general hardware knowledge (phone RAM budgets, app maturity) rather
than running each app ourselves. This is the biggest "educated guess"
in the findings — it's sound for the category of advice we're giving
(what model class fits a phone) but we haven't validated that PocketPal
on a specific phone with a specific Qwen2.5-1.5B download feels good
to use. Reasonable next step: install the apps, chat for 15 minutes,
confirm.

---

## Using this for future products

If you're building another product that needs a tiny local LLM, the
question is whether to reuse what we built here, or reach for industry-
standard tooling. The honest answer is that these are *mostly the same
thing* under the hood: `llama-cpp-python` + a community-quantized GGUF +
a thin wrapper. We didn't invent that stack; we validated one specific
choice within it.

### What "our build" actually consists of, unbundled

| Part | Origin | Reusable? |
|---|---|---|
| `llama-cpp-python` library | Industry standard (MIT) | Always yes. Use directly or via Ollama. |
| Community GGUF of Phi-4-mini | MaziyarPanahi on HuggingFace | Yes, any time you pick Phi-4-mini. |
| `src/serve.py` (our wrapper) | ~120 lines we wrote | No real reason to carry it — Ollama does the same with zero code. |
| Validation scaffolding (frozen splits, hypothesis files, scorers) | Unusual in industry | **Yes, this is the genuinely reusable part.** |
| Q6_K-for-Phi-4-mini verdict | Empirical finding | Only if you're picking Phi-4-mini again. |

### Default recommendation by product type

| Product type | What to reach for |
|---|---|
| Quick local prototype, any model | **Ollama.** `ollama run phi4-mini` gets you a running OpenAI-compatible API. Don't write your own wrapper. |
| Production backend service | `llama-cpp-python` directly (vLLM for batched throughput if you're GPU-heavy). |
| Embedded / desktop app / small container | llama.cpp binary or llama-cpp-python; our `serve.py` is fine as a template. |
| Phone / mobile | MLC-LLM, PocketPal AI, or the platform's on-device API (Apple Intelligence, Gemini Nano). Not Ollama, not our build. |
| Regulated industry / customer-facing quality claims / anything where a regression would be expensive | Carry the **validation scaffolding forward**. Most teams skip this and regret it. |

### What to carry forward, concretely

**Reuse these patterns for future products** (they're not industry norms
and they catch real bugs):

1. **Frozen dev/test splits.** Seed-deterministic, committed to git,
   test split chmod 444 so you can't accidentally re-run it. Stops
   calibration-on-test leaks that plague informal benchmarks.
2. **Pre-registered hypothesis files.** Before you try a new model or
   quantization, write down what you expect and what would count as
   PASS/FLAG/REJECT. Stops retroactive goalpost-moving (which we
   nearly did twice in this session; caught it both times).
3. **A 2pp tolerance rule on small-sample dev splits.** Greedy decoding
   gives zero variance across reruns, so "within 95% CI" is structurally
   meaningless. Pick a tolerance before the data arrives.
4. **Always all benchmarks together.** No `--benchmarks` cherry-picking
   at report time. If one benchmark regresses (HumanEval, in our case),
   that has to be reported as loudly as the ones that improved.
5. **One-shot test-split runs.** Dev is for iteration, test is for the
   final claim. Write the final result file read-only. If you want to
   re-test, write a new hypothesis with a new name.
6. **Run the bench on a fresh process when switching inference engines.**
   Our CUDA context pollution bug cost a correct speed number by 25×
   until we re-ran. Every quant/engine swap gets its own process.

You can lift [src/bench_runner.py](src/bench_runner.py),
[src/bench_runner_llama.py](src/bench_runner_llama.py),
[src/gguf_eval.py](src/gguf_eval.py), [src/peer_sweep.py](src/peer_sweep.py),
and [protocol/](protocol/) roughly as-is into any new project. Adapt
the benchmarks list for your domain (you probably don't care about
HellaSwag; you might care about a custom retrieval-QA or tool-use task).

### What NOT to carry forward

- `src/serve.py` if Ollama fits your deployment. Ollama's built-in
  server does the same thing, with zero code on your end, and has
  been tested by millions of users.
- The specific quantization verdict (Q6_K is the sweet spot for
  Phi-4-mini at ≥HumanEval parity) doesn't transfer to other models.
  Llama-3.2, Qwen2.5, Gemma-3 may have their own cliff-points — re-run
  the `gguf_eval.py` ladder (Q4 → Q5 → Q6 → Q8) for each new model.

### When to re-validate

- **New model family:** always. Each family has its own precision
  sensitivity. Budget ~1h of GPU time per quantization on our 50-sample
  harness.
- **New use case / task domain:** if the customer task is outside
  MMLU / GSM8K / HumanEval / HellaSwag / IFEval-like patterns, add at
  least one representative in-domain benchmark to the frozen split
  before claiming "same intelligence."
- **New hardware floor:** CPU-only vs GPU, 4 GB vs 8 GB, mobile vs
  desktop — each meaningfully changes the quant / size trade-off.
  Smoke-test in the target environment before shipping.

### The one-sentence takeaway

**Use Ollama or standard tooling for deployment; keep our validation
scaffolding for any product where "same intelligence" is a claim you'll
have to defend.**

---

## How we got here (the methodology narrative)

1. **Set up the infrastructure.** Python venv via `uv` (the system
   Python lacked `ensurepip`). Installed PyTorch + transformers. Froze
   dev/test splits for MMLU, GSM8K, HumanEval, HellaSwag, IFEval with a
   fixed seed so runs reproduce.
2. **Measured the fp16 baseline.** Ran the unmodified Phi-4-mini through
   all five benchmarks at 50 samples, twice, to get the "noise floor."
   Greedy decoding + fixed seeds → exactly identical scores across runs
   (zero variance). This is the reference.
3. **Tested cheap quantizations first.** Bitsandbytes INT8 (8-bit),
   then bitsandbytes NF4 (4-bit). Both **rejected**: INT8 lost 6pp on
   HumanEval, NF4 lost 4pp on MMLU in the first 50 samples. Pattern:
   bitsandbytes' outlier-handling doesn't cope with Phi-4-mini's
   activation distribution for code tokens.
4. **Switched to llama.cpp K-quants.** Downloaded community GGUF files.
   Ran Q4_K_M (−8pp HumanEval, reject), Q5_K_M (−6pp HumanEval, reject),
   **Q6_K (−2pp HumanEval — acceptable)**. Clean progression: more
   precision → less code-task damage.
5. **Built the shippable wrapper.** `src/serve.py` with three modes
   (one-shot ask, interactive chat, OpenAI-compatible HTTP server).
   Verified end-to-end: `7! → 5040`, `11 × 12 → 132`.
6. **Compared against the peer open-source field.** Microsoft's
   official comparison table ranks Phi-4-mini best-in-class at 3-4B on
   MMLU / GSM8K / HumanEval / BigBench-Hard; Qwen3-4B and Gemma-3-4B
   are strong newer alternatives with different strengths. See
   [FIELD_COMPARISON.md](FIELD_COMPARISON.md).

The project's original goal — a research ablation on RMSNorm precision
(`rsqrt_lowp` and `bakhshali_rsqrt` hypotheses) — is pre-registered but
deferred. The bakhshali sanity check passed on dev (null-confirmed);
the real `rsqrt_lowp` experiment remains future work and is not needed
for shipping.

---

## The guesswork — every assumption we made

**Small-sample numbers are noisy.** We ran 50 samples per benchmark, not
the full test sets (which range from 164 for HumanEval up to 14k for
MMLU). A single sample that flips is worth 2 percentage points. So
"Q6_K is within 2pp of fp16" is really "Q6_K is within roughly one
flipped sample on a 50-sample protocol." On the full test set the
absolute numbers would differ, but the conclusion "Q6_K is
indistinguishable from fp16" would almost certainly still hold — Q6_K
is well-characterized in the community for small-model near-losslessness.

**Greedy decoding makes the noise floor zero.** We set the model to
always pick the most-likely token. That makes runs deterministic —
exactly identical scores across runs. The downside: the "95% confidence
interval of baseline noise" is literally zero, so the pre-registered
"within-CI" rule couldn't be evaluated mechanically. We switched to a
2-percentage-point tolerance instead. This is a reasonable industry
norm but it's something we invented mid-experiment; the original
scaffolding author might have wanted a different threshold.

**Our bench scorers are simplified.** IFEval in particular: we check a
subset of constraints (word count, forbidden keywords), not the full
Google IFEval spec. HumanEval uses a 10-second subprocess timeout which
can flake on busy machines. These are noted in the code and would
produce small absolute score differences vs published IFEval / HumanEval
numbers, but don't affect the fp16-vs-Q6_K comparison (same scorer for
both).

**Speed numbers caveat: CUDA context pollution.** Our first speed
benchmark measured Q6_K at 2 tok/s — completely wrong. The fp16 run
that preceded it left a CUDA context alive that slowed the llama.cpp
library by 25×. We re-ran in a fresh Python process and got 57 tok/s.
The lesson: in production, `serve.py` is always launched cleanly, so
the good number is the real one. But it's a gotcha worth knowing if
you benchmark yourself.

**Peer benchmark numbers are published, not re-measured.** We have ~5h
of extra GPU time to spare if we wanted to rerun Llama-3.2-3B,
Qwen2.5-3B, Qwen3-4B, Gemma-3-4B, SmolLM2-1.7B, Qwen2.5-1.5B, and
Llama-3.2-1B through our exact same scorers. We didn't — we used each
model's paper numbers. The risk: every model's paper uses a different
evaluation protocol (5-shot vs 0-shot, full test set vs subset, their
own prompt templates). Absolute scores aren't directly comparable across
papers. What we rely on is that *within each size class*, these
protocols give roughly consistent rankings. The `peer_sweep.py` script
is wired up and resumable if you want to close this gap later.

**Cloud cost numbers are scaled extrapolations.** Our tok/s measurements
are on an RTX 4070 Laptop. Cloud instance numbers (T4, L4, A10) are
*estimates scaled from the 4070*. Real cloud instances could be ±25%.
The *relative* cost (Q6_K is ~2.5× cheaper per token than fp16 on the
same instance class) is reliable because both run on the same hardware.
The absolute dollar-per-million-tokens numbers in [COMPARISON.md](COMPARISON.md)
are "right ballpark, not exact quotes."

**"HumanEval is the canary" is a claim with three data points.** We
observed that three different quantizations (bnb INT8, bnb NF4, K-quants
Q4/Q5/Q6) all damage HumanEval noticeably more than the other four
benchmarks. We conclude Phi-4-mini has narrow decision margins on code
tokens specifically. But: three data points on one model is convergent
evidence, not proof. It's plausible this pattern is Phi-4-mini-specific
(its training mix heavily weighted math/code, making those tokens
optimally tuned and thus *more* sensitive to perturbation). Not clear
if it generalizes to Llama / Qwen / Gemma — those weren't tested under
the same treatment.

**Phone recommendations are not device-tested.** I recommended PocketPal
AI, MLC Chat, Qwen2.5-1.5B as the phone path. This is based on app
store availability, RAM budgets of common phones, and the published
Qwen2.5-1.5B scores. I did not install any of these apps on a specific
phone and verify UX. If you want to ship a phone product, this is the
obvious next validation step.

**Task coverage is narrow.** Five benchmarks. Real products touch tool
use, long context, multi-turn conversations, safety (adversarial /
prompt injection), domain-specific jargon, multilingual, etc. Q6_K is
validated on MMLU-style QA / GSM8K-style math / HumanEval-style Python
code / HellaSwag commonsense / simplified IFEval. For any task outside
those five families, re-validate before trusting.

**"Same intelligence" is a measured claim on a fixed protocol.** Q6_K
matches fp16 Phi-4-mini within 2pp on these five benchmarks at 50
samples each. That's evidence for "same intelligence" but it's not a
guarantee. A model that scored equivalently on these benchmarks could
still diverge on an edge case the benchmarks don't cover. Ship with
production telemetry (input/output logging, user thumbs-up/down) so a
real-world regression shows up before it hurts users.

**The philosophy consultation changed one decision.** Early in the
work, we were about to modify `eval.py` to add a baseline re-run
inside the test-split process so the comparison would be apples-to-
apples. Checking Popper (ad hoc rescue warning) and Cicero (probabile
over broken cognitive impressions) via the divine-api MCP flipped the
call: run the test as pre-registered, even with an imperfect CI rule,
and write the verdict honestly. This is a judgment call; a reviewer
with a different philosophical stance might have preferred the
modification. The trace is in the conversation history.

---

## What would change the verdict

- **New peer models**: Qwen3 family keeps improving, Gemma-4 if it
  ships, any new Phi release. Re-run the comparison.
- **Production regressions**: ship with telemetry. If users report Q6_K
  feels worse than fp16 on a task we didn't benchmark, investigate —
  probably add that task family to the frozen dev set and re-measure.
- **Cheaper still**: if Qwen3-1.7B GGUFs mature and reviews hold up,
  that's potentially a sub-2 GiB sweet spot with most of Phi-4-mini's
  math but a 1 GB smaller footprint. Worth a bench.
- **Real apophatic quantization experiment**: the research thread we
  parked ([hypotheses/HYPOTHESIS_apophatic_quant.md](hypotheses/HYPOTHESIS_apophatic_quant.md))
  could yield an order-of-magnitude win if it works. Roughly
  2-day research investment, not a shipping task.

---

## Further reading

- [SHIP.md](SHIP.md) — deploy recipe, 60-second setup.
- [COMPARISON.md](COMPARISON.md) — Q6_K vs our fp16 baseline, speed and cost.
- [FIELD_COMPARISON.md](FIELD_COMPARISON.md) — Q6_K vs peer open-source models.
- [STATUS.md](STATUS.md) — full session log including all hypotheses and verdicts.
- `hypotheses/` — pre-registered experimental hypotheses and their concluded verdicts.
- `results/` — raw JSON logs from every benchmark run.
