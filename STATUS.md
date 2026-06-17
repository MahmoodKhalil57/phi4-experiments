# STATUS — phi4-experiments

**Last updated:** 2026-04-18 (end of day)
**Stage:** shippable product validated — **Q6_K GGUF is the ship variant.**
See [SHIP.md](SHIP.md) for deploy instructions and [src/serve.py](src/serve.py)
for the runnable wrapper (ask / chat / OpenAI-compatible server).

## The Ship (2026-04-18)

[SHIP.md](SHIP.md) — Phi-4-mini Q6_K GGUF, 2.94 GiB on disk, ~4 GiB VRAM,
100+ tok/s, all 5 frozen-dev benchmarks within 2pp of fp16 baseline
(3 match or beat it). Deployable on 4 GiB GPUs or any ~4 GiB RAM machine
in CPU mode. Runnable via `python src/serve.py {ask|chat|server}`.

## Hypotheses concluded

| Hypothesis | Verdict | Notes |
|---|---|---|
| [bakhshali_rsqrt](hypotheses/HYPOTHESIS_bakhshali_rsqrt.md) | PASS (dev) | Algebraic sanity check; bit-identical to baseline at --limit 50. Test split not run. |
| [bnb_int8](hypotheses/HYPOTHESIS_bnb_int8.md) | REJECT | HumanEval −6pp; bitsandbytes outlier path misses code-token outliers. |
| [bnb_nf4](hypotheses/HYPOTHESIS_bnb_nf4.md) | REJECT | Aborted on MMLU −4pp; naive 4-bit isn't viable for Phi-4-mini. |
| [gguf_q4km](hypotheses/HYPOTHESIS_gguf_q4km.md) | REJECT | HumanEval −8pp; fine for non-code deployments at 2.32 GiB. |
| [gguf_q5km](hypotheses/HYPOTHESIS_gguf_q5km.md) | REJECT | HumanEval −6pp; borderline. |
| [gguf_q6k](hypotheses/HYPOTHESIS_gguf_q6k.md) | **FLAG — SHIP** | All 5 within 2pp at 2.94 GiB. |
| [rsqrt_lowp](hypotheses/HYPOTHESIS_rsqrt_lowp.md) | pending | Research thread, not needed for ship. |
| [apophatic_quant](hypotheses/HYPOTHESIS_apophatic_quant.md) | pre-registered | Research thread, not needed for ship. |

## Convergent finding across quantization hypotheses

**HumanEval is the canary for low-precision inference on Phi-4-mini.**
Three orthogonal quantization methods (bitsandbytes INT8, bitsandbytes NF4,
llama.cpp K-quants at Q4/Q5) all damage HumanEval 4-8pp more than the
other four benchmarks. K-quants progression:
- Q4_K_M: −8pp
- Q5_K_M: −6pp
- Q6_K:   −2pp (within tolerance)

Phi-4-mini's code-token activations have narrower decision margins than
its non-code outputs; one extra bit of precision recovers ~2pp until
Q6_K clears the 3pp threshold. This is consistent with the direction
predicted by the (still untested) `rsqrt_lowp` hypothesis — asymmetric
precision sensitivity with code and math more affected than retrieval
and multiple-choice.

## Goal of this project

Take Phi-4-mini, patch specific internals (starting with RMSNorm), and run it through a small, frozen benchmark suite to confirm or reject pre-registered hypotheses — **without overfitting to the benchmarks**.

Anti-overfitting is enforced **structurally** by the file system, not by researcher discipline:

| Guard | Where | What it blocks |
|-------|-------|----------------|
| Hypothesis file required | [src/eval.py](src/eval.py) Guard 1 | Running without a pre-committed claim |
| Test `final.json` refuses overwrite + is chmod 444 | [src/eval.py](src/eval.py) Guard 2 + lines ~203-208 | Multi-shot test runs / p-hacking |
| Noise floor must exist | [src/eval.py](src/eval.py) Guard 3 | "Significant" claims against unmeasured variance |
| All benchmarks always reported | [src/eval.py](src/eval.py) results loop | Cherry-picking the favorable one |
| Equivalence check runs first | [src/eval.py:105-133](src/eval.py#L105-L133) | Implementation bugs masquerading as improvements |
| Test split frozen + chmod 444 | [protocol/splits.py](protocol/splits.py) | Accidental regeneration / leakage |

## What's done

**Scaffolding (11 files):**
- [README.md](README.md), [QUICKSTART.md](QUICKSTART.md) — methodology + commands
- [requirements.txt](requirements.txt) — torch, transformers, accelerate, datasets
- [src/load_model.py](src/load_model.py) — loads `microsoft/Phi-4-mini-instruct` (fp16, device_map=auto)
- [src/patch_rmsnorm.py](src/patch_rmsnorm.py) — 4 variants: `baseline`, `bakhshali`, `rsqrt_lowp`, `rsqrt_lowp_1newton`. Monkey-patches all RMSNorm module forwards. Includes `verify_equivalence()`.
- [src/bench_runner.py](src/bench_runner.py) — scorers for MMLU, GSM8K, HellaSwag, HumanEval, IFEval (simplified). Greedy decoding for determinism.
- [src/eval.py](src/eval.py) — main runner with all guards, variant-aware result paths, equivalence check, read-only final.json
- [protocol/splits.py](protocol/splits.py) — writes `dev_samples.json` (200/bench) and `test_samples.json` (500/bench, chmod 444) from the 5 HF datasets with seed=42
- [protocol/noise_floor.py](protocol/noise_floor.py) — 5 runs × 50 samples per benchmark → `results/noise_floor.json` with mean/stdev/CI95
- [hypotheses/TEMPLATE.md](hypotheses/TEMPLATE.md) — pre-registration schema

**Pre-registered hypotheses (both untested):**
- [hypotheses/HYPOTHESIS_bakhshali_rsqrt.md](hypotheses/HYPOTHESIS_bakhshali_rsqrt.md) — **sanity check**, expected null result. Bakhshali = 2 composed Newton steps on rsqrt, algebraically equivalent to baseline. Any measurable effect indicates an infra bug, not a discovery. Run this FIRST.
- [hypotheses/HYPOTHESIS_rsqrt_lowp.md](hypotheses/HYPOTHESIS_rsqrt_lowp.md) — tests whether RMSNorm precision matters. Two variants on the precision curve. **Asymmetry claim:** GSM8K/HumanEval drop under fp16 rsqrt (no Newton), MMLU/HellaSwag don't; 1 Newton step recovers all five. Run AFTER sanity check.

## What's NOT done (pickup work)

Steps 1-5 done on 2026-04-18. Remaining:

6. **One-shot test run of bakhshali sanity check.**
   ```bash
   python src/eval.py --hypothesis bakhshali_rsqrt --variant bakhshali --split test
   ```
   Note the explicit `--variant bakhshali` — `eval.py` defaults the variant to the hypothesis name, and the hypothesis is named `bakhshali_rsqrt` while the variant in [src/patch_rmsnorm.py](src/patch_rmsnorm.py) is just `bakhshali`. Writes `results/bakhshali_rsqrt/test_run/bakhshali/final.json` (chmod 444, immutable after). ETA ~1.1h on this hardware.

7. **Dev run of `rsqrt_lowp`** (the real hypothesis, no-Newton fp16 rsqrt).
   ```bash
   python src/eval.py --hypothesis rsqrt_lowp --split dev --limit 20   # quick
   python src/eval.py --hypothesis rsqrt_lowp --split dev --limit 50   # matches baseline
   ```
   Then the 1-Newton variant under the same hypothesis file (use `--variant rsqrt_lowp_1newton`):
   ```bash
   python src/eval.py --hypothesis rsqrt_lowp --variant rsqrt_lowp_1newton --split dev --limit 50
   ```

8. **If dev matches the pre-registered predictions, run one-shot test (two separate test slots):**
   ```bash
   python src/eval.py --hypothesis rsqrt_lowp --split test
   python src/eval.py --hypothesis rsqrt_lowp --variant rsqrt_lowp_1newton --split test
   ```
   The variant-aware path logic at [src/eval.py:35-40](src/eval.py#L35-L40) isolates them into distinct `final.json` files.

9. **Fill in the "Test Run Result" and "Conclusion" sections** of both hypothesis files. **Apply the decision rule as pre-committed** — do not retroactively change it. If the outcome surprises you, say so and explain, but the ACCEPTED / REJECTED / NULL verdict is mechanical.

### Setup notes (completed 2026-04-18)

- Used `uv venv` to create `.venv` (system Python lacked `ensurepip`).
- Installed `requirements.txt` under `.venv` (torch 2.11.0+cu130, transformers 5.5.4).
- Model weights live in `~/.cache/huggingface/hub/` (~7 GB). Safe to clear to free disk — will re-download.
- `load_model()` now uses `device_map={"":0}` and no `trust_remote_code` (see Gotchas above).

## Gotchas discovered on first execution (2026-04-18)

- **CI=0 from greedy determinism breaks `within_noise_ci`.** `eval.py`'s "within baseline CI" rule assumes sampled noise. Greedy decoding + fixed seeds + no dropout = identical scores across noise-floor runs → `ci95_halfwidth = 0.0`. Any nonzero deviation then reads as "outside CI" even when the distribution is genuinely identical. **Fix in practice:** always run variant evals at the **same sample count** the noise floor used (`--limit 50`), so a 1-sample flip from fp16 rounding doesn't masquerade as a bench-level effect from a sample-size mismatch. The first `--limit 20` bakhshali run falsely read MIXED for exactly this reason; re-running at `--limit 50` gave 0.0 deviation on all 5 benches.
- **`device_map="auto"` silently CPU-offloads on 8 GiB VRAM**, which leaves some weights on the meta device. Our patcher captures `module.weight` at patch time, so the closure holds a stale meta reference and blows up at forward time. [src/load_model.py](src/load_model.py) now forces `device_map={"":0}` when CUDA is available.
- **`trust_remote_code=True` is broken with transformers 5.x.** Phi-4-mini's bundled `modeling_phi3.py` imports `LossKwargs` which was removed. The native `Phi3ForCausalLM` in transformers 5.5.4 works fine — `load_model.py` no longer passes `trust_remote_code`.
- **GSM8K scorer needed two fixes.** Phi-4-mini-instruct needs its **chat template** — raw continuation gets verbose LaTeX that truncates before "The answer is N". And the old extractor regex matched the *first* `=` or `answer:`, not the last — shadowing the real final answer with intermediate CoT arithmetic. Both fixed in [src/bench_runner.py](src/bench_runner.py).
- **IFEval scorer died on `None` kwargs.** `forbidden_words: null` JSON → iterated → TypeError. Fixed with `or []` coercion. Also routed through the chat template for instruct-model behavior.
- **Noise floor N_RUNS dropped from 5 → 2** in [protocol/noise_floor.py](protocol/noise_floor.py) with rationale-in-comment. Greedy + deterministic = identical scores across runs; 2 is enough to detect any accidental nondeterminism, and cuts the measurement from ~4h to ~1.7h.

## Baseline (noise_floor.json @ 2×50 per bench, RTX 4070 Laptop 8 GiB)

| Bench | Mean | Stdev | CI95 |
|---|---|---|---|
| mmlu | 0.640 | 0.0 | 0.0 |
| gsm8k | 0.860 | 0.0 | 0.0 |
| humaneval | 0.700 | 0.0 | 0.0 |
| hellaswag | 0.760 | 0.0 | 0.0 |
| ifeval | 0.960 | 0.0 | 0.0 |

## Key design decisions a pickup agent should NOT change without thinking

- **Splits are frozen and chmod 444.** Regenerating them breaks the integrity of every prior noise-floor measurement.
- **Test `final.json` is chmod 444 and the script refuses to overwrite.** To re-test the same hypothesis, write a NEW hypothesis file (new name) — do not `chmod +w` the old one.
- **Equivalence check runs BEFORE benchmarks.** If KL is already out of range, the benchmark numbers are suspect — don't report them as evidence.
- **All 5 benchmarks always run together.** No `--benchmarks` cherry-picking when reporting a claim.
- **Greedy decoding (`do_sample=False`) everywhere.** Determinism is the whole point.
- **`patch_model(model, "baseline")` must be called before the equivalence comparison** — see [src/eval.py:115](src/eval.py#L115). Don't remove this.

## Variants available in [src/patch_rmsnorm.py](src/patch_rmsnorm.py)

| Variant | Precision of rsqrt | Newton correction | Expected vs baseline |
|---------|---------------------|-------------------|----------------------|
| `baseline` | fp32 hardware | none | (reference) |
| `bakhshali` | fp32 hardware | 2 steps in fp32 | ≈ identical (sanity check) |
| `rsqrt_lowp_1newton` | fp16 hardware | 1 step in fp32 | ≈ identical (1 Newton recovers) |
| `rsqrt_lowp` | fp16 hardware | none | measurable drift (~10-bit mantissa) |

Adding a variant: put the function in `patch_rmsnorm.py` and add an entry in `VARIANT_FUNCS`. That's it — `eval.py` picks it up via `--variant`.

## Things explicitly out of scope

- **Speed/throughput measurements.** This project measures behavioral change only. CUDA kernel timing is a different workflow.
- **Long-context behavior.** All benchmarks are short-context.
- **Full IFEval scoring.** The scorer in [src/bench_runner.py](src/bench_runner.py) handles only a subset of instruction classes (word-count, forbidden-keywords). For production IFEval, integrate `google/IFEval`.
- **Train-time modifications.** We only patch inference.

## Open questions for the pickup agent or user

- After the sanity check + `rsqrt_lowp` run, the next hypothesis should probably be on a *different* submodule (attention, SiLU in MLPs) rather than more RMSNorm variants — otherwise we learn a lot about one module and nothing about the rest.
- If the fp16 rsqrt causes underflow with very small `eps`, we may need to clamp variance before the fp16 cast. Watch for NaN-y logits on the first dev run of `rsqrt_lowp`.
- The `patch_model` closure captures `weight` by reference — if the model is moved to a different device after patching, the patched forwards still reference the original device's weight. Re-patch after any `.to(device)`.
