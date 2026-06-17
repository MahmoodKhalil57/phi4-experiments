# Quickstart

## One-time setup

```bash
cd phi4-experiments
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## One-time: generate frozen splits

```bash
python protocol/splits.py
```

This downloads the 5 benchmarks, splits them with seed=42, and freezes:
- `protocol/dev_samples.json` (200 samples per benchmark)
- `protocol/test_samples.json` (500 samples per benchmark, chmod 444)

Once done, these files should NEVER be regenerated without deleting them manually.

## One-time: measure noise floor

```bash
python protocol/noise_floor.py
```

This runs the baseline (unmodified) Phi-4-mini 5 times on 50 dev samples per benchmark. Output: `results/noise_floor.json` with mean, stdev, and 95% CI per benchmark.

This is your "minimum detectable effect" — any modification that changes scores by less than the CI is within noise.

## Running your first hypothesis

The pre-loaded hypothesis `bakhshali_rsqrt` is a SANITY CHECK: the modification is algebraically equivalent to the baseline, so it should produce no measurable change. If it does, we have a bug to fix — not a discovery.

### Iterate on DEV

```bash
# Small sample for fast iteration (20 samples per benchmark)
python src/eval.py --hypothesis bakhshali_rsqrt --split dev --limit 20

# Full dev set when you're ready
python src/eval.py --hypothesis bakhshali_rsqrt --split dev
```

Read the output. If equivalence check shows KL < 1e-4 and all benchmarks within noise CI, the infrastructure works.

### When you're CERTAIN, run TEST

```bash
python src/eval.py --hypothesis bakhshali_rsqrt --split test
```

This writes `results/bakhshali_rsqrt/test_run/final.json`. The file is chmod'd read-only immediately. The script will refuse to run again for this hypothesis on the test split.

## Creating a NEW hypothesis

```bash
cp hypotheses/TEMPLATE.md hypotheses/HYPOTHESIS_my_idea.md
# Fill in all fields. Commit to git.
# Add your modification as a new variant in src/patch_rmsnorm.py
# Iterate on dev, then ONE test run.
```

## What each guard prevents

| Guard | Prevents |
|-------|----------|
| Hypothesis file required | Running without committing to a claim |
| Test file read-only after first run | Multiple test-run iterations |
| Noise floor required | "Significant" claims against unmeasured baseline |
| All benchmarks reported | Cherry-picking the favorable one |
| Equivalence check first | Implementation bugs masquerading as improvements |

## What this setup does NOT test

- **Speed improvements**: requires proper CUDA kernel benchmarking (different workflow). This project measures BEHAVIORAL change, not throughput.
- **Novel prompts**: dev/test are fixed-seed subsets of standard benchmarks, so we can't catch benchmark contamination in the base model.
- **Long-context behavior**: benchmarks are short-context; attention-level changes should be tested separately.
