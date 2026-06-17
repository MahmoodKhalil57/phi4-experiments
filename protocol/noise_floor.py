"""
Measure the noise floor: how much do benchmark scores vary ACROSS REPEATED RUNS
of the same (unmodified) baseline model?

This establishes the "minimum detectable effect" for any subsequent modification.
A change of less than the 95% CI width is noise, not a discovery.

Run once per hardware/environment setup. Results go to results/noise_floor.json.
"""

import json
import time
from pathlib import Path
from statistics import mean, stdev

import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from load_model import load_model
from patch_rmsnorm import patch_model

N_RUNS = 2  # greedy decoding + fixed seeds is deterministic; 2 runs is enough to
            # detect any nondeterminism. Bump to 5+ only if the pipeline introduces
            # randomness (sampling, dropout, nondeterministic CUDA ops).
N_SAMPLES_PER_BENCH = 50  # small for speed during noise measurement

HERE = Path(__file__).parent
DEV_FILE = HERE / "dev_samples.json"
OUTPUT = Path(__file__).parent.parent / "results" / "noise_floor.json"


def run_one_pass(model, tokenizer, samples, benchmark_name):
    """Run one benchmark pass and return the score. Reused from eval.py."""
    from bench_runner import score_benchmark  # we'll define this
    return score_benchmark(model, tokenizer, samples, benchmark_name)


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        print(f"Noise floor already measured at {OUTPUT}.")
        print("Delete it to re-measure.")
        return

    if not DEV_FILE.exists():
        print(f"Run protocol/splits.py first to generate {DEV_FILE.name}")
        return

    with open(DEV_FILE) as f:
        dev = json.load(f)

    print(f"Loading model...")
    model, tok = load_model()
    patch_model(model, "baseline")
    print(f"Model loaded on {model.device}")

    results = {}
    for bench_name, samples in dev.items():
        subset = samples[:N_SAMPLES_PER_BENCH]
        if not subset:
            continue

        print(f"\nMeasuring {bench_name} noise floor ({N_RUNS} runs × {len(subset)} samples)...")
        scores = []
        latencies = []

        for run in range(N_RUNS):
            torch.manual_seed(run)  # per-run seed
            t0 = time.time()
            score = run_one_pass(model, tok, subset, bench_name)
            elapsed = time.time() - t0
            scores.append(score)
            latencies.append(elapsed)
            print(f"  run {run + 1}: score={score:.4f} ({elapsed:.1f}s)")

        m = mean(scores)
        s = stdev(scores) if len(scores) > 1 else 0.0
        ci95 = 1.96 * s / (len(scores) ** 0.5)

        results[bench_name] = {
            "n_runs": N_RUNS,
            "n_samples": len(subset),
            "scores": scores,
            "mean": m,
            "stdev": s,
            "ci95_halfwidth": ci95,
            "latency_mean_sec": mean(latencies),
        }

        print(f"  mean: {m:.4f} ± {ci95:.4f} (95% CI)")

    OUTPUT.write_text(json.dumps(results, indent=2))
    print(f"\n✓ Noise floor written to {OUTPUT}")
    print("\nUse these CI widths as the minimum detectable effect for future experiments.")
    print("Any claimed improvement that doesn't exceed the CI is within noise.")


if __name__ == "__main__":
    main()
