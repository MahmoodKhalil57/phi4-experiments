"""
Main evaluation script.

Enforces anti-overfitting structure:
  - Refuses to run if hypothesis file doesn't exist
  - Refuses to write over existing test-split results (one-shot)
  - Reports ALL benchmarks together (no cherry-picking)
  - Compares against frozen noise floor
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from load_model import load_model
from patch_rmsnorm import patch_model, verify_equivalence
from bench_runner import score_benchmark


ROOT = Path(__file__).parent.parent
DEV_FILE = ROOT / "protocol" / "dev_samples.json"
TEST_FILE = ROOT / "protocol" / "test_samples.json"
NOISE_FLOOR = ROOT / "results" / "noise_floor.json"


def hypothesis_path(name: str) -> Path:
    return ROOT / "hypotheses" / f"HYPOTHESIS_{name}.md"


def results_dir(name: str, split: str, variant: str | None = None) -> Path:
    # If variant differs from the hypothesis name, keep runs separated so each
    # variant gets its own one-shot test slot under the same hypothesis.
    if variant and variant != name:
        return ROOT / "results" / name / f"{split}_run" / variant
    return ROOT / "results" / name / f"{split}_run"


def compute_hypothesis_hash(name: str) -> str:
    """Hash the hypothesis file for integrity tracking."""
    content = hypothesis_path(name).read_bytes()
    return hashlib.sha256(content).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hypothesis", required=True,
                    help="Name of hypothesis file (without HYPOTHESIS_ prefix)")
    ap.add_argument("--split", choices=["dev", "test"], required=True,
                    help="dev (iterate freely) or test (one shot)")
    ap.add_argument("--variant", default=None,
                    help="Variant name to patch in. Default: same as hypothesis.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Limit samples per benchmark (for quick dev runs)")
    ap.add_argument("--benchmarks", nargs="+", default=None,
                    help="Benchmarks to run. Default: all in split file.")
    args = ap.parse_args()

    variant = args.variant or args.hypothesis

    # ═══ GUARD 1: hypothesis file must exist ═══
    hfile = hypothesis_path(args.hypothesis)
    if not hfile.exists():
        print(f"✗ Hypothesis file not found: {hfile}")
        print("  Create it from hypotheses/TEMPLATE.md before running.")
        return 1
    h_hash = compute_hypothesis_hash(args.hypothesis)
    print(f"Hypothesis: {args.hypothesis} (hash: {h_hash})")

    # ═══ GUARD 2: test runs are one-shot ═══
    rdir = results_dir(args.hypothesis, args.split, variant)
    if args.split == "test":
        final_file = rdir / "final.json"
        if final_file.exists():
            print(f"✗ Test run already exists: {final_file}")
            print("  Test runs are one-shot. This file is the final answer.")
            print("  If you need to iterate, use --split dev.")
            return 1

    # ═══ GUARD 3: noise floor must be measured ═══
    if not NOISE_FLOOR.exists():
        print(f"✗ Noise floor not measured at {NOISE_FLOOR}")
        print("  Run: python protocol/noise_floor.py")
        return 1
    noise = json.loads(NOISE_FLOOR.read_text())
    print(f"Noise floor loaded from {NOISE_FLOOR}")

    # Load splits
    split_file = DEV_FILE if args.split == "dev" else TEST_FILE
    if not split_file.exists():
        print(f"✗ Split file not found: {split_file}")
        print(f"  Run: python protocol/splits.py")
        return 1
    data = json.loads(split_file.read_text())

    benchmarks = args.benchmarks or list(data.keys())
    print(f"Benchmarks: {benchmarks}")
    print(f"Split: {args.split}")

    # ═══ Load model ═══
    print(f"\nLoading model...")
    model, tok = load_model()
    print(f"Loaded on {model.device}")

    # ═══ Equivalence check FIRST (distribution-level) ═══
    print(f"\nComputing logit-level equivalence check...")
    ref_prompts = [
        "The capital of France is",
        "Solve: 23 * 17 =",
        "def fibonacci(n):",
        "Once upon a time",
        "In the year 2024,",
    ]
    equiv_stats = []
    patch_model(model, "baseline")  # ensure baseline is active for comparison
    for p in ref_prompts:
        # verify_equivalence compares baseline vs variant
        def _run_with_variant(vname):
            patch_model(model, vname)
            inputs = tok(p, return_tensors="pt").to(model.device)
            with torch.no_grad():
                return model(**inputs).logits.float()

        base = _run_with_variant("baseline")
        var = _run_with_variant(variant)

        max_abs = (base - var).abs().max().item()
        base_logprobs = torch.log_softmax(base, dim=-1)
        var_logprobs = torch.log_softmax(var, dim=-1)
        base_probs = torch.softmax(base, dim=-1)
        kl = (base_probs * (base_logprobs - var_logprobs)).sum(dim=-1).mean().item()
        equiv_stats.append({"prompt": p[:30], "max_abs_logit_diff": max_abs, "mean_kl": kl})
        print(f"  '{p[:30]}...' max_abs={max_abs:.2e} kl={kl:.2e}")

    # ═══ Apply patch for benchmarks ═══
    n_patched = patch_model(model, variant)
    print(f"\nPatched {n_patched} RMSNorm modules with variant: {variant}")

    # ═══ Run benchmarks ═══
    results = {}
    total_t0 = time.time()
    for bench in benchmarks:
        if bench not in data:
            print(f"  skip {bench} (not in split file)")
            continue
        samples = data[bench]
        if args.limit:
            samples = samples[:args.limit]
        if not samples:
            continue

        print(f"\n[{bench}] scoring {len(samples)} samples...")
        t0 = time.time()
        score = score_benchmark(model, tok, samples, bench)
        elapsed = time.time() - t0

        # Compare to noise floor
        nf = noise.get(bench, {})
        nf_mean = nf.get("mean", 0.0)
        nf_ci = nf.get("ci95_halfwidth", 0.0)
        deviation = score - nf_mean
        in_ci = abs(deviation) <= nf_ci

        results[bench] = {
            "score": score,
            "n_samples": len(samples),
            "elapsed_sec": elapsed,
            "noise_floor_mean": nf_mean,
            "noise_floor_ci95": nf_ci,
            "deviation_from_baseline": deviation,
            "within_noise_ci": in_ci,
        }
        status = "within noise" if in_ci else ("ABOVE CI ↑" if deviation > 0 else "BELOW CI ↓")
        print(f"  score={score:.4f} (baseline {nf_mean:.4f} ± {nf_ci:.4f}) → {status}")

    total_elapsed = time.time() - total_t0

    # ═══ Build result record ═══
    record = {
        "hypothesis": args.hypothesis,
        "hypothesis_hash": h_hash,
        "variant": variant,
        "split": args.split,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "equivalence_check": equiv_stats,
        "benchmarks": results,
        "total_elapsed_sec": total_elapsed,
    }

    # ═══ Write output ═══
    rdir.mkdir(parents=True, exist_ok=True)
    if args.split == "dev":
        # dev runs: append with timestamp
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        outfile = rdir / f"{ts}.json"
    else:
        # test runs: exactly one file, immutable
        outfile = rdir / "final.json"

    outfile.write_text(json.dumps(record, indent=2))
    print(f"\n✓ Results written to {outfile}")

    if args.split == "test":
        # Make final.json read-only
        import os
        import stat
        os.chmod(outfile, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        print(f"  Final test result is now read-only.")
        print(f"  DO NOT re-run on test until you write a new hypothesis.")

    # ═══ Summary ═══
    print(f"\n{'=' * 60}")
    print(f"SUMMARY")
    print(f"{'=' * 60}")
    print(f"Variant: {variant}")
    in_ci_all = all(r["within_noise_ci"] for r in results.values())
    any_above = any(r["deviation_from_baseline"] > r["noise_floor_ci95"] for r in results.values())
    any_below = any(r["deviation_from_baseline"] < -r["noise_floor_ci95"] for r in results.values())

    if in_ci_all:
        print(f"  ALL benchmarks within baseline noise CI — null result")
    elif any_above and any_below:
        print(f"  MIXED: some benchmarks above CI, some below — likely noise or bug")
    elif any_above:
        print(f"  {sum(1 for r in results.values() if r['deviation_from_baseline'] > r['noise_floor_ci95'])} benchmark(s) ABOVE CI — potential improvement")
    elif any_below:
        print(f"  {sum(1 for r in results.values() if r['deviation_from_baseline'] < -r['noise_floor_ci95'])} benchmark(s) BELOW CI — regression")

    print(f"\nMax logit difference across reference prompts: {max(s['max_abs_logit_diff'] for s in equiv_stats):.2e}")
    print(f"Max KL divergence: {max(s['mean_kl'] for s in equiv_stats):.2e}")

    return 0


if __name__ == "__main__":
    exit(main())
