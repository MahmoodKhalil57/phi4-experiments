"""
Quantization-aware evaluator for GGUF files via llama-cpp-python.

Mirrors quant_eval.py's discipline (hypothesis guard, noise-floor gate,
all-benchmarks-together, one-shot test writes) but loads a GGUF checkpoint
through llama.cpp rather than through HF transformers.

Scorers live in bench_runner_llama.py — same prompts, same extractors as
bench_runner.py, just driven through the llama_cpp.Llama API.
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import hf_hub_download
from llama_cpp import Llama

from bench_runner_llama import score_benchmark_llama


ROOT = Path(__file__).parent.parent
DEV_FILE = ROOT / "protocol" / "dev_samples.json"
TEST_FILE = ROOT / "protocol" / "test_samples.json"
NOISE_FLOOR = ROOT / "results" / "noise_floor.json"


def load_gguf(repo: str, filename: str, n_gpu_layers: int = -1, n_ctx: int = 4096):
    path = hf_hub_download(repo, filename)
    llm = Llama(
        model_path=path,
        n_gpu_layers=n_gpu_layers,
        n_ctx=n_ctx,
        logits_all=True,  # required for mmlu/hellaswag logprobs
        verbose=False,
    )
    return llm, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hypothesis", required=True)
    ap.add_argument("--gguf-repo", default="MaziyarPanahi/Phi-4-mini-instruct-GGUF")
    ap.add_argument("--gguf-file", required=True,
                    help="e.g. Phi-4-mini-instruct.Q4_K_M.gguf")
    ap.add_argument("--variant-tag", required=True,
                    help="short name used in result paths (e.g. q4_k_m)")
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--benchmarks", nargs="+", default=None)
    ap.add_argument("--n-gpu-layers", type=int, default=-1)
    ap.add_argument("--n-ctx", type=int, default=4096)
    args = ap.parse_args()

    hfile = ROOT / "hypotheses" / f"HYPOTHESIS_{args.hypothesis}.md"
    if not hfile.exists():
        print(f"✗ Hypothesis file not found: {hfile}")
        return 1
    h_hash = hashlib.sha256(hfile.read_bytes()).hexdigest()[:16]
    print(f"Hypothesis: {args.hypothesis} (hash: {h_hash})")
    print(f"GGUF: {args.gguf_repo}/{args.gguf_file}")
    print(f"variant-tag: {args.variant_tag}")

    rdir = ROOT / "results" / args.hypothesis / f"{args.split}_run" / args.variant_tag
    if args.split == "test" and (rdir / "final.json").exists():
        print(f"✗ Test run already exists: {rdir/'final.json'}")
        return 1

    if not NOISE_FLOOR.exists():
        print(f"✗ Noise floor not measured at {NOISE_FLOOR}")
        return 1
    noise = json.loads(NOISE_FLOOR.read_text())

    split_file = DEV_FILE if args.split == "dev" else TEST_FILE
    data = json.loads(split_file.read_text())
    benchmarks = args.benchmarks or list(data.keys())
    print(f"Benchmarks: {benchmarks}; split={args.split}; limit={args.limit}")

    print(f"\nLoading GGUF...")
    t0 = time.time()
    llm, gguf_path = load_gguf(args.gguf_repo, args.gguf_file,
                               n_gpu_layers=args.n_gpu_layers, n_ctx=args.n_ctx)
    load_elapsed = time.time() - t0
    import os
    size_gib = os.path.getsize(gguf_path) / 1024**3
    print(f"Loaded in {load_elapsed:.1f}s; file size={size_gib:.2f} GiB")

    results = {}
    total_t0 = time.time()
    for bench in benchmarks:
        if bench not in data:
            continue
        samples = data[bench]
        if args.limit:
            samples = samples[:args.limit]
        if not samples:
            continue
        print(f"\n[{bench}] scoring {len(samples)} samples...")
        t0 = time.time()
        score = score_benchmark_llama(llm, samples, bench)
        elapsed = time.time() - t0
        nf = noise.get(bench, {})
        nf_mean = nf.get("mean", 0.0)
        deviation = score - nf_mean
        results[bench] = {
            "score": score,
            "n_samples": len(samples),
            "elapsed_sec": elapsed,
            "baseline_mean": nf_mean,
            "deviation": deviation,
            "abs_deviation": abs(deviation),
        }
        tag = "✓" if abs(deviation) <= 0.02 else ("↑" if deviation > 0 else "↓")
        print(f"  score={score:.4f} (baseline {nf_mean:.4f}, Δ={deviation:+.4f}) {tag}")

    total_elapsed = time.time() - total_t0

    record = {
        "hypothesis": args.hypothesis,
        "hypothesis_hash": h_hash,
        "gguf_repo": args.gguf_repo,
        "gguf_file": args.gguf_file,
        "variant_tag": args.variant_tag,
        "file_size_gib": size_gib,
        "split": args.split,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_gpu_layers": args.n_gpu_layers,
        "n_ctx": args.n_ctx,
        "load_elapsed_sec": load_elapsed,
        "benchmarks": results,
        "total_elapsed_sec": total_elapsed,
    }
    rdir.mkdir(parents=True, exist_ok=True)
    if args.split == "dev":
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        outfile = rdir / f"{ts}.json"
    else:
        outfile = rdir / "final.json"
    outfile.write_text(json.dumps(record, indent=2))
    print(f"\n✓ Results written to {outfile}")

    if args.split == "test":
        import os, stat
        os.chmod(outfile, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        print("  Final test result is now read-only.")

    max_drop = max((-r["deviation"] for r in results.values()), default=0.0)
    drops_ge_1pp = sum(1 for r in results.values() if r["deviation"] <= -0.01)
    drops_ge_3pp = sum(1 for r in results.values() if r["deviation"] <= -0.03)
    print(f"\n{'='*60}\nSUMMARY")
    print(f"{'='*60}")
    print(f"max_drop={max_drop:.4f}  drops≥1pp={drops_ge_1pp}  drops≥3pp={drops_ge_3pp}")
    if drops_ge_3pp >= 1 or drops_ge_1pp > 2:
        verdict = "REJECT"
    elif drops_ge_1pp >= 1:
        verdict = "FLAG"
    else:
        verdict = "PASS"
    print(f"Verdict per pre-registered rule: {verdict}")
    return 0


if __name__ == "__main__":
    exit(main())
