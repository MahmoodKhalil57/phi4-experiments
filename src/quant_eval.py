"""
Quantization-aware evaluator.

Mirrors the discipline of eval.py (hypothesis guard, noise-floor gate, all-benchmarks-
together, one-shot test writes) but loads a quantized model instead of RMSNorm-patching
a fp16 one. Logit-level equivalence is skipped — quantization introduces genuine noise
and the primary metric is benchmark-level match.

Supported quantizations:
  - int8: bitsandbytes LLM.int8() (per-column FP16 outlier + INT8 vector-wise)
  - int4_nf4: bitsandbytes 4-bit NF4 with FP16 compute
  - int4_fp4: bitsandbytes 4-bit FP4 with FP16 compute
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from bench_runner import score_benchmark


ROOT = Path(__file__).parent.parent
DEV_FILE = ROOT / "protocol" / "dev_samples.json"
TEST_FILE = ROOT / "protocol" / "test_samples.json"
NOISE_FLOOR = ROOT / "results" / "noise_floor.json"
MODEL_NAME = "microsoft/Phi-4-mini-instruct"


def load_quantized(quant: str):
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if quant == "int8":
        bnb = BitsAndBytesConfig(load_in_8bit=True)
    elif quant == "int4_nf4":
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    elif quant == "int4_fp4":
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="fp4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        raise ValueError(f"unknown quant: {quant}")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, quantization_config=bnb, device_map={"": 0},
    )
    model.eval()
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hypothesis", required=True,
                    help="Hypothesis file name (without HYPOTHESIS_ prefix)")
    ap.add_argument("--quantize", required=True,
                    choices=["int8", "int4_nf4", "int4_fp4"])
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--benchmarks", nargs="+", default=None)
    args = ap.parse_args()

    hfile = ROOT / "hypotheses" / f"HYPOTHESIS_{args.hypothesis}.md"
    if not hfile.exists():
        print(f"✗ Hypothesis file not found: {hfile}")
        return 1
    h_hash = hashlib.sha256(hfile.read_bytes()).hexdigest()[:16]
    print(f"Hypothesis: {args.hypothesis} (hash: {h_hash})")
    print(f"Quantization: {args.quantize}")

    rdir = ROOT / "results" / args.hypothesis / f"{args.split}_run" / args.quantize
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

    print(f"\nLoading quantized model ({args.quantize})...")
    t0 = time.time()
    model, tok = load_quantized(args.quantize)
    load_elapsed = time.time() - t0
    vram = torch.cuda.memory_allocated() / 1024**3
    print(f"Loaded in {load_elapsed:.1f}s on {model.device}; VRAM={vram:.2f} GiB")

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
        score = score_benchmark(model, tok, samples, bench)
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
        "quantization": args.quantize,
        "split": args.split,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "vram_gib": vram,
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

    # Summary vs the hypothesis's pre-committed PASS/FLAG/REJECT thresholds
    max_drop = max((-r["deviation"] for r in results.values()), default=0.0)
    drops_ge_1pp = sum(1 for r in results.values() if r["deviation"] <= -0.01)
    drops_ge_3pp = sum(1 for r in results.values() if r["deviation"] <= -0.03)

    print(f"\n{'='*60}\nSUMMARY")
    print(f"{'='*60}")
    print(f"max_drop={max_drop:.4f}  drops≥1pp={drops_ge_1pp}  drops≥3pp={drops_ge_3pp}")
    if drops_ge_3pp >= 1 or drops_ge_1pp > 2:
        verdict = "REJECT"
    elif drops_ge_1pp >= 1 and drops_ge_1pp <= 2:
        verdict = "FLAG"
    else:
        verdict = "PASS"
    print(f"Verdict per pre-registered rule: {verdict}")

    return 0


if __name__ == "__main__":
    exit(main())
