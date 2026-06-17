"""
Head-to-head sweep of peer open-source instruct models vs our Q6_K Phi-4-mini.

Runs each peer through the same bench_runner_llama scorers on the same frozen
50-sample dev subset, same Q6_K quantization level where available.

Resumable: skips any peer whose result JSON already exists in
results/peer_sweep/<tag>.json.
"""

import json, time
import os, subprocess
from pathlib import Path
from datetime import datetime, timezone
import gc

from huggingface_hub import hf_hub_download
from llama_cpp import Llama


ROOT = Path(__file__).parent.parent
DEV_FILE = ROOT / "protocol" / "dev_samples.json"


# (tag, display_name, repo, filename, approx_params_M)
PEERS = [
    ("phi4_mini_q6k",    "Phi-4-mini-instruct (ours)",  "MaziyarPanahi/Phi-4-mini-instruct-GGUF", "Phi-4-mini-instruct.Q6_K.gguf", 3836),
    ("llama32_3b_q6k",   "Llama-3.2-3B-Instruct",       "bartowski/Llama-3.2-3B-Instruct-GGUF",    "Llama-3.2-3B-Instruct-Q6_K.gguf", 3213),
    ("qwen25_3b_q6k",    "Qwen2.5-3B-Instruct",          "bartowski/Qwen2.5-3B-Instruct-GGUF",      "Qwen2.5-3B-Instruct-Q6_K.gguf", 3086),
    ("qwen3_4b_q6k",     "Qwen3-4B-Instruct-2507",       "bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF", "Qwen_Qwen3-4B-Instruct-2507-Q6_K.gguf", 4022),
    ("gemma3_4b_q6k",    "Gemma-3-4B-IT",                "unsloth/gemma-3-4b-it-GGUF",              "gemma-3-4b-it-Q6_K.gguf", 4300),
    ("smollm2_17b_q6k",  "SmolLM2-1.7B-Instruct",        "bartowski/SmolLM2-1.7B-Instruct-GGUF",    "SmolLM2-1.7B-Instruct-Q6_K.gguf", 1710),
    ("qwen25_15b_q6k",   "Qwen2.5-1.5B-Instruct",        "bartowski/Qwen2.5-1.5B-Instruct-GGUF",    "Qwen2.5-1.5B-Instruct-Q6_K.gguf", 1540),
    ("llama32_1b_q6k",   "Llama-3.2-1B-Instruct",        "bartowski/Llama-3.2-1B-Instruct-GGUF",    "Llama-3.2-1B-Instruct-Q6_K.gguf", 1236),
]

OUTPUT_DIR = ROOT / "results" / "peer_sweep"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def nvsmi_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


def run_peer(tag, display, repo, filename, params_M, dev):
    outfile = OUTPUT_DIR / f"{tag}.json"
    if outfile.exists():
        print(f"[{tag}] already done, skipping. ({outfile})", flush=True)
        return json.loads(outfile.read_text())

    print(f"\n{'='*70}\n[{tag}] {display}\n  repo={repo}\n  file={filename}\n{'='*70}", flush=True)
    t0 = time.time()
    gguf_path = hf_hub_download(repo, filename)
    dl_sec = time.time() - t0
    file_gib = os.path.getsize(gguf_path) / 1024**3
    print(f"  GGUF: {file_gib:.2f} GiB (download {dl_sec:.1f}s, likely cached)", flush=True)

    t0 = time.time()
    llm = Llama(
        model_path=gguf_path, n_gpu_layers=-1, n_ctx=4096,
        logits_all=True, verbose=False,
    )
    load_sec = time.time() - t0
    nvsmi = nvsmi_mib()
    print(f"  Loaded in {load_sec:.1f}s, nvidia-smi reports {nvsmi} MiB used", flush=True)

    from bench_runner_llama import score_benchmark_llama

    bench_results = {}
    total_t0 = time.time()
    for bench in ["mmlu", "gsm8k", "humaneval", "hellaswag", "ifeval"]:
        samples = dev[bench][:50]
        print(f"\n  [{bench}] scoring {len(samples)} samples...", flush=True)
        t0 = time.time()
        score = score_benchmark_llama(llm, samples, bench)
        elapsed = time.time() - t0
        bench_results[bench] = {"score": score, "n_samples": len(samples), "elapsed_sec": elapsed}
        print(f"    score={score:.4f} ({elapsed:.1f}s)", flush=True)
    total_elapsed = time.time() - total_t0

    record = {
        "tag": tag,
        "display": display,
        "repo": repo,
        "filename": filename,
        "approx_params_M": params_M,
        "file_size_gib": file_gib,
        "load_elapsed_sec": load_sec,
        "nvsmi_after_load_mib": nvsmi,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "benchmarks": bench_results,
        "total_elapsed_sec": total_elapsed,
    }
    outfile.write_text(json.dumps(record, indent=2))
    print(f"\n  ✓ Written {outfile}  (total {total_elapsed:.1f}s)", flush=True)

    # Free llama.cpp backend before next peer
    del llm
    gc.collect()
    return record


def main():
    dev = json.loads(DEV_FILE.read_text())
    all_results = []
    for tag, display, repo, filename, params_M in PEERS:
        try:
            all_results.append(run_peer(tag, display, repo, filename, params_M, dev))
        except Exception as e:
            print(f"[{tag}] FAILED: {type(e).__name__}: {e}", flush=True)
            import traceback; traceback.print_exc()
    summary = OUTPUT_DIR / "_summary.json"
    summary.write_text(json.dumps(all_results, indent=2))
    print(f"\n✓ Summary written to {summary}")


if __name__ == "__main__":
    main()
