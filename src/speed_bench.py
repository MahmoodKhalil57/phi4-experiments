"""
Head-to-head speed benchmark: fp16 HF transformers vs Q6_K llama-cpp-python.

Measures on identical prompts of varied lengths:
  - Load time
  - Time-to-first-token (TTFT) via prompt prefill
  - Tokens/sec during decode
  - Peak VRAM during inference
"""

import time, json, os, subprocess
from pathlib import Path


PROMPTS = [
    ("short", "What is the capital of France?"),
    ("medium", "Summarize the causes of the French Revolution in 3 sentences."),
    ("long", (
        "Write a Python function that computes the n-th Fibonacci number using "
        "memoization. Include a docstring describing time complexity and provide "
        "three example calls demonstrating correctness."
    )),
]
MAX_NEW_TOKENS = 256


def nvsmi_mem_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


def bench_fp16_hf():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct")
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        "microsoft/Phi-4-mini-instruct", dtype=torch.float16, device_map={"": 0},
    )
    model.eval()
    load_sec = time.time() - t0
    peak = torch.cuda.memory_allocated() / 1024**3
    results = {"mode": "fp16_hf", "load_sec": load_sec, "vram_after_load_gib": peak,
               "nvsmi_after_load_mib": nvsmi_mem_mib(), "per_prompt": []}
    for label, prompt in PROMPTS:
        msgs = [{"role": "user", "content": prompt}]
        enc = tok.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to("cuda:0")
        n_prompt = enc["input_ids"].shape[1]

        # TTFT: one forward pass for the full prompt (prefill only, no generate)
        torch.cuda.synchronize()
        t_start = time.time()
        with torch.no_grad():
            _ = model(**enc)
        torch.cuda.synchronize()
        ttft = time.time() - t_start

        # Full generation
        torch.cuda.synchronize()
        t_start = time.time()
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
        torch.cuda.synchronize()
        gen_sec = time.time() - t_start
        n_gen = out.shape[1] - n_prompt
        tok_per_s = n_gen / gen_sec if gen_sec > 0 else 0
        peak_inf = torch.cuda.max_memory_allocated() / 1024**3

        results["per_prompt"].append({
            "label": label, "n_prompt_tokens": n_prompt, "n_gen_tokens": n_gen,
            "prefill_ttft_sec": ttft, "gen_sec": gen_sec, "tok_per_s": tok_per_s,
            "peak_vram_gib": peak_inf,
        })
        print(f"  fp16 {label}: {n_gen} tok in {gen_sec:.2f}s = {tok_per_s:.1f} tok/s, TTFT {ttft*1000:.0f}ms")
    del model
    torch.cuda.empty_cache()
    return results


def bench_q6k_llama():
    from llama_cpp import Llama
    from huggingface_hub import hf_hub_download
    gguf = hf_hub_download("MaziyarPanahi/Phi-4-mini-instruct-GGUF",
                           "Phi-4-mini-instruct.Q6_K.gguf")
    t0 = time.time()
    llm = Llama(model_path=gguf, n_gpu_layers=-1, n_ctx=4096, verbose=False)
    load_sec = time.time() - t0
    results = {"mode": "q6k_llamacpp", "load_sec": load_sec,
               "nvsmi_after_load_mib": nvsmi_mem_mib(), "per_prompt": []}
    for label, prompt in PROMPTS:
        msgs = [{"role": "user", "content": prompt}]

        # TTFT proxy: streaming first token
        t_start = time.time()
        first = None
        stream = llm.create_chat_completion(
            messages=msgs, max_tokens=1, temperature=0.0,
        )
        ttft = time.time() - t_start
        n_prompt = stream["usage"]["prompt_tokens"]

        # Full generation
        t_start = time.time()
        out = llm.create_chat_completion(
            messages=msgs, max_tokens=MAX_NEW_TOKENS, temperature=0.0,
        )
        gen_sec = time.time() - t_start
        n_gen = out["usage"]["completion_tokens"]
        tok_per_s = n_gen / gen_sec if gen_sec > 0 else 0

        results["per_prompt"].append({
            "label": label, "n_prompt_tokens": n_prompt, "n_gen_tokens": n_gen,
            "prefill_ttft_sec": ttft, "gen_sec": gen_sec, "tok_per_s": tok_per_s,
            "nvsmi_peak_mib": nvsmi_mem_mib(),
        })
        print(f"  Q6_K {label}: {n_gen} tok in {gen_sec:.2f}s = {tok_per_s:.1f} tok/s, TTFT {ttft*1000:.0f}ms")
    del llm
    return results


def main():
    print("=== fp16 HF transformers ===")
    fp16 = bench_fp16_hf()
    print("\n=== Q6_K llama-cpp-python ===")
    q6k = bench_q6k_llama()
    out = Path(__file__).parent.parent / "results" / "speed_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"fp16_hf": fp16, "q6k_llamacpp": q6k}, indent=2))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
