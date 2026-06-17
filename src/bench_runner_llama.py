"""
Benchmark scorers adapted for llama-cpp-python.

Parallel to bench_runner.py but targets a Llama instance (loaded from a GGUF
file) instead of an HF model. Keeps the same benchmarks, same extractor logic,
same prompts — only the forward/generate plumbing differs.

Conventions
-----------
- MC benches (mmlu, hellaswag) use create_completion with logprobs to read
  log-probabilities over the choice continuations. We ask for top-k logprobs
  and score each choice letter by its presence in the top-k. For HellaSwag we
  sum per-token logprobs of each ending via echo=True.
- Generation benches (gsm8k, humaneval, ifeval) use create_chat_completion
  which applies the GGUF's built-in chat template. max_tokens matches
  bench_runner.py.
"""

import numpy as np
from bench_runner import _extract_gsm8k_answer, _run_humaneval_test


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


# ═══════════════════════════════════════════════════════════════
# MMLU — raw eval + scores (avoids the slow create_completion path)
# ═══════════════════════════════════════════════════════════════

def score_mmlu_llama(llm, samples):
    letter_ids = [llm.tokenize(f" {L}".encode("utf-8"), add_bos=False)[-1] for L in "ABCD"]
    correct = 0
    for s in samples:
        prompt = f"Question: {s['question']}\n"
        for i, c in enumerate(s["choices"]):
            prompt += f"{chr(65+i)}. {c}\n"
        prompt += "Answer:"
        tokens = llm.tokenize(prompt.encode("utf-8"))
        llm.reset()
        llm.eval(tokens)
        logits = np.array(llm.scores[len(tokens) - 1])
        logp = _log_softmax(logits)
        scores = [logp[tid] for tid in letter_ids]
        pred = int(np.argmax(scores))
        if pred == s["answer"]:
            correct += 1
    return correct / len(samples) if samples else 0.0


# ═══════════════════════════════════════════════════════════════
# GSM8K
# ═══════════════════════════════════════════════════════════════

def score_gsm8k_llama(llm, samples):
    correct = 0
    for s in samples:
        msgs = [{
            "role": "user",
            "content": (
                f"{s['question']}\n\n"
                "Think step by step, then end with 'The answer is <number>.'"
            ),
        }]
        out = llm.create_chat_completion(
            messages=msgs, max_tokens=512, temperature=0.0,
        )
        text = out["choices"][0]["message"]["content"]
        pred = _extract_gsm8k_answer(text)
        gold = s["answer"].replace(",", "").strip()
        if pred is not None:
            try:
                if abs(float(pred) - float(gold)) < 1e-6:
                    correct += 1
            except ValueError:
                pass
    return correct / len(samples) if samples else 0.0


# ═══════════════════════════════════════════════════════════════
# HellaSwag — length-normalized log-likelihood over each ending
# ═══════════════════════════════════════════════════════════════

def score_hellaswag_llama(llm, samples):
    correct = 0
    for s in samples:
        ctx = s["ctx"]
        label = s["label"]
        ctx_plus_space_tokens = llm.tokenize((ctx + " ").encode("utf-8"))
        n_ctx_t = len(ctx_plus_space_tokens)

        scores = []
        for ending in s["endings"]:
            full_tokens = llm.tokenize((ctx + " " + ending).encode("utf-8"))
            n_full_t = len(full_tokens)
            llm.reset()
            llm.eval(full_tokens)
            all_scores = np.array(llm.scores)[:n_full_t]  # [seq, vocab]
            total_lp = 0.0
            count = 0
            for j in range(n_ctx_t, n_full_t):
                logp = _log_softmax(all_scores[j - 1])
                total_lp += float(logp[full_tokens[j]])
                count += 1
            scores.append(total_lp / max(1, count))
        pred = int(np.argmax(scores))
        if pred == label:
            correct += 1
    return correct / len(samples) if samples else 0.0


# ═══════════════════════════════════════════════════════════════
# HumanEval — code completion via text-completion (non-chat), then exec test
# ═══════════════════════════════════════════════════════════════

def score_humaneval_llama(llm, samples):
    passed = 0
    stop_markers = ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", '\n"""']
    for s in samples:
        out = llm.create_completion(
            s["prompt"], max_tokens=512, temperature=0.0,
        )
        completion = out["choices"][0]["text"]
        cutoff = len(completion)
        for m in stop_markers:
            idx = completion.find(m)
            if 0 < idx < cutoff:
                cutoff = idx
        completion = completion[:cutoff]

        if _run_humaneval_test(s["prompt"], completion, s["test"], s["entry_point"]):
            passed += 1
    return passed / len(samples) if samples else 0.0


# ═══════════════════════════════════════════════════════════════
# IFEval — chat-mode generation + the same subset of constraints
# ═══════════════════════════════════════════════════════════════

def score_ifeval_llama(llm, samples):
    passed = 0
    for s in samples:
        msgs = [{"role": "user", "content": s["prompt"]}]
        out = llm.create_chat_completion(
            messages=msgs, max_tokens=512, temperature=0.0,
        )
        response = out["choices"][0]["message"]["content"]

        ok = True
        kwargs_list = s.get("kwargs") or [{}]
        kwargs = kwargs_list[0] if kwargs_list and kwargs_list[0] is not None else {}
        for instr_id in s.get("instruction_id_list") or []:
            if "length_constraints:number_words" in instr_id:
                num_words = kwargs.get("num_words") or 0
                if num_words > 0 and len(response.split()) < num_words * 0.8:
                    ok = False
            elif "keywords:forbidden_words" in instr_id:
                forbidden = kwargs.get("forbidden_words") or []
                if any(w.lower() in response.lower() for w in forbidden):
                    ok = False
        if ok:
            passed += 1
    return passed / len(samples) if samples else 0.0


# ═══════════════════════════════════════════════════════════════
# Dispatcher
# ═══════════════════════════════════════════════════════════════

SCORERS = {
    "mmlu": score_mmlu_llama,
    "gsm8k": score_gsm8k_llama,
    "hellaswag": score_hellaswag_llama,
    "humaneval": score_humaneval_llama,
    "ifeval": score_ifeval_llama,
}


def score_benchmark_llama(llm, samples, benchmark_name):
    if benchmark_name not in SCORERS:
        raise ValueError(f"Unknown benchmark: {benchmark_name}")
    return SCORERS[benchmark_name](llm, samples)
