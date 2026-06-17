"""
Unified benchmark runner for MMLU, GSM8K, HumanEval, HellaSwag, IFEval (mini subsets).

Each function returns a single scalar score (0.0-1.0) that is directly comparable
across runs. Uses greedy decoding for determinism.
"""

import re
import torch
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════
# MMLU: multiple-choice via log-likelihood comparison
# ═══════════════════════════════════════════════════════════════

def score_mmlu(model, tokenizer, samples):
    correct = 0
    for s in samples:
        question = s["question"]
        choices = s["choices"]
        answer_idx = s["answer"]

        prompt = f"Question: {question}\n"
        for i, c in enumerate(choices):
            prompt += f"{chr(65+i)}. {c}\n"
        prompt += "Answer:"

        # Compute log-prob of each answer letter
        scores = []
        for letter in "ABCD":
            full = prompt + " " + letter
            ids = tokenizer(full, return_tensors="pt").input_ids.to(model.device)
            with torch.no_grad():
                out = model(ids)
            # Log-prob of the last token (the answer letter)
            logprobs = F.log_softmax(out.logits[0, -2], dim=-1)
            answer_token = tokenizer(" " + letter, add_special_tokens=False).input_ids[-1]
            scores.append(logprobs[answer_token].item())

        pred_idx = max(range(4), key=lambda i: scores[i])
        if pred_idx == answer_idx:
            correct += 1

    return correct / len(samples) if samples else 0.0


# ═══════════════════════════════════════════════════════════════
# GSM8K: generate answer, extract final number
# ═══════════════════════════════════════════════════════════════

def _extract_gsm8k_answer(text: str) -> str | None:
    """Extract the final numeric answer from GSM8K output.

    Priority order: explicit "The answer is N" / "####" / boxed; then the last
    number in the text. Scanning must be right-to-left: CoT contains many
    intermediate "= N" and "answer: N" fragments that would shadow the final one.
    """
    matches = list(re.finditer(
        r"(?:[Tt]he\s+answer\s+is|[Aa]nswer\s*[:=]|####|\\boxed\{)\s*\$?(-?[\d,]+(?:\.\d+)?)",
        text,
    ))
    if matches:
        return matches[-1].group(1).replace(",", "")
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "")
    return None


def score_gsm8k(model, tokenizer, samples):
    correct = 0
    for s in samples:
        # Phi-4-mini-instruct needs its chat template; raw-text prompting gets
        # verbose LaTeX CoT that truncates before "The answer is N".
        messages = [{
            "role": "user",
            "content": (
                f"{s['question']}\n\n"
                "Think step by step, then end with 'The answer is <number>.'"
            ),
        }]
        enc = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=512, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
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
# HellaSwag: multiple-choice via log-likelihood
# ═══════════════════════════════════════════════════════════════

def score_hellaswag(model, tokenizer, samples):
    correct = 0
    for s in samples:
        ctx = s["ctx"]
        label = s["label"]
        scores = []
        for ending in s["endings"]:
            full_text = ctx + " " + ending
            ctx_ids = tokenizer(ctx, return_tensors="pt").input_ids.to(model.device)
            full_ids = tokenizer(full_text, return_tensors="pt").input_ids.to(model.device)

            # Log-prob of the ending conditional on the context
            with torch.no_grad():
                out = model(full_ids)
            logprobs = F.log_softmax(out.logits, dim=-1)

            ctx_len = ctx_ids.shape[1]
            total_ctx_logprob = 0.0
            count = 0
            for i in range(ctx_len - 1, full_ids.shape[1] - 1):
                target = full_ids[0, i + 1]
                total_ctx_logprob += logprobs[0, i, target].item()
                count += 1

            # Length-normalized
            scores.append(total_ctx_logprob / max(1, count))

        pred = max(range(len(scores)), key=lambda i: scores[i])
        if pred == label:
            correct += 1

    return correct / len(samples) if samples else 0.0


# ═══════════════════════════════════════════════════════════════
# HumanEval: generate code, run tests in subprocess
# ═══════════════════════════════════════════════════════════════

def _run_humaneval_test(prompt, completion, test, entry_point) -> bool:
    """Execute the test. Returns True if all tests pass."""
    import subprocess
    import tempfile

    full_code = prompt + completion + "\n\n" + test + f"\ncheck({entry_point})"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(full_code)
        path = f.name
    try:
        result = subprocess.run(
            ["python", path], capture_output=True, timeout=10, text=True,
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False
    finally:
        import os
        try:
            os.unlink(path)
        except OSError:
            pass


def score_humaneval(model, tokenizer, samples):
    passed = 0
    for s in samples:
        prompt = s["prompt"]
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
        with torch.no_grad():
            out = model.generate(
                ids, max_new_tokens=512, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        completion = tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        # HumanEval convention: take up to next function definition or end
        stop_markers = ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", '\n"""']
        cutoff = len(completion)
        for m in stop_markers:
            idx = completion.find(m)
            if 0 < idx < cutoff:
                cutoff = idx
        completion = completion[:cutoff]

        if _run_humaneval_test(prompt, completion, s["test"], s["entry_point"]):
            passed += 1

    return passed / len(samples) if samples else 0.0


# ═══════════════════════════════════════════════════════════════
# IFEval: generate response, check instruction adherence
# Simplified: check prompt-specific constraints without full IFEval scoring
# ═══════════════════════════════════════════════════════════════

def score_ifeval(model, tokenizer, samples):
    """Simplified strict compliance. For full IFEval scoring use google/IFEval package."""
    passed = 0
    for s in samples:
        messages = [{"role": "user", "content": s["prompt"]}]
        enc = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=512, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)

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
# Unified dispatcher
# ═══════════════════════════════════════════════════════════════

SCORERS = {
    "mmlu": score_mmlu,
    "gsm8k": score_gsm8k,
    "hellaswag": score_hellaswag,
    "humaneval": score_humaneval,
    "ifeval": score_ifeval,
}


def score_benchmark(model, tokenizer, samples, benchmark_name):
    if benchmark_name not in SCORERS:
        raise ValueError(f"Unknown benchmark: {benchmark_name}")
    return SCORERS[benchmark_name](model, tokenizer, samples)
