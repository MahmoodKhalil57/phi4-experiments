"""
Generate FROZEN dev/test splits for each benchmark.

CRITICAL: these files are generated ONCE with a fixed seed.
After generation, they are committed to git and read-only.

Dev split: 200 samples per benchmark. Use freely during iteration.
Test split: 500 samples per benchmark. Use ONCE for final evaluation.
"""

import json
import random
from pathlib import Path

DEV_N = 200
TEST_N = 500
SEED = 42

HERE = Path(__file__).parent
DEV_FILE = HERE / "dev_samples.json"
TEST_FILE = HERE / "test_samples.json"


def load_mmlu():
    """MMLU: knowledge + reasoning. Use subset of test split."""
    from datasets import load_dataset
    # All MMLU subjects concatenated
    ds = load_dataset("cais/mmlu", "all", split="test")
    return [
        {
            "id": f"mmlu-{i}",
            "benchmark": "mmlu",
            "question": ex["question"],
            "choices": ex["choices"],
            "answer": ex["answer"],  # 0-3 index
            "subject": ex["subject"],
        }
        for i, ex in enumerate(ds)
    ]


def load_gsm8k():
    """GSM8K: grade-school math. Use test split."""
    from datasets import load_dataset
    ds = load_dataset("gsm8k", "main", split="test")
    return [
        {
            "id": f"gsm8k-{i}",
            "benchmark": "gsm8k",
            "question": ex["question"],
            "answer": ex["answer"].split("####")[-1].strip(),
            "full_answer": ex["answer"],
        }
        for i, ex in enumerate(ds)
    ]


def load_humaneval():
    """HumanEval: code completion."""
    from datasets import load_dataset
    ds = load_dataset("openai_humaneval", split="test")
    return [
        {
            "id": f"humaneval-{i}",
            "benchmark": "humaneval",
            "prompt": ex["prompt"],
            "test": ex["test"],
            "entry_point": ex["entry_point"],
            "canonical_solution": ex["canonical_solution"],
        }
        for i, ex in enumerate(ds)
    ]


def load_hellaswag():
    """HellaSwag: commonsense."""
    from datasets import load_dataset
    ds = load_dataset("Rowan/hellaswag", split="validation")
    return [
        {
            "id": f"hellaswag-{i}",
            "benchmark": "hellaswag",
            "ctx": ex["ctx"],
            "endings": ex["endings"],
            "label": int(ex["label"]) if ex["label"] != "" else -1,
        }
        for i, ex in enumerate(ds) if ex["label"] != ""
    ]


def load_ifeval():
    """IFEval: instruction following."""
    from datasets import load_dataset
    ds = load_dataset("google/IFEval", split="train")  # IFEval only has one split
    return [
        {
            "id": f"ifeval-{i}",
            "benchmark": "ifeval",
            "key": ex["key"],
            "prompt": ex["prompt"],
            "instruction_id_list": ex["instruction_id_list"],
            "kwargs": ex["kwargs"],
        }
        for i, ex in enumerate(ds)
    ]


LOADERS = {
    "mmlu": load_mmlu,
    "gsm8k": load_gsm8k,
    "humaneval": load_humaneval,
    "hellaswag": load_hellaswag,
    "ifeval": load_ifeval,
}


def main():
    if DEV_FILE.exists() or TEST_FILE.exists():
        print(f"ERROR: {DEV_FILE.name} or {TEST_FILE.name} already exists.")
        print("Refusing to overwrite frozen splits. Delete manually if you really mean to.")
        return

    rng = random.Random(SEED)

    dev_out = {}
    test_out = {}

    for name, loader in LOADERS.items():
        print(f"Loading {name}...")
        try:
            all_samples = loader()
        except Exception as e:
            print(f"  SKIPPED {name}: {e}")
            continue

        rng.shuffle(all_samples)

        if len(all_samples) < DEV_N + TEST_N:
            # Small benchmark (HumanEval has only 164) — give max to test, rest to dev
            test_n = min(TEST_N, len(all_samples) // 2)
            dev_n = len(all_samples) - test_n
            print(f"  {name}: small benchmark, split is dev={dev_n}, test={test_n}")
        else:
            dev_n = DEV_N
            test_n = TEST_N

        dev_out[name] = all_samples[:dev_n]
        test_out[name] = all_samples[dev_n:dev_n + test_n]

        print(f"  {name}: dev={len(dev_out[name])}, test={len(test_out[name])}")

    DEV_FILE.write_text(json.dumps(dev_out, indent=2))
    TEST_FILE.write_text(json.dumps(test_out, indent=2))

    # Make test file read-only as a reminder
    import os
    import stat
    os.chmod(TEST_FILE, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    print(f"\n✓ Written {DEV_FILE.name} and {TEST_FILE.name}")
    print(f"  Test file set read-only. chmod +w if you REALLY need to regenerate.")


if __name__ == "__main__":
    main()
