"""Load Phi-4-mini for experiments."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "microsoft/Phi-4-mini-instruct"


def load_model(dtype=torch.float16, device_map=None):
    """Load Phi-4-mini with deterministic settings.

    Uses the native Phi3ForCausalLM in transformers >= 5.x (no trust_remote_code).
    Defaults to full single-GPU placement; CPU offload would leave some weights
    on the meta device, and our RMSNorm patcher captures `module.weight` at patch
    time — a stale meta reference then explodes at forward time.
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if device_map is None:
        device_map = {"": 0} if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=dtype,
        device_map=device_map,
    )
    model.eval()
    return model, tokenizer


def generate_deterministic(model, tokenizer, prompt, max_new_tokens=256):
    """Generate with greedy decoding for reproducibility."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy
            temperature=1.0,
            top_p=1.0,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
        )
    # Return only the new tokens
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def get_logits(model, tokenizer, prompt):
    """Return logits for every token position, for distribution-level comparison."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model(**inputs)
    return out.logits  # [batch, seq, vocab]


if __name__ == "__main__":
    print(f"Loading {MODEL_NAME}...")
    model, tok = load_model()
    print(f"Loaded. Device: {model.device}, dtype: {model.dtype}")
    print(f"\nTest generation:")
    print(generate_deterministic(model, tok, "The first five prime numbers are:", max_new_tokens=40))
