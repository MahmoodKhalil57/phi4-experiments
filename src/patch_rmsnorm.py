"""
Patch Phi-4-mini's RMSNorm with a modified implementation.

Design principle: we REPLACE the forward method of all RMSNorm instances
in the model, so we can A/B test without modifying the transformers library.
"""

import torch
import torch.nn as nn
from typing import Callable


# ═══════════════════════════════════════════════════════════════
# RMSNorm implementations
# ═══════════════════════════════════════════════════════════════

def rmsnorm_baseline(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Standard RMSNorm as used in Phi-4-mini (and Llama, Mistral, etc.)."""
    input_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return (weight * x.to(input_dtype))


def rmsnorm_lowp(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """
    RMSNorm where rsqrt is deliberately computed at FP16 precision with NO Newton refinement.

    Drops ~13 bits of mantissa precision in the normalization factor vs. baseline.
    Probes the question: how much does RMSNorm precision matter for benchmark scores?

    Expected to produce a measurable (but small) logit drift. If benchmark scores stay
    within the noise-floor CI, modern LLMs are robust to norm precision — useful to know
    for low-precision inference hardware. If they drop, precision is load-bearing.
    """
    input_dtype = x.dtype
    x32 = x.to(torch.float32)
    variance = x32.pow(2).mean(-1, keepdim=True) + eps
    y_coarse = torch.rsqrt(variance.to(torch.float16)).to(torch.float32)
    return (weight * (x32 * y_coarse).to(input_dtype))


def rmsnorm_lowp_1newton(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """
    RMSNorm with FP16 initial rsqrt estimate + 1 Newton refinement step in FP32.

    Recovers most of the precision lost by rmsnorm_lowp. Newton on 1/√v roughly doubles
    correct bits per step, so ~10 bits (fp16) + 1 step ≈ ~20 bits, close to fp32.

    Used as the mid-point on the precision curve: if rmsnorm_lowp regresses but this
    matches baseline, we've localized the effect to the truncation, not the fp16 cast.
    """
    input_dtype = x.dtype
    x32 = x.to(torch.float32)
    variance = x32.pow(2).mean(-1, keepdim=True) + eps
    y = torch.rsqrt(variance.to(torch.float16)).to(torch.float32)
    y = y * (3.0 - variance * y * y) * 0.5  # 1 Newton step
    return (weight * (x32 * y).to(input_dtype))


def rmsnorm_bakhshali(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """
    Bakhshali-form RMSNorm: rsqrt computed as closed-form 2 Newton iterations.

    For y = 1/√v, Newton's update is: y' = y * (3 - v*y²) / 2.

    Applying twice gives the same result as calling torch.rsqrt (which is already
    hardware-accurate), but exposes the intermediate step so we can study:
      - numerical stability under low-precision inputs
      - whether manual Newton correction adds or loses precision vs. hardware rsqrt

    For this first hypothesis, we expect the OUTPUT to match rmsnorm_baseline
    to within FP16 rounding. If it doesn't, our implementation is buggy.
    """
    input_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True) + eps

    # Initial rsqrt estimate (same source as baseline)
    y = torch.rsqrt(variance)

    # 1st Newton refinement
    vy2 = variance * y * y
    y = y * (3.0 - vy2) * 0.5

    # 2nd Newton refinement (completes the Bakhshali "composed two-step" form)
    vy2 = variance * y * y
    y = y * (3.0 - vy2) * 0.5

    return (weight * (x * y).to(input_dtype))


# ═══════════════════════════════════════════════════════════════
# Patcher
# ═══════════════════════════════════════════════════════════════

VARIANT_FUNCS: dict[str, Callable] = {
    "baseline": rmsnorm_baseline,
    "bakhshali": rmsnorm_bakhshali,
    "rsqrt_lowp": rmsnorm_lowp,
    "rsqrt_lowp_1newton": rmsnorm_lowp_1newton,
}


def _find_rmsnorm_modules(model: nn.Module):
    """Return list of (name, module) for all RMSNorm instances in the model."""
    found = []
    for name, module in model.named_modules():
        cls_name = module.__class__.__name__
        # Match common names used across HF model families
        if cls_name in ("RMSNorm", "Phi3RMSNorm", "LlamaRMSNorm", "MistralRMSNorm"):
            found.append((name, module))
    return found


def patch_model(model: nn.Module, variant: str) -> int:
    """
    Replace the forward method of all RMSNorm modules with the chosen variant.
    Returns the number of modules patched.
    """
    if variant not in VARIANT_FUNCS:
        raise ValueError(f"Unknown variant: {variant}. Available: {list(VARIANT_FUNCS)}")

    func = VARIANT_FUNCS[variant]
    modules = _find_rmsnorm_modules(model)

    for _, module in modules:
        weight = module.weight
        # variance_epsilon is the attribute name used across HF models for RMSNorm eps
        eps = getattr(module, "variance_epsilon", getattr(module, "eps", 1e-6))

        # Bind the function to the module with its specific weight+eps
        def _make_forward(w, e, f):
            def forward(x):
                return f(x, w, e)
            return forward

        module.forward = _make_forward(weight, eps, func)

    return len(modules)


def unpatch_model(model: nn.Module) -> int:
    """Reset to baseline (useful for A/B testing within the same loaded model)."""
    return patch_model(model, "baseline")


# ═══════════════════════════════════════════════════════════════
# Sanity check
# ═══════════════════════════════════════════════════════════════

def verify_equivalence(model: nn.Module, prompt_text: str, tokenizer, atol: float = 1e-3) -> dict:
    """
    Run the model with baseline and bakhshali variants on the same prompt.
    Return max absolute deviation in logits and mean KL divergence.

    For Bakhshali: expected to match baseline closely because it's algebraically equivalent.
    """
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    patch_model(model, "baseline")
    with torch.no_grad():
        baseline_logits = model(**inputs).logits.float()

    patch_model(model, "bakhshali")
    with torch.no_grad():
        bakhshali_logits = model(**inputs).logits.float()

    patch_model(model, "baseline")  # restore

    # Max absolute deviation
    abs_diff = (baseline_logits - bakhshali_logits).abs()
    max_abs = abs_diff.max().item()

    # KL divergence per position (then mean)
    base_probs = torch.softmax(baseline_logits, dim=-1)
    bak_logprobs = torch.log_softmax(bakhshali_logits, dim=-1)
    base_logprobs = torch.log_softmax(baseline_logits, dim=-1)
    kl_per_token = (base_probs * (base_logprobs - bak_logprobs)).sum(dim=-1)  # [batch, seq]
    mean_kl = kl_per_token.mean().item()
    max_kl = kl_per_token.max().item()

    return {
        "max_abs_logit_diff": max_abs,
        "mean_kl_divergence": mean_kl,
        "max_kl_divergence": max_kl,
        "equivalent": max_abs < atol,
    }


if __name__ == "__main__":
    from load_model import load_model

    model, tok = load_model()
    n = patch_model(model, "bakhshali")
    print(f"Patched {n} RMSNorm modules with bakhshali variant")

    result = verify_equivalence(model, "The capital of France is", tok)
    print(f"\nEquivalence check:")
    for k, v in result.items():
        print(f"  {k}: {v}")
