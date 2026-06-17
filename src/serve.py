"""
Shippable Phi-4-mini inference wrapper.

Three modes:
  chat   — interactive CLI chat, local inference.
  ask    — one-shot prompt, prints the completion, exits.
  server — OpenAI-compatible HTTP server on localhost:8000 (delegates to
           llama_cpp.server). Drop-in replacement for OpenAI SDK clients.

Uses a GGUF Phi-4-mini checkpoint via llama-cpp-python, CUDA-offloaded by
default. The model file is lazily downloaded from HuggingFace the first
time (~2-3 GiB depending on quant). Runs on any machine with ≥4 GiB VRAM
or ~4 GiB CPU RAM.
"""

import argparse
import os
import sys
from pathlib import Path


DEFAULT_REPO = "MaziyarPanahi/Phi-4-mini-instruct-GGUF"
# Q6_K is the validated ship variant (hypotheses/HYPOTHESIS_gguf_q6k.md):
# all 5 dev benchmarks within 2pp of fp16 baseline at 2.94 GiB / ~4 GiB VRAM.
# Q5_K_M and Q4_K_M REJECTed on HumanEval; see their hypothesis files for details.
DEFAULT_FILE = os.environ.get("PHI4_GGUF_FILE", "Phi-4-mini-instruct.Q6_K.gguf")
DEFAULT_CTX = 4096
DEFAULT_MAX_TOKENS = 512


def resolve_model_path(repo: str, filename: str) -> str:
    """Return a local path to the GGUF, downloading from HF if missing."""
    if os.path.isfile(filename):
        return filename
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, filename)


def build_llm(model_path: str, n_gpu_layers: int, n_ctx: int):
    from llama_cpp import Llama
    return Llama(
        model_path=model_path,
        n_gpu_layers=n_gpu_layers,
        n_ctx=n_ctx,
        verbose=False,
    )


def cmd_ask(args):
    path = resolve_model_path(args.repo, args.file)
    llm = build_llm(path, args.n_gpu_layers, args.n_ctx)
    msgs = [{"role": "user", "content": args.prompt}]
    out = llm.create_chat_completion(
        messages=msgs, max_tokens=args.max_tokens, temperature=args.temperature,
    )
    print(out["choices"][0]["message"]["content"])


def cmd_chat(args):
    path = resolve_model_path(args.repo, args.file)
    llm = build_llm(path, args.n_gpu_layers, args.n_ctx)
    history = []
    print(f"Phi-4-mini ({args.file}) — type 'quit' or Ctrl-D to exit.", file=sys.stderr)
    while True:
        try:
            user = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if user in ("quit", "exit", ":q"):
            return
        if not user:
            continue
        history.append({"role": "user", "content": user})
        out = llm.create_chat_completion(
            messages=history,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            stream=True,
        )
        print("\nAssistant: ", end="", flush=True)
        chunks = []
        for chunk in out:
            delta = chunk["choices"][0].get("delta", {}).get("content", "")
            if delta:
                chunks.append(delta)
                print(delta, end="", flush=True)
        print()
        history.append({"role": "assistant", "content": "".join(chunks)})


def cmd_server(args):
    """OpenAI-compatible server via llama_cpp.server."""
    path = resolve_model_path(args.repo, args.file)
    # Delegate to llama_cpp.server — already speaks the OpenAI API shape.
    os.environ["MODEL"] = path
    os.environ.setdefault("N_GPU_LAYERS", str(args.n_gpu_layers))
    os.environ.setdefault("N_CTX", str(args.n_ctx))
    os.environ.setdefault("HOST", args.host)
    os.environ.setdefault("PORT", str(args.port))
    # llama_cpp.server reads from env + CLI flags.
    sys.argv = [
        "llama_cpp.server",
        "--model", path,
        "--n_gpu_layers", str(args.n_gpu_layers),
        "--n_ctx", str(args.n_ctx),
        "--host", args.host,
        "--port", str(args.port),
    ]
    from llama_cpp.server.__main__ import main as server_main
    server_main()


def main():
    ap = argparse.ArgumentParser(prog="phi4-serve")
    ap.add_argument("--repo", default=DEFAULT_REPO,
                    help="HuggingFace repo with GGUF files")
    ap.add_argument("--file", default=DEFAULT_FILE,
                    help="GGUF filename within the repo (or a local path)")
    ap.add_argument("--n-gpu-layers", type=int, default=-1,
                    help="-1 = all layers on GPU. 0 = CPU only.")
    ap.add_argument("--n-ctx", type=int, default=DEFAULT_CTX)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--temperature", type=float, default=0.2)

    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ask = sub.add_parser("ask", help="one-shot prompt")
    p_ask.add_argument("prompt", help="the user prompt")
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="interactive chat")
    p_chat.set_defaults(func=cmd_chat)

    p_srv = sub.add_parser("server", help="OpenAI-compatible HTTP server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.set_defaults(func=cmd_server)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
