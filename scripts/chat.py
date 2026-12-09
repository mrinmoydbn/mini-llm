"""Generate a continuation or an assistant reply from a saved checkpoint."""

import argparse
from pathlib import Path

from mini_llm.config import GenerateConfig
from mini_llm.generate import generate_text, load_inference
from mini_llm.trainer import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--prompt", help="Generate one reply instead of reading prompts interactively")
    parser.add_argument("--chat", action="store_true", help="Use the assistant role markers from SFT")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    config = GenerateConfig(args.max_new_tokens, args.temperature, args.top_k, args.top_p,
                            args.repetition_penalty, args.seed)
    model, tokenizer = load_inference(args.checkpoint, resolve_device(args.device), args.tokenizer)
    if args.prompt is not None:
        print(generate_text(model, tokenizer, args.prompt, config, chat=args.chat))
        return
    while True:
        try:
            prompt = input("Prompt (blank to exit): ")
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt:
            break
        print(generate_text(model, tokenizer, prompt, config, chat=args.chat))


if __name__ == "__main__":
    main()
