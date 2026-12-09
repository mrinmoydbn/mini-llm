"""Score validation data and write a JSON report with sample continuations."""

import argparse
import json
from pathlib import Path

from mini_llm.config import GenerateConfig
from mini_llm.data import MemmapDataset
from mini_llm.eval import STORY_PROMPTS, evaluate
from mini_llm.generate import load_inference
from mini_llm.sft import SFTDataset, read_instructions
from mini_llm.tokenizer import BPETokenizer
from mini_llm.trainer import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--validation", type=Path, default=Path("data/val.bin"))
    sources.add_argument("--instructions", type=Path, help="Score assistant tokens in a JSONL file")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/evaluation.json"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--prompt", action="append", help="Repeat to supply multiple sample prompts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    model, tokenizer = load_inference(args.checkpoint, resolve_device(args.device), args.tokenizer)
    if args.instructions:
        examples = list(read_instructions(args.instructions))
        dataset = SFTDataset(examples, tokenizer, model.config.context_len)
        prompts = args.prompt or [prompt for prompt, _ in examples[:3]]
    else:
        dataset_tokenizer = args.validation.with_name("tokenizer.json")
        if dataset_tokenizer.is_file() and BPETokenizer.load(dataset_tokenizer).fingerprint() != tokenizer.fingerprint():
            parser.error("Validation data uses a different tokenizer than the checkpoint")
        dataset = MemmapDataset(args.validation, model.config.context_len, tokenizer.vocab_size)
        prompts = args.prompt or STORY_PROMPTS
    result = evaluate(
        model, tokenizer, dataset, prompts,
        GenerateConfig(max_new_tokens=args.max_new_tokens, seed=args.seed),
        batch_size=args.batch_size, max_batches=args.max_batches, chat=args.instructions is not None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(f"Loss {result['loss']:.4f}, perplexity {result['perplexity']:.2f}, "
          f"{result['tokens_per_second']:,.0f} tokens/s. Wrote {args.output}")


if __name__ == "__main__":
    main()
