"""Fine-tune a checkpoint on instruction pairs or run a bounded toy exercise."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from mini_llm.config import MODEL_PRESETS, TrainConfig
from mini_llm.generate import load_inference
from mini_llm.model import MiniLLM
from mini_llm.sft import SFTDataset, read_instructions, toy_instructions
from mini_llm.tokenizer import BPETokenizer
from mini_llm.trainer import Trainer, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--toy", action="store_true")
    sources.add_argument("--train-file", type=Path)
    parser.add_argument("--val-file", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Start from pretrained weights")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/sft"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()
    if not args.toy and args.checkpoint is None:
        parser.error("--train-file requires a pretrained --checkpoint")
    examples = list(toy_instructions() if args.toy else read_instructions(args.train_file))
    if args.val_file:
        validation = list(read_instructions(args.val_file))
    else:
        if len(examples) < 2:
            parser.error("Supply two examples or a separate --val-file")
        held_out = max(1, len(examples) // 10)
        examples, validation = examples[:-held_out], examples[-held_out:]
    device = resolve_device(args.device)
    config = TrainConfig(batch_size=args.batch_size, grad_accum_steps=2, max_steps=args.steps,
                         warmup_steps=args.steps // 10, learning_rate=args.learning_rate,
                         min_learning_rate=args.learning_rate / 10,
                         eval_interval=min(50, max(1, args.steps // 4)), eval_batches=8)
    torch.manual_seed(config.seed)
    if args.checkpoint:
        model, tokenizer = load_inference(args.checkpoint, device, args.tokenizer)
    else:
        tokenizer = (
            BPETokenizer.load(args.tokenizer) if args.tokenizer
            else BPETokenizer.train(text for pair in examples for text in pair)
        )
        model = MiniLLM(replace(MODEL_PRESETS["tiny_debug"], vocab_size=tokenizer.vocab_size))
    if (args.output / "loss_history.jsonl").exists() or (args.output / "latest.pt").exists():
        parser.error("Choose a new output directory for SFT")
    tokenizer.save(args.output / "tokenizer.json")
    datasets = [SFTDataset(rows, tokenizer, model.config.context_len) for rows in (examples, validation)]
    trainer = Trainer(model, config, device, tokenizer_fingerprint=tokenizer.fingerprint())
    trainer.fit(*datasets, args.output)


if __name__ == "__main__":
    main()
