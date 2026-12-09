"""Pretrain on the memory-mapped dataset prepared by scripts.prepare_data."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from mini_llm.config import MODEL_PRESETS, ModelConfig, TrainConfig
from mini_llm.data import MemmapDataset
from mini_llm.model import MiniLLM
from mini_llm.tokenizer import BPETokenizer
from mini_llm.trainer import Trainer, read_checkpoint, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/pretrain"))
    parser.add_argument("--preset", choices=MODEL_PRESETS)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--eval-interval", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    state = read_checkpoint(args.resume) if args.resume else None
    tokenizer = BPETokenizer.load(args.data / "tokenizer.json")
    overrides = {
        key: value for key, value in {
            "max_steps": args.steps, "batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum, "warmup_steps": args.warmup_steps,
            "eval_interval": args.eval_interval, "seed": args.seed,
        }.items() if value is not None
    }
    if state is not None:
        if overrides or args.preset:
            parser.error("Resume reads the model preset and training settings from the checkpoint")
        config = TrainConfig(**state["train_config"])
        architecture = ModelConfig(**state["model_config"])
        if architecture.vocab_size != tokenizer.vocab_size:
            parser.error("Dataset tokenizer size differs from the checkpoint vocabulary")
    else:
        defaults = TrainConfig()
        overrides.setdefault("warmup_steps", min(defaults.warmup_steps, (args.steps or defaults.max_steps) // 10))
        config = replace(defaults, **overrides)
        architecture = replace(MODEL_PRESETS[args.preset or "story_15m"], vocab_size=tokenizer.vocab_size)
    device = resolve_device(args.device)
    torch.manual_seed(config.seed)
    trainer = Trainer(MiniLLM(architecture), config, device,
                      tokenizer_fingerprint=tokenizer.fingerprint())
    if state is not None:
        trainer.restore(state)
        del state
    train, validation = (
        MemmapDataset(args.data / name, architecture.context_len, architecture.vocab_size)
        for name in ("train.bin", "val.bin")
    )
    output_tokenizer = args.output / "tokenizer.json"
    if output_tokenizer.exists():
        if BPETokenizer.load(output_tokenizer).fingerprint() != tokenizer.fingerprint():
            parser.error("Output directory contains a different tokenizer")
    else:
        tokenizer.save(output_tokenizer)
    print(f"Training {trainer.model.count_parameters():,} parameters on {device}")
    trainer.fit(train, validation, args.output)


if __name__ == "__main__":
    main()
