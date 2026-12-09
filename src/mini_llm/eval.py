"""Evaluate a checkpoint and record reproducible sample continuations."""

from collections.abc import Sequence
from dataclasses import replace

from torch.utils.data import DataLoader, Dataset

from mini_llm.config import GenerateConfig
from mini_llm.generate import generate_text
from mini_llm.model import MiniLLM
from mini_llm.tokenizer import BPETokenizer
from mini_llm.trainer import evaluate_batches

STORY_PROMPTS = ("Once upon a time", "One morning, a little fox", "The moon was bright")


def evaluate(model: MiniLLM, tokenizer: BPETokenizer, validation: Dataset,
             prompts: Sequence[str], sampling: GenerateConfig, *,
             batch_size: int = 4, max_batches: int | None = None,
             chat: bool = False) -> dict:
    if batch_size < 1 or (max_batches is not None and max_batches < 1):
        raise ValueError("Batch size and evaluation limit must be positive")
    device = model.embedding.weight.device
    batches = DataLoader(validation, batch_size=batch_size, num_workers=0)
    result = evaluate_batches(model, batches, device, max_batches=max_batches)
    samples = []
    for index, prompt in enumerate(prompts):
        settings = replace(sampling, seed=None if sampling.seed is None else sampling.seed + index)
        samples.append({"prompt": prompt, "continuation": generate_text(
            model, tokenizer, prompt, settings, chat=chat
        )})
    return {**result, "parameter_count": model.count_parameters(), "device": str(device),
            "samples": samples}
