"""Format supervised examples with loss only on the assistant response."""

import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset

from mini_llm.generate import chat_prompt
from mini_llm.tokenizer import BPETokenizer
from mini_llm.trainer import IGNORE_INDEX

Instruction = tuple[str, str]


def toy_instructions() -> Iterator[Instruction]:
    yield "Name a color in the sky.", "The daytime sky is often blue."
    yield "What is two plus two?", "Four."
    yield "Name an animal that purrs.", "A cat."
    yield "What do bees make?", "Honey."
    yield "Name a fruit with a peel.", "An orange."
    yield "What is the opposite of cold?", "Hot."
    yield "What do you use to write on a chalkboard?", "Chalk."
    yield "What is the opposite of up?", "Down."


def read_instructions(path: Path) -> Iterator[Instruction]:
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                prompt = row.get("prompt")
                response = row.get("response")
                if isinstance(prompt, str) and isinstance(response, str) and response.strip():
                    yield prompt, response
                    continue
            raise ValueError(f"{path}:{line_number} needs a string prompt and a nonblank response")


class SFTDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, examples: Sequence[Instruction], tokenizer: BPETokenizer,
                 context_len: int) -> None:
        if context_len < 4:
            raise ValueError("SFT needs room for role markers, a reply token, and EOS")
        if not examples:
            raise ValueError("SFT requires at least one example")
        self.examples, self.tokenizer, self.context_len = examples, tokenizer, context_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        prompt, response = self.examples[index]
        prefix = chat_prompt(self.tokenizer, prompt)
        reply = self.tokenizer.encode(response, literal=True)
        if not reply:
            raise ValueError("SFT response must contain at least one token")
        budget = self.context_len + 1
        if len(prefix) + len(reply) + 1 > budget:
            # Keep the control tokens and prioritize the response when trimming.
            reply = reply[: budget - 4]
            prompt_budget = budget - len(reply) - 4
            prompt_start = max(2, len(prefix) - 1 - prompt_budget)
            prefix = prefix[:2] + prefix[prompt_start:]
        completion = [*reply, self.tokenizer.eos_id]
        pad_count = budget - len(prefix) - len(completion)
        ids = [*prefix, *completion, *([self.tokenizer.pad_id] * pad_count)]
        targets = [IGNORE_INDEX] * len(prefix) + completion + [IGNORE_INDEX] * pad_count
        return torch.tensor(ids[:-1], dtype=torch.long), torch.tensor(targets[1:], dtype=torch.long)
