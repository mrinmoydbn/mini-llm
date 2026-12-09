"""Regenerate the tiny, deliberately one-example offline UI checkpoint."""

from pathlib import Path

import numpy as np
import torch

from mini_llm.config import TrainConfig
from mini_llm.demo import DEMO_CONFIG, DEMO_PROMPT, DEMO_REPLY
from mini_llm.model import MiniLLM
from mini_llm.tokenizer import BPETokenizer
from mini_llm.trainer import Trainer


def main() -> None:
    torch.set_num_threads(2)
    torch.manual_seed(42)
    tokenizer = BPETokenizer.train([], DEMO_CONFIG.vocab_size)
    model = MiniLLM(DEMO_CONFIG)
    config = TrainConfig(max_steps=100, warmup_steps=0, learning_rate=0.006,
                         min_learning_rate=0.006, weight_decay=0)
    trainer = Trainer(model, config, torch.device("cpu"))
    ids = [*tokenizer.encode(DEMO_PROMPT + DEMO_REPLY), tokenizer.eos_id]
    x, y = torch.tensor([ids[:-1]]), torch.tensor([ids[1:]])
    for _ in range(config.max_steps):
        if trainer.train_step([(x, y)]) < 0.025:
            break
    assets = Path(__file__).resolve().parents[1] / "src" / "mini_llm" / "assets"
    tokenizer.save(assets / "demo_tokenizer.json")
    np.savez_compressed(assets / "demo_weights.npz",
                        **{name: value.numpy() for name, value in model.state_dict().items()})


if __name__ == "__main__":
    main()
