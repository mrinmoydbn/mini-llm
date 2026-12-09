"""Load the bundled offline checkpoint and its tokenizer."""

from importlib.resources import as_file, files

import numpy as np
import torch

from mini_llm.config import ModelConfig
from mini_llm.model import MiniLLM
from mini_llm.tokenizer import BPETokenizer

DEMO_PROMPT = "Once upon a time"
DEMO_REPLY = " a little fox found a silver bell."
DEMO_CONFIG = ModelConfig(vocab_size=261, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
                          context_len=64, ffn_hidden=64)


def load_demo() -> tuple[MiniLLM, BPETokenizer]:
    assets = files("mini_llm").joinpath("assets")
    with as_file(assets.joinpath("demo_tokenizer.json")) as path:
        tokenizer = BPETokenizer.load(path)
    with assets.joinpath("demo_weights.npz").open("rb") as source, np.load(source) as weights:
        state = {name: torch.from_numpy(weights[name]) for name in weights.files}
    model = MiniLLM(DEMO_CONFIG)
    model.load_state_dict(state)
    return model.eval(), tokenizer
