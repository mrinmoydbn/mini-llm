"""Validated configurations shared by the command-line tools."""

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelConfig:
    vocab_size: int = 4096
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 2
    context_len: int = 256
    ffn_hidden: int = 1024
    tie_embeddings: bool = True
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        dimensions = (self.vocab_size, self.d_model, self.n_layers, self.n_heads,
                      self.n_kv_heads, self.context_len, self.ffn_hidden)
        if any(type(value) is not int or value < 1 for value in dimensions):
            raise ValueError("Model dimensions must be positive integers")
        if not 5 <= self.vocab_size <= 65_536:
            raise ValueError("Vocabulary must fit uint16 IDs and hold five special tokens")
        if self.d_model % self.n_heads or self.head_dim % 2:
            raise ValueError("Model width must divide into heads of even width")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("Query heads must be a multiple of key/value heads")
        if not all(math.isfinite(x) and x > 0 for x in (self.rope_theta, self.norm_eps)):
            raise ValueError("RoPE theta and normalization epsilon must be finite and positive")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass(frozen=True, slots=True)
class TrainConfig:
    batch_size: int = 4
    grad_accum_steps: int = 8
    max_steps: int = 10_000
    warmup_steps: int = 250
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    eval_interval: int = 250
    eval_batches: int = 16
    seed: int = 42
    num_workers: int = 0
    amp: bool = True

    def __post_init__(self) -> None:
        counts = (self.batch_size, self.grad_accum_steps, self.max_steps,
                  self.eval_interval, self.eval_batches)
        if any(type(value) is not int or value < 1 for value in counts):
            raise ValueError("Batch sizes, step counts and evaluation settings must be positive integers")
        if not 0 <= self.warmup_steps < self.max_steps or self.num_workers < 0:
            raise ValueError("Warmup must be shorter than training and worker count cannot be negative")
        if not 0 <= self.min_learning_rate <= self.learning_rate < math.inf or self.learning_rate == 0:
            raise ValueError("Learning rates must be finite and ordered with a positive peak")
        if not 0 <= self.weight_decay < math.inf or not 0 < self.max_grad_norm < math.inf:
            raise ValueError("Weight decay and gradient clipping settings are invalid")


@dataclass(frozen=True, slots=True)
class GenerateConfig:
    max_new_tokens: int = 80
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    repetition_penalty: float = 1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.max_new_tokens < 0 or self.top_k < 0:
            raise ValueError("Token budget and top-k cannot be negative")
        if not 0 <= self.temperature < math.inf or not 0 < self.top_p <= 1:
            raise ValueError("Temperature must be finite and nonnegative and top-p must be in (0, 1]")
        if not 1 <= self.repetition_penalty < math.inf:
            raise ValueError("Repetition penalty must be finite and at least one")


MODEL_PRESETS = {
    "tiny_debug": ModelConfig(vocab_size=4096, d_model=96, n_layers=2, n_heads=4,
                              n_kv_heads=2, context_len=64, ffn_hidden=192),
    "base_15m": ModelConfig(),
    "story_15m": ModelConfig(ffn_hidden=1664),
}
