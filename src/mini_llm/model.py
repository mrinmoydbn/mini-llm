"""A pre-norm decoder with rotary positions and grouped-query attention."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mini_llm.config import ModelConfig

LayerCache = tuple[Tensor, Tensor]
KVCache = tuple[LayerCache, ...]


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        values = x.float()
        normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normalized * self.weight).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, context_len: int, theta: float) -> None:
        super().__init__()
        frequency = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angles = torch.outer(torch.arange(context_len, dtype=torch.float32), frequency)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, offset: int, length: int) -> tuple[Tensor, Tensor]:
        return self.cos[offset : offset + length], self.sin[offset : offset + length]


def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    even, odd = x[..., ::2], x[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        kv_width = self.n_kv_heads * self.head_dim
        self.k_proj = nn.Linear(config.d_model, kv_width, bias=False)
        self.v_proj = nn.Linear(config.d_model, kv_width, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(
        self, x: Tensor, rotary: tuple[Tensor, Tensor], mask: Tensor | None,
        past: LayerCache | None, use_cache: bool,
    ) -> tuple[Tensor, LayerCache | None]:
        batch, length, width = x.shape
        q = self.q_proj(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_emb(q, *rotary), apply_rotary_emb(k, *rotary)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        cache = (k, v) if use_cache else None
        repeats = self.n_heads // self.n_kv_heads
        if repeats > 1:
            k, v = k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out_proj(attended.transpose(1, 2).reshape(batch, length, width)), cache


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(config.d_model, config.ffn_hidden, bias=False)
        self.up = nn.Linear(config.d_model, config.ffn_hidden, bias=False)
        self.down = nn.Linear(config.ffn_hidden, config.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attention = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.ffn = SwiGLU(config)

    def forward(
        self, x: Tensor, rotary: tuple[Tensor, Tensor], mask: Tensor | None,
        past: LayerCache | None, use_cache: bool,
    ) -> tuple[Tensor, LayerCache | None]:
        attended, cache = self.attention(self.attention_norm(x), rotary, mask, past, use_cache)
        x = x + attended
        return x + self.ffn(self.ffn_norm(x)), cache


class MiniLLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.rotary = RotaryEmbedding(config.head_dim, config.context_len, config.rope_theta)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.norm = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        if config.tie_embeddings:
            self.lm_head.weight = self.embedding.weight
        for block in self.blocks:
            for layer in (block.attention.out_proj, block.ffn.down):
                nn.init.normal_(layer.weight, std=0.02 / math.sqrt(2 * config.n_layers))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=0.02)

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(
        self, input_ids: Tensor, *, past_key_values: KVCache | None = None, use_cache: bool = False,
    ) -> tuple[Tensor, KVCache | None]:
        if input_ids.ndim != 2 or not input_ids.shape[1]:
            raise ValueError("Input IDs must have shape [batch, positive length]")
        batch, length = input_ids.shape
        offset = 0
        if past_key_values is not None:
            if len(past_key_values) != len(self.blocks):
                raise ValueError("Expected one key/value cache per layer")
            offset = past_key_values[0][0].shape[2]
            shape = (batch, self.config.n_kv_heads, offset, self.config.head_dim)
            if any(key.shape != shape or value.shape != shape for key, value in past_key_values):
                raise ValueError("Key/value cache shape does not match the model or batch")
        if offset + length > self.config.context_len:
            raise ValueError("Input and cached prefix exceed context length")
        rotary = self.rotary(offset, length)
        mask = None
        if length > 1:
            positions = torch.arange(offset + length, device=input_ids.device)
            mask = positions[None, :] <= positions[offset:, None]
        x = self.embedding(input_ids)
        cache = []
        for index, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[index]
            x, layer_cache = block(x, rotary, mask, past, use_cache)
            if layer_cache is not None:
                cache.append(layer_cache)
        return self.lm_head(self.norm(x)), tuple(cache) if use_cache else None
