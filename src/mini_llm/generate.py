"""Sample continuations with a compact KV cache and a rolling context."""

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from mini_llm.config import GenerateConfig
from mini_llm.model import KVCache, MiniLLM
from mini_llm.tokenizer import BPETokenizer
from mini_llm.trainer import model_from_checkpoint, read_checkpoint


def sample_next_token(logits: Tensor, config: GenerateConfig, history: Sequence[int] = (),
                      generator: torch.Generator | None = None) -> int:
    scores = logits.float()
    if config.repetition_penalty != 1 and history:
        scores = scores.clone()
        indexes = torch.tensor(sorted(set(history)), device=scores.device)
        repeated = scores[indexes]
        penalty = config.repetition_penalty
        scores[indexes] = torch.where(repeated < 0, repeated * penalty, repeated / penalty)
    if config.temperature == 0:
        return int(scores.argmax())

    candidates = None
    if 0 < config.top_k < scores.numel():
        scores, candidates = scores.topk(config.top_k)
    # Subtracting the maximum keeps the leading score finite even at tiny temperatures.
    temperature = max(config.temperature, torch.finfo(scores.dtype).tiny)
    scores = (scores - scores.max()) / temperature
    if config.top_p < 1:
        scores, order = scores.sort(descending=True)
        candidates = order if candidates is None else candidates[order]
        cumulative = scores.softmax(dim=-1).cumsum(dim=-1)
        discard = torch.cat((torch.zeros_like(cumulative[:1], dtype=torch.bool),
                             cumulative[:-1] >= config.top_p))
        scores = scores.masked_fill(discard, -torch.inf)
    sampled = torch.multinomial(scores.softmax(dim=-1), 1, generator=generator)
    return int(sampled if candidates is None else candidates[sampled])


@torch.inference_mode()
def generate_ids(model: MiniLLM, prompt: Sequence[int], config: GenerateConfig, *,
                 eos_id: int, use_cache: bool = True, vocab_size: int | None = None) -> list[int]:
    if not prompt:
        raise ValueError("Supply at least one prompt token")
    vocabulary = model.config.vocab_size if vocab_size is None else vocab_size
    if not 0 <= eos_id < vocabulary <= model.config.vocab_size:
        raise ValueError("EOS ID or generation vocabulary is outside the model vocabulary")
    if min(prompt) < 0 or max(prompt) >= vocabulary:
        raise ValueError("Prompt ID is outside the generation vocabulary")
    device = model.embedding.weight.device
    generator = None if config.seed is None else torch.Generator(device=device).manual_seed(config.seed)
    history = list(prompt)
    emitted = []
    cache: KVCache | None = None
    previous_mode = model.training
    model.eval()
    try:
        for _ in range(config.max_new_tokens):
            if cache is not None and cache[0][0].shape[2] < model.config.context_len:
                inputs = history[-1:]
            else:
                inputs = history[-model.config.context_len :]
                cache = None
            x = torch.tensor([inputs], dtype=torch.long, device=device)
            logits, cache = model(x, past_key_values=cache, use_cache=use_cache)
            token = sample_next_token(logits[0, -1, :vocabulary], config, history, generator)
            emitted.append(token)
            if token == eos_id:
                break
            history.append(token)
    finally:
        model.train(previous_mode)
    return emitted


def chat_prompt(tokenizer: BPETokenizer, prompt: str) -> list[int]:
    return [tokenizer.bos_id, tokenizer.user_id, *tokenizer.encode(prompt, literal=True),
            tokenizer.assistant_id]


def generate_text(model: MiniLLM, tokenizer: BPETokenizer, prompt: str,
                  config: GenerateConfig, *, chat: bool = False, use_cache: bool = True) -> str:
    ids = chat_prompt(tokenizer, prompt) if chat else tokenizer.encode(prompt, literal=True)
    if not ids:
        ids = [tokenizer.bos_id]
    emitted = generate_ids(model, ids, config, eos_id=tokenizer.eos_id, use_cache=use_cache,
                           vocab_size=tokenizer.vocab_size)
    return tokenizer.decode(emitted, skip_special_tokens=True)


def load_inference(checkpoint: Path, device: torch.device, tokenizer_path: Path | None = None
                   ) -> tuple[MiniLLM, BPETokenizer]:
    state = read_checkpoint(checkpoint)
    tokenizer = BPETokenizer.load(tokenizer_path or checkpoint.with_name("tokenizer.json"))
    if tokenizer.vocab_size > state["model_config"]["vocab_size"]:
        raise ValueError("Tokenizer vocabulary exceeds the checkpoint vocabulary")
    fingerprint = state.get("tokenizer_fingerprint")
    if fingerprint is not None and tokenizer.fingerprint() != fingerprint:
        raise ValueError("Checkpoint was made with a different tokenizer")
    return model_from_checkpoint(state, device), tokenizer
