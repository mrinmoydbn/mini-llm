from dataclasses import replace

import pytest
import torch

from mini_llm.config import MODEL_PRESETS, GenerateConfig, TrainConfig
from mini_llm.generate import chat_prompt, generate_ids, generate_text, sample_next_token
from mini_llm.model import MiniLLM
from mini_llm.sft import SFTDataset, toy_instructions
from mini_llm.tokenizer import BPETokenizer
from mini_llm.trainer import IGNORE_INDEX, Trainer, token_loss


@pytest.fixture(scope="module")
def tokenizer():
    return BPETokenizer.train(text for pair in toy_instructions() for text in pair)


def test_cached_and_uncached_match_through_context_rollover(tokenizer):
    torch.manual_seed(56)
    architecture = replace(MODEL_PRESETS["tiny_debug"], vocab_size=tokenizer.vocab_size,
                           context_len=8)
    model = MiniLLM(architecture)
    config = GenerateConfig(temperature=0, max_new_tokens=12)
    prompt = tokenizer.encode("A")
    cached = generate_ids(model, prompt, config, eos_id=tokenizer.eos_id)
    uncached = generate_ids(model, prompt, config, eos_id=tokenizer.eos_id, use_cache=False)
    assert cached == uncached
    assert len(cached) == config.max_new_tokens
    assert generate_text(model, tokenizer, "A", config) == generate_text(
        model, tokenizer, "A", config, use_cache=False
    )
    assert model.training


def test_zero_budget_and_stop_at_eos():
    architecture = replace(MODEL_PRESETS["tiny_debug"], vocab_size=261)
    model = MiniLLM(architecture)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    config = GenerateConfig(temperature=0, max_new_tokens=5)
    assert generate_ids(model, [7], config, eos_id=0) == [0]
    assert generate_ids(model, [7], replace(config, max_new_tokens=0), eos_id=0) == []


@pytest.mark.parametrize(("top_k", "top_p", "allowed"), [
    (1, 1, {3}), (100, 0.001, {3}), (2, 1, {2, 3}), (0, 1, {0, 1, 2, 3}),
])
def test_sampling_top_k_top_p_and_seed(top_k, top_p, allowed):
    logits = torch.tensor([0.0, 1, 2, 3])
    config = GenerateConfig(temperature=1, top_k=top_k, top_p=top_p)

    def draws():
        generator = torch.Generator().manual_seed(7)
        return [sample_next_token(logits, config, generator=generator) for _ in range(20)]

    actual = draws()
    assert set(actual) <= allowed
    assert actual == draws()
    assert sample_next_token(logits, replace(config, temperature=1e-100)) == 3


def test_repetition_penalizes_positive_and_negative_logits():
    config = GenerateConfig(temperature=0, repetition_penalty=2)
    assert sample_next_token(torch.tensor([3., 2., 1.]), config, [0, 0]) == 1
    assert sample_next_token(torch.tensor([-1., -1.5, -3.]), config, [0]) == 1


def test_prompt_and_padding_have_zero_loss_gradient(tokenizer):
    prompt = "What is <|assistant|>?"
    response = "A label."
    x, labels = SFTDataset([(prompt, response)], tokenizer, 48)[0]
    prefix = chat_prompt(tokenizer, prompt)
    first_reply = len(prefix) - 1
    reply = tokenizer.encode(response) + [tokenizer.eos_id]
    assert prefix.count(tokenizer.assistant_id) == 1
    assert x[:len(prefix)].tolist() == prefix
    assert (labels[:first_reply] == IGNORE_INDEX).all()
    assert labels[first_reply : first_reply + len(reply)].tolist() == reply
    assert (labels[first_reply + len(reply) :] == IGNORE_INDEX).all()
    logits = torch.randn(1, len(labels), tokenizer.vocab_size, requires_grad=True)
    token_loss(logits, labels.unsqueeze(0)).backward()
    assert torch.count_nonzero(logits.grad[0, labels == IGNORE_INDEX]) == 0
    assert torch.count_nonzero(logits.grad[0, labels != IGNORE_INDEX]) > 0


def test_truncation_keeps_roles_and_supervised_eos(tokenizer):
    x, y = SFTDataset([("a long prompt " * 10, "a long reply " * 10)], tokenizer, 8)[0]
    assert x[:3].tolist() == [tokenizer.bos_id, tokenizer.user_id, tokenizer.assistant_id]
    assert y[:2].tolist() == [IGNORE_INDEX, IGNORE_INDEX]
    assert y[-1] == tokenizer.eos_id


def test_sft_overfits_one_batch(tokenizer):
    torch.manual_seed(25)
    architecture = replace(MODEL_PRESETS["tiny_debug"], vocab_size=tokenizer.vocab_size)
    model = MiniLLM(architecture)
    pair = next(toy_instructions())
    x, y = SFTDataset([pair], tokenizer, architecture.context_len)[0]
    config = TrainConfig(max_steps=50, warmup_steps=0, learning_rate=0.004,
                         min_learning_rate=0.004, weight_decay=0)
    trainer = Trainer(model, config, torch.device("cpu"))
    for _ in range(config.max_steps):
        loss = trainer.train_step([(x.unsqueeze(0), y.unsqueeze(0))])
        if loss < 0.2:
            break
    print(f"SFT overfit loss {loss:.4f} at step {trainer.step}")
    assert loss < 0.2
    result = generate_text(model, tokenizer, pair[0], GenerateConfig(temperature=0), chat=True)
    assert result == pair[1]
