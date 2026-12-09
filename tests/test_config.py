import pytest

from mini_llm.config import MODEL_PRESETS, GenerateConfig, ModelConfig, TrainConfig


def test_presets():
    base = MODEL_PRESETS["base_15m"]
    assert base == ModelConfig(4096, 384, 6, 6, 2, 256, 1024)
    assert base.head_dim == 64
    assert MODEL_PRESETS["tiny_debug"].context_len < base.context_len
    assert MODEL_PRESETS["story_15m"].ffn_hidden == 1664


@pytest.mark.parametrize("overrides", [
    {"d_model": 390}, {"n_kv_heads": 4}, {"n_layers": 0}, {"vocab_size": 65537},
])
def test_invalid_model_dimensions(overrides):
    with pytest.raises(ValueError):
        ModelConfig(**overrides)


def test_train_defaults():
    config = TrainConfig()
    assert config.num_workers == 0
    assert config.max_grad_norm == 1.0


@pytest.mark.parametrize("overrides", [
    {"batch_size": 0}, {"warmup_steps": 10000}, {"min_learning_rate": 0.01},
])
def test_invalid_train_settings(overrides):
    with pytest.raises(ValueError):
        TrainConfig(**overrides)


@pytest.mark.parametrize("overrides", [
    {"temperature": -1}, {"top_k": -1}, {"top_p": 0}, {"repetition_penalty": 0.5},
])
def test_invalid_generation_settings(overrides):
    with pytest.raises(ValueError):
        GenerateConfig(**overrides)


def test_greedy_and_empty_generation_config():
    config = GenerateConfig(temperature=0, top_k=0, top_p=1, max_new_tokens=0)
    assert config.max_new_tokens == 0
