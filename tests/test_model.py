import pytest
import torch
from torch.nn import functional as F

from mini_llm.config import MODEL_PRESETS
from mini_llm.model import MiniLLM


def debug_model():
    torch.manual_seed(12)
    return MiniLLM(MODEL_PRESETS["tiny_debug"])


@pytest.mark.parametrize(("preset", "parameters"), [
    ("tiny_debug", 559_584), ("base_15m", 11_015_040), ("story_15m", 15_438_720),
])
def test_shape_and_unique_parameter_count(preset, parameters):
    model = MiniLLM(MODEL_PRESETS[preset])
    with torch.no_grad():
        logits, cache = model(torch.zeros((2, 8), dtype=torch.long))
    assert logits.shape == (2, 8, model.config.vocab_size)
    assert cache is None
    assert model.count_parameters() == parameters
    assert model.lm_head.weight is model.embedding.weight


def test_future_token_cannot_change_past_logits():
    model = debug_model().eval()
    ids = torch.randint(model.config.vocab_size, (2, 14))
    perturbed = ids.clone()
    t = 6
    perturbed[:, t + 1] = (perturbed[:, t + 1] + 1) % model.config.vocab_size
    with torch.no_grad():
        before, _ = model(ids)
        after, _ = model(perturbed)
    torch.testing.assert_close(before[:, : t + 1], after[:, : t + 1], atol=1e-5, rtol=0)
    assert (before[:, t + 1] - after[:, t + 1]).abs().max() > 1e-3


@pytest.mark.parametrize("chunks", [(1,) * 13, (3, 5, 5)])
def test_kv_cache_matches_float32_full_forward(chunks):
    model = debug_model().eval()
    ids = torch.randint(model.config.vocab_size, (2, sum(chunks)))
    cache = None
    cached_logits = []
    with torch.no_grad():
        full, _ = model(ids)
        for chunk in ids.split(chunks, dim=1):
            logits, cache = model(chunk, past_key_values=cache, use_cache=True)
            cached_logits.append(logits)
    assert (full - torch.cat(cached_logits, dim=1)).abs().max().item() < 1e-4
    assert len(cache) == model.config.n_layers
    assert cache[0][0].shape == (2, model.config.n_kv_heads, 13, model.config.head_dim)


def test_every_parameter_gets_a_finite_nonzero_gradient():
    model = debug_model()
    ids = torch.randint(model.config.vocab_size, (2, 13))
    logits, _ = model(ids[:, :-1])
    F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten()).backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
