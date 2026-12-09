import importlib
import json
from pathlib import Path

import pytest
import torch
from streamlit.testing.v1 import AppTest
from torch.utils.data import TensorDataset

from mini_llm import ui
from mini_llm.config import GenerateConfig
from mini_llm.demo import DEMO_PROMPT, DEMO_REPLY, load_demo
from mini_llm.eval import evaluate
from mini_llm.generate import generate_text


def test_all_scripts_and_ui_import():
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    for path in scripts_dir.glob("*.py"):
        if path.stem != "__init__":
            assert callable(importlib.import_module(f"scripts.{path.stem}").main)
    assert callable(ui.main)


def test_evaluation_counts_tokens_and_generates_with_bundled_weights():
    model, tokenizer = load_demo()
    ids = [*tokenizer.encode(DEMO_PROMPT + DEMO_REPLY), tokenizer.eos_id]
    x, y = torch.tensor([ids[:-1]]), torch.tensor([ids[1:]])
    config = GenerateConfig(temperature=0, max_new_tokens=48)
    result = evaluate(model, tokenizer, TensorDataset(x, y), [DEMO_PROMPT], config)
    assert result["tokens"] == x.numel()
    assert result["loss"] < 0.2
    assert result["perplexity"] == pytest.approx(torch.tensor(result["loss"]).exp().item())
    assert result["tokens_per_second"] > 0
    assert result["samples"] == [{"prompt": DEMO_PROMPT, "continuation": DEMO_REPLY}]
    assert sum(ui.parameter_breakdown(model).values()) == model.count_parameters()
    assert generate_text(model, tokenizer, DEMO_PROMPT, config) == DEMO_REPLY


def test_streamlit_fallback_generation_and_charts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    history = tmp_path / "checkpoints" / "pretrain" / "loss_history.jsonl"
    history.parent.mkdir(parents=True)
    entries = [
        {"step": 1, "train_loss": 3.1},
        {"step": 2, "train_loss": 2.4, "val_loss": 2.2, "perplexity": 9.03},
        {"step": 3, "train_loss": 2.0, "val_loss": 1.9, "perplexity": 6.69},
    ]
    history.write_text("".join(json.dumps(row) + "\n" for row in entries) + "{", encoding="utf-8")
    assert ui.read_history(history) == entries
    app = AppTest.from_file(ui.__file__, default_timeout=20).run()
    assert not app.exception
    assert app.selectbox[0].value == "Bundled demo"
    assert len(app.get("vega_lite_chart")) == 3
    assert app.metric[0].label == "Parameters"
    app.button[0].click().run()
    assert not app.exception
    assert app.text[0].value == DEMO_REPLY.strip()
