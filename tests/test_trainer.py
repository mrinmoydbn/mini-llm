import json
from dataclasses import replace

import pytest
import torch
from torch.utils.data import TensorDataset

from mini_llm.config import MODEL_PRESETS, TrainConfig
from mini_llm.data import MemmapDataset
from mini_llm.model import MiniLLM
from mini_llm.tokenizer import BPETokenizer
from mini_llm.trainer import Trainer, learning_rate_at, read_checkpoint, resolve_device
from scripts.prepare_data import SAMPLE_TRAIN, SAMPLE_VAL, prepare


def test_lr_warmup_and_cosine():
    config = TrainConfig(max_steps=6, warmup_steps=2)
    rates = [learning_rate_at(config, step) for step in range(1, 7)]
    assert rates[:3] == pytest.approx([config.learning_rate / 2, config.learning_rate, config.learning_rate])
    assert rates[3] > rates[4] > rates[5]
    assert rates[-1] == pytest.approx(config.min_learning_rate)


def test_tiny_debug_overfits_one_shifted_batch():
    torch.manual_seed(71)
    model = MiniLLM(MODEL_PRESETS["tiny_debug"])
    config = TrainConfig(max_steps=60, warmup_steps=0, learning_rate=0.004,
                         min_learning_rate=0.004, weight_decay=0)
    trainer = Trainer(model, config, torch.device("cpu"))
    ids = torch.randint(model.config.vocab_size, (1, 13))
    batch = [(ids[:, :-1], ids[:, 1:])]
    first = trainer.train_step(batch)
    for _ in range(config.max_steps - 1):
        final = trainer.train_step(batch)
        if final < 0.2:
            break
    print(f"Tiny overfit loss {first:.4f} to {final:.4f} at step {trainer.step}")
    assert final < 0.2 < first


def test_resume_matches_uninterrupted_training(tmp_path):
    torch.manual_seed(3)
    ids = torch.randint(271, (9, 11))
    dataset = TensorDataset(ids[:, :-1], ids[:, 1:])
    architecture = replace(MODEL_PRESETS["tiny_debug"], vocab_size=271)
    config = TrainConfig(max_steps=8, warmup_steps=2, grad_accum_steps=2,
                         batch_size=2, eval_interval=4, eval_batches=2)
    device = torch.device("cpu")
    torch.manual_seed(77)
    baseline = Trainer(MiniLLM(architecture), config, device)
    baseline.fit(dataset, dataset, tmp_path / "baseline")
    torch.manual_seed(77)
    interrupted = Trainer(MiniLLM(architecture), config, device)
    path = tmp_path / "resume"
    interrupted.fit(dataset, dataset, path, until_step=4)
    state = read_checkpoint(path / "latest.pt")
    restarted = Trainer(MiniLLM(architecture), config, device)
    restarted.restore(state)
    assert restarted.step == 4
    assert restarted.optimizer.state
    restarted.fit(dataset, dataset, path)
    assert restarted.step == baseline.step == 8
    for name, value in restarted.model.state_dict().items():
        assert torch.equal(value, baseline.model.state_dict()[name]), name
    for index, values in baseline.optimizer.state_dict()["state"].items():
        for name, value in values.items():
            assert torch.equal(value, restarted.optimizer.state_dict()["state"][index][name]), name
    assert (path / "loss_history.jsonl").read_bytes() == (
        tmp_path / "baseline" / "loss_history.jsonl"
    ).read_bytes()


def test_twenty_step_memmap_smoke(tmp_path):
    torch.manual_seed(32)
    device = resolve_device()
    data = tmp_path / "tokens"
    prepare(data, lambda: iter(SAMPLE_TRAIN * 64), lambda: iter(SAMPLE_VAL * 64))
    tokenizer = BPETokenizer.load(data / "tokenizer.json")
    if device.type == "cuda":
        # Keep the full LM head as well as the 256-token attention window.
        architecture = MODEL_PRESETS["story_15m"]
        torch.cuda.reset_peak_memory_stats(device)
    else:
        architecture = replace(MODEL_PRESETS["tiny_debug"], vocab_size=tokenizer.vocab_size)
    config = TrainConfig(batch_size=4, grad_accum_steps=2, max_steps=20, warmup_steps=2,
                         eval_interval=10, eval_batches=2)
    datasets = [MemmapDataset(data / f"{name}.bin", architecture.context_len, tokenizer.vocab_size)
                for name in ("train", "val")]
    trainer = Trainer(MiniLLM(architecture), config, device)
    output = tmp_path / "run"
    trainer.fit(*datasets, output)
    rows = [json.loads(line) for line in (output / "loss_history.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == list(range(1, 21))
    assert rows[-1]["train_loss"] < rows[0]["train_loss"]
    assert rows[-1]["perplexity"] > 1
    assert read_checkpoint(output / "latest.pt")["step"] == 20
    assert (output / "best.pt").is_file()
    if device.type == "cuda":
        peak = torch.cuda.max_memory_reserved(device) / 1024**2
        print(f"Peak PyTorch reserved GPU memory: {peak:.0f} MiB")
        assert peak < 3072
