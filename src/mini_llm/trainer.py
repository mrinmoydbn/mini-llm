"""Bounded-memory training, validation, and resumable checkpoints."""

import json
import math
import time
from collections.abc import Iterator
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from mini_llm.config import ModelConfig, TrainConfig
from mini_llm.model import MiniLLM

Batch = tuple[Tensor, Tensor]
IGNORE_INDEX = -100


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    result = torch.device(device)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access it")
    return result


def learning_rate_at(config: TrainConfig, step: int) -> float:
    """Learning rate for one-based optimizer steps."""
    if step <= config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps
    decay_steps = config.max_steps - config.warmup_steps
    progress = (step - config.warmup_steps - 1) / max(1, decay_steps - 1)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return config.min_learning_rate + cosine * (config.learning_rate - config.min_learning_rate)


def token_loss(logits: Tensor, labels: Tensor, *, reduction: str = "mean") -> Tensor:
    """Labels are already shifted and may mask positions with IGNORE_INDEX."""
    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(),
                           ignore_index=IGNORE_INDEX, reduction=reduction)


def perplexity(loss: float) -> float:
    return math.exp(loss) if loss < 709 else math.inf


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as output:
        temporary = Path(output.name)
        try:
            torch.save(payload, output)
            output.close()
            temporary.replace(path)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)


def read_checkpoint(path: str | Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint version")
    return state


def model_from_checkpoint(state: dict, device: torch.device) -> MiniLLM:
    model = MiniLLM(ModelConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval()


class StepBatchSampler(Sampler[list[int]]):
    """Choose batches from a seed derived from the optimizer step."""

    def __init__(self, size: int, config: TrainConfig, start: int, stop: int) -> None:
        if size < 1:
            raise ValueError("Training dataset must contain a window")
        self.size, self.config, self.start, self.stop = size, config, start, stop

    def __iter__(self) -> Iterator[list[int]]:
        random = torch.Generator()
        for step in range(self.start, self.stop):
            random.manual_seed((self.config.seed + step) % 2**64)
            for _ in range(self.config.grad_accum_steps):
                yield torch.randint(self.size, (self.config.batch_size,), generator=random).tolist()

    def __len__(self) -> int:
        return (self.stop - self.start) * self.config.grad_accum_steps


@torch.inference_mode()
def evaluate_batches(model: MiniLLM, batches: DataLoader, device: torch.device, *,
                     max_batches: int | None = None, amp: bool = False) -> dict[str, float | int]:
    previous_mode = model.training
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    total_loss = torch.zeros((), device=device)
    tokens, input_tokens = 0, 0
    try:
        for x, y in islice(batches, max_batches):
            tokens += int(y.ne(IGNORE_INDEX).sum())
            input_tokens += x.numel()
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
                logits, _ = model(x)
                total_loss += token_loss(logits, y, reduction="sum")
        if not tokens:
            raise ValueError("Evaluation contains no supervised tokens")
        mean = float(total_loss) / tokens
        return {"loss": mean, "perplexity": perplexity(mean), "tokens": tokens,
                "tokens_per_second": input_tokens / max(time.perf_counter() - start, 1e-9)}
    finally:
        model.train(previous_mode)


class Trainer:
    def __init__(self, model: MiniLLM, config: TrainConfig, device: torch.device, *,
                 tokenizer_fingerprint: str | None = None) -> None:
        self.model, self.config, self.device = model.to(device), config, device
        self.tokenizer_fingerprint = tokenizer_fingerprint
        self.amp = config.amp and device.type == "cuda"
        decay, no_decay = [], []
        for parameter in self.model.parameters():
            if parameter.requires_grad:
                (decay if parameter.ndim >= 2 else no_decay).append(parameter)
        self.optimizer = torch.optim.AdamW(
            [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=config.learning_rate, weight_decay=config.weight_decay, betas=(0.9, 0.95),
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.step = 0
        self.best_loss = math.inf

    def train_step(self, batches: list[Batch]) -> float:
        self.model.train()
        lr = learning_rate_at(self.config, self.step + 1)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        tokens = sum(int(y.ne(IGNORE_INDEX).sum()) for _, y in batches)
        if not tokens:
            raise ValueError("Training batch contains no supervised tokens")
        self.optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=self.device)
        for x, y in batches:
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            with torch.amp.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                logits, _ = self.model(x)
                loss = token_loss(logits, y, reduction="sum") / tokens
            self.scaler.scale(loss).backward()
            total += loss.detach()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm,
                                      error_if_nonfinite=not self.amp)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.step += 1
        return float(total)

    def state_dict(self) -> dict:
        return {
            "format_version": 1, "model_config": asdict(self.model.config),
            "train_config": asdict(self.config), "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(),
            "step": self.step, "best_loss": self.best_loss,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        }

    def save(self, path: Path) -> None:
        save_checkpoint(path, self.state_dict())

    def restore(self, state: dict) -> None:
        if state["model_config"] != asdict(self.model.config):
            raise ValueError("Checkpoint model configuration differs")
        if state["train_config"] != asdict(self.config):
            raise ValueError("Checkpoint training configuration differs")
        if state.get("tokenizer_fingerprint") != self.tokenizer_fingerprint:
            raise ValueError("Checkpoint was made with a different tokenizer")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.amp and state["scaler"]:
            self.scaler.load_state_dict(state["scaler"])
        self.step = state["step"]
        self.best_loss = state["best_loss"]
        torch.set_rng_state(state["cpu_rng"])
        if self.device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)

    def fit(self, train: Dataset, validation: Dataset, output: Path, *,
            until_step: int | None = None) -> None:
        stop = self.config.max_steps if until_step is None else until_step
        if not self.step <= stop <= self.config.max_steps:
            raise ValueError("Stop step must be between current step and max_steps")
        if self.step == stop:
            return
        output.mkdir(parents=True, exist_ok=True)
        metrics = output / "loss_history.jsonl"
        if self.step == 0 and (metrics.exists() or (output / "latest.pt").exists()):
            raise FileExistsError(f"{output} already contains a run. Resume or choose another directory.")
        if metrics.exists():
            with metrics.open("r+", encoding="utf-8") as history:
                while True:
                    position = history.tell()
                    line = history.readline()
                    if not line:
                        break
                    try:
                        if json.loads(line)["step"] <= self.step:
                            continue
                    except json.JSONDecodeError:
                        pass
                    history.seek(position)
                    history.truncate()
                    break
        generator = torch.Generator().manual_seed(self.config.seed)
        loader_options = dict(num_workers=self.config.num_workers, generator=generator,
                              pin_memory=self.device.type == "cuda")
        sampler = StepBatchSampler(len(train), self.config, self.step, stop)
        batches = iter(DataLoader(train, batch_sampler=sampler, **loader_options))
        val_loader = DataLoader(validation, batch_size=self.config.batch_size, **loader_options)
        with metrics.open("a", encoding="utf-8") as log:
            while self.step < stop:
                loss = self.train_step(list(islice(batches, self.config.grad_accum_steps)))
                row = {"step": self.step, "train_loss": loss, "learning_rate": self.optimizer.param_groups[0]["lr"]}
                save = self.step % self.config.eval_interval == 0 or self.step == stop
                best = False
                if save:
                    result = evaluate_batches(self.model, val_loader, self.device,
                                              max_batches=self.config.eval_batches, amp=self.amp)
                    row.update(val_loss=result["loss"], perplexity=result["perplexity"])
                    best = result["loss"] < self.best_loss
                    self.best_loss = min(self.best_loss, result["loss"])
                    print(f"Step {self.step}: train {loss:.4f}, validation {result['loss']:.4f}")
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                if save:
                    self.save(output / "latest.pt")
                    if best:
                        self.save(output / "best.pt")
