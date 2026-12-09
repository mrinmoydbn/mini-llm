"""Byte-level BPE that preserves whitespace, Unicode and chat markers."""

import hashlib
import json
from collections.abc import Iterable, Sequence
from functools import cached_property
from pathlib import Path

from tokenizers import Tokenizer as Backend
from tokenizers import decoders, models, pre_tokenizers, trainers

BOS, EOS, PAD, USER, ASSISTANT = SPECIAL_TOKENS = (
    "<|bos|>", "<|eos|>", "<|pad|>", "<|user|>", "<|assistant|>"
)
MIN_VOCAB_SIZE = 256 + len(SPECIAL_TOKENS)


class BPETokenizer:
    def __init__(self, backend: Backend) -> None:
        self._backend = backend
        for token, name in zip(SPECIAL_TOKENS, ("bos", "eos", "pad", "user", "assistant")):
            index = backend.token_to_id(token)
            if index is None:
                raise ValueError(f"Tokenizer is missing {token}")
            setattr(self, f"{name}_id", index)

    bos_id: int
    eos_id: int
    pad_id: int
    user_id: int
    assistant_id: int

    @classmethod
    def train(cls, documents: Iterable[str], vocab_size: int = 4096) -> "BPETokenizer":
        if not MIN_VOCAB_SIZE <= vocab_size <= 65_536:
            raise ValueError(f"Vocabulary size must be between {MIN_VOCAB_SIZE} and 65536")
        if isinstance(documents, str):
            raise TypeError("Pass an iterable of documents, such as [text]")
        backend = Backend(models.BPE())
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=list(SPECIAL_TOKENS),
        )
        backend.train_from_iterator(documents, trainer)
        return cls(backend)

    @property
    def vocab_size(self) -> int:
        return self._backend.get_vocab_size()

    def fingerprint(self) -> str:
        canonical = json.dumps(json.loads(self._backend.to_str()), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()

    @cached_property
    def _literal_backend(self) -> Backend:
        backend = Backend.from_str(self._backend.to_str())
        backend.encode_special_tokens = True
        return backend

    def encode(self, text: str, *, literal: bool = False) -> list[int]:
        backend = self._literal_backend if literal else self._backend
        return backend.encode(text, add_special_tokens=False).ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        return self._backend.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._backend.save(str(target))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls(Backend.from_file(str(path)))
