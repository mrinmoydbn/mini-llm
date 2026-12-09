"""Prepare little-endian uint16 token streams and read fixed-length windows."""

import operator
from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from mini_llm.tokenizer import BPETokenizer

TOKEN_DTYPE = np.dtype("<u2")


def write_token_file(path: Path, documents: Iterable[str], tokenizer: BPETokenizer) -> int:
    """Write each document, followed by one EOS, without retaining the corpus."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as output:
        temporary = Path(output.name)
        try:
            for text in documents:
                ids = tokenizer.encode(text)
                ids.append(tokenizer.eos_id)
                if min(ids) < 0 or max(ids) >= min(tokenizer.vocab_size, 65_536):
                    raise ValueError("Token IDs must fit both the vocabulary and uint16")
                output.write(np.asarray(ids, dtype=TOKEN_DTYPE).tobytes())
                count += len(ids)
            if count < 2:
                raise ValueError(f"{path.name} needs at least two tokens")
            output.close()
            temporary.replace(path)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)
    return count


class MemmapDataset(Dataset[tuple[Tensor, Tensor]]):
    """Read one token window at a time. Adjacent windows share their boundary ID."""

    def __init__(self, path: str | Path, context_len: int, vocab_size: int | None = None) -> None:
        self.path = Path(path)
        if type(context_len) is not int or context_len < 1:
            raise ValueError("Context length must be a positive integer")
        if vocab_size is not None and not 1 <= vocab_size <= 65_536:
            raise ValueError("Vocabulary size must fit uint16")
        byte_count = self.path.stat().st_size
        if byte_count % TOKEN_DTYPE.itemsize:
            raise ValueError(f"{self.path} contains an incomplete uint16 ID")
        self.context_len = context_len
        self.vocab_size = vocab_size
        self.token_count = byte_count // TOKEN_DTYPE.itemsize
        self._length = (self.token_count - 1) // context_len
        if self._length < 1:
            raise ValueError(f"{self.path} needs at least {context_len + 1} tokens")
        self._tokens: np.memmap | None = None

    def __len__(self) -> int:
        return self._length

    def __getstate__(self) -> dict:
        # Spawned workers open their own mapping instead of pickling file contents.
        return {**vars(self), "_tokens": None}

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        index = operator.index(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._tokens is None:
            self._tokens = np.memmap(self.path, dtype=TOKEN_DTYPE, mode="r")
        start = index * self.context_len
        tokens = self._tokens[start : start + self.context_len + 1].astype(np.int64)
        if self.vocab_size is not None and tokens.max() >= self.vocab_size:
            raise ValueError(f"{self.path} contains an ID outside the vocabulary")
        window = torch.from_numpy(tokens)
        return window[:-1], window[1:]
