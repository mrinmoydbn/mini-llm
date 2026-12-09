import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mini_llm.data import TOKEN_DTYPE, MemmapDataset, write_token_file
from mini_llm.tokenizer import BPETokenizer
from scripts import prepare_data


def test_memmap_shift_and_document_boundaries(tmp_path):
    documents = ["cat🐈", "dog", "last one"]
    tokenizer = BPETokenizer.train(documents, 261)
    path = tmp_path / "train.bin"
    written = write_token_file(path, iter(documents), tokenizer)
    expected = [token for doc in documents for token in tokenizer.encode(doc) + [tokenizer.eos_id]]
    assert written == len(expected)
    assert np.fromfile(path, dtype=TOKEN_DTYPE).tolist() == expected
    dataset = MemmapDataset(path, 4, tokenizer.vocab_size)
    assert len(dataset) == (written - 1) // 4
    for index in range(len(dataset)):
        x, y = dataset[index]
        assert x.dtype == y.dtype == torch.long
        assert torch.equal(x[1:], y[:-1])
        assert x.tolist() == expected[index * 4 : index * 4 + 4]
        assert y.tolist() == expected[index * 4 + 1 : index * 4 + 5]
        assert torch.isfinite(x).all() and 0 <= x.min() <= x.max() < tokenizer.vocab_size
    with pytest.raises(IndexError):
        dataset[len(dataset)]
    with pytest.raises(IndexError):
        dataset[-1]


def test_corrupt_files_raise(tmp_path):
    path = tmp_path / "val.bin"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="incomplete"):
        MemmapDataset(path, 2)
    np.array([0, 1, 999], dtype=TOKEN_DTYPE).tofile(path)
    with pytest.raises(ValueError, match="at least 4"):
        MemmapDataset(path, 3)
    with pytest.raises(ValueError, match="outside"):
        MemmapDataset(path, 2, 400)[0]


def test_sample_cli_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["prepare_data", "--sample", "--output", str(tmp_path)])
    prepare_data.main()
    tokenizer = BPETokenizer.load(tmp_path / "tokenizer.json")
    for split in ("train", "val"):
        dataset = MemmapDataset(tmp_path / f"{split}.bin", 64, tokenizer.vocab_size)
        assert len(dataset) > 0
        dataset[0]


def test_local_text_jsonl_and_failed_rebuild(tmp_path):
    train = tmp_path / "train.txt"
    train.write_bytes(b"an apple\r\na pear\r\n")
    validation = tmp_path / "val.jsonl"
    validation.write_text(json.dumps({"text": "an orange"}) + "\n", encoding="utf-8")
    output = tmp_path / "prepared"
    prepare_data.prepare(output, lambda: prepare_data.documents_from_file(train),
                         lambda: prepare_data.documents_from_file(validation))
    prior = (output / "train.bin").read_bytes()
    with pytest.raises(ValueError):
        prepare_data.prepare(output, lambda: iter(["new training"]), lambda: iter([]))
    assert (output / "train.bin").read_bytes() == prior


def test_tinystories_cli_caps_both_splits(tmp_path, monkeypatch):
    calls = []

    def load_dataset(name, *, split, streaming):
        assert name == "roneneldan/TinyStories" and streaming
        for index in range(5):
            calls.append((split, index))
            yield {"text": f"{split} story number {index}"}

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    monkeypatch.setattr("sys.argv", [
        "prepare_data", "--dataset", "tinystories", "--max-docs", "2",
        "--output", str(tmp_path),
    ])
    prepare_data.main()
    assert calls == [("train", 0), ("train", 1)] * 2 + [("validation", 0), ("validation", 1)]
