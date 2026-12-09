"""Build train.bin, val.bin, and a byte-level tokenizer."""

import argparse
from collections.abc import Callable, Iterable
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from mini_llm.data import write_token_file
from mini_llm.tokenizer import BPETokenizer
from scripts.train_tokenizer import documents_from_file

SAMPLE_TRAIN = (
    "Mia found a blue kite. She ran across the grass, and the kite flew high.",
    "A little fox sat beside the pond. It watched the moon ripple in the water.",
    "Sam put seeds in a pot. Each day he gave them water and watched them grow.",
)
SAMPLE_VAL = (
    "The wind lifted a little red kite above the trees. Sam smiled and waved.",
    "Mia looked into the pond and saw a silver fish swim past.",
)
Documents = Callable[[], Iterable[str]]


def tiny_stories(split: str) -> Iterable[str]:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError('Install the TinyStories extra with pip install -e ".[tinystories]"') from error
    for row in load_dataset("roneneldan/TinyStories", split=split, streaming=True):
        yield row["text"]


def prepare(output: Path, train: Documents, validation: Documents, *,
            vocab_size: int = 4096, tokenizer_docs: int = 20_000,
            tokenizer_path: Path | None = None) -> tuple[int, int]:
    tokenizer = (
        BPETokenizer.load(tokenizer_path) if tokenizer_path is not None
        else BPETokenizer.train(islice(train(), tokenizer_docs), vocab_size)
    )
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        staging = Path(directory)
        train_count = write_token_file(staging / "train.bin", train(), tokenizer)
        val_count = write_token_file(staging / "val.bin", validation(), tokenizer)
        tokenizer.save(staging / "tokenizer.json")
        for name in ("train.bin", "val.bin", "tokenizer.json"):
            (staging / name).replace(output / name)
    return train_count, val_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--sample", action="store_true")
    sources.add_argument("--dataset", choices=["tinystories"])
    sources.add_argument("--train-file", type=Path)
    parser.add_argument("--val-file", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--max-docs", type=int, help="Optional document cap per split")
    parser.add_argument("--tokenizer-docs", type=int, default=20_000)
    parser.add_argument("--tokenizer", type=Path, help="Use an existing tokenizer")
    parser.add_argument("--vocab-size", type=int, default=4096)
    args = parser.parse_args()
    if (args.train_file is None) != (args.val_file is None):
        parser.error("--train-file and --val-file must be supplied together")
    if args.tokenizer_docs < 1 or (args.max_docs is not None and args.max_docs < 1):
        parser.error("Document caps must be positive")

    def documents(split: str) -> Iterable[str]:
        if args.sample:
            stories = SAMPLE_TRAIN if split == "train" else SAMPLE_VAL
            return iter(stories * 64)
        if args.dataset:
            return tiny_stories(split)
        path = args.train_file if split == "train" else args.val_file
        return documents_from_file(path)

    train_count, val_count = prepare(
        args.output,
        lambda: islice(documents("train"), args.max_docs),
        lambda: islice(documents("validation"), args.max_docs),
        vocab_size=args.vocab_size, tokenizer_docs=args.tokenizer_docs,
        tokenizer_path=args.tokenizer,
    )
    print(f"Wrote {train_count:,} training and {val_count:,} validation IDs to {args.output}")


if __name__ == "__main__":
    main()
