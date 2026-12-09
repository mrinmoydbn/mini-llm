"""Train a tokenizer on UTF-8 text or JSONL with a text field."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

from mini_llm.tokenizer import BPETokenizer


def documents_from_file(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8", newline="") as source:
        for line_number, line in enumerate(source, 1):
            if path.suffix.lower() == ".jsonl":
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    raise ValueError(f"{path}:{line_number} requires a string text field")
                yield row["text"]
            else:
                yield line


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("data/tokenizer.json"))
    parser.add_argument("--vocab-size", type=int, default=4096)
    args = parser.parse_args()
    documents = (text for path in args.inputs for text in documents_from_file(path))
    tokenizer = BPETokenizer.train(documents, args.vocab_size)
    tokenizer.save(args.output)
    print(f"Saved {tokenizer.vocab_size} tokens to {args.output}")


if __name__ == "__main__":
    main()
