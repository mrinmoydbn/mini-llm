# Build log

## Milestone 1 · Project setup

- Added the package, scripts directory, test setup, dependency list, ignore rules, and preset documentation. Model, training, and text-generation settings live in `src/mini_llm/config.py`.
- Ran `python -m pytest -v` with pytest 9.2.0. All 14 tests passed, including checks for incompatible attention sizes, invalid sampling settings, and the Windows default of zero data-loader workers.
- Windows Python 3.14.6, PyTorch 2.11.0+cu128, and CUDA 12.8 were detected. PyTorch reported CUDA available on the NVIDIA GeForce RTX 3050 Laptop GPU. The driver reported 4,096 MiB of VRAM and version 621.40.
- The exact requested `base_15m` dimensions imply about 11.02 million weights with tied embeddings. Kept those dimensions and added `story_15m`, which reaches about 15.44 million by widening only the feed-forward layers. Model tests will check the actual parameter counts.

## Milestone 2 · Byte-level tokenizer

- Added `src/mini_llm/tokenizer.py`, `scripts/train_tokenizer.py`, and `tests/test_tokenizer.py`. The tokenizer starts with all 256 byte values and merges frequently repeated pairs into larger tokens. Even text it has never seen can be represented using the original bytes.
- All 23 tests passed on Windows with the Rust-backed `tokenizers` 0.23.3. Tests checked exact round trips for punctuation, whitespace, Unicode, and the five chat markers. They also checked that reversing the small training corpus produced the same saved tokenizer and that an empty corpus still supports every byte.
- The vocabulary budget includes five reserved IDs. A small corpus can produce fewer tokens than requested if it runs out of pairs that occur at least twice.
