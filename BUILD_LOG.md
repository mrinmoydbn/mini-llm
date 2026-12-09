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
- A separate installation and import verified the `tokenizers` 0.23.3 Windows wheel on Python 3.14.6.

## Milestone 3 · Dataset preparation

- Added `src/mini_llm/data.py`, `scripts/prepare_data.py`, and `tests/test_data.py`. Preparation writes two-byte token IDs and puts an end marker after each document. Training reads one window from disk at a time and pairs each input token with the one that follows it.
- All 28 tests passed. They checked the exact byte layout, one-token shift, end markers, out-of-range IDs, odd-length files, local text and JSONL, and the network-free sample command. A stub of the TinyStories stream checked both hosted split names and document limits.
- Preparation stages both splits before publishing them, so a parsing or tokenization failure leaves existing outputs in place. Tokenizer training uses a capped subset of training documents, and TinyStories uses its published validation split.

## Milestone 4 · Transformer

- Added `src/mini_llm/model.py`, `tests/test_model.py`, and `tests/conftest.py`. The model uses rotary positions, grouped attention, and shared input and output weights. During generation, a cache lets it reuse keys and values for earlier tokens.
- All 35 tests passed. Changing a future token kept all earlier logits within 1e-5. Cached and full float32 logits agreed within 1e-4 for single-token and multi-token cache updates. Every trainable parameter received finite, nonzero gradients.
- The model tests counted 559,584 weights for `tiny_debug`, 11,015,040 for `base_15m`, and 15,438,720 for `story_15m`. Multi-token cache updates use a mask offset by the cached prefix so new tokens can attend to the prefix without seeing later tokens.

## Milestone 5 · Pretraining

- Added `src/mini_llm/trainer.py`, `scripts/train.py`, and `tests/test_trainer.py`. Training updates the model in small batches and keeps a log, a latest checkpoint, and a checkpoint for the best validation loss.
- All 39 tests passed. The one-batch CPU test brought loss from 8.2956 to 0.1781 in 25 steps. An interrupted CPU run resumed from step 4 and exactly matched the uninterrupted model weights, optimizer tensors, and JSONL metrics at step 8.
- A 20-step CUDA smoke test exercised the full 15.44M model at context 256 with a batch size of four and two accumulation batches. PyTorch reserved at most 552 MiB on the RTX 3050. The run used local sample data.
- Checkpoints save the optimizer, mixed-precision scaler, and step counter. Batch choices can be rebuilt from the saved step and seed. Resume checks that the tokenizer is the same, even when a different tokenizer has the same vocabulary size.

## Milestone 6 · Generation and fine-tuning

- Added `src/mini_llm/generate.py`, `src/mini_llm/sft.py`, `scripts/chat.py`, `scripts/sft.py`, and `tests/test_generate_and_sft.py`. Generation supports greedy decoding, random sampling, and early stopping. Fine-tuning accepts built-in examples and prompt/response JSONL files.
- All 49 tests passed. Greedy output matched with and without the cache, even after the context filled. Tests covered sampling cutoffs, deterministic seeds, repeated tokens, and EOS stopping. A gradient check confirmed that masked prompt and padding positions contribute zero directly to the loss.
- The fine-tuning overfit test reached 0.1832 loss in 20 steps and then generated the exact training reply. When examples exceed the context, the formatter keeps the role markers and reserves space for the reply and EOS.

## Milestone 7 · Evaluation and Streamlit demo

- Added `src/mini_llm/eval.py`, `scripts/evaluate.py`, `src/mini_llm/ui.py`, `src/mini_llm/demo.py`, `scripts/build_demo.py`, the demo assets under `src/mini_llm/assets/`, and `tests/test_integration.py`. Evaluation saves loss, perplexity, speed, and generated samples. Streamlit 1.56.0 displays model settings and training curves and can load local weights or a bundled checkpoint trained on one short continuation.
- From a cleared pytest cache, all 52 tests passed with CUDA available. All 52 also passed with CUDA hidden, exercising automatic CPU fallback. The integration tests imported every script, checked the evaluation report, and used the Streamlit test runner to render all three charts and generate the bundled reply.
- A live TinyStories run streamed eight stories per split and wrote 1,642 training and 2,172 validation IDs. It reached CUDA step 20 using the small subset's vocabulary. A separate offline CPU run exercised preparation, training, fine-tuning, evaluation, and chat from the command line.
- The local virtual environment was configured to reuse the system CUDA-enabled PyTorch installation. The README includes new-environment setup and commands for the full TinyStories run, resume, evaluation, and fine-tuning. Full-corpus pretraining was left for the user to start.
