# mini-llm

A decoder-only Transformer built from scratch in PyTorch. It supports a 4 GB
NVIDIA GPU on Windows and falls back to CPU when CUDA is unavailable.

## Install on Windows

Run from the repository root in PowerShell. The CUDA wheel below matches the
verified RTX 3050 setup. On a CPU-only machine, use
`https://download.pytorch.org/whl/cpu` as the wheel index in the same command.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e ".[test,tinystories,ui]"
.\.venv\Scripts\python.exe -m pytest -v
```

## Try it offline

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_data --sample --output data/sample
.\.venv\Scripts\python.exe -m scripts.train --data data/sample --output checkpoints/smoke --preset tiny_debug --steps 20 --batch-size 2 --grad-accum 1 --eval-interval 5
.\.venv\Scripts\python.exe -m streamlit run src/mini_llm/ui.py --server.address 127.0.0.1
```

The Streamlit app can load a local checkpoint or its bundled CPU demo.
Select **Bundled demo** and generate from `Once upon a time` to try the
one-example checkpoint. Select **Training** to view curves for a run with
a `loss_history.jsonl` file.

## Pretrain on TinyStories

The first command reads the full published training and validation splits of
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories).
Omitting `--max-docs` is what makes this a full dataset preparation. The tokenizer
learns from up to 20,000 training documents. Preparation writes
`train.bin`, `val.bin`, and `tokenizer.json` to the selected directory.

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_data --dataset tinystories --output data/tinystories
.\.venv\Scripts\python.exe -m scripts.train --data data/tinystories --output checkpoints/tinystories --preset story_15m --steps 10000 --batch-size 4 --grad-accum 8 --device cuda
```

`story_15m` has 15,438,720 parameters with the full 4,096-token vocabulary.
`base_15m` retains the requested six-layer architecture and has 11,015,040 parameters.
The 10,000-step training budget is user-adjustable when starting a new run.
To continue an interrupted run, reuse the same prepared data and output directory.
The checkpoint supplies the training settings and step counter.

```powershell
.\.venv\Scripts\python.exe -m scripts.train --data data/tinystories --output checkpoints/tinystories --resume checkpoints/tinystories/latest.pt --device cuda
.\.venv\Scripts\python.exe -m scripts.evaluate --checkpoint checkpoints/tinystories/best.pt --validation data/tinystories/val.bin --output checkpoints/tinystories/evaluation.json
.\.venv\Scripts\python.exe -X utf8 -m scripts.chat --checkpoint checkpoints/tinystories/best.pt --prompt "Once upon a time" --seed 42
```

Evaluation reports validation cross-entropy, perplexity, input tokens per second,
and text continuations. Add `--max-batches 16` for a quick evaluation subset.
For your own corpus, use `--train-file` and `--val-file` with UTF-8 text
(one document per line) or JSONL with a `text` field. You can also train a
separate tokenizer with `python -m scripts.train_tokenizer` and pass it to
`prepare_data --tokenizer`.

## Fine-tune a pretrained checkpoint

Create `data/instructions.jsonl` with one pair per line, for example
`{"prompt":"Name a color.","response":"Blue."}`. The last tenth, with a
minimum of one pair, is held out for validation when `--val-file` is omitted.
Use `--toy` in place of `--train-file` for built-in examples.

```powershell
.\.venv\Scripts\python.exe -m scripts.sft --checkpoint checkpoints/tinystories/best.pt --train-file data/instructions.jsonl --output checkpoints/tinystories-sft --steps 300 --device cuda
.\.venv\Scripts\python.exe -X utf8 -m scripts.chat --checkpoint checkpoints/tinystories-sft/best.pt --chat --prompt "Name a color." --seed 42
```

See [the build log](BUILD_LOG.md) for verified milestones.
