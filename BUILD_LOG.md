# Build log

## Milestone 1 · Project setup

- Added the package, scripts directory, test setup, dependency list, ignore rules, and preset documentation. Model, training, and text-generation settings live in `src/mini_llm/config.py`.
- Ran `python -m pytest -v` with pytest 9.2.0. All 14 tests passed, including checks for incompatible attention sizes, invalid sampling settings, and the Windows default of zero data-loader workers.
- Windows Python 3.14.6, PyTorch 2.11.0+cu128, and CUDA 12.8 were detected. PyTorch reported CUDA available on the NVIDIA GeForce RTX 3050 Laptop GPU. The driver reported 4,096 MiB of VRAM and version 621.40.
- The exact requested `base_15m` dimensions imply about 11.02 million weights with tied embeddings. Kept those dimensions and added `story_15m`, which reaches about 15.44 million by widening only the feed-forward layers. Model tests will check the actual parameter counts.
