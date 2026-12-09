# mini-llm

A decoder-only Transformer project for Windows, designed for a 4 GB NVIDIA GPU
with CPU fallback for local tests.

From the repository root, use a Python environment with PyTorch already
installed. Install the package in editable mode and run the test suite.

```powershell
python -m pip install -e ".[test]"
python -m pytest -v
```

See [the build log](BUILD_LOG.md) for verified milestones.
