# Model presets

The typed definitions in `src/mini_llm/config.py` are the source of truth.

| Preset | Use |
| --- | --- |
| `tiny_debug` | Fast local smoke tests |
| `base_15m` | Requested six-layer, width-384 design with a 1,024-wide feed-forward layer |
| `story_15m` | Six-layer training preset with a 1,664-wide feed-forward layer to reach 15.4M parameters |
