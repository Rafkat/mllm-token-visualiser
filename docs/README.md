# Documentation

[Project README](../README.md)

Each page covers one use of `mllm-token-visualiser`.

| Page | Use it to |
|---|---|
| [Installation](installation.md) | Install the package, its requirements, and FFmpeg for video and audio |
| [Analysing a prompt](analyze.md) | Count one prompt's tokens (`analyze`) or compare models on it (`compare`); report fields, terminal, HTML, and CSV views |
| [Supported models](models.md) | See how each model family is counted, set video sampling (`--num-frames`, `--video-fps`), count video soundtracks (`--soundtrack`), switch off the Qwen frame cap (`--no-frame-cap`), set Qwen image resolution (`--min-pixels`, `--max-pixels`), and read worked examples |
| [KV-cache estimation](kv-cache.md) | Understand the memory estimates, and estimate total GPU memory with weights and activations (`memory`) |
| [GPU memory coverage](gpu-memory-coverage.md) | Check which checkpoints have measured GPU peaks and which have processor tests |
| [Token growth](sweep.md) | Plot tokens against image size or video and audio duration (`sweep`) |
| [What fits](fit.md) | Find the most images or the longest video or audio that fits a context, KV-cache, or GPU memory budget (`fit`) |
| [Conversation sets](conversations.md) | Get statistics across many conversations, per message and turn, with prefix-cache reuse (`conversations`) |
| [Turn-by-turn growth](turns.md) | Follow a chat's context and KV cache message by message (`turns`) |
| [Streaming](streaming.md) | Simulate MiniCPM-o 4.5's full-duplex live mode second by second (`stream`), and JoyAI-VL-Interaction's per-second request loop (`live`) |
| [Python API](python-api.md) | Use the library from Python |
| [Development](development.md) | Architecture, tests, and release checks for contributors |
