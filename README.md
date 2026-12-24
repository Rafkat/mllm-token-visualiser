# MLLM Token Visualiser

> Measure how text, images, video, and audio expand into model context—and estimate their memory cost before inference.

`mllm-token-visualiser` is a Python library for analysing tokenised multimodal inputs without loading complete model weights. It exposes one typed, model-independent API while keeping processor-specific behaviour inside adapters.

The library distinguishes user text, modality positions, chat-template overhead, and padding instead of treating every special token as removable noise.

## Features

- Counts total, text, image, video, audio, and template tokens with each model family's own processor and chat template, without loading model weights.
- Preserves interleaved multimodal content order and reports tokens per message and per media item.
- Excludes padding through the attention mask.
- Estimates `input_ids` memory and decoder KV-cache memory, following each model's layer layout (hybrid, sliding-window, and shared-KV layers).
- Shows how tokens grow with image size or video and audio duration, and how much fits a context or memory budget.
- Analyses many conversations, chats turn by turn with cache reuse, and MiniCPM-o's full-duplex streaming.
- Terminal, HTML, JSON, and CSV output; an adapter interface for further model families.

## Supported models

| Model family | Text | Image | Video | Audio | Status |
|---|:---:|:---:|:---:|:---:|---|
| Qwen3-VL | ✅ | ✅ | ✅ | — | Implemented |
| Qwen3-Omni | ✅ | ✅ | ✅ | ✅ | Implemented |
| Qwen3.5 / 3.6 / 3.8 | ✅ | ✅ | ✅ | — | Implemented |
| Qwen4 (and Qwen3.8-Flash-Next) | ✅ | ✅ | ✅ | — | Implemented (Transformers 5.26+, remote code) |
| MiniCPM-o 4.5 | ✅ | ✅ | ✅ | ✅ | Implemented (remote code) |
| Gemma 4 | ✅ | ✅ | Checkpoint-dependent | Checkpoint-dependent | Implemented |
| NVIDIA Nemotron 3 Nano Omni FP8 | ✅ | ✅ | ✅ | ✅ | Implemented (remote code) |
| LiquidAI LFM3-Omni | ✅ | ✅ | ✅ | ✅ | Implemented (remote code) |
| Tencent WeMM-Video (2B, 4B, 9B, 35B-A3B) | ✅ | ✅ | ✅ | ✅ | Implemented (remote code) |
| JoyAI-VL-Interaction (Qwen3-VL based) | ✅ | ✅ | ✅ | — | Implemented (prompts, and its live request loop: `live`) |
| DuplexOmni (Qwen3-Omni based) | ✅ | ✅ | ✅ | ✅ | Implemented (prompts; its live loop is not modelled) |
| InternLM Sage-Interaction (MiniCPM-o 4.5 based) | ✅ | ✅ | ✅ | ✅ | Implemented, with `stream` (remote code) |

How each family is counted, worked examples, and video sampling options: [Supported models](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/models.md).

## Installation

```bash
pip install mllm-token-visualiser
# or, in a uv project
uv add mllm-token-visualiser
```

The package is imported as `mllm_tokens` and installs the `mllm-tokens` command. For Qwen3-Omni, add the optional utilities with `pip install "mllm-token-visualiser[omni]"`. Requirements, development setup, and FFmpeg for video and audio: [Installation](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/installation.md).

## Quick start

From the command line:

```bash
mllm-tokens analyze Qwen/Qwen3-VL-8B-Instruct examples/assets/image_sample.jpg "What is this?"
```

From Python:

```python
from mllm_tokens import Analyzer, Image, Message, Text

analyzer = Analyzer.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")

messages = [
    Message.user(
        Image("examples/assets/image_sample.jpg"),
        Text("Describe this image."),
    )
]

report = analyzer.analyze(messages)
report.print_dict()
```

`Analyzer.from_pretrained()` loads the processor and configuration needed for analysis, not complete model weights. Reuse an `Analyzer` across inputs to avoid repeatedly loading processor metadata.

## Commands and documentation

Each use has its own page:

| Command | What it answers | Documentation |
|---|---|---|
| `mllm-tokens analyze` | How many tokens of each kind does this prompt take, per message and media item? | [Analysing a prompt](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/analyze.md) |
| `mllm-tokens compare` | How do several models count the same input? | [Analysing a prompt](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/analyze.md) |
| `mllm-tokens sweep` | How do tokens, processed frame size and effective fps change as inputs grow? | [Token growth](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/sweep.md) |
| `mllm-tokens plan-video` | Which duration, resolution and sampling rate fit my token budget? | [Video planning](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/fit.md#compare-video-settings) |
| `mllm-tokens fit` | How many images, or how long a video or audio clip, fits a context, KV-cache, or GPU memory budget? | [What fits](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/fit.md) |
| `mllm-tokens memory` | How much GPU memory does a prompt need: weights, KV cache, and activations (estimate)? | [KV-cache estimation](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/kv-cache.md#total-gpu-memory-memory-fit---gpu-memory) |
| `mllm-tokens conversations` | Which conversations and messages take the most tokens across a set, and how much could a prefix cache reuse? | [Conversation sets](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/conversations.md) |
| `mllm-tokens turns` | How do the context and KV cache grow message by message in a chat that keeps its cache? | [Turn-by-turn growth](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/turns.md) |
| `mllm-tokens stream` | How does MiniCPM-o 4.5's context grow in full-duplex live mode? | [Streaming](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/streaming.md) |
| `mllm-tokens stream-trace` | How many LLM and audio tokens did a recorded stream generate? | [Replay](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/streaming.md#recorded-stream-counts-stream-trace) |
| `mllm-tokens live` | How long are JoyAI-VL-Interaction's per-second live requests, and how much does prefix caching save? | [Streaming](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/streaming.md#joyai-vl-interactions-request-loop-live) |

Also: [Supported models](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/models.md) · [KV-cache estimation](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/kv-cache.md) · [Python API](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/python-api.md) · [Installation](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/installation.md) · [Development](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/development.md) · [all documentation](https://github.com/Rafkat/mllm-token-visualiser/blob/main/docs/README.md)

## Contributing

Issues and pull requests are welcome, especially for processor compatibility, new adapters, reference token-count fixtures, media-decoding portability, and more accurate memory modelling.

When adding an adapter, include processor-level tests and document the model checkpoints and Transformers versions used for validation.

## License

Licensed under the [Apache License 2.0](https://github.com/Rafkat/mllm-token-visualiser/blob/main/LICENSE.md). See the [changelog](https://github.com/Rafkat/mllm-token-visualiser/blob/main/CHANGELOG.md) for release notes.

---

Built to make multimodal context measurable before it becomes an out-of-memory error.
