# Installation

[Documentation index](README.md) · [Project README](../README.md)

Requirements, installation options, and FFmpeg setup for video and audio decoding.

## Requirements

- Python `>=3.11,<3.15`
- PyTorch 2.13 or later
- Transformers `>=5.2,<6`
- PyAV 18 or later for Nemotron and MiniCPM-o video decoding
- FFmpeg shared libraries for processor paths that decode audio or video through TorchCodec

TorchAudio 2.11 supports PyTorch 2.11 and later through PyTorch's stable ABI. TorchCodec 0.16 adds support for FFmpeg 9.

Some models need more:

- **Remote code.** MiniCPM-o 4.5, Nemotron 3 Nano Omni, LFM3-Omni, WeMM-Video, and Qwen4 ship their processors as code in the checkpoint; pass `--trust-remote-code` (Python: `trust_remote_code=True`). Only processor, configuration, and code files are downloaded, never weights.
- **Qwen4 and Qwen3.8-Flash-Next** need Transformers 5.26 or newer and `pip install tiktoken xgrammar` for their processor.
- **Qwen3-Omni** uses the optional `omni` extra (below).

## Installation

Install from PyPI:

```bash
pip install mllm-token-visualiser
# or, in a uv project
uv add mllm-token-visualiser
```

The package is imported as `mllm_tokens` and installs the `mllm-tokens` command. For Qwen3-Omni, add the optional utilities with `pip install "mllm-token-visualiser[omni]"`.

PyTorch is a dependency. If you need a specific CUDA or CPU build, install PyTorch first by following the [PyTorch instructions](https://pytorch.org/get-started/locally/).

### Development installation

The project uses [uv](https://docs.astral.sh/uv/) for dependency management and packaging.

```bash
git clone https://github.com/Rafkat/mllm-token-visualiser.git
cd mllm-token-visualiser
uv sync
```

Install optional Qwen3-Omni utilities with:

```bash
uv sync --extra omni
```

### Install a built wheel

Build the distribution:

```bash
uv build
```

From a uv project next to the `mllm-token-visualiser` checkout, install the wheel.
Adjust the path if your directories differ.

```bash
uv add ../mllm-token-visualiser/dist/mllm_token_visualiser-1.0.0rc1-py3-none-any.whl
```

### FFmpeg and video support

TorchCodec requires an FFmpeg installation that exposes shared libraries. On macOS with Homebrew:

```bash
brew install ffmpeg
ffmpeg -version
```

Recent TorchCodec releases support FFmpeg major versions 4 through 9. The FFmpeg executable being available in `PATH` does not by itself guarantee that the operating-system dynamic loader can locate `libavutil`, `libavcodec`, and the other shared libraries.

During video analysis, the library requests one FFmpeg decoding thread
for TorchCodec CPU video streams. This prevents inconsistent frames and
native crashes observed on indexed H.264 reads. The setting is scoped to
the analysis call and leaves PyTorch's global thread count unchanged.
We verified this behaviour with TorchCodec 0.16 and 1.0.

For Qwen video processing, TorchCodec can be selected explicitly:

```bash
FORCE_QWENVL_VIDEO_READER=torchcodec \
  uv run python examples/basic_video.py
```
