# Development

[Documentation index](README.md) · [Project README](../README.md)

Architecture, repository layout, development workflow, and release testing.

## Architecture

```text
src/mllm_tokens/
├── __init__.py
├── __main__.py
├── analyzer.py
├── cli.py
├── display.py
├── html_report.py
├── inputs.py
├── media.py
├── registry.py
├── report.py
├── spans.py
├── templates/
│   └── report.html
└── adapters/
    ├── base.py
    ├── dtype_bytes.py
    ├── gemma4.py
    ├── minicpmo45.py
    ├── nemotron.py
    ├── qwen_adapter.py
    ├── qwen3omni.py
    └── qwen3vl.py
```

Each model family owns processor conversion and token accounting inside an adapter. Adapters report placeholder positions and processor details; `spans.py` (model-independent position mapping) and `media.py` (file-header probing) turn them into the detailed report. `Analyzer` depends on the common `ModelAdapter` contract, so model support remains additive.

`Analyzer.from_pretrained()` selects the adapter from the checkpoint's `config.model_type`, before the processor is loaded, so local paths and renamed fine-tunes resolve correctly and unsupported models fail early. Checkpoints whose `model_type` is not recognised fall back to matching the model ID. `minicpmo` is shared by several MiniCPM-o generations, so it additionally requires `config.version == "4.5"`.

| Adapter | `config.model_type` |
|---|---|
| Qwen3-VL | `qwen3_vl`, `qwen3_vl_moe` |
| Qwen3-Omni | `qwen3_omni_moe` |
| MiniCPM-o 4.5 | `minicpmo` (version `4.5`) |
| Gemma 4 | `gemma4` |
| Gemma 4 12B | `gemma4_unified` |
| Nemotron 3 Nano Omni | `NemotronH_Nano_Omni_Reasoning_V3` |

## Repository layout

```text
mllm-token-visualiser/
├── pyproject.toml
├── README.md
├── src/mllm_tokens/
├── tests/
└── examples/
    ├── assets/
    ├── basic_audio.py
    ├── basic_image.py
    ├── basic_video.py
    ├── detailed_report.py
    └── interleaved.py
```

## Development

```bash
uv sync
uv run ruff format --check .
uv run ruff check .
uv run pytest
uv build
```

Opt-in checks against real Hugging Face processors download processor and configuration files only (no weights):

```bash
MLLM_TOKENS_INTEGRATION=1 uv run pytest tests/integration
# MiniCPM-o and Nemotron processors execute remote code:
MLLM_TOKENS_INTEGRATION=1 MLLM_TOKENS_TRUST_REMOTE_CODE=1 uv run pytest tests/integration
```

`tests/fixtures/spans/` holds span-builder inputs recorded from real processors with `scripts/record_span_fixtures.py`; `tests/test_span_fixtures.py` replays them offline.

Verify the public import:

```bash
uv run python -c "import mllm_tokens; print(mllm_tokens.__file__)"
```

## Testing the wheel externally

Create a separate project so the test cannot accidentally import the source tree:

```bash
mkdir test_project
cd test_project
uv init
uv python pin 3.12
uv add ../mllm-token-visualiser/dist/mllm_token_visualiser-0.10.0-py3-none-any.whl
uv run python -c "import mllm_tokens; print(mllm_tokens.__file__)"
```

The printed path should be inside `test_project/.venv/.../site-packages/`.

## Design principles

- **Processor-aware:** count the sequence the model processor creates.
- **Content-aware:** distinguish user content from chat-template overhead.
- **Model-extensible:** isolate family-specific behaviour behind adapters.
- **Lightweight:** analyse tokenisation without loading full model weights when possible.
- **Transparent:** expose assumptions behind every memory estimate.
- **Library first:** keep the core usable from Python; a CLI can reuse it.

## Roadmap

- [x] Typed text, image, video, and audio inputs
- [x] Ordered interleaved message representation
- [x] Adapter registry and common adapter contract
- [x] Structured token and memory report
- [x] Qwen3-VL adapter
- [x] Qwen3-Omni adapter and Thinker KV-cache estimate
- [x] MiniCPM-o 4.5 adapter
- [x] Gemma 4 adapter
- [x] Add NVIDIA Nemotron support after selecting and validating the target multimodal checkpoint family
- [ ] Add a separate streaming-analysis track for incremental MLLM inputs and outputs
- [x] Report tokens per message across a conversation
- [x] Statistics across many conversations and per message inside each
- [x] Token growth curves over image size and video or audio duration
- [x] Report token growth and cache reuse per turn
- [x] Report token growth per streaming chunk (MiniCPM-o 4.5 full duplex)
- [x] Estimate KV-cache growth and retained context during streaming inference
- [ ] Separate input-context, generated-text, and generated-audio accounting where the model exposes distinct generation pipelines
- [x] Add adapter-level unit and integration fixtures
- [x] Add a CLI built on the library API
- [x] Add richer terminal visualisation and export formats
- [ ] Add further MLLM adapters
- [ ] Stabilise the public API and publish to PyPI
