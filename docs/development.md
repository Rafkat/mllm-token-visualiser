# Development

[Documentation index](README.md) · [Project README](../README.md)

Architecture, repository layout, development workflow, and release testing.

## Architecture

```text
src/mllm_tokens/
├── __init__.py          public API
├── __main__.py          python -m mllm_tokens
├── analyzer.py          Analyzer: loads config and processor, picks the adapter
├── cli.py               the mllm-tokens command
├── inputs.py            Text, Image, Video, Audio, Message
├── report.py            TokenReport and its parts
├── spans.py             position mapping (model-independent)
├── media.py             file-header probing
├── display.py           terminal views
├── html_report.py       HTML pages
├── notebook.py          Jupyter display
├── conversations.py     conversation sets
├── prefix.py            prefix-cache reuse between prompts
├── turns.py             turn-by-turn growth
├── streaming.py         duplex simulation and recorded count replay
├── live_loop.py         JoyAI per-request simulation
├── sweep.py             token growth over size or duration
├── fit.py               what fits a context or memory budget
├── planning.py          video trade-offs under a token budget
├── gpu_memory.py        weights, KV cache, fixed state and activations
├── registry.py          adapter selection
├── templates/           report, conversations, turns, stream, and sweep pages
└── adapters/
    ├── base.py          ModelAdapter contract and shared helpers
    ├── dtype_bytes.py
    ├── qwen_adapter.py  shared by the Qwen-style processors
    ├── qwen3vl.py
    ├── qwen3_5.py       Qwen3.5 / 3.6 / 3.8 and Qwen4
    ├── qwen3omni.py
    ├── gemma4.py        Gemma 4 and Gemma 4 12B
    ├── minicpmo45.py
    ├── nemotron.py
    ├── lfm3_omni.py
    └── wemm.py
```

Each model family owns processor conversion and token accounting inside an adapter. Adapters report placeholder positions and processor details; `spans.py` (model-independent position mapping) and `media.py` (file-header probing) turn them into the detailed report. `Analyzer` depends on the common `ModelAdapter` contract, so model support remains additive. An adapter can load its own processor (`ModelAdapter.load_processor`, used by LFM3-Omni to skip its audio-output codec) and declare processing options (`OPTIONS`: `max_slice_nums`, `num_frames`, `video_fps`); options an adapter does not declare are ignored with a report warning.

`Analyzer.from_pretrained()` selects the adapter from the checkpoint's config before the processor is loaded, so local paths and renamed fine-tunes resolve correctly and unsupported models fail early. It checks, in order: `config.architectures`, for checkpoints that reuse another family's `model_type` (WeMM-Video says `qwen3_5`); `config.model_type`; `minicpmo` with `config.version == "4.5"`, as several MiniCPM-o generations share that type; and, when the config matches none of them, the model ID.

| Adapter | Selected by |
|---|---|
| Qwen3-VL | `model_type` `qwen3_vl`, `qwen3_vl_moe` |
| Qwen3.5, 3.6, 3.8 | `model_type` `qwen3_5`, `qwen3_5_moe` |
| Qwen4, Qwen3.8-Flash-Next | `model_type` `qwen4`, `qwen4_moe`, `qwen4_exp` |
| Qwen3-Omni | `model_type` `qwen3_omni_moe` |
| MiniCPM-o 4.5 | `model_type` `minicpmo` with `version` `4.5` |
| Gemma 4 | `model_type` `gemma4` |
| Gemma 4 12B | `model_type` `gemma4_unified` |
| Nemotron 3 Nano Omni | `model_type` `NemotronH_Nano_Omni_Reasoning_V3` |
| LFM3-Omni | `model_type` `lfm3_omni` |
| WeMM-Video | `architectures` `WeMMVideoForConditionalGeneration` |

## Repository layout

```text
mllm-token-visualiser/
├── pyproject.toml
├── uv.lock
├── README.md            overview (also the PyPI page)
├── CHANGELOG.md
├── docs/                one page per use
├── src/mllm_tokens/
├── tests/               unit tests; integration/ for real processors
├── scripts/             record_span_fixtures.py, check_doc_examples.py,
│                        frame_count_check.py
└── examples/
    ├── assets/          sample image, video, audio, and conversations
    ├── prefix-demo/     the prefix-cache example (docs/conversations.md)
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
# MiniCPM-o, Nemotron, LFM3-Omni, WeMM-Video, and Qwen4 processors execute remote code:
MLLM_TOKENS_INTEGRATION=1 MLLM_TOKENS_TRUST_REMOTE_CODE=1 uv run pytest tests/integration
```

`scripts/check_doc_examples.py LOGDIR` runs every `bash` and `python` example in the README and `docs/` (and `examples/*.py`) and reports which fail; install and development commands are listed but not run. It downloads processor files for every documented model and writes example outputs, so run it in a disposable copy of the repository.

`scripts/frame_count_check.py OUTDIR MODEL...` downloads model **weights** and needs a GPU: it checks whether a model still reads a video with a non-default frame count (results in [Supported models](models.md#does-the-model-still-read-the-video)).

`tests/fixtures/spans/` holds span-builder inputs recorded from real processors with `scripts/record_span_fixtures.py`; `tests/test_span_fixtures.py` replays them offline.

Verify the public import:

```bash
uv run python -c "import mllm_tokens; print(mllm_tokens.__file__)"
```

## Compatibility checks

Run the offline suite under each supported Python minor (3.11–3.14) in
separate environments with the project and test dependencies installed.
Repeat on the locked environment and a fresh installation before release.

```bash
python -m pytest --ignore=tests/integration -W error::DeprecationWarning:av -W error::DeprecationWarning:mllm_tokens
```

`tests/test_public_contracts.py` checks earlier imports, representative
call signatures and core JSON fields for every report type against the
[public contract](python-api.md#compatibility-and-json). Keep older test
cases when adding optional fields.

## Reproducible release builds

Run `bash scripts/build_release.sh` from a clean checkout of the intended
commit on Linux. It builds twice with the same PEP 517 backend, checks
the distribution bytes and prints the SHA-256 manifest. The destination
defaults to `dist` and must be new. Pass a different destination as the
first argument to keep earlier builds intact. Publish the exact checked
pair to both indexes. Verify the uploaded files against `SHA256SUMS`.

## Testing the wheel externally

After running `uv build`, start in the directory that contains the
`mllm-token-visualiser` checkout. Create a sibling project so the test
imports the installed wheel.

```bash
mkdir test_project
cd test_project
uv init
uv python pin 3.12
uv add ../mllm-token-visualiser/dist/mllm_token_visualiser-1.0.0rc1-py3-none-any.whl
uv run python -c "import mllm_tokens; print(mllm_tokens.__file__)"
```

The printed path should be inside `test_project/.venv/.../site-packages/`.

Before a release, run the whole suite against the dependency versions a fresh install resolves, not only the lock file: install the built wheel into a clean environment (CPU PyTorch is enough), then run the tests from the source tree with that environment and `MLLM_TOKENS_INTEGRATION=1 MLLM_TOKENS_TRUST_REMOTE_CODE=1`. A newer Transformers release can change a processor's output; 0.7.0 shipped with a Gemma 4 regression that only appeared on a newer Transformers than the lock file's.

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
- [x] Add a separate streaming-analysis track for incremental MLLM inputs and outputs
- [x] Report tokens per message across a conversation
- [x] Statistics across many conversations and per message inside each
- [x] Token growth curves over image size and video or audio duration
- [x] Report token growth and cache reuse per turn
- [x] Report token growth per streaming chunk (MiniCPM-o 4.5 full duplex)
- [x] Estimate KV-cache growth and retained context during streaming inference
- [x] Separate LLM input, generated text, control positions and recorded audio codec output
- [x] Rank measured video settings under a token budget
- [x] Define versioned core JSON fields and check existing Python entry points
- [x] Add adapter-level unit and integration fixtures
- [x] Add a CLI built on the library API
- [x] Add richer terminal visualisation and export formats
- [x] Qwen3.5 / 3.6 / 3.8, Qwen4, LFM3-Omni, and WeMM-Video adapters
- [x] Publish to PyPI
- [x] Context and memory budgets (`fit`) and video sampling options
- [ ] Add further MLLM adapters (streaming-capable models next)
- [x] Stabilise the public API (1.0)
