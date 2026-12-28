# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/) (0.x: minor versions may change
behaviour).

## [Unreleased]

### Fixed

- Preserve sub-millisecond video duration when counting live requests.
- Render live timelines with missing frame and memory settings, including empty timelines.

## [1.0.0] - 2026-12-24

### Added

- `plan-video` compares measured video settings within a token budget.
  `fit --descending --max N` searches down from a bound for the longest
  fit even when token counts decrease at a later duration.
- `stream-trace` replays recorded one-second counts with optional model
  KV estimates. Stream reports separate text, control and audio output.
- Versioned [JSON report fields](docs/python-api.md#compatibility-and-json)
  and a reproducible build check in `scripts/build_release.sh`.

### Changed

- The [1.x compatibility policy](docs/python-api.md#compatibility-and-json)
  covers documented Python calls, result attributes, CLI commands and options.
  Existing 0.11.0 calls still work. JSON consumers should accept new fields
  and CSV readers should select columns by name.
- GPU budgets include known Qwen3.5 recurrent state. Text-only BF16
  estimates use separate measurements for Qwen3-VL-2B, Qwen3.5-2B,
  LFM3-Omni-2B, WeMM-Video-2B and Gemma 4 E2B within their tested ranges. Keep a margin for workload differences.

### Fixed

- Inconsistent frames and native crashes during indexed H.264 reads.
  Video analysis now uses one FFmpeg thread for TorchCodec CPU video
  decoding while leaving other PyTorch operations free to use multiple cores.
- Deprecated PyAV codec access and NumPy conversions in Qwen3-Omni.
- Stream cache peaks now include retained text markers after eviction.

## [0.11.0] - 2026-12-23

### Added

- `memory` and `fit --gpu-memory` accept `--gpu-margin` for extra GPU
  headroom. The activation estimate identifies family calibration,
  extrapolation or fallback. `memory` reports the estimated total and
  required capacity separately.
- Video sweeps chart processed frame area, effective fps and tokens per frame.
  Tables highlight the first observed drop in frame area or sampling rate.
  Analysis and fit reports also show effective fps and processed size when known.
- `fit --exhaustive --max N` (Python `exhaustive=True, max_amount=N`) checks
  every amount through the limit. This catches longer videos that fit again
  after the processor reduces frame resolution. The default fast search
  can miss these durations.
- `mllm-tokens live` (`mllm_tokens.live_loop.live_timeline`): JoyAI-VL-
  Interaction's live loop, one fresh request per second as its
  `live_adapter.py` sends them: the chunk's frames and replies, chunk
  summaries, long-term memory blocks, the background-summary carry-over,
  and prefix-cache reuse between requests (computed vs reused tokens).
  Frames and template are counted with the processor; summary and reply
  lengths are inputs (defaults: the repository's start script).
- GPU memory estimate: weights (the checkpoint's parameter counts from the
  Hub's safetensors metadata, no weights downloaded), KV cache, and prefill
  activations. `mllm-tokens memory MODEL ...` (`--new-tokens`, `--gpu`,
  `--weights-dtype`), `fit --gpu-memory 12GiB`, and
  `Analyzer.estimate_gpu_memory`. Activations per prompt token were
  measured per family with `scripts/frame_count_check.py` (Qwen3-VL,
  Qwen3.5, WeMM-Video, LFM3-Omni and Gemma 4 on 2B-class models).
  Estimates were within 0.16 GiB of peak allocation on the 66 completed
  RTX 4070 video runs used for calibration. Errors can be larger on other
  inputs, especially long text prompts. Other families use a fallback
  factor of 80, rounded up from 77.6.
- `--min-pixels` / `--max-pixels` (`options={"max_pixels": N}`): the
  image pixel range of the Qwen family (Qwen3-VL, Qwen3.5, Qwen4,
  Qwen3-Omni), as the model cards' `min_pixels`/`max_pixels`. Passed as the
  image processor's `size` in `images_kwargs`, so video frames are not
  changed; a bound left out keeps the processor's value. The report warns
  when images were resized with them. Other families ignore them with a
  warning.
- Three real-time interaction models, checked on their processors:
  JoyAI-VL-Interaction (Qwen3-VL based), DuplexOmni (Qwen3-Omni based), and
  Sage-Interaction (MiniCPM-o 4.5 based, remote code). They keep their base
  model's processor, so prompts count as the base model's (same image,
  video, and audio counts on the sample files). `stream` accepts
  Sage-Interaction, whose duplex code is MiniCPM-o 4.5's (same timeline).
  The `live` command simulates JoyAI's per-second requests. DuplexOmni's
  serving stack remains outside the simulation.
- `scripts/frame_count_check.py`: checks with model weights whether a model
  still reads a video sampled with `num_frames` (synthetic digit videos,
  scored by in-order recall), and that each count equals the model's real
  input length. Results for five 2B-class models are in the model docs: more
  frames helped the Qwen family, LFM3-Omni, and WeMM-Video on a short clip;
  Gemma 4 did worse beyond its fixed 32 frames.
- `--soundtrack` (`analyze`, `compare`, `conversations`, `turns`, `sweep`,
  `fit`; `options={"soundtrack": True}` in Python) counts each video's audio
  track too, placed as the model's processor places it: Qwen3-Omni
  (interleaved by time), LFM3-Omni (after each frame group), WeMM-Video
  (inside each second's frame group), and MiniCPM-o 4.5 (the model card's
  omni chat, a piece of audio after each frame). The soundtrack is its own
  `audio` media entry for the video (`"soundtrack": true`). Videos without an
  audio track are counted without one, with a warning; other models ignore
  the option with a warning. Qwen3-Omni soundtracks are decoded with PyAV, so
  torchcodec 0.17 is not needed. `sweep video` and `fit video` give their
  synthetic videos a tone track with the option (`make_video(...,
  soundtrack=True)`).
- Qwen3.5, Qwen3.6, and Qwen3.8 (`model_type` `qwen3_5` and `qwen3_5_moe`).
  They use Qwen3-VL's processor; the KV-cache estimate counts only the
  full-attention layers of their hybrid decoders (one in four), as a
  Transformers cache holds them.
- Qwen4 (`qwen4`, `qwen4_moe`) and Qwen3.8-Flash-Next (`qwen4_exp`), with
  Transformers 5.26+. Qwen4's processor is remote code and needs `tiktoken`
  and `xgrammar`. The KV-cache estimate counts the `indexed_attention`
  layers' keys and values plus the indexer's compressed keys.
- LiquidAI LFM3-Omni (`lfm3_omni`): text, images, video, and audio through
  the checkpoint's processor (remote code), loaded without its audio-output
  codec so no weights are downloaded. The KV-cache estimate counts
  full-attention layers and sliding-attention layers up to their window.
- Adapters can load their processor themselves (`ModelAdapter.load_processor`;
  `None` keeps `AutoProcessor`).
- Tencent WeMM-Video (2B, 4B, 9B, 35B-A3B): text, images, video, and audio
  through the checkpoint's processor (remote code). Its config says
  `qwen3_5`, so adapters can now be chosen by `config.architectures` before
  `model_type`. Audio counts per clip come from the processor's metadata,
  as each clip is split into per-second runs.
- `fit video` shows the frames each model's processor samples at the
  largest length that fits, and the seconds between them (`FitProbe.frames`,
  `seconds_per_frame`). When a model's input stops growing (Gemma 4 takes
  32 video frames at any length), a note says from which length and how
  sparsely the longest input is seen (`FitResult.capped_from`), so a long
  video that "fits" is not mistaken for one the model sees in full. When
  frames get smaller as a video grows (Qwen3.5, Qwen4, and LFM3-Omni bound
  the pixels of the whole video), a note says so, with the tokens per frame.
- `Analyzer.kv_cache_bytes(tokens)`: the KV-cache estimate for any context
  length, with the model's layer layout.
- `--num-frames N` and `--video-fps F` (`analyze`, `compare`, `conversations`,
  `turns`, `sweep`, `fit`; `options={"num_frames": N}` or `{"video_fps": F}`
  in Python) replace a model's default video sampling. Each adapter passes
  them the way its processor takes them, checked on the real processors:
  Gemma 4 takes only a frame count (its fixed 32 frames override a rate);
  Qwen3-VL, Qwen3.5, and Qwen4 clear the default 2 fps for a frame count;
  Qwen3-Omni samples only when asked; MiniCPM-o and Nemotron, whose frames
  the adapter samples, spread an exact count over the video or change the
  rate (with their 64- and 256-frame caps). The report warns that the model
  may not have been trained with the chosen sampling.

### Fixed

- Python `fit` rejects invalid context and search limits before analysis.
  Previously a zero context silently selected the model default.
- Video and soundtrack columns stay aligned across models in `compare`.
  Terminal and HTML reports preserve separate media details and overhead.
- `fit` and `memory` show warnings for ignored options. `live` rejects queries
  outside the simulated requests.
- Explicit MiniCPM frame counts use complete tenths of a second even at
  floating-point boundaries. Qwen3-Omni uses the same sampling settings in
  analysis and the frame-count experiment.
- `fit --memory` with sliding-window models (Gemma 4, LFM3-Omni): the
  memory limit came from the average KV bytes per token of the first,
  short prompt, which is higher than in a long one, so far less was said to
  fit (Gemma 4 12B: 11 instead of 169 images of 1280×720 in 1 GiB). The
  limit now comes from the cache size at each length.
- `fit` errors for inputs no length of which could be analysed no longer
  repeat the exception name.

### Changed

- Qwen3-VL, Qwen3.5, Qwen4 (and JoyAI-VL-Interaction) videos are counted
  with the per-frame pixel cap of the reference pipeline (`qwen-vl-utils`):
  Transformers' `cap_pixels_per_frame=True`, which its video processor
  announces as the coming default. Clips shorter than about 16 s (at
  1280×720) count 18% fewer tokens: 2 s is 1,440 instead of 1,760, the same
  as `qwen-vl-utils`; longer clips are unchanged. `--no-frame-cap`
  (`options={"cap_pixels_per_frame": False}`) keeps the uncapped count, with
  a report warning. `qwen-vl-utils`' default total budget (about 115,000
  tokens per video) is larger than the processor's (about 24,576), so long
  videos still count fewer tokens here than there; this is documented, not
  replicated.
- The development lock file uses Transformers 5.26.0. The dependency
  range is unchanged, so a fresh install can select a newer version. The
  dev group adds `tiktoken` and `xgrammar` for Qwen4's processor tests. Every
  adapter passes its real-processor tests on 5.26.0. Counts follow the
  installed processor: Qwen3-VL and Qwen3.5 prompts are 2 tokens shorter than
  on 5.14.1 (chat template), and media counts are unchanged.
- The README is now a short overview; each use has its own page under
  `docs/` (installation, analyse and compare, supported models and video
  sampling, KV cache, sweep, fit, conversations, turns, streaming, Python
  API, development), linked from a table of commands.
- Every docs page has runnable examples: Python for each command (fit,
  sweep, turns, streaming, KV cache, video sampling) and CLI where there is
  one; examples use the repository's sample files instead of placeholder
  names. `scripts/check_doc_examples.py` runs them all. The docs describe
  the current adapters, adapter selection, remote-code models, and roadmap.

## [0.10.0] - 2026-12-04

### Added

- Turn-by-turn growth: `mllm-tokens turns MODEL ...` follows a chat session
  that keeps the KV cache between turns. For each message it reports the
  context, the KV cache, and the tokens reused, prefilled, or generated, and
  marks prompts that differ from the cache before its end (chat templates
  that render earlier turns differently from how they were generated). Table,
  JSON, CSV, or HTML. In Python: `mllm_tokens.turns.analyze_turns()`.
- `TokenReport.token_ids` holds the active token IDs (not serialised), and
  report metadata includes the decoder's `max_position_embeddings`.
- Streaming timeline for MiniCPM-o 4.5's full-duplex mode: `mllm-tokens
  stream` simulates the LLM KV cache second by second (one unit per second:
  frame, audio, and generated tokens, counted with the model's processor)
  with the model's sliding windows (`off`, `basic`, `context`), marks when
  the cache passes the context limit, and writes a table, JSON, CSV, or HTML
  timeline. In Python: `mllm_tokens.streaming.duplex_timeline()`.
  `--text SECOND:TEXT` adds text sent in a second (the duplex
  `text_list` input); with `--no-video --no-audio` the stream is text alone.
- Prefix cache across conversations: `mllm-tokens conversations` reports,
  for each conversation, the longest prefix it shares with an earlier one
  (what a server with prefix caching reuses), the total reused and
  prefilled, and the prefix common to all. Media positions are keyed by file
  content, so different images never match. `--block-size` rounds reuse to
  whole cache blocks. In Python: `ConversationSetReport.prefix_sharing`.
- `mllm-tokens fit image|video|audio -m MODEL`: the most images of one size,
  or seconds of video or audio, that fit the model's context or a KV-cache
  memory budget (`--memory 8GiB`), with `--reserve` tokens for the answer.
  Each count is an exact analysis of a synthetic input. In Python:
  `mllm_tokens.fit.fit()`.
- Conversation sets by turn: `ConversationSetReport.by_turn()`, a "By turn"
  table, a `turn` column in the messages CSV, and a "By turn" view of the
  HTML heatmap. A turn starts at each user message (`system`, `user 1`,
  `assistant 1`, ...), so conversations with and without a system prompt
  line up.
- Notebook display: `TokenReport`, `ConversationSetReport`, `TurnGrowth`,
  `StreamTimeline`, and `SweepResult` show their HTML page inline in Jupyter
  (`_repr_html_`, in an `iframe`).
- `--max-slice-nums N` and `Analyzer.from_pretrained(..., options=...)`:
  MiniCPM-o's image slicing limit, for every image and frame (as
  `model.chat(max_slice_nums=N)`). Adapters declare the options they use;
  other models ignore them with a report warning, and reports record the
  options in `metadata["options"]`.

### Fixed

- MiniCPM-o 4.5 undercounted large images: every image was processed with
  `max_slice_nums=1`, so it counted 64 tokens at any size. Images in a chat
  without video now use the processor's default slicing (9), as
  `model.chat()` does: 448 image tokens at 1280×720 and 576 at 1920×1080,
  matching the processor's placeholders. Chats with video still use
  `max_slice_nums=1`, as the model card's video example.

## [0.9.0] - 2026-12-02

### Fixed

- Gemma 4 12B (`model_type` `gemma4_unified`) has its own adapter. Before,
  it was matched by model ID to the Gemma 4 adapter, which divided image and
  video counts by the pooling area a second time: on the sample files, 29
  image tokens instead of 266 and 213 video tokens instead of 1,920, with a
  "Token spans unavailable" warning. Audio counts were already correct. The
  KV-cache estimate matches a real `DynamicCache` for the 12B layout.

### Added

- Per-message statistics: `TokenReport.tokens_by_message()` returns a
  `MessageTokens` entry per message (tokens, share, breakdown by kind,
  KV-cache share, positions) plus one for the closing template and generation
  prompt, and `messages_csv()` exports them. A message owns its role header and
  the previous end-of-turn marker. `to_json()` includes them under
  `derived.tokens_by_message`.
- The terminal view and HTML report show a Messages section, with the largest
  message, for conversations with at least two messages.
- Command line: `system:`, `user:`, and `assistant:` arguments start new
  messages, `--messages FILE.json` reads a whole conversation, `-f
  messages-csv` writes one row per message, and `compare` adds a tokens-per-
  message table.
- Token growth curves: `mllm-tokens sweep image|video|audio -m MODEL ...`
  analyses synthetic images of several sizes, or videos or audio of several
  durations, with each model, and writes a table, CSV, JSON, or an HTML page
  with line charts of tokens and KV cache. In Python: `mllm_tokens.sweep`.
- Conversation sets: `mllm-tokens conversations MODEL FILES...` analyses
  many conversations (JSONL, JSON, or directories) with one model and reports
  per-conversation totals, per-message counts, token distributions per
  conversation and per message, totals by role and message position, and the
  largest conversations and messages, as a table, JSON, CSV, messages CSV, or
  an HTML page with a conversation × message heatmap. In Python:
  `load_conversations()` and `analyze_conversations()`, returning a
  `ConversationSetReport`.

## [0.8.0] - 2026-12-02

### Fixed

- Gemma 4 works with transformers 5.15 and later again, and the
  `transformers<5.15` limit from 0.7.1 is lifted (`>=5.2,<6`). The adapter
  reads per-layer attention settings from `config.per_layer_config` when
  present. It also reads video frames from the per-frame
  `video_position_ids` layout and `num_frames_per_video` that transformers
  uses from 5.19.
- The Gemma 4 KV-cache estimate is computed per layer: `global_head_dim`
  and `num_global_key_value_heads` for full-attention layers, no cache for
  KV-shared layers, and at most `sliding_window - 1` positions for sliding
  layers. It matches the bytes in transformers' `DynamicCache` exactly
  (measured for E2B, E4B, 26B-A4B, and 31B layouts on transformers 5.14.1
  and 5.24.1). Earlier versions overestimated every checkpoint. Per position
  in short contexts, E4B was 86,016 bytes and is now 57,344 (bf16); at
  128k tokens, 31B was 120 GiB and is now 10.8 GiB.
- Correction to the 0.7.1 notes: they said the old Gemma 4 estimate could be
  too high or too low. For all official checkpoints it was too high, so
  0.7.0's "upper bound" was correct, but loose.

### Changed

- `kv_cache_bytes_per_token` is the average over the analysed context, which
  differs from the per-layer rate only for models with sliding windows or
  shared KV (Gemma 4). `kv_cache_bytes_by_kind()` splits `kv_cache_bytes` in
  proportion to token counts. This gives the same numbers as before for every
  other model.
- Adapters can override `_kv_cache_bytes(total_tokens, dtype)` for estimates
  that are not linear in the context length.

## [0.7.1] - 2026-12-01

### Fixed

- Limit `transformers` to `<5.15`, the tested range. With 0.7.0, a fresh
  install resolves transformers 5.24, where every Gemma 4 analysis fails
  (from 5.15, `config.head_dim` is a per-layer attribute) and Gemma 4 video
  fails (from 5.19, `video_position_ids` is returned per frame). Other models
  and the newer torch 2.15 and librosa 1.0 pass the full test suite.

### Known issues

- The Gemma 4 KV-cache estimate uses `head_dim` (256) for every layer. Gemma 4
  full-attention layers use `global_head_dim` (512), E2B and E4B share KV caches
  between some layers, and sliding-window layers keep only the last
  `sliding_window` tokens. The estimate can therefore be too high or too low;
  0.7.0 incorrectly described it as an upper bound. A fix is planned.

## [0.7.0] - 2026-11-30

First release published to PyPI.

### Changed: token counts

Several video counts are corrected and differ from 0.6.0 for the same input.
Compare old and new reports with care.

| Model | Input (25.1 s sample video) | 0.6.0 | 0.7.0 |
|---|---|---|---|
| Nemotron 3 Nano Omni FP8 | video tokens | 26,163 | 13,056 (51 frames × 256) |
| Qwen3-Omni | video tokens | 134,848 | 11,200 |
| MiniCPM-o 4.5 | video tokens / frames | 1,600 / 25 | 1,664 / 26 |

- **Nemotron:** the FP8 tokenizer has no single `<video>` token, so the
  processor output is not the layout the model expects. The adapter rebuilds
  each frame as 256 positions of `config.video_context_token_id` and adds a
  warning. Frame timestamps now use the sampling rate (the last frame of the
  sample was stamped "2.09 seconds"; it is now "25.00 seconds").
- **Qwen3-Omni:** video is sampled at 2 fps like the model card's
  `qwen-omni-utils` pipeline. Before, every source frame was kept.
- **MiniCPM-o 4.5:** frames are sampled like `minicpmo-utils` 1.0.6: one per
  started second, and at most 64 frames, spread evenly, for videos longer than
  64 s (a 10-minute video counted 600 frames before). `use_image_id=False`
  when video is present, as in the model card's video example.

### Added

- **Detailed reports:** `TokenReport.spans` maps every position to text,
  image, video, audio, or template, with its input item and decoded text.
  `TokenReport.media` gives per-item details: file properties, processor
  details such as patch grids, frames, and tiles, and template overhead.
  Also: `metadata`, `assumptions`, `warnings`, `tokens_by_kind()`,
  `token_shares()`, and `kv_cache_bytes_by_kind()`.
- **Export:** `to_json()` (with a schema version), `spans_csv()`,
  `segments_csv()`.
- **Terminal view:** `report.show()` prints a summary, composition bar, item
  table, token map, and optionally template spans. It is readable without
  colour.
- **HTML report:** `report.save_html(path)` writes one self-contained page:
  composition, an interactive token map, items, template spans, light and dark
  themes, table views, and JSON download. Media is embedded only with
  `embed_media=True`.
- **Command line:** `mllm-tokens analyze MODEL CONTENT...` and
  `mllm-tokens compare CONTENT... -m MODEL -m MODEL`, with table, JSON, HTML,
  and CSV output.
- **Nemotron Efficient Video Sampling:** reports `tokens_after_evs`, the video
  tokens the model keeps after pruning. Totals and KV-cache estimates still
  count tokens before EVS.

### Fixed

- Adapters are chosen from `config.model_type`, with the model ID as a
  fallback, so local paths and renamed fine-tunes work. MiniCPM-o checkpoints
  other than 4.5 are rejected instead of being analysed with the 4.5 adapter.
- Gemma 4 audio support is read from `config.audio_config` instead of the
  model ID. It is set for E2B, E4B, and 12B, and null for 26B-A4B and 31B.

### Dependencies

- `torch==2.13` is relaxed to `torch>=2.13`, and `librosa==0.11.0` to
  `librosa>=0.11.0`.
- MiniCPM-o video decoding uses PyAV instead of the `ffmpeg` executable.

## Earlier versions

Versions 0.2.0 to 0.6.0 were tagged on GitHub without a changelog; see the
[tags](https://github.com/Rafkat/mllm-token-visualiser/tags).
