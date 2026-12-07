# MLLM Token Visualiser

> Measure how text, images, video, and audio expand into model context—and estimate their memory cost before inference.

`mllm-token-visualiser` is a Python library for analysing tokenised multimodal inputs without loading complete model weights. It exposes one typed, model-independent API while keeping processor-specific behaviour inside adapters.

The library distinguishes user text, modality positions, chat-template overhead, and padding instead of treating every special token as removable noise.

## Features

- Counts total, text, image, video, audio, and template tokens.
- Uses each model family's processor and chat template.
- Preserves interleaved multimodal content order.
- Reports tokens per message and statistics across many conversations.
- Excludes padding through the attention mask.
- Estimates `input_ids` memory and decoder KV-cache memory.
- Loads processor/configuration metadata rather than full model weights.
- Provides an adapter interface for adding further model families.

## Supported models

| Model family | Text | Image | Video | Audio | Status |
|---|:---:|:---:|:---:|:---:|---|
| Qwen3-VL | ✅ | ✅ | ✅ | — | Implemented |
| Qwen3-Omni | ✅ | ✅ | ✅ | ✅ | Implemented |
| Qwen3.5 / 3.6 / 3.8 | ✅ | ✅ | ✅ | — | Implemented |
| Qwen4 (and Qwen3.8-Flash-Next) | ✅ | ✅ | ✅ | — | Implemented (Transformers 5.26+, remote code) |
| MiniCPM-o 4.5 | ✅ | ✅ | ✅ | ✅ | Implemented |
| Gemma 4 | ✅ | ✅ | Checkpoint-dependent | Checkpoint-dependent | Implemented |
| NVIDIA Nemotron 3 Nano Omni FP8 | ✅ | ✅ | ✅ | ✅ | Implemented |
| LiquidAI LFM3-Omni | ✅ | ✅ | ✅ | ✅ | Implemented (remote code) |
| Tencent WeMM-Video (2B, 4B, 9B, 35B-A3B) | ✅ | ✅ | ✅ | ✅ | Implemented (remote code) |

Qwen3.5, 3.6, and 3.8 (`model_type` `qwen3_5` and `qwen3_5_moe`, 0.8B to 397B) use Qwen3-VL's processor, so images and video are counted the same way (192 image and 11,200 video tokens on the sample files, matching the processor's placeholders). Their decoders are hybrid: only every fourth layer is full attention, and the others are linear-attention (Gated DeltaNet) layers with a fixed-size state. The KV-cache estimate counts the full-attention layers only (32 KiB per token in bfloat16 for Qwen3.5-9B, where counting all 32 layers would give 128 KiB); this matches the keys and values a Transformers `DynamicCache` holds, and the fixed-size linear-attention state is not included.

Qwen4 (`qwen4`, `qwen4_moe`; 1,048,576-token context) and Qwen3.8-Flash-Next (`qwen4_exp`) need Transformers 5.26 or newer. Qwen4's processor is remote code (`--trust-remote-code`) that renders the chat in Python and needs `pip install tiktoken xgrammar`; its image and video counts match Qwen3.5's on the sample files. Their hybrid decoders use `indexed_attention` layers, which keep keys and values per position, plus an indexer that caches one compressed key per four positions: 21,120 bytes per token in bfloat16 for Qwen4-35B-A3B (10 of 40 layers). This matches the growth of a Transformers cache measured on a small model with the same layer layout; the uncompressed indexer tail of fewer than four positions is not included.

LFM3-Omni (`lfm3_omni`, LiquidAI/LFM3-Omni-2B) uses its checkpoint's processor (`--trust-remote-code`) with its defaults, as in the model card: images and video frames at native resolution with each 2×2 block of 16 px patches as one token, video at 2 fps (4 to 384 frames) without its soundtrack, and audio from 128-bin mel features. On the sample files: 192 image, 11,200 video, and 313 audio tokens, matching the processor's placeholders. The processor is loaded without its LiquidCodec audio tokenizer, which only decodes generated speech and would download 140 MiB of weights. The decoder mixes `conv` layers (fixed-size state), `sliding_attention` layers (at most `sliding_window - 1` = 255 cached positions), and `full_attention` layers; the KV-cache estimate counts the last two and matches a Transformers cache measured on a small model with the same layout.

WeMM-Video (`WeMMVideoForConditionalGeneration`) has `model_type` `qwen3_5` because its decoder is Qwen3.5's, so the adapter is chosen by `config.architectures`, which is checked before `model_type`. It uses the checkpoint's processor (`WeMMProcessor`, `--trust-remote-code`) with its defaults (video at 2 fps, 4 to 128 frames, with per-frame timestamps). Audio goes through a Whisper encoder: the processor puts a timestamp before each second of audio and pads each clip to the encoder's 30 s windows, so the 25 s sample costs 300 audio tokens (250 of audio and 50 of padding) plus 25 timestamps, counted as template tokens. On the sample files: 192 image, 11,200 video, and 300 audio tokens, matching the processor's placeholders. The KV-cache estimate is Qwen3.5's (full-attention layers only). Video is counted without its soundtrack (`use_audio_in_video=False`, the processor default).

Gemma 4 modality support depends on the selected checkpoint and its processor. The adapter can account for image, video, and audio placeholders when the checkpoint supports them. Audio support is read from `config.audio_config`, so local paths and renamed fine-tunes work: it is set for E2B, E4B, and 12B, and null for 26B-A4B and 31B. Only a config without that attribute falls back to the model ID, with a warning. The 12B checkpoint (`model_type` `gemma4_unified`) has its own adapter: its processor merges each 3×3 block of 16 px patches before the model sees them, so each valid position row is one token (on the sample files: 266 image tokens, 32 frames × 60 video tokens, and 625 audio tokens, 25 per second).

MiniCPM-o 4.5 images in a chat without video use the processor's default slicing (`max_slice_nums=9`), as `model.chat()` does in the model card's image examples: a large image is encoded as the source image plus a grid of slices, 64 tokens each (448 image tokens at 1280×720, 576 at 1920×1080, 64 for images up to about 448×448). The media properties report `slices` (the encoded pieces) and `max_slice_nums`. Versions up to 0.9.0 always used `max_slice_nums=1` and counted 64 tokens for any image.

`--max-slice-nums N` (CLI: `analyze`, `compare`, `conversations`, `turns`, `sweep`, `fit`) or `Analyzer.from_pretrained(..., options={"max_slice_nums": N})` sets the slicing limit for every image and video frame, as `model.chat(max_slice_nums=N)` does. More slices cost more tokens until the image's own size limits them (about one slice per 448×448 of area); image tokens from the real processor:

| Image | 1 | 2 | 4 | 6 | 9 (default) | 12 | 16 |
|---|---|---|---|---|---|---|---|
| 1280×720 | 64 | 192 | 256 | 448 | 448 | 448 | 448 |
| 1920×1080 | 64 | 192 | 256 | 448 | 576 | 832 | 832 |
| 3840×2160 | 64 | 192 | 256 | 448 | 576 | 832 | 1,024 |

Other models ignore the option and add a warning to the report.

MiniCPM-o 4.5 video frames are sampled the way `minicpmo-utils` 1.0.6 (`get_video_frame_audio_segments`, used by the model card) does it: one frame per started second (`ceil(duration)` frames), or 64 uniformly spaced frames for videos longer than 64 seconds. Each frame is one image with `max_slice_nums=1`, and `use_image_id=False` when the conversation contains video. Frames are decoded with PyAV, so this path does not need the `ffmpeg` executable. The `stack_frames` high-refresh mode and the `MAX_NUM_FRAMES` environment override are not modelled.

The Nemotron adapter has been checked against the processor of
`nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8` (revision `0acd4b1c`).
Other precision variants may use different revisions of the remote processor
and have not yet been validated.
Nemotron 3 Nano Omni currently supports one video per request. Video files are sampled with PyAV before being passed to the model processor.

This project is still pre-`1.0`; its public API and report schema may evolve.

## What it reports

| Metric | Meaning |
|---|---|
| `total_tokens` | All active input positions, excluding padding |
| `text_tokens` | Tokens produced by user-provided text only |
| `image_tokens` | Image positions inserted into model context |
| `video_tokens` | Video positions inserted into model context |
| `audio_tokens` | Audio positions inserted into model context |
| `template_tokens` | Roles, separators, generation prompt, and other template overhead |
| `token_id_bytes` | Memory occupied by the `input_ids` tensor |
| `kv_cache_bytes` | Estimated KV-cache memory for the analysed input |
| `kv_cache_bytes_per_token` | Estimated decoder KV-cache cost per active context position |
| `segments` | Per-content token counts with message index, content index, role, and modality |
| `spans` | The whole active sequence as contiguous runs: `text`, `image`, `video`, `audio`, or `template`, with the source item and decoded text |
| `media` | One entry per image/video/audio: tokens, interior overhead, placeholder groups, source-file metadata, and processor details |
| `metadata` | Library/Transformers versions, adapter, processor class, generation-prompt flag, and KV-cache dimensions |
| `assumptions` | The accounting and estimation assumptions that apply to this report |
| `warnings` | Problems detected during analysis, for example a span that could not be aligned |

KV-cache values are architectural estimates. They exclude model weights, encoder activations, temporary attention buffers, framework overhead, and allocator fragmentation.

## Detailed report

### Token spans

`report.spans` maps every active position to its origin, in sequence order. Spans always cover the whole active sequence exactly once:

```python
for span in report.spans:
    print(span.start, span.end, span.kind, span.content_index, repr(span.text))
```

```text
0     3     template None '<|im_start|>system\n'
3     9     text     0    'You are a helpful assistant.'
...
17    18    template None '<|vision_start|>'
18    210   image    1    None
210   211   template None '<|vision_end|>'
```

- Media spans come from the processor's placeholder positions and are exact. One item can produce several spans, for example one per video frame group.
- Template positions between the first and last placeholder of one media item, such as frame timestamps, are attributed to that item (`message_index`/`content_index` set, `kind == "template"`). The total appears as `MediaDetail.overhead_tokens`.
- Each `Text` item is located in conversation order. `exact` is `False` when its isolated tokenization does not appear verbatim because the tokenizer merged it with neighbouring template characters (for example `":"` + newline). The item is then located by its characters and the span includes the merged token.
- If spans cannot be aligned, the report still contains all counts and explains the problem in `warnings`.

### Media details

```python
for item in report.media:
    print(item.modality, item.tokens, item.overhead_tokens, item.properties)
```

Measured with `Qwen/Qwen3-VL-8B-Instruct` and Transformers 5.26.0 on `examples/assets/video_sample.mp4` (1024×432, 25.1 s, 23.976 fps):

```text
video 11200 207 {'duration_seconds': 25.108, 'grid_thw': [25, 28, 64], 'frames_sampled': 50,
                 'tokens_per_frame_group': 448, 'tokens_per_second': 446.07, ...}
```

Source properties (`width`, `height`, `duration_seconds`, `source_fps`, `sample_rate`) are read from file headers only. Processor properties depend on the model family: patch grids for Qwen, pooled patches for Gemma 4, slices and sampled frames for MiniCPM-o, and tiles and sampled frames for Nemotron.

### Terminal view

```python
report.show()  # summary, composition, items, token map, warnings, assumptions
report.show(show_template=True)  # also list decoded chat-template spans
report.show(width=80, map_rows=4)  # bar/map width in cells, map height in rows
```

Abridged output (bar shortened, one item row shown) for `Qwen/Qwen3-VL-8B-Instruct` with `examples/detailed_report.py`:

```text
Total tokens          11,636
KV cache (estimate)   1.60 GiB  (144.00 KiB per token, bfloat16)

Composition
█▓▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒··
  Kind          Tokens    Share    KV cache
  ██ text           15     0.1%    2.11 MiB
  ▓▓ image         192     1.6%   27.00 MiB
  ▒▒ video      11,200    96.2%    1.54 GiB
  ░░ audio           0     0.0%         0 B
  ·· template      232     2.0%   32.62 MiB

Input items
  Msg  Role    Item      Tokens  Share  Details
    1  user    ▒▒ video  11,200  96.2%  1024×432 → 1024×448, 25.108 s, 50 frames,
                                        grid 25×28×64, 446.07 tok/s, 224 tok/frame,
                                        +207 overhead
```

Each kind has its own colour and glyph (`█ text`, `▓ image`, `▒ video`, `░ audio`, `· template`), so the view also works without colour, for example with `NO_COLOR=1` or in logs. In the token map one cell stands for several positions and shows their majority kind; use `report.spans` or the template view for exact positions. `mllm_tokens.display.render_report()` returns the `rich` renderable for embedding in other output.

### HTML report

```python
report.save_html("report.html")  # one self-contained file, no external assets
report.save_html("report.html", embed_media=True)  # also embed image thumbnails
html = report.to_html(title="Qwen3-VL, 25 s clip")
```

The page shows the total, the KV-cache estimate, a composition bar, a token map with one lane per kind (hover, or focus it and use the arrow keys, to see each span's positions, owner, and decoded text), the input items with their media properties, the decoded template spans, and the warnings, assumptions, and run details. Every chart has a table view, the page follows the system light or dark theme (with a toggle; `?theme=dark` also works), and "Download JSON" saves `report.to_json()`.

By default the file contains no media: only counts, file names, header metadata, and decoded text and template spans. `embed_media=True` adds 240 px JPEG thumbnails of image inputs; keep it off for reports you share.

### Breakdowns and export

```python
report.tokens_by_kind()  # {'text': ..., 'image': ..., 'template': ...}
report.token_shares()  # fraction of total_tokens per kind
report.kv_cache_bytes_by_kind()  # estimated KV-cache bytes per kind

report.to_json()  # versioned JSON with derived breakdowns and field accuracy
report.segments_csv()  # one row per content item
report.spans_csv()  # one row per span
```

`to_json()` includes `schema_version` and a `field_accuracy` map that labels each count as processor-exact, tokenizer-based, derived, or estimated.

### Messages

For conversations with several messages, `report.tokens_by_message()` gives each message's tokens, share, breakdown by kind, KV-cache share, and position range:

```python
for entry in report.tokens_by_message():
    print(entry.message_index, entry.role, entry.tokens, f"{entry.share:.1%}")

report.messages_csv()  # one row per message
```

A message owns its items and the template tokens between the previous message's last item and its own last item, which are its role header and the previous end-of-turn marker. The last entry (`message_index=None`) holds the tokens after the last message's last item: its end-of-turn marker and the generation prompt. The entries add up to `total_tokens`. Content counts are exact. Where one turn ends and the next begins inside the template between two messages follows this rule, so it can be a few tokens off from the chat template's own turn boundary. Reports without spans don't split template tokens: they all go to the last entry. KV-cache bytes are split in proportion to tokens, as in `kv_cache_bytes_by_kind()`.

The terminal view and the HTML report add a Messages section when there are at least two messages. Output for `google/gemma-4-e4b-it` with `examples/assets/conversation.json` (column widths shortened):

```text
Messages
  Msg  Role                Tokens  Share  Composition               By kind                               KV cache
    0  system                  11   0.3%  █                         text 7, template 4                  246.57 KiB
    1  user                   280   8.8%  █▓·                       text 6, image 266, template 8         6.13 MiB
    2  assistant               17   0.5%  █                         text 12, template 5                 381.06 KiB
    3  user                 2,219  69.6%  █▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒···  text 7, video 1,920, template 292    48.57 MiB
    4  assistant               16   0.5%  █                         text 11, template 5                 358.65 KiB
    5  user                   638  20.0%  █░░░░░·                   text 6, audio 625, template 7        13.97 MiB
    —  after last message       5   0.2%  ·                         template 5                          112.08 KiB
Largest: message 3 (user), 2,219 tokens, 69.6% of the sequence.
```

## Why special-token filtering is not enough

An MLLM context contains more than ordinary text tokens:

```text
total context
├── user text
├── image / video / audio positions
└── template overhead
    ├── role markers
    ├── separators and newlines
    └── optional generation prompt
```

Removing every special token would also remove genuine modality positions, while template fragments such as role text or newlines may remain. The library instead combines the original structured input with the final processor output.

## Requirements

- Python `>=3.11,<3.15`
- PyTorch 2.13 or later
- Transformers `>=5.2,<6`
- PyAV 18 or later for Nemotron and MiniCPM-o video decoding
- FFmpeg shared libraries for processor paths that decode audio or video through TorchCodec

TorchAudio 2.11 supports PyTorch 2.11 and later through PyTorch's stable ABI. TorchCodec 0.16 adds support for FFmpeg 9.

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

Install the built wheel (version 0.10.0) into another uv project:

```bash
uv add ../mllm-token-visualiser/dist/mllm_token_visualiser-0.10.0-py3-none-any.whl
```

### FFmpeg and video support

TorchCodec requires an FFmpeg installation that exposes shared libraries. On macOS with Homebrew:

```bash
brew install ffmpeg
ffmpeg -version
```

Recent TorchCodec releases support FFmpeg major versions 4 through 9. The FFmpeg executable being available in `PATH` does not by itself guarantee that the operating-system dynamic loader can locate `libavutil`, `libavcodec`, and the other shared libraries.

For Qwen video processing, TorchCodec can be selected explicitly:

```bash
FORCE_QWENVL_VIDEO_READER=torchcodec \
  uv run python examples/basic_video.py
```

## Quick start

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

## Command line

Installing the package adds `mllm-tokens` (also available as `python -m mllm_tokens`). Content is given in conversation order as positional arguments: a media file path (the modality comes from its extension), `image:PATH`, `video:PATH`, `audio:PATH`, `text:TEXT`, or any other text. The arguments `system:`, `user:`, and `assistant:` start a new message; content before the first of them is a user message. A whole conversation can instead come from a JSON file with `--messages` (see `examples/assets/conversation.json`): a list of `{"role": ..., "content": ...}` where content is a string or a list of `{"type": "text", "text": ...}` and `{"type": "image" | "video" | "audio", "path": ...}` items, with relative paths resolved against the file's directory.

```bash
# Terminal view (add --show-template to list decoded template spans)
mllm-tokens analyze Qwen/Qwen3-VL-8B-Instruct examples/assets/image_sample.jpg "What is this?"

# Other formats: --format json|html|spans-csv|segments-csv, or inferred from -o
mllm-tokens analyze Qwen/Qwen3-VL-8B-Instruct clip.mp4 "Describe." -o report.html
mllm-tokens analyze google/gemma-4-e4b-it --system "Be brief." photo.png "Caption it." -f json

# Several messages: role markers, or a JSON conversation (-f messages-csv for one row per message)
mllm-tokens analyze google/gemma-4-e4b-it photo.png "What is it?" assistant: "A cat." user: "Which breed?"
mllm-tokens analyze google/gemma-4-e4b-it --messages examples/assets/conversation.json

# Same input, several models (table, --format json, or --format csv)
mllm-tokens compare examples/assets/video_sample.mp4 "Describe the video." \
  -m Qwen/Qwen3-VL-8B-Instruct -m google/gemma-4-e4b-it \
  -m nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8 --trust-remote-code
```

Other options: `--trust-remote-code` (MiniCPM-o and Nemotron processors), `--kv-dtype`, `--no-generation-prompt`, and `--embed-media` for HTML. With several messages, `compare` adds a "Tokens per message" table and marks each model's largest message with `*`. In `compare`, a model that fails (for example, one that does not accept the given modality) is shown as an error row and the others are still compared.

Output of the `compare` command above with the 25 s sample video (processor and config files only, transformers 5.26.0):

```text
Tokens by kind
 Model                                               Total  Text   Video  Template  KV cache (est.)  Warnings
 Qwen/Qwen3-VL-8B-Instruct                          11,427     4  11,200       223         1.57 GiB         0
 google/gemma-4-e4b-it                               2,220     4   1,920       296        54.65 MiB         0
 nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8  13,971     5  13,056       910        81.86 MiB       ⚠ 1
```

Nemotron's warning explains how its video placeholders are rebuilt (see the Nemotron section); of its 13,056 video tokens, 3,916 remain after Efficient Video Sampling.

## Token growth (what-if curves)

`mllm-tokens sweep` shows how tokens and the KV-cache estimate grow with image size or with video or audio duration. It generates synthetic inputs, so no media files are needed. Processors size their output from dimensions, duration, and frame rate, not content, so the counts match real files of the same shape. Content-dependent pruning, such as Nemotron's Efficient Video Sampling, is not reflected.

```bash
mllm-tokens sweep image -m Qwen/Qwen3-VL-8B-Instruct -m google/gemma-4-e4b-it --sizes 512x512,1024x1024,1920x1080
mllm-tokens sweep video -m Qwen/Qwen3-Omni-30B-A3B-Instruct -m google/gemma-4-e4b-it \
  --seconds 5,10,30,60,120 --video-size 1280x720 --fps 24 -o video.html
mllm-tokens sweep audio -m google/gemma-4-e4b-it -m openbmb/MiniCPM-o-4_5 --trust-remote-code -f csv
```

Formats are `table` (default), `json`, `csv`, and `html` (line charts of tokens and KV cache with hover details and a table view), or inferred from `-o`. A model that cannot take the modality gets error points and the others continue. In Python, `mllm_tokens.sweep.sweep(models, "video", seconds=[...])` returns a `SweepResult` with the same exports.

Video tokens with defaults (1280×720 at 24 fps; frames sampled in parentheses; processor and config files only, transformers 5.26.0):

| Duration | Qwen3-VL-8B | Qwen3-Omni | Gemma 4 E4B | Gemma 4 12B | MiniCPM-o 4.5 | Nemotron 3 Nano Omni |
|---|---|---|---|---|---|---|
| 5 s | 4,400 (10) | 3,600 (10) | 2,112 (32) | 2,112 (32) | 320 (5) | 2,560 (10) |
| 30 s | 11,700 (60) | 21,600 (60) | 2,112 (32) | 2,112 (32) | 1,920 (30) | 15,360 (60) |
| 120 s | 10,920 (240) | 86,400 (240) | 2,112 (32) | 2,112 (32) | 4,096 (64) | 61,440 (240) |

Qwen3-VL samples more frames for longer videos but stops growing at about 12,000 tokens, while Qwen3-Omni grows linearly. Gemma 4 always samples 32 frames, and MiniCPM-o caps at 64. For audio, Gemma 4 E4B stops at 750 tokens (30 s), while the 12B processor keeps adding 25 tokens per second.

## What fits (context and memory budgets)

`mllm-tokens fit` works backwards from `sweep`: it finds the most images of one size in one prompt, or the most seconds of video or audio, that fit a budget.

```bash
mllm-tokens fit image -m Qwen/Qwen3-Omni-30B-A3B-Instruct --reserve 1024     # images of 1280×720 within the context
mllm-tokens fit video -m google/gemma-4-e4b-it -m Qwen/Qwen3-VL-8B-Instruct --memory 1GiB
mllm-tokens fit audio -m openbmb/MiniCPM-o-4_5 --trust-remote-code --memory 1GiB -f json
```

The budget is the smallest of the model's context length (or `--context`) and the most tokens whose KV cache fits in `--memory` (for example `8GiB` or `500MB`), minus `--reserve` tokens kept free for the answer. The memory limit follows the model's layer layout (`Analyzer.kv_cache_bytes(tokens)`): sliding-window layers stop growing at their window, so Gemma 4 and LFM3-Omni hold more tokens per GiB in a long prompt than in a short one. Every count is an exact analysis of a synthetic input (`--size`, `--video-size`, and `--fps` set its shape; the synthetic video is 4 fps by default, above the sampling rate of the supported models). Images grow linearly, so a guess from one and two images is checked at the guess and one more; durations double from 1 s and are then bisected to the second. Inputs too short for a processor are skipped (Gemma 4 needs at least 32 video frames). A `+` means the search limit (`--max`: 1,024 images or 3,600 s) still fits. In Python: `mllm_tokens.fit.fit(["Qwen/Qwen3-VL-8B-Instruct"], "video", memory_bytes=2**30)`.

The search assumes the prompt does not shrink as the input grows.

### Video that "fits" is not always video the model sees

For video, the table shows the frames the model's processor samples at the longest length that fits, the seconds between them, and the video tokens per frame. These matter because a model's processor decides how much of a video it takes, and many take a bounded amount whatever the length. A long video then fits in little memory only because most of it is skipped or shrunk. The output says so in a note:

```text
ⓘ google/gemma-4-e4b-it: the input stops growing by 8 s (the shortest length tried that reaches it): the model
  takes 32 frames at any longer length, so the rest is skipped, not held in memory. At 3,600 s that is one frame every 112 s.
ⓘ Qwen/Qwen3.5-9B: frames get smaller as the video grows: 440 tokens per frame at 1 s, 14 at 3,600 s, as the
  processor bounds the pixels of the whole video.
```

### Every adapter with a 1 GiB KV cache

```bash
mllm-tokens fit video --memory 1GiB --trust-remote-code -m google/gemma-4-e4b-it -m Qwen/Qwen3.5-9B ...  # and so on for each model
```

1280×720 synthetic inputs, a 1 GiB KV-cache budget (bfloat16), no reserve, the search limit at 3,600 s; processor and config files only, transformers 5.26.0. "Budget" is the most tokens whose KV cache fits in 1 GiB; in every case it is below the model's context, so memory is the limit.

**Video** (each model's default sampling, without the soundtrack):

| Model | Budget (tokens) | Fits | Frames sampled | One frame every | Tokens per frame | Prompt tokens | KV cache | Why |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Gemma 4 E4B | 64,258 | 3,600 s+ | 32 | 112 s | 66 | 2,411 | 57.6 MiB | 32 frames at any length |
| Gemma 4 12B | 45,076 | 3,600 s+ | 32 | 112 s | 66 | 2,415 | 357.4 MiB | 32 frames at any length |
| Gemma 4 31B | 2,877 | 3,600 s+ | 32 | 112 s | 66 | 2,415 | 987.9 MiB | 32 frames at any length |
| Qwen3-VL-8B | 7,281 | 8 s | 16 | 0.5 s | 440 | 7,115 | 1,000.6 MiB | memory: 2 fps at full size |
| Qwen3-Omni-30B-A3B | 10,922 | 15 s | 30 | 0.5 s | 360 | 10,813 | 1,013.7 MiB | memory: 2 fps at full size |
| Qwen3.5-9B | 32,768 | 3,600 s+ | 768 | 4.7 s | 14 | 14,870 | 464.7 MiB | pixel budget, then 768 frames |
| Qwen4-35B-A3B | 50,840 | 3,600 s+ | 768 | 4.7 s | 14 | 14,884 | 299.8 MiB | pixel budget, then 768 frames |
| MiniCPM-o 4.5 | 7,281 | 3,600 s+ | 64 | 56 s | 64 | 4,240 | 596.3 MiB | 1 fps up to 64 frames |
| Nemotron 3 Nano Omni | 174,762 | 3,600 s+ | 256 | 14 s | 256 | 70,353 | 412.2 MiB | 2 fps up to 256 frames |
| LFM3-Omni-2B | 87,168 | 3,600 s+ | 384 | 9.4 s | 30 | 13,211 | 157.3 MiB | pixel budget, then 384 frames |
| WeMM-Video-9B | 32,768 | 44 s | 88 | 0.5 s | 360 | 32,081 | 1,002.5 MiB | memory: 2 fps at full size |

Three behaviours show up:

- **A fixed number of frames.** Gemma 4 always samples 32 frames, so every length from 8 s on costs the same 2,411 tokens; an hour of video is 32 stills, one every 112 s. MiniCPM-o takes one frame per second up to 64 (from 64 s on, frames are spread out), and Nemotron two per second up to 256 (from 128 s on). Their tokens stop growing at that point, and so does the KV cache.
- **A pixel budget for the whole video.** The video processors of Qwen3.5, Qwen4, and LFM3-Omni limit the pixels of all frames together (`size.longest_edge` = 25,165,824 in their video processor configs, about 12,000 tokens). Up to about 13 s each 1280×720 frame keeps its full 440 tokens; after that the processor takes more frames (2 per second, up to 768 or 384) but shrinks each one, down to 14 tokens per frame for Qwen3.5 at an hour (about 1/30 of the pixels of a frame in a short clip). The video tokens stay near 11,000 at any length. Qwen3-VL has the same pixel budget in its config, but its larger KV cache per token runs out of memory first, at 8 s.
- **Growth until the memory runs out.** Qwen3-VL, Qwen3-Omni, and WeMM-Video keep 2 frames per second at full size within this budget, so their limit is a real length: 8 s, 15 s, and 44 s. WeMM's pixel budget is four times larger (100,663,296), so it would keep full-size frames up to about a minute.

So "3,600 s+" answers "will an hour of video run out of KV-cache memory?" (no), not "will the model see the hour?". To compare what the models see, read the frames and tokens per frame, or give the length you need and compare the KV cache.

**Images** (1280×720, as many as fit in one prompt):

| Model | Budget (tokens) | Tokens per image | Fits | Prompt tokens | KV cache |
|---|---:|---:|---:|---:|---:|
| Gemma 4 E4B | 64,258 | 264 | 241 images | 64,118 | 1,021.8 MiB |
| Gemma 4 12B | 45,076 | 264 | 169 images | 44,970 | 1,022.3 MiB |
| Gemma 4 31B | 2,877 | 264 | 10 images | 2,676 | 1,008.3 MiB |
| Qwen3-VL-8B | 7,281 | 880 | 8 images | 7,067 | 993.8 MiB |
| Qwen3-Omni-30B-A3B | 10,922 | 880 | 12 images | 10,595 | 993.3 MiB |
| Qwen3.5-9B | 32,768 | 880 | 37 images | 32,647 | 1,020.2 MiB |
| Qwen4-35B-A3B | 50,840 | 880 | 57 images | 50,299 | 1,013.1 MiB |
| MiniCPM-o 4.5 | 7,281 | 448 | 15 images | 7,025 | 987.9 MiB |
| Nemotron 3 Nano Omni | 174,762 | 768 | 226 images | 174,266 | 1,021.1 MiB |
| LFM3-Omni-2B | 87,168 | 880 | 98 images | 86,450 | 1,015.6 MiB |
| WeMM-Video-9B | 32,768 | 880 | 37 images | 32,649 | 1,020.3 MiB |

Images have no sampling cap, so every model fills the budget. The differences come from the KV cache per token: Nemotron (6 attention layers among 52 Mamba-2 and MoE layers) and the hybrid Qwen3.5, Qwen4, and LFM3-Omni decoders keep keys and values in few layers, while Qwen3-VL and MiniCPM-o keep them in every layer.

**Audio** (models with an audio encoder):

| Model | Budget (tokens) | Audio tokens per second | Fits | Prompt tokens | KV cache | Why |
|---|---:|---:|---:|---:|---:|---|
| Gemma 4 E4B | 64,258 | 25 | 3,600 s+ | 764 | 31.9 MiB | at most 750 audio tokens (30 s) |
| Gemma 4 12B | 45,076 | 25 | 1,802 s | 45,068 | 1,023.9 MiB | memory |
| Qwen3-Omni-30B-A3B | 10,922 | 13 | 839 s | 10,920 | 1,023.8 MiB | memory |
| MiniCPM-o 4.5 | 7,281 | 10 | 726 s | 7,279 | 1,023.6 MiB | memory |
| Nemotron 3 Nano Omni | 174,762 | 12.5 | 3,600 s+ | 45,021 | 263.8 MiB | search limit; the memory holds about 4 hours |
| LFM3-Omni-2B | 87,168 | 12.5 | 3,600 s+ | 45,016 | 530.0 MiB | search limit; the memory holds about 2 hours |
| WeMM-Video-9B | 32,768 | 10 (+1 timestamp) | 1,770 s | 32,537 | 1,016.8 MiB | memory |

Gemma 4 E4B's processor stops at 750 audio tokens, so longer audio is cut at 30 s (the 12B processor does not cut). Gemma 4 31B, Qwen3-VL, Qwen3.5, and Qwen4 have no audio input and report an error. WeMM-Video adds one timestamp token per second of audio (counted as template) and pads each clip to 30 s windows.

## Conversation sets

`mllm-tokens conversations` analyses many conversations with one model and reports statistics across them and per message inside each one: which conversations and which messages take the most tokens, the distribution of tokens per conversation and per message, totals by role, and the average message at each position.

```bash
mllm-tokens conversations google/gemma-4-e4b-it examples/assets/conversations.jsonl
mllm-tokens conversations Qwen/Qwen3-VL-8B-Instruct chats/ -o chats.html
```

Input is one or more `.jsonl` files (one conversation per line), `.json` files (one conversation, a list of them, or `{"conversations": [...]}`), or directories of them. A conversation is a list of messages in the `--messages` format, or `{"id": ..., "messages": [...]}`; without an `id` it is named after the file (`chats:3` for the third conversation of `chats.jsonl`). Each conversation is a separate prompt with its own context: totals add the prompts up, and the summed KV cache is the memory to hold all of their caches at once. A conversation that fails is reported as an error and the rest are still analysed.

Formats are `table` (default; `--top N` limits the tables to the N largest conversations), `json`, `csv` (one row per conversation), `messages-csv` (one row per message of every conversation), and `html`: stacked bars per conversation that open into per-message bars, a conversation × message heatmap marking each conversation's largest message, the average message by position, and per-role totals, each with a table view. Output for `examples/assets/conversations.jsonl` (processor and config files only, transformers 5.26.0; column widths shortened):

```text
Conversations          5
Messages               17
Total tokens           3,900
Per conversation       median 575 · mean 780 · p90 1,614 · max 2,262
Per message            median 15 · mean 227.9 · p90 583 · max 2,217
Largest conversation   video-follow-up: 2,262 tokens (58.0% of all)
KV cache, all (est.)   137.27 MiB (bfloat16)
Prefix cache           15 of 3,900 tokens (0.4%) reused from earlier conversations; 3,885 prefilled
Common prefix          2 tokens start every conversation

Tokens per message
  Conversation             #0        #1       #2      #3      #4     #5    end
  video-follow-up    u 2,217*      a 15     u 11    a 14                     5
  transcribe           u 637*                                                5
  two-images           u 547*      a 11     u 12                             5
  image-qa               s 11    u 280*     a 17                             5
  text-only              s 10      u 15    a 38*    u 13    a 20    u 7      5

By role
  Role         Messages    Tokens    Share    Median     Mean      Max    Largest in
  system              2        21     0.5%      10.5     10.5       11        0 of 5
  user                9     3,739    95.9%        15    415.4    2,217        4 of 5
  assistant           6       115     2.9%        16     19.2       38        1 of 5
```

In Python:

```python
from mllm_tokens import Analyzer, analyze_conversations, load_conversations

analyzer = Analyzer.from_pretrained("google/gemma-4-e4b-it")
stats = analyze_conversations(analyzer, load_conversations("chats.jsonl"))
stats.conversation_tokens()  # Distribution: count, total, min, mean, median, p90, max
stats.by_role(), stats.by_position(), stats.largest_messages(5)
stats.conversations[0].messages  # MessageTokens per message
stats.messages_csv()
stats.save_html("chats.html")
```

`analyze_conversations` also accepts a dict of ID to messages or a list of message lists.

Positions are message indices, so when some conversations start with a system prompt and others do not, "message 1" is a user message in some and an assistant message in others (each position lists its roles). The "By turn" table and the HTML heatmap's "By turn" view line conversations up by turn instead: a turn starts at each user message, giving `system`, `user 1`, `assistant 1`, `user 2`, ...; several messages with one label in a conversation are added together. In Python: `stats.by_turn()`; the messages CSV has a `turn` column.

For `examples/assets/conversations.jsonl`, two conversations start with a system prompt and three do not, so by position message #0 mixes system prompts with first questions and #1 mixes questions with answers. By turn, each row holds one kind of message:

```text
By message position
  Msg    Roles                  Count    Median     Mean      Max    Largest in
   #0    system 2, user 3           5       547    684.4    2,217             3
   #1    user 2, assistant 2        4        15     80.2      280             1
   #2    assistant 2, user 2        4      14.5     19.5       38             1
   #3    assistant 1, user 1        2      13.5     13.5       14             0
   #4    assistant                  1        20       20       20             0
   #5    user                       1         7        7        7             0

By turn
  Turn           Convs    Median     Mean      Max    Largest in
  system             2      10.5     10.5       11             0
  user 1             5       547    739.2    2,217             4
  assistant 1        4        16     20.2       38             1
  user 2             3        12       12       13             0
  assistant 2        2        17       17       20             0
  user 3             1         7        7        7             0
```

The first user turn, where the media is, holds most of the tokens in four of the five conversations; follow-up questions and answers are 7 to 38 tokens. The messages CSV labels each row:

```text
conversation_id,message_index,role,turn,tokens,share,text,image,video,audio,template,kv_cache_bytes,largest
image-qa,0,system,system,11,0.035144,7,0,0,0,4,630784,False
image-qa,1,user,user 1,280,0.894569,6,266,0,0,8,16056320,True
image-qa,2,assistant,assistant 1,17,0.054313,12,0,0,0,5,974848,False
image-qa,,,,5,0.015974,0,0,0,0,5,286720,False
video-follow-up,0,user,user 1,2217,0.980106,6,0,1920,0,291,56837497,True
```

The row without a message index is the closing template and generation prompt.

### Prefix cache across conversations

Servers with automatic prefix caching (vLLM, SGLang) keep the KV cache of earlier requests. When a new prompt starts with exactly the same tokens as an earlier one, the server reuses those cached positions and prefills only the rest. Given a set of conversations, the report estimates how many tokens of each one such a server would not prefill again.

How it is calculated:

1. **Each conversation becomes one prompt**, as `analyze` builds it, and its token IDs are the cache keys. Every image is the same placeholder ID repeated, so raw IDs would make any two images of one size look identical. Media positions are therefore keyed by the file's content hash (SHA-256) and the position inside the item, as vLLM hashes multimodal inputs: a byte-identical copy of an image matches, under any file name; a different image differs from its first token.
2. **The conversations are sent one after another**, in the order given. Each one reuses its longest common prefix with *any* earlier conversation: tokens are compared from the start, and reuse stops at the first difference. Everything after that difference is prefilled again, even text that is identical further on. The first conversation reuses nothing.
3. **`--block-size N`** rounds each reuse down to whole blocks of N tokens, as vLLM reuses only complete blocks (16 tokens by default).
4. **Totals**: reused is the sum over conversations ("Reused prefix" column, `shared_prefix_tokens`); prefilled is the total minus reused; the common prefix is what every conversation starts with, such as a shared system prompt.

Example with Qwen3-VL-8B (processor and config files only, transformers 5.26.0). Four conversations share the system prompt "You are a helpful assistant."; `photo-copy.jpg` is a byte-identical copy of `examples/assets/image_sample.jpg` and `other.jpg` is a mirrored version of it (same size, different pixels). Each prompt is 219 tokens: 15 before the image, 192 image tokens, then the question and the generation prompt. `prefix-demo.jsonl` has one line per conversation in the format above, for example:

```json
{"id": "photo-copy", "messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": [{"type": "image", "path": "photo-copy.jpg"}, {"type": "text", "text": "What is in this picture?"}]}]}
```

```bash
mllm-tokens conversations Qwen/Qwen3-VL-8B-Instruct prefix-demo.jsonl
mllm-tokens conversations Qwen/Qwen3-VL-8B-Instruct prefix-demo.jsonl --block-size 16
```

| # | Conversation | Image | Question | Reused | Reused, 16-token blocks | Why |
|---|---|---|---|---|---|---|
| 1 | `photo` | `image_sample.jpg` | "What is in this picture?" | 0 | 0 | nothing cached yet |
| 2 | `photo-copy` | `photo-copy.jpg` | same | 219 | 208 | the whole prompt matches #1: same text, same image content |
| 3 | `other-image` | `other.jpg` | same | 15 | 0 | matches up to the first image token; the question after the image is prefilled again |
| 4 | `photo-new-question` | `image_sample.jpg` | "How many objects are there?" | 208 | 208 | matches #1 up to the end of the image; only the question and what follows are prefilled |
| | **Total** | | | **442 of 876 (50.5%)** | **416 (47.5%)** | common prefix: 15 tokens |

Putting what conversations share first (system prompt, reference images, few-shot examples) and what varies last is what makes reuse possible; a different image early in the prompt stops it there. In Python: `stats.prefix_sharing` (a `PrefixSharing`: `shared_tokens`, `prefilled_tokens`, `common_tokens`, `share`), `stats.conversations[i].shared_prefix_tokens`, and `analyze_conversations(..., block_size=16)`.

Checked on all five model families: with the same system prompt and question, a copy of the image reuses the whole prompt, and a different image stops reuse at the first image token (position 15 to 18, depending on the model).

The cache is assumed large enough to keep every earlier prompt; eviction, and reuse of generated tokens from earlier answers, are not modelled. The total reused does not depend on the order of the conversations.

## Turn-by-turn growth

`mllm-tokens turns` follows a chat session that keeps the KV cache between turns, message by message:

```bash
mllm-tokens turns google/gemma-4-12B-it --messages examples/assets/conversation.json -o turns.html
```

For each user or system message, it processes the conversation up to that message with the generation prompt, as a chat application sends it: the server keeps the common token prefix with its cache and prefills the rest. For each assistant message, it assumes the model generated exactly that text and the template's end-of-turn tokens after the prompt it was given, and appends them to the cache. The output shows the context and KV cache after each message, the tokens reused, prefilled, and generated at each step, and the total prefill with the cache kept compared with processing every prompt from scratch. Formats are `table`, `json`, `csv`, and `html` (charts of the context by kind, the work per step, and the KV cache, with a table view). In Python: `mllm_tokens.turns.analyze_turns(analyzer, messages)` returns a `TurnGrowth`.

Some chat templates render earlier turns differently from how the model generated them. The next prompt then differs from the cache before its end: the cache is valid only up to the first differing token, and the rest, including the earlier answer, is prefilled again. The output marks these steps and says what the cache and the new prompt hold at that position. With `examples/assets/conversation.json` (processor and config files only, transformers 5.26.0):

| Model | Final context | Prefilled, cache kept / from scratch | Cache breaks |
|---|---|---|---|
| Gemma 4 E4B | 3,186 | 3,159 / 6,014 | none |
| Gemma 4 12B | 3,190 | 3,198 / 6,026 | messages 3 and 5: the generation prompt opens an empty thought channel (`<\|channel>thought\n<channel\|>`) that earlier answers lose; 35 cached tokens dropped |
| Qwen3-VL-8B | 11,677 (message 4) | 11,650 / 11,884 | none (message 5 has audio, which Qwen3-VL does not accept) |
| Qwen3-Omni | 11,805 | 11,778 / 23,476 | none |
| Qwen3.5-9B | 11,682 (message 4) | 11,668 / 11,888 | message 3: the generation prompt opens `<think>\n`, which earlier answers lose; 19 cached tokens dropped (message 5 has audio, which Qwen3.5 does not accept) |
| Qwen4-35B-A3B | 11,696 (message 4) | 11,667 / 11,916 | none: earlier answers are rendered as generated (message 5 has audio, which Qwen4 does not accept) |
| MiniCPM-o 4.5 | 2,124 | 2,213 / 4,067 | message 5: the generation prompt's empty `<think></think>` block is dropped from earlier answers. Message 3: the adapter passes `use_image_id=False` once a video is present (the model card's video setting), which re-renders the earlier image; 116 cached tokens dropped in total |
| Nemotron 3 Nano Omni | 17,686 | 17,659 / 38,388 | none |
| LFM3-Omni-2B | 12,003 | 11,973 / 23,884 | none |
| WeMM-Video-9B | 12,162 | 12,170 / 24,054 | messages 3 and 5: like Qwen3.5, the generation prompt's `<think>` block is dropped from earlier answers; 35 cached tokens dropped |

Each step processes the whole conversation again, so long conversations with video take a while. Generated counts follow the assistant text as given; a model that writes reasoning or speech tokens generates more.

## Streaming (MiniCPM-o 4.5 full duplex)

`mllm-tokens stream` simulates the LLM KV cache of MiniCPM-o 4.5's full-duplex live mode (`model.as_duplex()`), second by second:

```bash
mllm-tokens stream --seconds 600 --speak 20-40          # 10 minutes of camera + microphone
mllm-tokens stream --seconds 600 --window basic -o stream.html
mllm-tokens stream --media examples/assets/video_sample.mp4 --window context
mllm-tokens stream --seconds 60 --text "5:What is on the table?" --speak 6-12
mllm-tokens stream --no-video --no-audio --text "0:Hi" --text "30:Tell me a story."
```

Duplex mode processes one unit per second: `<unit>`, the second's frame (`<image>`, 64 query embeddings, `</image>`, plus `<slice>` groups with `--max-slice-nums`), the second's audio embeddings, any text sent in that second (`--text SECOND:TEXT`, the duplex `text_list` input, tokenized without markers), the tokens the model generates, and `</unit>`. A listening unit generates `<|listen|>`; a speaking unit generates up to `max_new_speak_tokens_per_chunk` (20) tokens. Whether the model speaks depends on its output, so `--speak START-END` marks the seconds in which it speaks at that cap; without it the model listens throughout (the smallest growth). A stream of text alone (`--no-video --no-audio`) has a unit only in the seconds with text, as the model skips empty seconds; text sent in never moves to the `context` window's previous block, which keeps generated text only. The counts come from the model's processor (frame slicing, streaming audio chunks: 10 tokens per second) and follow `MiniCPMODuplex` in the model's `modeling_minicpmo.py`, including its sliding windows (`--window`):

- `off`, the model's default: every unit stays in the cache.
- `basic`: past 8,000 tokens (`--high`), the oldest units are dropped until the cache is at most 6,000 (`--low`). The system prompt is kept.
- `context`: past 24 units (`--max-units`), the oldest are dropped, and text they generated moves to a "previous" block of at most 500 tokens after the system prompt.

With the model card's settings (1 frame per second, `max_slice_nums=1`, the "Streaming Omni Conversation." system prompt; processor and config files only), a listening second adds 79 tokens (64 image, 10 audio, 4 markers, 1 generated) and a speaking second adds 98. Without a window, the cache reaches the model's 40,960-token context after about 8.5 minutes (second 513 of the first command above, 5.6 GiB of bfloat16 KV cache). With `basic`, it saws between 6,000 and 8,000 tokens (at most 1.11 GiB). `--ref-seconds` adds a reference voice to the system prompt (10 tokens per second), as in the model card's example. Formats are `table`, `json`, `csv`, and `html` (the cache over time with the window's watermarks and the context limit, a unit's composition, and a table view). In Python: `mllm_tokens.streaming.duplex_timeline(analyzer, seconds=600)`.

This models the LLM cache only: the audio encoder's own streaming cache and the TTS model's cache are not included, and speaking units are counted at the cap. Only MiniCPM-o 4.5 is supported: the simulation follows its own duplex code. For chat sessions with any supported model, see Turn-by-turn growth.

## Interleaved multimodal input

Content order is preserved:

```python
from mllm_tokens import Analyzer, Image, Message, Text

analyzer = Analyzer.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")

messages = [
    Message.user(
        Text("First image:"),
        Image("examples/assets/first.jpg"),
        Text("Second image:"),
        Image("examples/assets/second.jpg"),
        Text("Compare them."),
    )
]

report = analyzer.analyze(messages)
report.print_dict()
```

Typed wrappers remove ambiguity: `"cat.jpg"` could mean text or a path, whereas `Text(...)` and `Image(...)` state the intended modality.

## Video example

```python
from mllm_tokens import Analyzer, Message, Text, Video

analyzer = Analyzer.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")

messages = [
    Message.user(
        Video("examples/assets/video_sample.mp4"),
        Text("What happens in this video?"),
    )
]

report = analyzer.analyze(messages)
report.print_dict()
```

Run the repository example with:

```bash
uv run python examples/basic_video.py
```

## Qwen3-Omni example

```python
from mllm_tokens import Analyzer, Audio, Image, Message, Text

analyzer = Analyzer.from_pretrained(
    "Qwen/Qwen3-Omni-30B-A3B-Instruct",
)

messages = [
    Message.user(
        Text("Listen to the recording and inspect the image."),
        Audio("examples/assets/audio_sample.wav"),
        Image("examples/assets/image_sample.jpg"),
        Text("Describe the situation and relevant sounds."),
    )
]

report = analyzer.analyze(messages)
report.print_dict()
```

Qwen3-Omni videos are sampled at 2 fps, as in the model card's `qwen-omni-utils` pipeline. The processor's own default keeps every source frame (about 12× more tokens for a 24 fps clip, enough to exceed the context window); the per-frame pixel limits of `qwen-omni-utils` are not replicated.

The Qwen3-Omni input KV-cache estimate uses the Thinker text decoder because it maintains the autoregressive multimodal context. Talker-generation memory is separate and is not included in this input-context estimate.

## Gemma 4 example

```python
from mllm_tokens import Analyzer, Image, Message, Text

analyzer = Analyzer.from_pretrained("google/gemma-4-e4b-it")

messages = [
    Message.user(
        Image("examples/assets/image_sample.jpg"),
        Text("Describe the image and identify its most important details."),
    )
]

report = analyzer.analyze(messages)
report.print_dict()
```

The Gemma 4 adapter applies the checkpoint's native chat template, counts supported modality placeholders in the active sequence, and derives KV-cache dimensions from `config.text_config`.

## NVIDIA Nemotron example

```python
from mllm_tokens import Analyzer, Audio, Image, Message, Text, Video

analyzer = Analyzer.from_pretrained(
    "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8", trust_remote_code=True
)

messages = [
    Message.user(
        Image("examples/assets/image_sample.jpg"),
        Audio("examples/assets/audio_sample.wav"),
        Video("examples/assets/video_sample.mp4"),
        Text("Describe the image, audio, and video."),
    )
]

report = analyzer.analyze(messages)
report.print_dict()
```
The Nemotron adapter uses PyAV to sample video frames at 2 fps (up to 256 frames) and passes them to the model processor with the sampling rate, so frame timestamps in the prompt are correct. The current processor integration supports one video per request.

Video placeholders need care with this checkpoint. Its tokenizer has no single `<video>` token, so the processor's output splits every frame placeholder into text fragments that the model never matches: the model scatters video embeddings into positions equal to `config.video_context_token_id`. The adapter rebuilds each frame as `num_image_token` (256) positions of that ID, which is the layout the model expects, and reports this as a warning. `video_tokens` is therefore 256 per sampled frame.

The model also applies Efficient Video Sampling (EVS) after the vision encoder and drops a fixed share of video tokens (`config.video_pruning_rate`, 0.7 for this checkpoint). The retained count is deterministic and is reported as `media[i].properties["tokens_after_evs"]`; `total_tokens` and the KV-cache estimate count video tokens before EVS.
NemotronH combines Mamba-2, attention, and MoE layers. Its KV-cache estimate includes only layers marked as attention layers in hybrid_override_pattern; recurrent Mamba state is not included.


## Text-token accounting

Text tokens are calculated from the original `Text` objects with model special tokens disabled. They are not inferred by subtracting every special token from the final template sequence. This keeps role markers, separators, and generation prompts in `template_tokens` rather than misclassifying them as user text.

For batched tensors, modality matching is combined with `attention_mask` so padding positions do not contribute to counts.

## KV-cache estimation

For a conventional decoder transformer, the approximate cache cost per active context position is:

```text
2 × num_hidden_layers × num_key_value_heads × head_dim × dtype_bytes
```

The factor `2` represents keys and values. Query heads are not used because queries are not retained in the KV cache.

Gemma 4 layers differ, so its estimate is summed layer by layer, following `Gemma4TextAttention` and transformers' `DynamicCache`:

- Full-attention layers use `global_head_dim` (512) and, when `attention_k_eq_v` is set, `num_global_key_value_heads`.
- The last `num_kv_shared_layers` layers reuse earlier layers' keys and values and add nothing (E2B: 20 of 35, E4B: 18 of 42).
- Sliding-window layers keep at most `sliding_window - 1` positions.

This matches the bytes held by a real `DynamicCache` exactly: we checked E2B, E4B, 26B-A4B, 31B, and 12B layouts with transformers 5.14.1 and 5.26.0 (and E2B to 31B also with 5.24.1). Because the total no longer grows linearly, `kv_cache_bytes_per_token` is the average over the analysed context, and `kv_cache_bytes_by_kind()` splits the total in proportion to token counts.

## Segments

```
report = analyzer.analyze(messages)

for segment in report.segments:
    print(
        segment.message_index,
        segment.content_index,
        segment.role,
        segment.modality,
        segment.tokens,
    )
```

## Public API

```python
from mllm_tokens import (
    Analyzer,
    Audio,
    Image,
    Message,
    Text,
    Video,
    analyze,
    analyze_conversations,
    load_conversations,
    Conversation,
    ConversationSetReport,
    ConversationStats,
    Distribution,
    MediaDetail,
    MessageTokens,
    TokenReport,
    TokenSegment,
    TokenSpan,
)
```

The distribution and import names intentionally differ:

```text
distribution: mllm-token-visualiser
import:       mllm_tokens
```


In Jupyter and other notebooks, a report as the last expression of a cell shows its HTML page inline (`TokenReport`, `ConversationSetReport`, `TurnGrowth`, `StreamTimeline`, and `SweepResult` define `_repr_html_`). The page runs in an `iframe`, so its styles and scripts stay separate from the notebook's; it grows to the page's height where the notebook lets outputs run scripts and stays 720 px high otherwise.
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

## Design principles

- **Processor-aware:** count the sequence the model processor creates.
- **Content-aware:** distinguish user content from chat-template overhead.
- **Model-extensible:** isolate family-specific behaviour behind adapters.
- **Lightweight:** analyse tokenisation without loading full model weights when possible.
- **Transparent:** expose assumptions behind every memory estimate.
- **Library first:** keep the core usable from Python; a CLI can reuse it.

## Contributing

Issues and pull requests are welcome, especially for processor compatibility, new adapters, reference token-count fixtures, media-decoding portability, and more accurate memory modelling.

When adding an adapter, include processor-level tests and document the model checkpoints and Transformers versions used for validation.

## License

Licensed under the [Apache License 2.0](https://github.com/Rafkat/mllm-token-visualiser/blob/main/LICENSE.md). See the [changelog](https://github.com/Rafkat/mllm-token-visualiser/blob/main/CHANGELOG.md) for release notes.

---

Built to make multimodal context measurable before it becomes an out-of-memory error.
