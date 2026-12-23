# Supported models

[Documentation index](README.md) · [Project README](../README.md)

Model families, how each one's processor is used, and worked examples. Counts are checked against each model's real processor (processor and config files only, no weights).

## Model families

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

MiniCPM-o 4.5 video frames are sampled the way `minicpmo-utils` 1.0.6 (`get_video_frame_audio_segments`, used by the model card) does it: one frame per started second (`ceil(duration)` frames), or 64 uniformly spaced frames for videos longer than 64 seconds. Each frame is one image with `max_slice_nums=1`, and `use_image_id=False` when the conversation contains video. Frames are decoded with PyAV, so this path does not need the `ffmpeg` executable. The `stack_frames` high-refresh mode is not modelled; instead of the `MAX_NUM_FRAMES` environment override, use `--num-frames` or `--video-fps` (see [Video sampling](#video-sampling---num-frames---video-fps)).

The Nemotron adapter has been checked against the processor of
`nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8` (revision `0acd4b1c`).
Other precision variants may use different revisions of the remote processor
and have not yet been validated.
Nemotron 3 Nano Omni currently supports one video per request. Video files are sampled with PyAV before being passed to the model processor.

This project is still pre-`1.0`; its public API and report schema may evolve.

Three real-time interaction models are fine-tunes that keep their base model's processor and config, so their prompts are counted by the base model's adapter (checked on the sample files: the same image, video, and audio counts as the base model):

- JoyAI-VL-Interaction (`jdopensource/JoyAI-VL-Interaction`, `qwen3_vl`): 192 image and 11,200 video tokens, as Qwen3-VL. Its live system ([GitHub](https://github.com/jd-opensource/JoyAI-VL-Interaction), `services/webinfer/live_adapter.py`) sends a new request about once a second with the frames of the current chunk (100 frames in its start script, at most 262,144 pixels each) and text summaries of earlier ones, and the model answers with a silence, response, or delegate signal. `mllm-tokens live` simulates that loop ([Streaming](streaming.md#joyai-vl-interactions-request-loop-live)); `analyze` counts any one request you write out.
- DuplexOmni (`MuyeHuang/DuplexOmni`, `qwen3_omni_moe`): 192 image, 11,200 video, and 325 audio tokens, as Qwen3-Omni. Its duplex serving stack ([GitHub](https://github.com/MuyeHuang/DuplexOmni)) is not modelled.
- Sage-Interaction (`internlm/Sage-Interaction`, MiniCPM-o 4.5 architecture, `--trust-remote-code`): 64 image, 1,664 video, and 250 audio tokens, as MiniCPM-o 4.5. Its duplex code is MiniCPM-o 4.5's (its `modeling_minicpmo.py` differs only in how audio embeddings are placed and the `use_tts_template` default; it adds a `<|delegate|>` token), so `mllm-tokens stream internlm/Sage-Interaction --seconds 60` gives the same timeline: 79 tokens per listening second and 98 per speaking second ([Streaming](streaming.md)).

## Video sampling (`--num-frames`, `--video-fps`)

By default each model's video is sampled the way its processor (or its model card's pipeline) does it. `--num-frames N` requests N frames and `--video-fps F` samples F frames per second instead; they are mutually exclusive and available on `analyze`, `compare`, `conversations`, `turns`, `sweep`, `memory`, and `fit` (in Python: `Analyzer.from_pretrained(model, options={"num_frames": N})` or `{"video_fps": F}`). The report records the setting and warns that the model may not have been trained with it: the counts are exact for that input, but whether the model still understands it is not something the processor can tell.

Each adapter passes the setting the way its processor takes it. Checked on the real processors with a 60 s, 4 fps video (240 source frames), transformers 5.26.0:

| Model | Default sampling | `--num-frames` | `--video-fps` | Notes |
|---|---|---|---|---|
| Gemma 4 | 32 frames at any length | ✅ (16 → 1,210 tokens, 200 → 15,010) | — ignored with a warning | The processor's fixed `num_frames=32` overrides any rate, so only a count can be set. A video needs at least as many frames as asked for. |
| Qwen3-VL, Qwen3.5, Qwen4 | 2 fps, 4 to 768 frames | ✅ (the default `fps=2` is cleared) | ✅ | More frames than the file has are accepted and repeat frames. The processor bounds the pixels of the whole video, so many frames are each smaller; each frame is also capped as in `qwen-vl-utils` (see [Qwen frame cap](#qwen-frame-cap---no-frame-cap)). |
| Qwen3-Omni | 2 fps (the model card's pipeline; the processor alone keeps every source frame) | ✅ | ✅ | Asking for more frames than the file has is an error. |
| LFM3-Omni | 2 fps, 4 to 384 frames | ✅ | ✅ | The pixel bound keeps tokens near 12,000–13,000 however many frames. |
| WeMM-Video | 2 fps, 4 to 128 frames | ✅, at most 128 | ✅, at most 128 frames | |
| MiniCPM-o 4.5 | 1 fps, at most 64 frames (spread out beyond 64 s) | ✅ (spread evenly, no 64-frame cap) | ✅ (same 64-frame cap) | An explicit count samples at most one frame per complete tenth of a second, with at least one frame for short clips. Each frame is one 64-token image. |
| Nemotron 3 Nano Omni | 2 fps, at most 256 frames | ✅ (spread evenly, repeated when the file has fewer) | ✅ (same 256-frame cap) | Frames are sampled by the adapter; the processor stamps them with the matching rate. |

Processors that pair frames (the Qwen family, LFM3-Omni, WeMM-Video) round the count to an even number: 1 fps over a 25 s clip gives 26 frames with Qwen3-VL and 24 with Qwen3-Omni and WeMM-Video. To see how sampling changes what fits in memory, run `fit video` with and without the option ([What fits](fit.md)):

```bash
mllm-tokens analyze google/gemma-4-e4b-it examples/assets/video_sample.mp4 "Describe." --num-frames 64
mllm-tokens fit video -m Qwen/Qwen3.5-9B -m google/gemma-4-e4b-it --memory 1GiB --num-frames 128
```

In Python:

```python
from mllm_tokens import Analyzer, Message, Text, Video

analyzer = Analyzer.from_pretrained("google/gemma-4-e4b-it", options={"num_frames": 64})
report = analyzer.analyze(
    [Message.user(Video("examples/assets/video_sample.mp4"), Text("Describe."))]
)
print(report.video_tokens, report.media[0].properties["frames_sampled"])
print(report.warnings)  # notes that the sampling is not the model's default
```

### Qwen frame cap (`--no-frame-cap`)

Qwen3-VL's video processor (also used by Qwen3.5, Qwen4, and JoyAI-VL-Interaction) gives a video's whole pixel budget, `size.longest_edge` = 25,165,824 pixels (about 12,288 merged video positions after temporal pairing), to however many frames are sampled. Without a per-frame cap, short clips can retain near-native resolution. The reference pipeline from the model cards, `qwen-vl-utils`, caps each frame instead: at most 768 tokens per two frames, and the budget shared evenly between frames. Transformers can do the same (`cap_pixels_per_frame=True`). Without it, it warns that the capped behaviour will become the default. The adapters turn the cap on.

Checked on the real processors (transformers 5.26.0, 1280×720 at 4 fps unless noted, video tokens). The reference column is from `qwen-vl-utils`, measured for Qwen3-VL-8B on the 2 s clip and worked out from its code for the others:

| Clip | Capped (default) | `--no-frame-cap` | `qwen-vl-utils` |
|---|---:|---:|---:|
| 2 s | 1,440 | 1,760 | 1,440 |
| 10 s | 7,200 | 8,800 | 7,200 |
| 60 s | 11,400 | 11,400 | 43,200 |
| 300 s, 640×360 | 9,600 | 9,600 | 66,000 |

Qwen3-VL-8B and Qwen3.5-9B give the same video counts on these clips. At 1280×720 and 2 fps, a short clip uses 360 tokens per frame with the cap and 440 without it. The whole-video budget reduces uncapped resolution as duration grows. By 16 s the counts converge. Rounding to patch boundaries can make counts decrease even as the processor takes more frames.

`qwen-vl-utils` has a much larger total budget by default: 90% of `MODEL_SEQ_LEN` (128,000), about 115,000 tokens per video. At 1280×720 this can retain 720 tokens per frame pair well beyond 16 seconds. This package keeps the processor's budget, as `apply_chat_template` and servers that run the Hugging Face processor do. The Qwen3-Omni adapter uses its own video processor defaults and ignores the frame-cap option.

```bash
mllm-tokens analyze Qwen/Qwen3-VL-8B-Instruct examples/assets/video_sample.mp4 "Describe." --no-frame-cap
```

In Python, `Analyzer.from_pretrained("Qwen/Qwen3-VL-8B-Instruct", options={"cap_pixels_per_frame": False})`. The report then warns that short videos count more than the reference pipeline gives them. With a Transformers version whose processor has no cap, counts are uncapped and the report says so.

### Does the model still read the video?

An exact count for a processor input does not establish that the model can cope with a frame count it was not trained on. `scripts/frame_count_check.py` measures this with weights: it writes videos that show one large digit per second, asks the model to list the digits, and scores the answer by recall, the share of the digits it gives in order (the longest common subsequence over the number of digits). Run on an RTX 4070 (12 GB) with the 2B-class checkpoints, bfloat16 and greedy decoding, one video per cell, on 2026-12-10:

16 s video (16 digits):

| Model | Default | 8 frames | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|
| Qwen3-VL-2B-Instruct | 0.81 (32 frames) | 0.19 | 0.50 | 0.81 | 0.94 | 1.00 | 1.00 |
| Qwen3.5-2B | 0.75 (32) | 0.25 | 1.00 ¹ | 0.75 | 0.94 | 0.94 | 1.00 |
| LFM3-Omni-2B | 0.69 (32) | 0.19 | 0.38 | 0.69 | 0.63 | 0.81 | 0.88 |
| WeMM-Video-2B ² | 0.69 (32) | 0.25 | 0.56 | 0.69 | 1.00 | 1.00 | 1.00 (128 frames) |
| Gemma 4 E2B | 1.00 (32) | 0.50 | 1.00 | 1.00 | 0.63 | out of memory | error ³ |

¹ The answer repeated until the token limit; it holds all 16 digits in order. ² Run with transformers 5.2.0, which its remote modelling code was written for (5.26 changed a cache method it calls). ³ Gemma's processor refuses more frames than the 16 s, 8 fps file has (128).

- Of 70 attempts, 69 produced both a token count and a processor input length. All 69 matched. Three of these ran out of GPU memory during generation. The rejected Gemma 4 request for 256 frames from a 128-frame file produced neither count.
- More frames than the default helped the Qwen family, LFM3-Omni, and WeMM-Video read a short clip (up to every digit at 64 to 256 frames). Gemma 4, whose processor defaults to 32 frames, did worse at 64 (0.63): sampling it differently is counted exactly but is outside what it was trained on.
- A 64 s video with 64 digits was too hard for these 2B models at any frame count (recall 0.06 to 0.91, mostly below 0.5, and the Qwen models often looped), so it does not separate frame counts. The script's JSON lines keep each answer, the frames, the tokens, and the peak GPU memory.

These are single runs of small models on a synthetic task: they show that a non-default count can help or hurt, not by how much for a real video.

## Image resolution (`--min-pixels`, `--max-pixels`)

Qwen image processors (Qwen3-VL, Qwen3.5, Qwen4, Qwen3-Omni, and the models built on them) resize each image so its pixel count, width × height, falls in a range. Then they round each side to a multiple of 32 (16 px patches, 2×2 merged into one token). The model cards set this range with `min_pixels` and `max_pixels`. `--min-pixels N` and `--max-pixels N` do the same (in Python, `options={"max_pixels": N}`). A bound you leave out keeps the processor's value. They change images only: the adapters pass them as the image processor's `size` in `images_kwargs`, so video frames keep their own budget (see [Qwen frame cap](#qwen-frame-cap---no-frame-cap)). When images are resized with them, the report warns that the model may behave differently at that resolution.

The 387×516 sample image with Qwen3-VL-8B (transformers 5.26.0):

| Setting | Resized to | Image tokens |
|---|---|---:|
| default | 384×512 | 192 |
| `--max-pixels 100000` | 256×352 | 88 |
| `--min-pixels 4000000` | 1760×2336 | 4,015 |

Other families size images differently and ignore these options with a warning. Gemma 4 has a fixed token budget per image, MiniCPM-o slices images (`--max-slice-nums`), and Nemotron uses tiles. LFM3-Omni and WeMM-Video have their checkpoints' own image processors and do not take the options yet.

```bash
mllm-tokens analyze Qwen/Qwen3-VL-8B-Instruct examples/assets/image_sample.jpg "Describe." --max-pixels 100000
mllm-tokens sweep image -m Qwen/Qwen3-VL-8B-Instruct --sizes 640x480,1920x1080 --max-pixels 262144
```

```python
from mllm_tokens import Analyzer, Image, Message, Text

analyzer = Analyzer.from_pretrained(
    "Qwen/Qwen3-VL-8B-Instruct", options={"max_pixels": 100_000}
)
report = analyzer.analyze(
    [Message.user(Image("examples/assets/image_sample.jpg"), Text("Describe."))]
)
print(report.image_tokens, report.media[0].properties)
print(report.warnings)  # notes the non-default resolution
```

## Video soundtrack (`--soundtrack`)

By default a video is counted without its audio track. `--soundtrack` counts the track too, the way each omni model's processor puts it next to the frames. It is available on the same commands as the sampling options (in Python: `options={"soundtrack": True}`). The soundtrack is a second media entry for the video: an `audio` entry with the video's path and `"soundtrack": true` in its properties, so audio totals include it and the video's own count is unchanged. A video without an audio track is counted without one, with a warning. Models that cannot take a soundtrack ignore the option with a warning.

Checked on the real processors with the 25 s sample video plus an audio track (transformers 5.26.0):

| Model | Video | Soundtrack | How the processor places it |
|---|---|---|---|
| Qwen3-Omni | 11,200 | 326 | Interleaved with the frames by time inside one `<\|audio_start\|>…<\|audio_end\|>` block (`load_audio_from_video`). |
| LFM3-Omni | 11,200 | 314 | After each frame group (`use_audio_in_video`). Every video in the prompt needs a track. |
| WeMM-Video | 11,200 | 300 | Each second's audio inside that second's frame group (`use_audio_in_video` per video). The Whisper encoder pads each clip to 30 s windows, so a 6 s soundtrack also costs 300 tokens. |
| MiniCPM-o 4.5 | 1,664 | 251 | The model card's omni chat: the audio is cut at the frame times and each frame is followed by its piece; items are joined without separators (`omni_mode=True`) and image ids keep the processor default. |

For a video with a soundtrack, the video entry owns shared template overhead. Its audio entry counts audio placeholders separately.

For Qwen3-Omni and DuplexOmni, the processor pads the audio clips in a prompt together. The active feature mask for a short clip can change when a longer clip is present. Analyse the complete prompt when budgeting for multiple clips.

The Qwen3-Omni adapter decodes audio with PyAV and passes the samples to the processor. Decoder builds can differ in how they handle AAC padding. In the [mixed-audio test](../tests/integration/test_real_processors.py), a 6 s soundtrack alongside a 25 s audio clip produced 96,256 samples and 79 audio tokens with PyAV 18.0.0. With PyAV 19.1.0 it produced 96,000 samples and 78 tokens. Record the PyAV and FFmpeg versions when comparing counts.

`fit video` and `sweep video` with `--soundtrack` give their synthetic videos a quiet tone as an audio track.

In Python (the first lines write a 6 s test video with a 440 Hz tone as its audio track):

```python
from mllm_tokens import Analyzer, Message, Text, Video
from mllm_tokens.sweep import make_video

make_video("video-with-sound.mp4", 6, 320, 240, 8, soundtrack=True)

analyzer = Analyzer.from_pretrained(
    "Qwen/Qwen3-Omni-30B-A3B-Instruct", options={"soundtrack": True}
)
report = analyzer.analyze(
    [Message.user(Video("video-with-sound.mp4"), Text("Describe."))]
)
video, soundtrack = report.media
print(video.tokens, soundtrack.tokens, soundtrack.properties["soundtrack"])
```

From the command line, with that file:

```bash
mllm-tokens analyze LiquidAI/LFM3-Omni-2B video-with-sound.mp4 "Describe." \
  --soundtrack --trust-remote-code
mllm-tokens fit video -m Qwen/Qwen3-Omni-30B-A3B-Instruct --memory 4GiB --soundtrack
```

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

Qwen3-Omni videos are sampled at 2 fps, as in the model card's `qwen-omni-utils` pipeline, unless `--num-frames` or `--video-fps` is given. The processor's own default keeps every source frame (about 12× more tokens for a 24 fps clip, enough to exceed the context window); the per-frame pixel limits of `qwen-omni-utils` are not replicated.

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
The Nemotron adapter uses PyAV to sample video frames at 2 fps (up to 256 frames; `--num-frames` and `--video-fps` change this) and passes them to the model processor with the sampling rate, so frame timestamps in the prompt are correct. The current processor integration supports one video per request.

Video placeholders need care with this checkpoint. Its tokenizer has no single `<video>` token, so the processor's output splits every frame placeholder into text fragments that the model never matches: the model scatters video embeddings into positions equal to `config.video_context_token_id`. The adapter rebuilds each frame as `num_image_token` (256) positions of that ID, which is the layout the model expects, and reports this as a warning. `video_tokens` is therefore 256 per sampled frame.

The model also applies Efficient Video Sampling (EVS) after the vision encoder and drops a fixed share of video tokens (`config.video_pruning_rate`, 0.7 for this checkpoint). The retained count is deterministic and is reported as `media[i].properties["tokens_after_evs"]`; `total_tokens` and the KV-cache estimate count video tokens before EVS.
NemotronH combines Mamba-2, attention, and MoE layers. Its KV-cache estimate includes only layers marked as attention layers in hybrid_override_pattern; recurrent Mamba state is not included.
