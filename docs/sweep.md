# Token growth (`sweep`)

[Documentation index](README.md) · [Project README](../README.md)

How tokens and KV cache grow with image size or video and audio duration.

`mllm-tokens sweep` shows how tokens and the KV-cache estimate grow with image size or with video or audio duration. It generates synthetic inputs, so no media files are needed. Processors size their output from dimensions, duration, and frame rate, not content, so the counts match real files of the same shape. Content-dependent pruning, such as Nemotron's Efficient Video Sampling, is not reflected.

```bash
mllm-tokens sweep image -m Qwen/Qwen3-VL-8B-Instruct -m google/gemma-4-e4b-it --sizes 512x512,1024x1024,1920x1080
mllm-tokens sweep video -m Qwen/Qwen3-Omni-30B-A3B-Instruct -m google/gemma-4-e4b-it \
  --seconds 5,10,30,60,120 --video-size 1280x720 --fps 24 -o video.html
mllm-tokens sweep audio -m google/gemma-4-e4b-it -m openbmb/MiniCPM-o-4_5 --trust-remote-code -f csv
```

Formats are `table` (default), `json`, `csv`, and `html` (line charts of tokens and KV cache with hover details and a table view), or inferred from `-o`. A model that cannot take the modality gets error points and the others continue. In Python, `sweep` returns a `SweepResult` with the same exports:

```python
from mllm_tokens.sweep import sweep

result = sweep(["Qwen/Qwen3-VL-8B-Instruct"], "video", seconds=[5, 30, 120])
for point in result.points:
    print(point.label, point.frames, point.media_tokens, point.total_tokens)
result.save_html("video.html")  # or result.to_json(), result.to_csv()
```

## What changes as the video gets longer?

```bash
mllm-tokens sweep video -m Qwen/Qwen3-VL-2B-Instruct --seconds 16,17,18 --video-size 1280x720 --fps 4 -o detail.html
```

Use the **Video detail** chart to switch between processed pixels per frame, effective fps and video tokens per frame. Hover over the chart or use the arrow keys to inspect a duration. The terminal and HTML highlight the first observed drop in each model's frame area or sampling rate. Missing measurements are skipped. A drop can reflect rounding, padding or a frame limit. The sweep cannot tell whether the model missed an event.

| Duration | Source | Processed | Frames | Effective fps | Video tokens/frame | Video tokens |
|---|---|---|---:|---:|---:|---:|
| 16 s | 1280×720 | 1152×640 | 32 | 2 | 360 | 11,520 |
| 17 s | 1280×720 | 1120×640 | 34 | 2 | 350 | 11,900 |
| 18 s | 1280×720 | 1088×608 | 36 | 2 | 323 | 11,628 |

With Transformers 5.26.0 the processor shrinks each frame to share a pixel budget across the video. At 18 s the frame area drops enough to offset the two extra frames. See [bounded fit searches](fit.md#when-a-longer-video-uses-fewer-tokens).

Python, JSON and video CSV expose `processed_width`, `processed_height`, `effective_fps` and `tokens_per_frame`. Source dimensions remain in `width` and `height`. Unknown processed sizes stay empty when the adapter lacks a reliable grid. Effective fps divides the processed frame count by the encoded duration, which can differ slightly from the requested duration for fractional seconds. Repeated or padded frames can count more than once. Video tokens per frame average across temporal groups and exclude audio and template tokens. Use `result.video_changes()` for the first observed drops.

Video tokens with defaults (1280×720 at 24 fps; frames sampled in parentheses; processor and config files only, transformers 5.26.0):

| Duration | Qwen3-VL-8B | Qwen3-Omni | Gemma 4 E4B | Gemma 4 12B | MiniCPM-o 4.5 | Nemotron 3 Nano Omni |
|---|---|---|---|---|---|---|
| 5 s | 3,600 (10) | 3,600 (10) | 2,112 (32) | 2,112 (32) | 320 (5) | 2,560 (10) |
| 30 s | 11,700 (60) | 21,600 (60) | 2,112 (32) | 2,112 (32) | 1,920 (30) | 15,360 (60) |
| 120 s | 10,920 (240) | 86,400 (240) | 2,112 (32) | 2,112 (32) | 4,096 (64) | 61,440 (240) |

Qwen3-VL samples more frames for longer videos (360 tokens per frame on short clips at this resolution) but stops growing at about 12,000 tokens, while Qwen3-Omni grows linearly. Gemma 4 always samples 32 frames, and MiniCPM-o caps at 64. For audio, Gemma 4 E4B stops at 750 tokens (30 s), while the 12B processor keeps adding 25 tokens per second.
