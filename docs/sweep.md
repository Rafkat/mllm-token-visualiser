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

Video tokens with defaults (1280×720 at 24 fps; frames sampled in parentheses; processor and config files only, transformers 5.26.0):

| Duration | Qwen3-VL-8B | Qwen3-Omni | Gemma 4 E4B | Gemma 4 12B | MiniCPM-o 4.5 | Nemotron 3 Nano Omni |
|---|---|---|---|---|---|---|
| 5 s | 3,600 (10) | 3,600 (10) | 2,112 (32) | 2,112 (32) | 320 (5) | 2,560 (10) |
| 30 s | 11,700 (60) | 21,600 (60) | 2,112 (32) | 2,112 (32) | 1,920 (30) | 15,360 (60) |
| 120 s | 10,920 (240) | 86,400 (240) | 2,112 (32) | 2,112 (32) | 4,096 (64) | 61,440 (240) |

Qwen3-VL samples more frames for longer videos (360 tokens per frame on short clips at this resolution) but stops growing at about 12,000 tokens, while Qwen3-Omni grows linearly. Gemma 4 always samples 32 frames, and MiniCPM-o caps at 64. For audio, Gemma 4 E4B stops at 750 tokens (30 s), while the 12B processor keeps adding 25 tokens per second.
