# What fits (`fit`)

[Documentation index](README.md) · [Project README](../README.md)

Estimate the largest input that fits a context, KV-cache or total GPU memory budget.

`mllm-tokens fit` works backwards from `sweep`: it finds the most images of one size in one prompt, or the most seconds of video or audio, that fit a budget.

Check the warnings for each model before comparing budgets. For example, a video-only model can ignore `--soundtrack`. In JSON, `settings.options` records the requested options. Each result lists the options its adapter accepts in `accepted_options` and collects distinct `warnings` from all successful probes.

With `--gpu-memory`, use [`--gpu-margin 512MiB`](kv-cache.md#gpu-headroom) to leave room for runtime overhead. Python uses `gpu_margin_bytes`. This reduces only the GPU budget. You can also reserve a reply in tokens with `--reserve`.

```bash
mllm-tokens fit image -m Qwen/Qwen3-Omni-30B-A3B-Instruct --reserve 1024     # images of 1280×720 within the context
mllm-tokens fit video -m google/gemma-4-e4b-it -m Qwen/Qwen3-VL-8B-Instruct --memory 1GiB
mllm-tokens fit audio -m openbmb/MiniCPM-o-4_5 --trust-remote-code --memory 1GiB -f json
```

The budget is the smallest of the model's context length (or `--context`), the most tokens whose KV cache fits in `--memory` (for example `8GiB` or `500MB`), and the most tokens whose weights, KV cache, and activations fit in `--gpu-memory` (an estimate, see [Total GPU memory](kv-cache.md#total-gpu-memory-memory-fit---gpu-memory)), minus `--reserve` tokens kept free for the answer. Reserved tokens count toward context and KV cache. Only prompt tokens incur prefill activation costs. The memory limit follows the model's layer layout (`Analyzer.kv_cache_bytes(tokens)`): sliding-window layers stop growing at their window, so Gemma 4 and LFM3-Omni hold more tokens per GiB in a long prompt than in a short one. Every count is an exact analysis of a synthetic input (`--size`, `--video-size`, and `--fps` set its shape; the synthetic video is 4 fps by default, above the sampling rate of the supported models). Images grow linearly, so a guess from one and two images is checked at the guess and one more; durations double from 1 s and are then bisected to the second. Inputs too short for a processor are skipped (Gemma 4 needs at least 32 video frames). A `+` means the search limit (`--max`: 1,024 images or 3,600 s) still fits. In Python:

```python
from mllm_tokens.fit import fit

report = fit(
    ["google/gemma-4-e4b-it", "Qwen/Qwen3-VL-8B-Instruct"],
    "video",
    memory_bytes=2**30,  # 1 GiB of KV cache
)
report.show()  # the table below; report.to_json() for every probe
for result in report.results:
    best = result.at_max
    if best is None:
        print(result.model_id, result.error or "No input fits")
    else:
        print(result.model_id, result.max_amount, best.frames, best.total_tokens)
```

`max_amount` is the most images or whole seconds that fit, `at_max` the analysis at that amount (frames, tokens, KV cache), and `capped_from` and `shrinking_frames` the notes about sampling below.

## When a longer video uses fewer tokens

The default search assumes prompt length never decreases as the input grows. A processor can shrink the patch grid as it samples more frames. In that case the fast search can miss a later duration that fits.

Use `--exhaustive` with an explicit, small `--max` to check every whole second or image count through the limit. In Python, pass `exhaustive=True, max_amount=19`. The JSON field `settings.exhaustive` records the search mode. Doubling a duration limit roughly quadruples the amount of synthetic media generated.

```bash
mllm-tokens fit video -m Qwen/Qwen3-VL-2B-Instruct --context 11791 --max 19 --exhaustive
```

With Transformers 5.26.0 and the default 1280×720 video at 4 fps, 17 seconds needed 12,054 tokens, 18 seconds needed 11,791 and 19 seconds needed 12,085. The fast search returned 16 seconds. Checking every duration found 18 seconds, exactly on budget.

Use `--descending --max 19` (Python `descending=True, max_amount=19`) to find
the largest fit without assuming token counts grow. After identifying the
first usable input, it checks downward from the bound and stops at the first
fit. In the example above this tests 1, 19 and 18 seconds. It can cost as
much as exhaustive search if almost nothing fits. Use `--exhaustive` if you
also need every intermediate point. Both modes report processor failures
after the initial too-short inputs.

## Compare video settings

```bash
mllm-tokens plan-video Qwen/Qwen3-VL-8B-Instruct --context 11791 \
  --seconds 16,17,18 --sizes 1280x720,640x360 --rates 1,2 -o tradeoffs.html
```

```python
from mllm_tokens.planning import plan_video

plan = plan_video(
    "Qwen/Qwen3-VL-8B-Instruct",
    context=11791,
    seconds=[16, 17, 18],
    sizes=[(1280, 720), (640, 360)],
    rates=[1, 2],
    priority="temporal",
)
for choice in plan.frontier():
    print(choice.point.seconds, choice.requested_fps, choice.point.total_tokens)
```

The planner measures each combination once using synthetic video. `--fps`
sets the source rate (4 by default), `--rates` requests processor sampling.
Give a context budget within the checkpoint limit. `--reserve` holds back
reply tokens. Only successful prompts within the remaining budget qualify.
The HTML bars compare processed pixels per frame and effective fps. Repeated
or padded frames contribute to effective fps. Neither measure establishes
what the model understands.

The frontier contains settings where improving duration, processed frame
area or effective fps requires sacrificing another of those three.
Choose `--priority duration` (default), `spatial` or `temporal` to maximize
that measure first. Ties use duration, area, fps and then fewer tokens.
The recommendation applies only to the supplied grid. Missing measurements
stay visible and unranked. JSON uses zero-based indices into `choices` and
a null `recommended_index` when no setting can be ranked. Inspect warnings
for ignored sampling options. The CLI exits with status 1 if no prompt fits.

Choose the priority to suit the task. In a single eight-second digit recall
check with Qwen3-VL-2B-Instruct, 224×224 at 2 fps recovered six digits in
order for 503 prompt tokens. At 448×448 and 1 fps it recovered three for
863 tokens. Both fit a 1,200-token budget. This example used eight large
digits, one per second. A task involving small lettering may benefit from
a different trade-off.

## Video that "fits" is not always video the model sees

For video, each probe records the sampled frames, effective fps and processed dimensions when available. The table shows the frames at the longest length found, the average seconds between them and the video tokens per frame. A long clip may fit because the processor skips or shrinks frames. Use a [video sweep](sweep.md) to compare the changes across durations. Example notes from `fit` follow.

```text
ⓘ google/gemma-4-e4b-it: the input stops growing by 8 s (the shortest length tried that reaches it): the model
  takes 32 frames at any longer length, so the rest is skipped, not held in memory. At 3,600 s that is one frame every 112 s.
ⓘ Qwen/Qwen3.5-9B: frames get smaller as the video grows: 360 tokens per frame at 1 s, 14 at 3,600 s, as the
  processor bounds the pixels of the whole video.
```

## Examples with a 1 GiB KV cache

```bash
mllm-tokens fit video --memory 1GiB --trust-remote-code \
  -m google/gemma-4-e4b-it \
  -m google/gemma-4-12B-it \
  -m google/gemma-4-31B-it \
  -m Qwen/Qwen3-VL-8B-Instruct \
  -m Qwen/Qwen3-Omni-30B-A3B-Instruct \
  -m Qwen/Qwen3.5-9B \
  -m Qwen/Qwen4-35B-A3B \
  -m openbmb/MiniCPM-o-4_5 \
  -m nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8 \
  -m LiquidAI/LFM3-Omni-2B \
  -m tencent/WeMM-Video-9B
# the same with fit image and fit audio for the other tables
```

The tables use 1280×720 synthetic inputs, a 1 GiB KV-cache budget (bfloat16), no reserve and search limits of 3,600 s or 1,024 images. Counts use processors and configuration files with Transformers 5.26.0. "Budget" is the most tokens whose KV cache fits in 1 GiB; in every case it is below the model's context, so memory is the limit.

**Video** (each model's default sampling, without the soundtrack; add `--soundtrack` to count a synthetic audio track too, see [Video soundtrack](models.md#video-soundtrack---soundtrack)):

| Model | Budget (tokens) | Fits | Frames sampled | One frame every | Tokens per frame | Prompt tokens | KV cache | Why |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Gemma 4 E4B | 64,258 | 3,600 s+ | 32 | 112 s | 66 | 2,411 | 57.6 MiB | 32 frames at any length |
| Gemma 4 12B | 45,076 | 3,600 s+ | 32 | 112 s | 66 | 2,415 | 357.4 MiB | 32 frames at any length |
| Gemma 4 31B | 2,877 | 3,600 s+ | 32 | 112 s | 66 | 2,415 | 987.9 MiB | 32 frames at any length |
| Qwen3-VL-8B | 7,281 | 9 s | 18 | 0.5 s | 360 | 6,563 | 922.9 MiB | memory at 2 fps with the frame cap |
| Qwen3-Omni-30B-A3B | 10,922 | 15 s | 30 | 0.5 s | 360 | 10,813 | 1,013.7 MiB | memory at 2 fps |
| Qwen3.5-9B | 32,768 | 3,600 s+ | 768 | 4.7 s | 14 | 14,870 | 464.7 MiB | pixel budget, then 768 frames |
| Qwen4-35B-A3B | 50,840 | 3,600 s+ | 768 | 4.7 s | 14 | 14,884 | 299.8 MiB | pixel budget, then 768 frames |
| MiniCPM-o 4.5 | 7,281 | 3,600 s+ | 64 | 56 s | 64 | 4,240 | 596.3 MiB | 1 fps up to 64 frames |
| Nemotron 3 Nano Omni | 174,762 | 3,600 s+ | 256 | 14 s | 256 | 70,353 | 412.2 MiB | 2 fps up to 256 frames |
| LFM3-Omni-2B | 87,168 | 3,600 s+ | 384 | 9.4 s | 30 | 13,211 | 157.3 MiB | pixel budget, then 384 frames |
| WeMM-Video-9B | 32,768 | 44 s | 88 | 0.5 s | 360 | 32,081 | 1,002.5 MiB | memory at 2 fps |

**Qwen3-VL-8B boundary.** With the default [frame cap](models.md#qwen-frame-cap---no-frame-cap), 9 seconds gives 6,480 video positions plus 83 text and template positions. The next second needs 7,291 positions, 10 over budget. At 147,456 KV bytes per position, the 9-second prompt uses 967,753,728 bytes. With `--no-frame-cap`, 8 seconds fits at 16 frames, 440 tokens per frame and 7,115 prompt tokens (1,000.5 MiB). The uncapped 9-second prompt needs 8,003 tokens.

```bash
mllm-tokens fit video -m Qwen/Qwen3-VL-8B-Instruct --memory 1GiB --max 10
mllm-tokens fit video -m Qwen/Qwen3-VL-8B-Instruct --memory 1GiB --max 10 --no-frame-cap
```

Three behaviours show up:

- **A fixed number of frames.** With these defaults, Gemma 4 samples 32 frames from 8 s on (2,411 prompt tokens for E4B and 2,415 for the other two variants), so an hour of video is 32 stills, one every 112 s. MiniCPM-o takes one frame per second up to 64 (from 64 s on, frames are spread out), and Nemotron two per second up to 256 (from 128 s on). Their tokens stop growing at that point, and so does the KV cache.
- **A pixel budget for the whole video.** The video processors of Qwen3.5, Qwen4, and LFM3-Omni limit the pixels of all frames together (`size.longest_edge` = 25,165,824 in their video processor configs, about 12,000 tokens). A 1280×720 frame keeps 440 tokens with LFM3-Omni up to about 13 s, and 360 tokens with Qwen3.5 and Qwen4 up to 16 s (the per-frame cap of the reference pipeline, see [Qwen frame cap](models.md#qwen-frame-cap---no-frame-cap)); after that the processor takes more frames (2 per second, up to 768 or 384) but shrinks each one, down to 14 tokens per frame for Qwen3.5 at an hour (about 1/26 of the pixels of a frame in a short clip). On long clips the video count stays near 11,000 tokens. Qwen3-VL has the same pixel budget in its config, but its larger KV cache per token limits it to 9 s before the whole-video pixel budget binds.
- **Growth until the memory runs out.** Qwen3-VL, Qwen3-Omni, and WeMM-Video sample 2 frames per second at a constant processed resolution near their respective limits of 9 s, 15 s and 44 s. WeMM's pixel budget is four times larger (100,663,296), so its whole-video limit comes later.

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
