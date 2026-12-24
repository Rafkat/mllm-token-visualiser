# Python API

[Documentation index](README.md) · [Project README](../README.md)

The library behind the command line.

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
    PrefixSharing,
    TokenReport,
    TokenSegment,
    TokenSpan,
    GpuMemoryEstimate,
    estimate_gpu_memory,
    VideoChoice,
    VideoPlan,
    plan_video,
    StreamTimeline,
    replay_stream,
    REPORT_SCHEMA_VERSION,
)
```

`Analyzer` is the entry point:

| Call | Does |
|---|---|
| `Analyzer.from_pretrained(model_id, trust_remote_code=False, options=None)` | Loads the config and processor (no weights) and picks the adapter. `options` sets processing options such as `{"max_slice_nums": 4}` (MiniCPM-o), `{"num_frames": 64}`, `{"video_fps": 1}`, or `{"soundtrack": True}`, or `{"cap_pixels_per_frame": False}` (Qwen3-VL family), or `{"max_pixels": N}` / `{"min_pixels": N}` (Qwen image resolution); one a model does not use is ignored with a report warning. |
| `analyzer.analyze(messages, add_generation_prompt=True, kv_cache_dtype="bfloat16")` | Returns a `TokenReport` ([Analysing a prompt](analyze.md)). |
| `analyzer.analyze_prompt(text, images=..., videos=..., audios=...)` | The same for one user message. |
| `analyzer.kv_cache_bytes(tokens, dtype="bfloat16")` | The KV-cache estimate for any context length ([KV-cache estimation](kv-cache.md)). |
| `analyzer.estimate_gpu_memory(prompt, new_tokens=0, weights_dtype=None, kv_cache_dtype="bfloat16", gpu_margin_bytes=0)` | Weights + KV cache + known fixed state + activations, a `GpuMemoryEstimate` with `total_bytes` ([Total GPU memory](kv-cache.md#total-gpu-memory-memory-fit---gpu-memory)); looks up the checkpoint's parameter counts, no weights downloaded. |

Each command has a module with the same function and result:

| Module | Function | Returns | Page |
|---|---|---|---|
| `mllm_tokens` | `analyze_conversations`, `load_conversations` | `ConversationSetReport` | [Conversation sets](conversations.md) |
| `mllm_tokens.sweep` | `sweep` | `SweepResult` | [Token growth](sweep.md) |
| `mllm_tokens.fit` | `fit` | `FitReport` | [What fits](fit.md) |
| `mllm_tokens.turns` | `analyze_turns` | `TurnGrowth` | [Turn-by-turn growth](turns.md) |
| `mllm_tokens` | `estimate_gpu_memory` | `GpuMemoryEstimate` | [Total GPU memory](kv-cache.md#total-gpu-memory-memory-fit---gpu-memory) |
| `mllm_tokens.live_loop` | `live_timeline` | `LiveTimeline` | [Live requests](streaming.md#joyai-vl-interactions-request-loop-live) |
| `mllm_tokens.streaming` | `duplex_timeline` | `StreamTimeline` | [Streaming](streaming.md) |
| `mllm_tokens` | `plan_video` | `VideoPlan` | [Video planning](fit.md#compare-video-settings) |
| `mllm_tokens` | `replay_stream` | `StreamTimeline` | [Stream traces](streaming.md#recorded-stream-counts-stream-trace) |

## Compatibility and JSON

Use the documented imports above and pass optional arguments by keyword.
Keep importing `fit` and `sweep` from their respective modules. Throughout
1.x, minor and patch releases preserve documented Python imports, call
patterns, result attributes, CLI commands and option names. New optional
arguments, report fields and commands can appear. Read CSV columns by
name. Internal helpers, terminal layouts and exact counts across processor
versions are outside this guarantee. Pin the processor revision and
dependencies when reproducing a measurement.

Use `report.to_json()` or CLI JSON output for interchange. The
[version 1 JSON Schema](report-v1.schema.json) lists required fields and
their types for each report. It covers the top level, leaving nested
model metadata open for extensions. Accept additional fields within a
version. Removing a required field or changing its type requires a new
schema version. A missing measurement represented by `null` differs from
a measured zero.

- Check `schema_version` (the string `"1"`) and `report_type` before
  reading a result. The schema version is independent of the package version.
- `compare` stays an array. Each row has its own version and type.
  Inspect `error` before using its counts. Both stream commands emit
  `"stream"`. A replay has `settings.trace` set to true.
- For older exports, select the producer using the original command.
  In 0.11.0, `analyze` already had a version but lacked `report_type`.
  Other older exports may lack both. `TokenReport.to_dict()` still returns
  the raw fields without the JSON metadata or derived values.

The distribution and import names intentionally differ:

```text
distribution: mllm-token-visualiser
import:       mllm_tokens
```


In Jupyter and other notebooks, a report as the last expression of a cell shows its HTML page inline (`TokenReport`, `ConversationSetReport`, `TurnGrowth`, `StreamTimeline`, and `SweepResult` define `_repr_html_`). The page runs in an `iframe`, so its styles and scripts stay separate from the notebook's; it grows to the page's height where the notebook lets outputs run scripts and stays 720 px high otherwise.
