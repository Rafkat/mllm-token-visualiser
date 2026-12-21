# Analysing a prompt (`analyze`, `compare`)

[Documentation index](README.md) · [Project README](../README.md)

`mllm-tokens analyze` counts one prompt's tokens by kind, message, and media item; `compare` runs the same input through several models. This page covers the command line, the report fields, and the terminal, HTML, and CSV views.

## Command line

Installing the package adds `mllm-tokens` (also available as `python -m mllm_tokens`). Content is given in conversation order as positional arguments: a media file path (the modality comes from its extension), `image:PATH`, `video:PATH`, `audio:PATH`, `text:TEXT`, or any other text. The arguments `system:`, `user:`, and `assistant:` start a new message; content before the first of them is a user message. A whole conversation can instead come from a JSON file with `--messages` (see `examples/assets/conversation.json`): a list of `{"role": ..., "content": ...}` where content is a string or a list of `{"type": "text", "text": ...}` and `{"type": "image" | "video" | "audio", "path": ...}` items, with relative paths resolved against the file's directory.

```bash
# Terminal view (add --show-template to list decoded template spans)
mllm-tokens analyze Qwen/Qwen3-VL-8B-Instruct examples/assets/image_sample.jpg "What is this?"

# Other formats: --format json|html|spans-csv|segments-csv, or inferred from -o
mllm-tokens analyze Qwen/Qwen3-VL-8B-Instruct examples/assets/video_sample.mp4 "Describe." -o report.html
mllm-tokens analyze google/gemma-4-e4b-it --system "Be brief." examples/assets/image_sample.jpg "Caption it." -f json

# Several messages: role markers, or a JSON conversation (-f messages-csv for one row per message)
mllm-tokens analyze google/gemma-4-e4b-it examples/assets/image_sample.jpg "What is it?" assistant: "A bicycle." user: "What colour is it?"
mllm-tokens analyze google/gemma-4-e4b-it --messages examples/assets/conversation.json

# Same input, several models (table, --format json, or --format csv)
mllm-tokens compare examples/assets/video_sample.mp4 "Describe the video." \
  -m Qwen/Qwen3-VL-8B-Instruct -m google/gemma-4-e4b-it \
  -m nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8 --trust-remote-code
```

Other options: `--trust-remote-code` (MiniCPM-o, Nemotron, LFM3-Omni, WeMM-Video, and Qwen4 processors), `--kv-dtype` ([KV-cache estimation](kv-cache.md)), `--no-generation-prompt`, `--embed-media` for HTML, and the processing options `--max-slice-nums` (MiniCPM-o image slicing), `--num-frames`, and `--video-fps` (video sampling; see [Supported models](models.md#video-sampling---num-frames---video-fps)), `--soundtrack` (count each video's audio track; see [Video soundtrack](models.md#video-soundtrack---soundtrack)), and `--no-frame-cap` (Qwen3-VL family: count frames without the reference pipeline's per-frame cap; see [Qwen frame cap](models.md#qwen-frame-cap---no-frame-cap)), and `--min-pixels` / `--max-pixels` (Qwen image resolution; see [Image resolution](models.md#image-resolution---min-pixels---max-pixels)). With several messages, `compare` adds a "Tokens per message" table and marks each model's largest message with `*`. In `compare`, a model that fails (for example, one that does not accept the given modality) is shown as an error row and the others are still compared.

With `--soundtrack`, the video and its audio have separate columns at the same input position. A model that omits the track shows `—` in the audio column and `null` at that position in the JSON `items` array.

Output of the `compare` command above with the 25 s sample video (processor and config files only, transformers 5.26.0):

```text
Tokens by kind
 Model                                               Total  Text   Video  Template  KV cache (est.)  Warnings
 Qwen/Qwen3-VL-8B-Instruct                          11,427     4  11,200       223         1.57 GiB         0
 google/gemma-4-e4b-it                               2,220     4   1,920       296        54.65 MiB         0
 nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8  13,971     5  13,056       910        81.86 MiB       ⚠ 1
```

Nemotron's warning explains how its video placeholders are rebuilt (see [the Nemotron example](models.md#nvidia-nemotron-example)); of its 13,056 video tokens, 3,916 remain after Efficient Video Sampling.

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
| `metadata` | Library/Transformers versions, adapter, processor class, generation-prompt flag, KV-cache dimensions, and processing options used (`options`) |
| `assumptions` | The accounting and estimation assumptions that apply to this report |
| `warnings` | Problems detected during analysis, for example a span that could not be aligned |

KV-cache values are architectural estimates. They exclude model weights, encoder activations, temporary attention buffers, framework overhead, and allocator fragmentation.

## Detailed report

The snippets below use a report like this one:

```python
from mllm_tokens import Analyzer, Image, Message, Text, Video

analyzer = Analyzer.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
report = analyzer.analyze(
    [
        Message.system(Text("You are a concise assistant.")),
        Message.user(
            Image("examples/assets/image_sample.jpg"),
            Video("examples/assets/video_sample.mp4"),
            Text("Do the photo and the clip show the same place?"),
        ),
    ]
)
```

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

## Interleaved multimodal input

Content order is preserved:

```python
from mllm_tokens import Analyzer, Image, Message, Text, Video

analyzer = Analyzer.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")

messages = [
    Message.user(
        Text("First the photo:"),
        Image("examples/assets/image_sample.jpg"),
        Text("then the clip:"),
        Video("examples/assets/video_sample.mp4"),
        Text("Do they show the same place?"),
    )
]

report = analyzer.analyze(messages)
report.print_dict()
```

Typed wrappers remove ambiguity: `"cat.jpg"` could mean text or a path, whereas `Text(...)` and `Image(...)` state the intended modality.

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

## Text-token accounting

Text tokens are calculated from the original `Text` objects with model special tokens disabled. They are not inferred by subtracting every special token from the final template sequence. This keeps role markers, separators, and generation prompts in `template_tokens` rather than misclassifying them as user text.

For batched tensors, modality matching is combined with `attention_mask` so padding positions do not contribute to counts.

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
