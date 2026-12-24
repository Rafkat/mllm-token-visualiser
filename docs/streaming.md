# Streaming (`stream`)

[Documentation index](README.md) · [Project README](../README.md)

A second-by-second simulation of MiniCPM-o 4.5's full-duplex live mode (also Sage-Interaction's, which is built on it and keeps its duplex code: `mllm-tokens stream internlm/Sage-Interaction --seconds 60`).

The `stream` command loads and executes the checkpoint’s processor code. Use it only with trusted repositories.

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

With the model card's settings (1 frame per second, `max_slice_nums=1`, the "Streaming Omni Conversation." system prompt; processor and config files only), a listening second adds 79 tokens (64 image, 10 audio, 4 markers, 1 generated) and a speaking second adds 98. Without a window, the cache reaches the model's 40,960-token context after about 8.5 minutes (second 513 of the first command above, 5.6 GiB of bfloat16 KV cache). With `basic`, it saws between 6,000 and 8,000 tokens (at most 1.11 GiB). `--ref-seconds` adds a reference voice to the system prompt (10 tokens per second), as in the model card's example. Formats are `table`, `json`, `csv`, and `html` (the cache over time with the window's watermarks and the context limit, a unit's composition, and a table view). In Python, `duplex_timeline` returns a `StreamTimeline`:

```python
from mllm_tokens.streaming import duplex_timeline

timeline = duplex_timeline(
    "openbmb/MiniCPM-o-4_5",  # or an Analyzer; loads its remote-code processor
    seconds=600,
    speak=[(20, 40)],
    window="basic",
    text={5: "What is on the table?"},
)
timeline.show()
print(timeline.tokens_per_second(), timeline.tokens_per_second(speaking=True))
print(timeline.peak_tokens, timeline.final_tokens, timeline.window_events)
timeline.save_html("stream.html")  # or timeline.to_json(), timeline.to_csv()
```

This models the LLM cache only: the audio encoder's own streaming cache and the TTS model's cache are not included, and speaking units are counted at the cap. `stream` supports MiniCPM-o 4.5 and models built on it only: the simulation follows its own duplex code. For JoyAI-VL-Interaction's request loop, see [below](#joyai-vl-interactions-request-loop-live). For chat sessions with any supported model, see Turn-by-turn growth.

## Recorded stream counts (`stream-trace`)

Use a JSON trace when your inference engine exposes separate language and
speech output counts. Each entry in `units` represents one second of **new**
positions. For an example, see [stream-trace.json](../examples/assets/stream-trace.json).
The file combines illustrative Qwen3-VL input and text counts with a separate
speech synthesizer. The figures are synthetic.

```bash
mllm-tokens stream-trace examples/assets/stream-trace.json -o trace.html
mllm-tokens stream-trace examples/assets/stream-trace.json --cache-model Qwen/Qwen3-VL-8B-Instruct -f json
```

```python
import json
from pathlib import Path
from mllm_tokens.streaming import replay_stream

trace = json.loads(Path("examples/assets/stream-trace.json").read_text())
timeline = replay_stream(**trace)
print(timeline.totals(), timeline.peak_tokens, timeline.final_tokens)
```

The example has 420 input positions including the system prompt, 15 generated
text tokens and 5 control positions. The LLM peaks at 440 positions. A
two-unit context window drops 152 positions, then adds a 3-token marker and
10 retained text tokens, leaving 301. The 75 audio codec tokens count only
toward the speech decoder. In the HTML view, use the arrow keys to inspect
each second's cache, output counts and retained text.

- Input fields are `text`, `image`, `audio` and `template`. Omissions mean zero.
- Output fields are `generated_text`, `generated_control` and `generated_audio`.
  Omit audio when unknown. Supply zero for known silence. An unknown second
  makes the audio total unknown. Text and control positions must be disjoint.
- Replay requires an append-only LLM stream before the chosen window policy.
  It cannot infer a model's serving policy or count codec positions fed back
  into the language model. Only generated text enters the previous block.
- Replay loads no model by default. Give `kv_cache_bytes_per_token` for a fixed
  stride or pass `--cache-model` matching `model_id` for a supported model's
  actual layout. In Python, use `timeline.with_cache(analyzer)`. Set
  `max_position_embeddings` in the trace for overflow checks. Cache estimates
  exclude the TTS cache and fixed recurrent state.

In MiniCPM-o and Sage simulations the text and control split is estimated
from the speaking cap. The codec count stays unknown. The existing
`generated` column remains the sum of LLM text and control positions.

## JoyAI-VL-Interaction's request loop (`live`)

JoyAI-VL-Interaction (built on Qwen3-VL-8B) serves live video differently: there is no persistent cache. Its live service (`services/webinfer/live_adapter.py` in the [GitHub repository](https://github.com/jd-opensource/JoyAI-VL-Interaction)) sends a fresh request to a vLLM server with prefix caching every second. `mllm-tokens live` simulates that loop with the defaults of the repository's start script:

- A request holds the system prompt and the current *chunk*. Each second of the chunk is a user message, `<T.0 seconds>` and the frame, followed by the model's reply: `</silence>`, or `</response>` and a sentence. Frames are resized to at most 262,144 pixels before they are sent, so a 1280×720 frame goes as 682×384, 252 image tokens.
- After `--chunk` frames (100), a summary model (Qwen3-VL-4B) summarises the chunk and the chunk starts again. Summaries go at the start of the first user message, under `[Video History]`.
- Every `--compress-every` summaries (5) are compressed into one long-term memory block; the last `--memory-window` blocks (15) are kept. Requests include long-term memory only once the user has asked something (`--text SECOND:TEXT`).
- Query indices start at zero. A 3 s stream accepts seconds 0, 1 and 2. A partial final second also gets a request. Queries outside the request range raise an error.
- With `--async-lead` (10), the summary is written in the background. The first chunk's last 9 frames carry over into the next chunk, and each later summary enters the requests 9 seconds after its chunk ends.

So a request grows by one frame (about 260 tokens) per second, falls back at each new chunk, and starts higher as summaries pile up, until compression replaces them with a shorter block. With prefix caching, a request reuses the previous request (its prompt and reply) while the chunk and the memory stay the same, so only the new second is computed. A new chunk or a new summary changes the first user message, and everything after the system prompt is computed again.

```bash
mllm-tokens live --seconds 1800                          # 30 minutes, silent model
mllm-tokens live --seconds 1800 --speak 300-310 --text 600:"What is the person doing?"
mllm-tokens live --media examples/assets/video_sample.mp4 -f csv -o live.csv
```

In Python:

```python
from mllm_tokens.live_loop import live_timeline

timeline = live_timeline("jdopensource/JoyAI-VL-Interaction", seconds=1800)
timeline.show()  # per chunk: frames, memory, first and last request, computed tokens
print(timeline.peak_tokens, timeline.new_tokens, timeline.cache_hit_rate)
for request in timeline.requests[95:105]:
    print(request.index, request.prompt_tokens, request.new_tokens, request.event)
```

The simulator keeps a query in its original turn, including any carry-over frames. Once that turn leaves the chunk, it adds the latest query to the prefix. Cache reuse rounds down to whole blocks (`--block-size`, default 16). Replacing a visible memory block can invalidate the prefix even when its length stays constant. `peak_tokens` measures the longest prompt. `peak_kv_cache_bytes` includes the reply and may peak on another request.

The frames, the template, the time markers, and the reply markers are counted with the model's processor. The simulation estimates prompt lengths by adding separately tokenized pieces. Token boundaries may shift when joined, and summary ranges use a representative time marker. The lengths of summaries (`--summary-tokens`, 3,000, the start script's target), memory blocks (`--memory-tokens`, 2,000), and spoken replies (`--reply-tokens`, 256, the reply cap) are inputs, as they depend on what the models write. Not modelled: the Q&A history, the background solver (`</delegation>`), several frames in one request, and the summary model's own requests. Other Qwen3-VL-family models are accepted, to see the same loop with another model's processor.
