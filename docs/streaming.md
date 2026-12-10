# Streaming (`stream`)

[Documentation index](README.md) · [Project README](../README.md)

A second-by-second simulation of MiniCPM-o 4.5's full-duplex live mode (also Sage-Interaction's, which is built on it and keeps its duplex code: `mllm-tokens stream internlm/Sage-Interaction`).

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

This models the LLM cache only: the audio encoder's own streaming cache and the TTS model's cache are not included, and speaking units are counted at the cap. Only MiniCPM-o 4.5 is supported: the simulation follows its own duplex code. For chat sessions with any supported model, see Turn-by-turn growth.
