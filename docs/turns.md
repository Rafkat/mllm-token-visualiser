# Turn-by-turn growth (`turns`)

[Documentation index](README.md) · [Project README](../README.md)

How the context and KV cache grow message by message in a chat that keeps its cache.

`mllm-tokens turns` follows a chat session that keeps the KV cache between turns, message by message:

```bash
mllm-tokens turns google/gemma-4-12B-it --messages examples/assets/conversation.json -o turns.html
```

For each user or system message, it processes the conversation up to that message with the generation prompt, as a chat application sends it: the server keeps the common token prefix with its cache and prefills the rest. For each assistant message, it assumes the model generated exactly that text and the template's end-of-turn tokens after the prompt it was given, and appends them to the cache. The output shows the context and KV cache after each message, the tokens reused, prefilled, and generated at each step, and the total prefill with the cache kept compared with processing every prompt from scratch. Formats are `table`, `json`, `csv`, and `html` (charts of the context by kind, the work per step, and the KV cache, with a table view). In Python, `analyze_turns` returns a `TurnGrowth`:

```python
from mllm_tokens import Analyzer, Image, Message, Text
from mllm_tokens.turns import analyze_turns

analyzer = Analyzer.from_pretrained("google/gemma-4-12B-it")
messages = [
    Message.user(
        Image("examples/assets/image_sample.jpg"), Text("What is in this picture?")
    ),
    Message.assistant(Text("A street scene with a parked bicycle.")),
    Message.user(Text("What colour is the bicycle?")),
]

growth = analyze_turns(analyzer, messages)
growth.show()
print(
    growth.final.total_tokens, growth.prefilled_tokens, growth.prefilled_without_cache
)
for step in growth.broken_steps():  # where the template re-renders earlier turns
    print(step.message_index, step.discarded_tokens, step.divergence_note)
growth.save_html("turns.html")  # or growth.to_json(), growth.to_csv()
```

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
