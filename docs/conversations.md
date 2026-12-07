# Conversation sets (`conversations`)

[Documentation index](README.md) · [Project README](../README.md)

Statistics across many conversations and per message inside each, including prefix-cache reuse between them.

`mllm-tokens conversations` analyses many conversations with one model and reports statistics across them and per message inside each one: which conversations and which messages take the most tokens, the distribution of tokens per conversation and per message, totals by role, and the average message at each position.

```bash
mllm-tokens conversations google/gemma-4-e4b-it examples/assets/conversations.jsonl
mllm-tokens conversations Qwen/Qwen3-VL-8B-Instruct examples/assets/ -o chats.html  # every .json/.jsonl in a folder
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
stats = analyze_conversations(
    analyzer, load_conversations("examples/assets/conversations.jsonl")
)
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

## Prefix cache across conversations

Servers with automatic prefix caching (vLLM, SGLang) keep the KV cache of earlier requests. When a new prompt starts with exactly the same tokens as an earlier one, the server reuses those cached positions and prefills only the rest. Given a set of conversations, the report estimates how many tokens of each one such a server would not prefill again.

How it is calculated:

1. **Each conversation becomes one prompt**, as `analyze` builds it, and its token IDs are the cache keys. Every image is the same placeholder ID repeated, so raw IDs would make any two images of one size look identical. Media positions are therefore keyed by the file's content hash (SHA-256) and the position inside the item, as vLLM hashes multimodal inputs: a byte-identical copy of an image matches, under any file name; a different image differs from its first token.
2. **The conversations are sent one after another**, in the order given. Each one reuses its longest common prefix with *any* earlier conversation: tokens are compared from the start, and reuse stops at the first difference. Everything after that difference is prefilled again, even text that is identical further on. The first conversation reuses nothing.
3. **`--block-size N`** rounds each reuse down to whole blocks of N tokens, as vLLM reuses only complete blocks (16 tokens by default).
4. **Totals**: reused is the sum over conversations ("Reused prefix" column, `shared_prefix_tokens`); prefilled is the total minus reused; the common prefix is what every conversation starts with, such as a shared system prompt.

Example with Qwen3-VL-8B (processor and config files only, transformers 5.26.0). Four conversations share the system prompt "You are a helpful assistant."; `photo-copy.jpg` is a byte-identical copy of `examples/assets/image_sample.jpg` and `other.jpg` is a mirrored version of it (same size, different pixels). Each prompt is 219 tokens: 15 before the image, 192 image tokens, then the question and the generation prompt. `examples/prefix-demo/conversations.jsonl` has one line per conversation in the format above, for example:

```json
{"id": "photo-copy", "messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": [{"type": "image", "path": "photo-copy.jpg"}, {"type": "text", "text": "What is in this picture?"}]}]}
```

```bash
# The copy and the mirrored image (not in the repository):
cp examples/assets/image_sample.jpg examples/prefix-demo/photo-copy.jpg
python -c "from PIL import Image, ImageOps; ImageOps.mirror(Image.open('examples/assets/image_sample.jpg')).save('examples/prefix-demo/other.jpg')"

mllm-tokens conversations Qwen/Qwen3-VL-8B-Instruct examples/prefix-demo/conversations.jsonl
mllm-tokens conversations Qwen/Qwen3-VL-8B-Instruct examples/prefix-demo/conversations.jsonl --block-size 16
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
