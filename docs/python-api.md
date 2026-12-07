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
    TokenReport,
    TokenSegment,
    TokenSpan,
)
```

The distribution and import names intentionally differ:

```text
distribution: mllm-token-visualiser
import:       mllm_tokens
```


In Jupyter and other notebooks, a report as the last expression of a cell shows its HTML page inline (`TokenReport`, `ConversationSetReport`, `TurnGrowth`, `StreamTimeline`, and `SweepResult` define `_repr_html_`). The page runs in an `iframe`, so its styles and scripts stay separate from the notebook's; it grows to the page's height where the notebook lets outputs run scripts and stays 720 px high otherwise.
