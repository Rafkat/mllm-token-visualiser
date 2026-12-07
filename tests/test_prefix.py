import csv
import io
import json

import pytest
from test_turns import FakeTemplate

from mllm_tokens import Image, Message, Text, analyze_conversations
from mllm_tokens.prefix import MediaKeys, cache_keys, common_prefix, shared_prefixes


def test_shared_prefixes_with_any_earlier_sequence() -> None:
    sequences = [(1, 2, 3, 4), (1, 2, 9), (1, 2, 3, 5), None, (7,), (1, 2, 3, 4)]

    # (1, 2, 3, 5) matches the first more than the second; the last repeats
    # the first entirely.
    assert shared_prefixes(sequences) == [0, 2, 3, None, 0, 4]
    assert shared_prefixes(sequences, block_size=2) == [0, 2, 2, None, 0, 4]
    with pytest.raises(ValueError, match="block_size"):
        shared_prefixes(sequences, block_size=0)


def test_common_prefix() -> None:
    assert common_prefix([(1, 2, 3), (1, 2, 4), (1, 2)]) == 2
    assert common_prefix([]) == 0


@pytest.fixture
def images(tmp_path):
    cat, same, dog = (tmp_path / name for name in ("cat.png", "copy.png", "dog.png"))
    cat.write_bytes(b"cat pixels")
    same.write_bytes(b"cat pixels")
    dog.write_bytes(b"dog pixels")
    return cat, same, dog


def chat(image, question):
    return [
        Message.system(Text("Be brief.")),
        Message.user(Image(image), Text(question)),
    ]


def test_media_positions_are_keyed_by_file_content(images) -> None:
    cat, same, dog = images
    template, media = FakeTemplate(), MediaKeys()

    def keys(image):
        messages = chat(image, "What is it?")
        return cache_keys(template.analyze(messages), messages, media)

    first, copy, other = keys(cat), keys(same), keys(dog)

    # The toy template gives every image the placeholder ID 99.
    assert template.analyze(chat(cat, "?")).token_ids[8:13] == (99,) * 5
    assert first == copy
    assert first[:8] == other[:8] and first[8] != other[8]
    assert all(key < 0 for key in first[8:13])


def test_keys_need_token_ids(images) -> None:
    messages = chat(images[0], "Hi")

    report = FakeTemplate(ids=False).analyze(messages)

    assert cache_keys(report, messages, MediaKeys()) is None


@pytest.fixture
def result(images):
    cat, same, dog = images
    conversations = {
        "a": chat(cat, "What is it?"),
        "b": chat(same, "What is that?"),  # the same picture, another question
        "c": chat(dog, "What is it?"),  # another picture
    }
    return analyze_conversations(FakeTemplate(), conversations)


def test_conversation_set_reuse(result) -> None:
    a, b, c = result.conversations
    sharing = result.prefix_sharing

    # <bos>, the system message (5), the user header (2): 8 tokens; then the
    # image (5) and "What is" (2) for the same picture.
    assert (a.shared_prefix_tokens, b.shared_prefix_tokens) == (0, 15)
    assert c.shared_prefix_tokens == 8
    assert (sharing.compared, sharing.total_tokens) == (3, 57)
    assert (sharing.shared_tokens, sharing.prefilled_tokens) == (23, 34)
    assert sharing.common_tokens == 8
    assert sharing.share == pytest.approx(23 / 57)


def test_block_size_and_missing_ids(images) -> None:
    cat, same, dog = images
    conversations = {"a": chat(cat, "What is it?"), "b": chat(same, "What is that?")}

    blocks = analyze_conversations(FakeTemplate(), conversations, block_size=4)
    no_ids = analyze_conversations(FakeTemplate(ids=False), conversations)

    assert blocks.conversations[1].shared_prefix_tokens == 12
    assert blocks.prefix_sharing.block_size == 4
    assert no_ids.prefix_sharing is None
    assert no_ids.conversations[1].shared_prefix_tokens is None


def test_exports_and_views(result) -> None:
    from rich.console import Console

    from mllm_tokens.display import render_conversations

    rows = list(csv.DictReader(io.StringIO(result.conversations_csv())))
    payload = json.loads(result.to_json())
    console = Console(width=200, record=True, color_system=None)
    console.print(render_conversations(result))
    output = console.export_text()

    assert [r["shared_prefix_tokens"] for r in rows] == ["0", "15", "8"]
    assert payload["prefix_sharing"]["prefilled_tokens"] == 34
    assert "23 of 57 tokens (40.4%) reused from earlier conversations" in output
    assert "8 tokens start every conversation" in output
    assert "Reused prefix" in output
    assert '"prefix_sharing"' in result.to_html()
