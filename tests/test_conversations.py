import csv
import io
import json
import re
from pathlib import Path

import pytest
from test_messages import make_report as report_a
from typer.testing import CliRunner

from mllm_tokens import (
    Conversation,
    Distribution,
    Message,
    Text,
    TokenSegment,
    TokenSpan,
    analyze_conversations,
    analyzer,
    load_conversations,
)
from mllm_tokens.cli import app

ASSETS = Path(__file__).resolve().parents[1] / "examples" / "assets"

# Conversation B: <header> | image | text | <end><header> | answer | <end><gen>
SPANS_B = (
    TokenSpan(0, 3, "template"),
    TokenSpan(3, 27, "image", 0, 0, "user"),
    TokenSpan(27, 30, "text", 0, 1, "user", "What is it?"),
    TokenSpan(30, 34, "template"),
    TokenSpan(34, 40, "text", 1, 0, "assistant", "A dog."),
    TokenSpan(40, 44, "template"),
)


def report_b(**overrides):
    values = {
        "total_tokens": 44,
        "text_tokens": 9,
        "image_tokens": 24,
        "template_tokens": 11,
        "kv_cache_bytes": 44 * 1024,
        "segments": (
            TokenSegment(0, 0, "user", "image", 24),
            TokenSegment(0, 1, "user", "text", 3),
            TokenSegment(1, 0, "assistant", "text", 6),
        ),
        "spans": SPANS_B,
    }
    return report_a(**(values | overrides))


class FakeAnalyzer:
    """Returns a report chosen by the first text of the conversation."""

    loaded: list[str] = []

    def __init__(self, model_id="test-model"):
        self.model_id = model_id

    @classmethod
    def from_pretrained(cls, model_id, *, trust_remote_code=False):
        cls.loaded.append(model_id)
        return cls(model_id)

    def analyze(self, messages, *, add_generation_prompt=True, kv_cache_dtype="x"):
        first = messages[0].content[0]
        name = first.text if isinstance(first, Text) else "image"
        if name == "fail":
            raise ValueError("too long")
        return report_b() if name == "image" else report_a()


def conversations():
    return [
        Conversation("a", (Message.system(Text("Be brief.")),)),
        Conversation("b", (Message.user(Text("image")),)),
        Conversation("c", (Message.user(Text("fail")),)),
    ]


@pytest.fixture
def result():
    return analyze_conversations(FakeAnalyzer(), conversations())


def test_per_conversation_totals_and_errors(result) -> None:
    a, b, c = result.conversations

    assert (a.total_tokens, b.total_tokens) == (40, 44)
    assert a.share == pytest.approx(40 / 84)
    assert c.error == "ValueError: too long" and c.total_tokens is None
    assert result.total_tokens == 84
    assert result.message_count == 5
    assert result.kv_cache_bytes == 84 * 1024
    assert [m.tokens for m in b.messages] == [30, 10, 4]
    assert b.largest_message.message_index == 0
    assert b.closing_tokens == 4
    assert result.largest_conversation().conversation_id == "b"


def test_tokens_by_kind_sum_over_conversations(result) -> None:
    kinds = result.tokens_by_kind()

    assert kinds["image"] == 8 + 24
    assert sum(kinds.values()) == 84


def test_distributions(result) -> None:
    assert result.conversation_tokens() == Distribution(2, 84, 40, 42.0, 42.0, 43.6, 44)
    messages = result.message_tokens()
    assert (messages.count, messages.median, messages.max) == (5, 10.0, 30)
    assert messages.p90 == pytest.approx(24.8)
    assert result.message_tokens("user").total == 47
    assert Distribution.of([]) == Distribution(0, 0, 0, 0.0, 0.0, 0.0, 0)


def test_by_role(result) -> None:
    roles = {r.role: r for r in result.by_role()}

    assert list(roles) == ["system", "user", "assistant"]
    assert (roles["user"].messages, roles["user"].tokens) == (2, 47)
    assert roles["user"].largest_in == 2
    assert roles["assistant"].tokens == 18
    assert roles["user"].by_kind["image"] == 32


def test_by_position_and_largest_messages(result) -> None:
    positions = result.by_position()

    assert [p.message_index for p in positions] == [0, 1, 2]
    assert positions[0].roles == {"system": 1, "user": 1}
    assert positions[0].distribution.median == 19.0
    assert [p.largest_in for p in positions] == [1, 1, 0]
    largest = result.largest_messages(3)
    assert [(e.conversation_id, e.message.message_index) for e in largest] == [
        ("b", 0),
        ("a", 1),
        ("b", 1),
    ]


def test_by_turn_lines_up_conversations_with_and_without_a_system_prompt(
    result,
) -> None:
    # Position 0 is a system message in "a" and a user message in "b"; the
    # turns line them up.
    turns = {t.turn: t for t in result.by_turn()}

    assert list(turns) == ["system", "user 1", "assistant 1"]
    assert (turns["user 1"].conversations, turns["user 1"].distribution.total) == (
        2,
        47,
    )
    assert turns["user 1"].largest_in == 2
    assert turns["assistant 1"].distribution.median == 9.0
    assert turns["system"].conversations == 1


def test_turn_labels_add_messages_with_one_label() -> None:
    from mllm_tokens.conversations import ConversationSetReport, ConversationStats
    from mllm_tokens.report import MessageTokens

    def message(index, role, tokens):
        return MessageTokens(
            index, role, tokens, by_kind={"text": tokens}, share=tokens / 30
        )

    # An assistant greeting before the first user message, then two
    # assistant messages answering one user message.
    stats = ConversationStats(
        "x",
        total_tokens=30,
        messages=(
            message(0, "assistant", 3),
            message(1, "user", 5),
            message(2, "assistant", 10),
            message(3, "assistant", 12),
        ),
    )
    turns = ConversationSetReport("m", (stats,)).by_turn()

    assert [t.turn for t in turns] == ["assistant 0", "user 1", "assistant 1"]
    assert (turns[2].messages, turns[2].distribution.total) == (2, 22)
    assert turns[2].largest_in == 1


def test_csv_and_json(result) -> None:
    rows = list(csv.DictReader(io.StringIO(result.conversations_csv())))
    messages = list(csv.DictReader(io.StringIO(result.messages_csv())))
    payload = json.loads(result.to_json())

    assert [r["conversation_id"] for r in rows] == ["a", "b", "c"]
    assert rows[1]["largest_message_tokens"] == "30"
    assert rows[2]["error"] == "ValueError: too long"
    assert len(messages) == 4 + 3  # message rows and closing rows of a and b
    assert [m["largest"] for m in messages if m["conversation_id"] == "b"] == [
        "True",
        "False",
        "False",
    ]
    assert payload["summary"]["failed"] == 1
    assert payload["by_role"][1]["role"] == "user"
    assert payload["conversation_tokens"]["max"] == 44
    turns = [t["turn"] for t in payload["by_turn"]]
    assert turns == ["system", "user 1", "assistant 1"]
    assert [m["turn"] for m in messages if m["conversation_id"] == "b"] == [
        "user 1",
        "assistant 1",
        "",
    ]


def test_terminal_view(result) -> None:
    from rich.console import Console

    from mllm_tokens.display import render_conversations

    console = Console(width=160, record=True, color_system=None)
    console.print(render_conversations(result))
    output = console.export_text()

    assert "Tokens per message" in output
    assert "u 30*" in output
    assert "2 of 2" in output  # user is the largest message in both
    assert "✗ Error: c: ValueError: too long" in output
    assert "median 42" in output
    assert "By turn" in output and "user 1" in output


def test_html_payload(result) -> None:
    page = result.to_html()
    match = re.search(
        r'<script type="application/json" id="conversations-payload">(.*?)</script>',
        page,
        re.DOTALL,
    )
    payload = json.loads(match.group(1))

    assert [c["conversation_id"] for c in payload["conversations"]] == ["a", "b", "c"]
    assert 'id="heat-chart"' in page


def test_accepts_mapping_and_lists() -> None:
    from_mapping = analyze_conversations(
        FakeAnalyzer(), {"x": [Message.user(Text("image"))]}
    )
    from_lists = analyze_conversations(FakeAnalyzer(), [[Message.user(Text("hi"))]])

    assert from_mapping.conversations[0].conversation_id == "x"
    assert from_lists.conversations[0].conversation_id == "1"
    with pytest.raises(ValueError, match="at least one"):
        analyze_conversations(FakeAnalyzer(), [])


# Loading -------------------------------------------------------------------


def chat(text="Hi"):
    return [{"role": "user", "content": text}]


def test_load_jsonl_with_and_without_ids(tmp_path) -> None:
    path = tmp_path / "set.jsonl"
    path.write_text(
        json.dumps({"id": "first", "messages": chat()})
        + "\n\n"
        + json.dumps(chat("Again"))
        + "\n"
    )

    loaded = load_conversations(path)

    assert [c.conversation_id for c in loaded] == ["first", "set:2"]
    assert loaded[1].messages[0].content == (Text("Again"),)
    assert loaded[0].source == str(path)


def test_load_json_single_list_and_object(tmp_path) -> None:
    (tmp_path / "one.json").write_text(json.dumps(chat()))
    (tmp_path / "many.json").write_text(json.dumps([chat(), {"messages": chat()}]))
    (tmp_path / "wrapped.json").write_text(
        json.dumps({"conversations": [{"id": 7, "messages": chat()}]})
    )

    loaded = load_conversations(tmp_path)

    assert [c.conversation_id for c in loaded] == ["many:1", "many:2", "one", "7"]


def test_media_paths_resolve_against_the_file(tmp_path) -> None:
    (tmp_path / "cat.jpg").write_bytes((ASSETS / "image_sample.jpg").read_bytes())
    path = tmp_path / "chat.json"
    content = [{"type": "image", "path": "cat.jpg"}, {"type": "text", "text": "?"}]
    path.write_text(json.dumps([{"role": "user", "content": content}]))

    (conversation,) = load_conversations(path)

    assert conversation.messages[0].content[0].path == tmp_path / "cat.jpg"


def test_duplicate_ids_get_suffixes(tmp_path) -> None:
    path = tmp_path / "set.jsonl"
    line = json.dumps({"id": "x", "messages": chat()})
    path.write_text(f"{line}\n{line}\n")

    assert [c.conversation_id for c in load_conversations(path)] == ["x", "x#2"]


@pytest.mark.parametrize(
    ("name", "text", "error"),
    [
        ("bad.jsonl", "{not json\n", "line 1"),
        ("empty.jsonl", "\n", "no conversations"),
        ("bad.json", json.dumps([{"content": "x"}]), "message 0: needs a string"),
        (
            "media.json",
            json.dumps(
                [[{"role": "user", "content": [{"type": "image", "path": "no"}]}]]
            ),
            "conversation 1: message 0: image file not found",
        ),
    ],
)
def test_load_errors(tmp_path, name, text, error) -> None:
    path = tmp_path / name
    path.write_text(text)

    with pytest.raises(ValueError, match=error):
        load_conversations(path)


def test_load_missing_path_and_empty_directory(tmp_path) -> None:
    with pytest.raises(ValueError, match="no such file"):
        load_conversations(tmp_path / "missing.jsonl")
    with pytest.raises(ValueError, match="no .json or .jsonl"):
        load_conversations(tmp_path)


# CLI -----------------------------------------------------------------------

runner = CliRunner()


@pytest.fixture
def conversation_file(tmp_path, monkeypatch):
    FakeAnalyzer.loaded = []
    monkeypatch.setattr(analyzer, "Analyzer", FakeAnalyzer)
    path = tmp_path / "set.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({"id": name, "messages": chat(name)})
            for name in ("hi", "image", "fail")
        )
    )
    return path


def test_cli_table(conversation_file) -> None:
    result = runner.invoke(app, ["conversations", "org/model", str(conversation_file)])

    assert result.exit_code == 0, result.output
    assert FakeAnalyzer.loaded == ["org/model"]
    for heading in ("Conversations", "Tokens per message", "By role", "Largest"):
        assert heading in result.output
    assert "Error: fail: ValueError: too long" in result.output
    assert "[3/3] fail: error" in result.output


@pytest.mark.parametrize(
    ("args", "start"),
    [
        (["-f", "csv"], "conversation_id,messages,total_tokens"),
        (["-f", "messages-csv"], "conversation_id,message_index,role"),
        (["-f", "json"], "{"),
    ],
)
def test_cli_formats(conversation_file, args, start) -> None:
    result = runner.invoke(
        app, ["conversations", "org/model", str(conversation_file), *args]
    )

    assert result.exit_code == 0, result.output
    assert start in result.output


def test_cli_html_output(conversation_file, tmp_path) -> None:
    output = tmp_path / "set.html"

    result = runner.invoke(
        app, ["conversations", "org/model", str(conversation_file), "-o", str(output)]
    )

    assert result.exit_code == 0, result.output
    assert "org/model" in output.read_text()


def test_cli_bad_file_and_all_failed(conversation_file, tmp_path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{oops\n")
    failing = tmp_path / "fail.jsonl"
    failing.write_text(json.dumps(chat("fail")))

    assert runner.invoke(app, ["conversations", "m", str(bad)]).exit_code == 2
    assert runner.invoke(app, ["conversations", "m", str(failing)]).exit_code == 1
