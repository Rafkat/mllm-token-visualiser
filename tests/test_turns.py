import csv
import io
import json
import re

import pytest
from typer.testing import CliRunner

from mllm_tokens import Image, Message, Text, TokenReport, TokenSpan, analyzer
from mllm_tokens.cli import app
from mllm_tokens.turns import analyze_turns, step_indices

ROLE_IDS = {"system": 20, "user": 21, "assistant": 22}
HEADER, END = 10, 11
KV_PER_TOKEN = 100


class FakeTemplate:
    """A toy chat template: <bos> then per message <header><role> content <end>.

    The generation prompt is <header><assistant>, so a prompt that ends with
    an assistant message extends the prompt that asked for it. With
    ``drop_history`` the template keeps only the first token of earlier
    assistant messages, like templates that drop earlier reasoning.
    """

    def __init__(
        self, drop_history=False, fail_at=None, limit=None, ids=True, think=False
    ):
        self.drop_history = drop_history
        self.think = think
        self.fail_at = fail_at
        self.limit = limit
        self.ids = ids
        self.calls = []

    def analyze(self, messages, *, add_generation_prompt=True, kv_cache_dtype="x"):
        self.calls.append((len(messages), add_generation_prompt))
        if self.fail_at == len(messages) - 1:
            raise ValueError("too long")
        ids, spans, kinds = [1], [TokenSpan(0, 1, "template", text="<bos>")], {}

        def add(values, kind, index=None, role=None, text=None):
            start = len(ids)
            ids.extend(values)
            spans.append(TokenSpan(start, len(ids), kind, index, 0, role, text))
            kinds[kind] = kinds.get(kind, 0) + len(values)

        last = len(messages) - 1
        for index, message in enumerate(messages):
            add([HEADER, ROLE_IDS[message.role]], "template")
            for item in message.content:
                if isinstance(item, Image):
                    add([99] * 5, "image", index, message.role)
                else:
                    words = item.text.split()
                    earlier = message.role == "assistant" and index < last
                    if self.drop_history and earlier:
                        words = words[:1]
                    values = [100 + len(w) for w in words]
                    add(values, "text", index, message.role, " ".join(words))
            add([END], "template")
        if add_generation_prompt:
            add([HEADER, ROLE_IDS["assistant"]], "template")
            if self.think:  # an empty reasoning block that history drops
                add([50, 51], "template")

        total = len(ids)
        return TokenReport(
            model_id="toy",
            total_tokens=total,
            text_tokens=kinds.get("text", 0),
            image_tokens=kinds.get("image", 0),
            video_tokens=0,
            audio_tokens=0,
            template_tokens=kinds.get("template", 0) + 1,  # and <bos>
            token_id_bytes=8 * total,
            kv_cache_bytes=KV_PER_TOKEN * total,
            kv_cache_bytes_per_token=KV_PER_TOKEN,
            spans=tuple(spans),
            metadata={"max_position_embeddings": self.limit},
            token_ids=tuple(ids) if self.ids else (),
        )


CHAT = [
    Message.system(Text("Be brief.")),
    Message.user(Image("cat.jpg"), Text("What is it?")),
    Message.assistant(Text("Thinking hard. A cat.")),
    Message.user(Text("Sure?")),
]


def test_steps_skip_a_leading_system_message() -> None:
    assert step_indices(CHAT) == [1, 2, 3]
    assert step_indices(CHAT[:1]) == [0]


def test_each_step_extends_the_previous_one() -> None:
    template = FakeTemplate()
    growth = analyze_turns(template, CHAT)

    first, answer, follow_up = growth.steps
    assert template.calls == [(2, True), (3, False), (4, True)]
    # <bos> + system (2+2+1) + user (2+5+3+1) + generation prompt (2)
    assert (first.total_tokens, first.reused_tokens, first.new_tokens) == (19, 0, 19)
    assert first.by_kind["image"] == 5
    # The answer: 4 words and <end>, generated after the generation prompt.
    assert (answer.reused_tokens, answer.new_tokens, answer.generated) == (19, 5, True)
    assert answer.added_by_kind["text"] == 4 and answer.kv_added_bytes == 500
    # Follow-up: header, 1 word, end, generation prompt.
    assert follow_up.prefix_kept and follow_up.new_tokens == 6
    assert growth.prefilled_tokens == 19 + 6
    assert growth.prefilled_without_cache == 19 + 30
    assert growth.generated_tokens == 5
    assert growth.broken_steps() == [] and growth.discarded_tokens == 0


def test_template_that_rewrites_history_breaks_the_prefix() -> None:
    growth = analyze_turns(FakeTemplate(drop_history=True), CHAT)

    follow_up = growth.steps[-1]
    # The previous step has 24 tokens; the second answer word is at 20.
    assert not follow_up.prefix_kept
    assert follow_up.divergence == 20 == follow_up.reused_tokens
    assert "message 2 text" in follow_up.divergence_note
    assert follow_up.new_tokens == follow_up.total_tokens - 20 == 7
    assert growth.discarded_tokens == 24 - 20
    assert [s.message_index for s in growth.broken_steps()] == [3]


def test_generation_prompt_that_history_drops() -> None:
    growth = analyze_turns(FakeTemplate(think=True), CHAT)

    first, answer, follow_up = growth.steps
    assert first.total_tokens == 21
    # The answer is generated after the full prompt, reasoning block included.
    assert (answer.reused_tokens, answer.new_tokens, answer.total_tokens) == (21, 5, 26)
    assert answer.prefix_kept
    # The next prompt renders the answer without the block: the cache is
    # valid up to the block, and the block and the answer are dropped.
    assert (follow_up.reused_tokens, follow_up.discarded_tokens) == (19, 7)
    assert follow_up.new_tokens == follow_up.total_tokens - 19
    assert "cached template, now message 2 text" in follow_up.divergence_note
    assert growth.discarded_tokens == 7


def test_a_failed_step_is_reported_and_skipped_for_comparison() -> None:
    growth = analyze_turns(FakeTemplate(fail_at=2), CHAT)

    assert growth.steps[1].error == "ValueError: too long"
    assert growth.steps[2].reused_tokens == 19
    assert growth.steps[2].prefix_kept


def test_context_limit_and_missing_ids() -> None:
    over = analyze_turns(FakeTemplate(limit=20), CHAT)
    no_ids = analyze_turns(FakeTemplate(ids=False), CHAT)

    assert [s.over_context for s in over.steps] == [False, True, True]
    assert over.max_position_embeddings == 20
    assert "Token IDs unavailable" in no_ids.steps[1].warnings[0]
    assert no_ids.steps[1].reused_tokens == 19


def test_exports() -> None:
    growth = analyze_turns(FakeTemplate(drop_history=True), CHAT)

    rows = list(csv.DictReader(io.StringIO(growth.to_csv())))
    payload = json.loads(growth.to_json())
    page = growth.to_html()
    match = re.search(
        r'<script type="application/json" id="turns-payload">(.*?)</script>',
        page,
        re.DOTALL,
    )

    assert [r["new_tokens"] for r in rows] == ["19", "5", "7"]
    assert rows[2]["prefix_kept"] == "False" and rows[0]["image"] == "5"
    assert payload["summary"]["broken_steps"] == [3]
    assert json.loads(match.group(1))["steps"][2]["divergence"] == 20


def test_terminal_view() -> None:
    from rich.console import Console

    from mllm_tokens.display import render_turns

    console = Console(width=200, record=True, color_system=None)
    console.print(render_turns(analyze_turns(FakeTemplate(drop_history=True), CHAT)))
    output = console.export_text()

    assert "5 gen" in output and "19 prefill" in output
    assert "⚠ cache valid only before position 20: cached message 2 text" in output
    assert "not at 1 step(s); 4 cached tokens dropped" in output


def test_report_keeps_token_ids_out_of_json() -> None:
    report = FakeTemplate().analyze(CHAT[:2])

    assert report.token_ids[:3] == (1, HEADER, ROLE_IDS["system"])
    assert "token_ids" not in report.to_dict()
    assert "token_ids" not in json.loads(report.to_json())


def test_needs_messages() -> None:
    with pytest.raises(ValueError, match="at least one"):
        analyze_turns(FakeTemplate(), [])


class FakeAnalyzer(FakeTemplate):
    @classmethod
    def from_pretrained(cls, model_id, *, trust_remote_code=False):
        return cls(drop_history=model_id == "org/drops")


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], "Steps"),
        (["-f", "csv"], "message_index,role,generation_prompt"),
        (["-f", "json"], '"broken_steps": [\n      3\n    ]'),
    ],
)
def test_cli(monkeypatch, args, expected) -> None:
    monkeypatch.setattr(analyzer, "Analyzer", FakeAnalyzer)
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "turns",
            "org/drops",
            "--system",
            "Be brief.",
            "Hi",
            "assistant:",
            "One two.",
            "user:",
            "More?",
            *args,
        ],
    )

    assert result.exit_code == 0, result.output
    assert expected in result.output
    assert "[3/3] message 3 (user)" in result.output
