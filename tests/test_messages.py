import csv
import io
import json

from mllm_tokens import MessageTokens, TokenReport, TokenSegment, TokenSpan

# <bos><system header> | system text | <end><user header> | image | user text
# | <end><assistant header> | assistant text | <end><generation prompt>
SPANS = (
    TokenSpan(0, 3, "template"),
    TokenSpan(3, 8, "text", 0, 0, "system", "Be brief."),
    TokenSpan(8, 12, "template"),
    TokenSpan(12, 20, "image", 1, 0, "user"),
    TokenSpan(20, 25, "text", 1, 1, "user", "What is it?"),
    TokenSpan(25, 29, "template"),
    TokenSpan(29, 33, "text", 2, 0, "assistant", "A cat."),
    TokenSpan(33, 40, "template"),
)
SEGMENTS = (
    TokenSegment(0, 0, "system", "text", 5),
    TokenSegment(1, 0, "user", "image", 8),
    TokenSegment(1, 1, "user", "text", 5),
    TokenSegment(2, 0, "assistant", "text", 4),
)


def make_report(**overrides) -> TokenReport:
    values = {
        "model_id": "test-model",
        "total_tokens": 40,
        "text_tokens": 14,
        "image_tokens": 8,
        "video_tokens": 0,
        "audio_tokens": 0,
        "template_tokens": 18,
        "token_id_bytes": 320,
        "kv_cache_bytes": 40 * 1024,
        "kv_cache_bytes_per_token": 1024,
        "segments": SEGMENTS,
        "spans": SPANS,
    }
    values.update(overrides)
    return TokenReport(**values)


def kinds(**counts) -> dict[str, int]:
    return {"text": 0, "image": 0, "video": 0, "audio": 0, "template": 0} | counts


def test_messages_own_their_header_and_preceding_end_of_turn() -> None:
    entries = make_report().tokens_by_message()

    assert entries == (
        MessageTokens(0, "system", 8, kinds(text=5, template=3), 0.2, 8192, 0, 8),
        MessageTokens(
            1, "user", 17, kinds(text=5, image=8, template=4), 0.425, 17408, 8, 25
        ),
        MessageTokens(2, "assistant", 8, kinds(text=4, template=4), 0.2, 8192, 25, 33),
        MessageTokens(None, None, 7, kinds(template=7), 0.175, 7168, 33, 40),
    )
    assert sum(entry.tokens for entry in entries) == 40


def test_media_overhead_inside_an_item_stays_with_its_message() -> None:
    spans = (
        TokenSpan(0, 2, "template"),
        TokenSpan(2, 6, "video", 0, 0, "user"),
        TokenSpan(6, 7, "template", 0, 0, "user"),  # frame timestamp
        TokenSpan(7, 11, "video", 0, 0, "user"),
        TokenSpan(11, 13, "template"),
    )
    report = make_report(
        total_tokens=13,
        text_tokens=0,
        image_tokens=0,
        video_tokens=8,
        template_tokens=5,
        segments=(TokenSegment(0, 0, "user", "video", 8),),
        spans=spans,
    )

    first, closing = report.tokens_by_message()

    assert (first.tokens, first.by_kind["template"], first.end) == (11, 3, 11)
    assert (closing.message_index, closing.tokens) == (None, 2)


def test_without_spans_template_tokens_go_to_the_closing_entry() -> None:
    entries = make_report(spans=()).tokens_by_message()

    assert [(e.message_index, e.tokens) for e in entries] == [
        (0, 5),
        (1, 13),
        (2, 4),
        (None, 18),
    ]
    assert {e.start for e in entries} == {None}
    assert sum(e.tokens for e in entries) == 40


def test_no_kv_estimate_and_no_closing_tokens() -> None:
    spans = SPANS[:-1]
    report = make_report(
        total_tokens=33, template_tokens=11, spans=spans, kv_cache_bytes=None
    )

    entries = report.tokens_by_message()

    assert [e.message_index for e in entries] == [0, 1, 2]
    assert {e.kv_cache_bytes for e in entries} == {None}


def test_messages_csv_and_json() -> None:
    report = make_report()

    rows = list(csv.DictReader(io.StringIO(report.messages_csv())))
    payload = json.loads(report.to_json())

    assert rows[1]["role"] == "user"
    assert (rows[1]["tokens"], rows[1]["image"], rows[1]["template"]) == (
        "17",
        "8",
        "4",
    )
    assert rows[-1]["message_index"] == ""
    by_message = payload["derived"]["tokens_by_message"]
    assert [m["tokens"] for m in by_message] == [8, 17, 8, 7]


def test_terminal_view_shows_messages_and_largest() -> None:
    from rich.console import Console

    from mllm_tokens.display import render_report

    console = Console(width=120, record=True, color_system=None)
    console.print(render_report(make_report(), width=40))
    output = console.export_text()

    assert "Messages" in output
    assert "Largest: message 1 (user), 17 tokens, 42.5% of the sequence." in output
    assert "after last message" in output
    assert "text 5, image 8, template 4" in output


def test_terminal_view_skips_messages_for_one_message() -> None:
    from rich.console import Console

    from mllm_tokens.display import render_report

    spans = (TokenSpan(0, 2, "template"), TokenSpan(2, 6, "text", 0, 0, "user"))
    report = make_report(
        total_tokens=6,
        text_tokens=4,
        image_tokens=0,
        template_tokens=2,
        segments=(TokenSegment(0, 0, "user", "text", 4),),
        spans=spans,
    )
    console = Console(width=120, record=True, color_system=None)
    console.print(render_report(report, width=40))

    assert "Largest: message" not in console.export_text()


def test_html_payload_has_messages() -> None:
    import re

    from mllm_tokens.html_report import render_html

    page = render_html(make_report())
    match = re.search(
        r'<script type="application/json" id="report-payload">(.*?)</script>',
        page,
        re.DOTALL,
    )
    payload = json.loads(match.group(1))

    assert [m["message"] for m in payload["messages"]] == [0, 1, 2, None]
    assert payload["messages"][1]["by_kind"]["image"] == 8
    assert payload["messages"][1]["kv_cache"] == "17.00 KiB"
    assert 'id="messages-card"' in page
