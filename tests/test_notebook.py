import html
import re

from test_conversations import FakeAnalyzer, conversations
from test_messages import make_report
from test_turns import CHAT, FakeTemplate

from mllm_tokens import analyze_conversations
from mllm_tokens.notebook import iframe
from mllm_tokens.turns import analyze_turns


def page_of(output: str) -> str:
    match = re.fullmatch(r'<iframe srcdoc="([^"]*)" .*</iframe>', output, re.DOTALL)
    assert match, output[:200]
    return html.unescape(match.group(1))


def test_iframe_escapes_the_page() -> None:
    page = '<p class="x">a & b</p><script>alert("hi")</script>'

    output = iframe(page, height=300)

    assert page_of(output) == page
    assert "height:300px" in output
    assert "<script>" not in output.split('" style=')[0]


def test_reports_show_their_page_in_notebooks() -> None:
    reports = [
        make_report(),
        analyze_conversations(FakeAnalyzer(), conversations()),
        analyze_turns(FakeTemplate(), CHAT),
    ]

    for report in reports:
        assert page_of(report._repr_html_()) == report.to_html()
