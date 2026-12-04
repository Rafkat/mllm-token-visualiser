from types import SimpleNamespace

from typer.testing import CliRunner

from mllm_tokens import Message, Text, analyzer
from mllm_tokens.adapters.base import ModelAdapter
from mllm_tokens.analyzer import Analyzer
from mllm_tokens.cli import app
from mllm_tokens.report import TokenReport


class PlainAdapter(ModelAdapter):
    """An adapter without options."""

    def analyze(self, messages, *, add_generation_prompt=True, kv_cache_dtype="x"):
        return TokenReport(
            model_id=self.model_id,
            total_tokens=1,
            text_tokens=1,
            image_tokens=0,
            video_tokens=0,
            audio_tokens=0,
            template_tokens=0,
            token_id_bytes=8,
            kv_cache_bytes=None,
            kv_cache_bytes_per_token=None,
        )


class SlicingAdapter(PlainAdapter):
    OPTIONS = ("max_slice_nums",)


def test_options_go_to_adapters_that_use_them() -> None:
    message = [Message.user(Text("hi"))]

    used = Analyzer(SlicingAdapter("m", None, None, {"max_slice_nums": 4}))
    ignored = Analyzer(PlainAdapter("m", None, None, {"max_slice_nums": 4}))
    plain = Analyzer(PlainAdapter("m", None, None))

    assert used._adapter.options == {"max_slice_nums": 4}
    report = used.analyze(message)
    assert report.metadata["options"] == {"max_slice_nums": 4}
    assert report.warnings == ()
    warned = ignored.analyze(message)
    assert "max_slice_nums do not apply to PlainAdapter" in warned.warnings[0]
    assert "options" not in warned.metadata
    assert plain.analyze(message).warnings == ()


def test_cli_passes_max_slice_nums(monkeypatch) -> None:
    calls = []

    def from_pretrained(model_id, *, trust_remote_code=False, options=None):
        calls.append(options)
        return Analyzer(SlicingAdapter(model_id, None, None, options))

    monkeypatch.setattr(
        analyzer, "Analyzer", SimpleNamespace(from_pretrained=from_pretrained)
    )
    runner = CliRunner()

    sliced = runner.invoke(app, ["analyze", "m", "hi", "--max-slice-nums", "4"])
    default = runner.invoke(app, ["analyze", "m", "hi"])
    bad = runner.invoke(app, ["analyze", "m", "hi", "--max-slice-nums", "0"])

    assert sliced.exit_code == 0 and default.exit_code == 0, sliced.output
    assert calls == [{"max_slice_nums": 4}, None]
    assert bad.exit_code == 2
