import json
import re
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import mllm_tokens.fit as fit_module
from mllm_tokens import Audio, Image, Video, analyzer
from mllm_tokens.cli import app
from mllm_tokens.fit import fit, parse_bytes

PER_TOKEN = 10


class FakeAnalyzer:
    """Prompt = 20 tokens + per item: 100 per image, 30 per second of video
    (at most ``cap`` media tokens), or 25 per second of audio."""

    calls: list[tuple[str, int]] = []

    def __init__(self, model_id="toy", context=1000, cap=None):
        self.model_id, self.context, self.cap = model_id, context, cap

    @classmethod
    def load(cls, **options):
        def load(model_id, *, trust_remote_code=False):
            return cls(model_id, **options)

        return load

    def analyze(self, messages, *, kv_cache_dtype="bfloat16"):
        content = messages[0].content
        media = [c for c in content if isinstance(c, Image | Video | Audio)]
        kinds = {"image": 0, "video": 0, "audio": 0}
        for item in media:
            if isinstance(item, Image):
                kinds["image"] += 100
            else:
                seconds = int(re.search(r"_(\d+)s", item.path.name).group(1))
                kind = "video" if isinstance(item, Video) else "audio"
                kinds[kind] += seconds * (30 if kind == "video" else 25)
        if self.cap is not None:
            kinds = {k: min(v, self.cap) for k, v in kinds.items()}
        total = 20 + sum(kinds.values())
        amount = len(media) if media and isinstance(media[0], Image) else None
        FakeAnalyzer.calls.append((self.model_id, amount or total))
        return SimpleNamespace(
            total_tokens=total,
            tokens_by_kind=lambda: kinds,
            kv_cache_bytes=total * PER_TOKEN,
            kv_cache_bytes_per_token=PER_TOKEN,
            metadata={"max_position_embeddings": self.context},
        )


@pytest.fixture(autouse=True)
def cheap_media(monkeypatch):
    def touch(path, *args, **kwargs):
        path.write_bytes(b"")

    for name in ("make_image", "make_video", "make_audio"):
        monkeypatch.setattr(fit_module, name, touch)
    FakeAnalyzer.calls = []


def run(modality, tmp_path, load=None, **options):
    return fit(
        ["toy"],
        modality,
        workdir=tmp_path,
        load_analyzer=load or FakeAnalyzer.load(),
        **options,
    ).results[0]


def test_images_from_a_linear_guess(tmp_path) -> None:
    result = run("image", tmp_path)

    # 20 + 9 x 100 = 920 fits 1,000; ten images need 1,020.
    assert result.max_amount == 9
    assert (result.at_max.total_tokens, result.over.total_tokens) == (920, 1020)
    assert [p.amount for p in result.probes] == [1, 2, 9, 10]
    assert result.budget == {"context": 1000} and not result.limited


def test_memory_budget_and_reserve(tmp_path) -> None:
    # 5,000 bytes of KV cache hold 500 tokens; 100 are kept for the answer.
    result = run("image", tmp_path, memory_bytes=5000, reserve=100)

    assert result.budget == {"context": 1000, "memory": 500}
    assert result.budget_tokens == 400
    assert result.max_amount == 3


def test_duration_bisection(tmp_path) -> None:
    result = run("video", tmp_path)

    # 20 + 30 x 32 = 980 fits; 33 s needs 1,010.
    assert result.max_amount == 32
    assert result.over.amount == 33
    # Doubling to 64, then bisection down to 33.
    assert {1, 2, 4, 8, 16, 32, 64} <= {p.amount for p in result.probes}
    assert len(result.probes) == 12


def test_capped_input_reaches_the_search_limit(tmp_path) -> None:
    result = run("audio", tmp_path, load=FakeAnalyzer.load(cap=500), max_amount=100)

    assert (result.max_amount, result.limited, result.over) == (100, True, None)
    assert result.at_max.media_tokens == 500


def test_nothing_fits_and_errors(tmp_path) -> None:
    small = run("image", tmp_path, context=50)
    unknown = run("image", tmp_path, load=FakeAnalyzer.load(context=None))

    assert small.max_amount == 0 and small.at_max is None
    assert small.over.amount == 1
    assert "give a context or memory" in unknown.error
    with pytest.raises(ValueError, match="modality"):
        fit(["toy"], "text")
    with pytest.raises(ValueError, match="reserve"):
        fit(["toy"], "image", reserve=-1)


def test_inputs_too_short_to_analyse_are_skipped(tmp_path) -> None:
    class NeedsFourSeconds(FakeAnalyzer):
        def analyze(self, messages, **options):
            name = messages[0].content[0].path.name
            if int(re.search(r"_(\d+)s", name).group(1)) < 4:
                raise ValueError("too few frames")
            return super().analyze(messages, **options)

    result = run("video", tmp_path, load=NeedsFourSeconds.load())
    never = run("video", tmp_path, load=NeedsFourSeconds.load(), max_amount=2)

    assert (result.min_amount, result.max_amount) == (4, 32)
    assert result.shorter_error == "ValueError: too few frames"
    assert "too few frames" in never.error


def test_parse_bytes() -> None:
    assert parse_bytes("8GiB") == 8 * 2**30
    assert parse_bytes("1.5 GB") == 1_500_000_000
    assert parse_bytes("2048") == 2048
    for bad in ("8 GiBs", "abc", "0"):
        with pytest.raises(ValueError, match="size"):
            parse_bytes(bad)


def test_report_views(tmp_path) -> None:
    from rich.console import Console

    from mllm_tokens.display import render_fit

    report = fit(
        ["toy", "capped"],
        "video",
        workdir=tmp_path,
        load_analyzer=lambda model_id, **_: FakeAnalyzer(
            model_id, cap=100 if model_id == "capped" else None
        ),
        max_amount=50,
        reserve=10,
    )
    console = Console(width=200, record=True, color_system=None)
    console.print(render_fit(report))
    output = console.export_text()
    payload = json.loads(report.to_json())

    assert "What fits: seconds of 1280×720 video (4 fps source)" in output
    assert "990 (context − 10)" in output
    assert "32 s" in output and "50 s+" in output
    assert "search limit (50 s) reached" in output
    assert payload["results"][0]["max_amount"] == 32


def test_cli(monkeypatch) -> None:
    monkeypatch.setattr(
        analyzer,
        "Analyzer",
        SimpleNamespace(from_pretrained=FakeAnalyzer.load()),
    )
    runner = CliRunner()

    table = runner.invoke(app, ["fit", "image", "-m", "toy", "--reserve", "100"])
    as_json = runner.invoke(
        app, ["fit", "image", "-m", "toy", "--memory", "5000", "-f", "json"]
    )
    bad = runner.invoke(app, ["fit", "image", "-m", "toy", "--memory", "lots"])

    assert table.exit_code == 0, table.output
    assert "8 images" in table.output
    assert json.loads(as_json.stdout)["results"][0]["max_amount"] == 4
    assert bad.exit_code == 2
