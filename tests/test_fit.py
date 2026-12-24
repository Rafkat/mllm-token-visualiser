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

    caps_frames = True

    def frames(self, media):
        """Two frames per second of video, at most ``cap // 15`` with a cap."""
        seconds = [
            int(re.search(r"_(\d+)s", item.path.name).group(1))
            for item in media
            if isinstance(item, Video)
        ]
        limit = self.cap // 15 if self.cap is not None and self.caps_frames else None
        return [2 * s if limit is None else min(2 * s, limit) for s in seconds]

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
        frames = [
            SimpleNamespace(modality="video", properties={"frames_sampled": f})
            for f in self.frames(media)
        ]
        return SimpleNamespace(
            media=frames,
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


def test_fit_retains_options_and_deduplicates_warnings(tmp_path) -> None:
    from rich.console import Console

    class Warned(FakeAnalyzer):
        def analyze(self, messages, **options):
            report = super().analyze(messages, **options)
            report.metadata["options"] = {"num_frames": 4}
            report.warnings = ("soundtrack ignored",)
            if report.total_tokens > 100:
                report.warnings += ("long video",)
            return report

    report = fit(
        ["toy"],
        "video",
        options={"num_frames": 4, "soundtrack": True},
        workdir=tmp_path,
        load_analyzer=lambda model, **kwargs: Warned(model),
    )
    data = json.loads(report.to_json())
    assert data["settings"]["options"]["soundtrack"] is True
    assert data["results"][0]["accepted_options"] == {"num_frames": 4}
    assert data["results"][0]["warnings"] == ["soundtrack ignored", "long video"]
    console = Console(record=True, width=160)
    report.show(console=console)
    assert console.export_text().count("toy: soundtrack ignored") == 1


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


@pytest.mark.parametrize(
    ("context", "best", "over"),
    [(99, 0, 1), (489, 5, 6), (490, 7, 8), (540, 8, None)],
)
def test_exhaustive_fit_recovers_after_a_resolution_drop(
    tmp_path, context, best, over
) -> None:
    totals = [100, 200, 300, 400, 480, 520, 490, 540]

    class Rounded(FakeAnalyzer):
        def analyze(self, messages, **options):
            report = super().analyze(messages, **options)
            seconds = report.media[0].properties["frames_sampled"] // 2
            report.total_tokens = totals[seconds - 1]
            report.kv_cache_bytes = report.total_tokens * PER_TOKEN
            report.tokens_by_kind = lambda: {"video": report.total_tokens - 20}
            return report

    result = run(
        "video",
        tmp_path,
        load=Rounded.load(),
        context=context,
        exhaustive=True,
        max_amount=len(totals),
    )
    assert [p.total_tokens for p in result.probes] == totals
    assert result.max_amount == best
    assert (result.over.amount if result.over else None) == over
    assert result.limited == (best == len(totals))
    assert len(FakeAnalyzer.calls) == len(totals)
    reverse = run(
        "video",
        tmp_path,
        load=Rounded.load(),
        context=context,
        descending=True,
        max_amount=len(totals),
    )
    assert reverse.max_amount == best
    assert reverse.over == result.over
    assert {p.amount for p in reverse.probes} == {
        1,
        *range(max(1, best), len(totals) + 1),
    }


def test_exhaustive_fit_preserves_processor_failures(tmp_path) -> None:
    class Limited(FakeAnalyzer):
        def analyze(self, messages, **options):
            seconds = self.frames(messages[0].content)[0] // 2
            if seconds < 3:
                raise ValueError("too short")
            if seconds == 5:
                raise RuntimeError("decoder failed")
            return super().analyze(messages, **options)

    valid = run("video", tmp_path, load=Limited.load(), exhaustive=True, max_amount=4)
    assert valid.min_amount == 3 and valid.max_amount == 4
    invalid = run("video", tmp_path, load=Limited.load(), exhaustive=True, max_amount=6)
    assert invalid.error == "RuntimeError: decoder failed"
    with pytest.raises(ValueError, match="max_amount"):
        run("video", tmp_path, exhaustive=True)


def test_descending_needs_an_unambiguous_bound(tmp_path):
    with pytest.raises(ValueError, match="max_amount"):
        run("video", tmp_path, descending=True)
    with pytest.raises(ValueError, match="either"):
        run("video", tmp_path, max_amount=3, descending=True, exhaustive=True)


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


def test_only_first_valid_duration_fits(tmp_path) -> None:
    class NeedsThreeSeconds(FakeAnalyzer):
        def analyze(self, messages, **options):
            if self.frames(messages[0].content)[0] < 6:
                raise ValueError("too few frames")
            return super().analyze(messages, **options)

    result = run("video", tmp_path, load=NeedsThreeSeconds.load(), context=110)
    assert (result.min_amount, result.max_amount, result.over.amount) == (3, 3, 4)
    with pytest.raises(ValueError, match="max_amount"):
        run("image", tmp_path, max_amount=0)


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True])
def test_invalid_fit_bounds_are_rejected_before_probing(tmp_path, invalid) -> None:
    with pytest.raises(ValueError, match="context"):
        run("image", tmp_path, context=invalid)
    with pytest.raises(ValueError, match="max_amount"):
        run("video", tmp_path, exhaustive=True, max_amount=invalid)
    assert not FakeAnalyzer.calls


def test_parse_bytes() -> None:
    assert parse_bytes("8GiB") == 8 * 2**30
    assert parse_bytes("1.5 GB") == 1_500_000_000
    assert parse_bytes("2048") == 2048
    for bad in ("8 GiBs", "abc", "0", "1e999GiB"):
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
    console = Console(width=400, record=True, color_system=None)
    console.print(render_fit(report))
    output = console.export_text()
    payload = json.loads(report.to_json())

    assert "What fits: seconds of 1280×720 video (4 fps source)" in output
    # 32 s at two frames per second; the capped model takes 6 frames.
    assert "64 (1 per 0.5 s)" in output and "6 (1 per 8.3 s)" in output
    assert "capped: the input stops growing by 4 s" in output
    assert "one frame every 8.3 s" in output
    assert payload["results"][0]["at_max"]["frames"] == 64
    assert payload["results"][0]["at_max"]["effective_fps"] == 2
    assert "2 fps effective" in output
    assert "990 (context − 10)" in output
    assert "32 s" in output and "50 s+" in output
    assert "search limit (50 s) reached" in output
    assert "--exhaustive" in output
    assert payload["settings"]["exhaustive"] is False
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


def test_cli_exhaustive_requires_a_bound(monkeypatch) -> None:
    monkeypatch.setattr(
        analyzer, "Analyzer", SimpleNamespace(from_pretrained=FakeAnalyzer.load())
    )
    runner = CliRunner()
    args = ["fit", "video", "-m", "toy", "--exhaustive"]
    missing = runner.invoke(app, args)
    assert missing.exit_code == 2 and "--max" in missing.output
    output = runner.invoke(app, [*args, "--max", "5", "-f", "json"])
    assert output.exit_code == 0, output.output
    data = json.loads(output.stdout)
    assert data["settings"]["exhaustive"] is True
    assert [p["amount"] for p in data["results"][0]["probes"]] == [1, 2, 3, 4, 5]


def test_frames_and_capped_inputs(tmp_path) -> None:
    capped = run("video", tmp_path, load=FakeAnalyzer.load(cap=100))
    growing = run("video", tmp_path)
    audio = run("audio", tmp_path)

    # 100 media tokens from 4 s on (30 per second); 6 frames from 3 s on.
    assert capped.limited and capped.capped_from == 4
    assert capped.at_max.frames == 6
    assert capped.at_max.seconds_per_frame == 3600 / 6
    assert growing.capped_from is None and growing.at_max.frames == 64
    assert audio.at_max.frames is None
    assert capped.shrinking_frames is None and growing.shrinking_frames is None


def test_fixed_frames_with_growing_soundtrack_are_not_a_prompt_cap(tmp_path) -> None:
    class FixedFrames(FakeAnalyzer):
        def frames(self, media):
            return [4]

        def analyze(self, messages, **options):
            report = super().analyze(messages, **options)
            # Fixed 20 video positions and 30 new audio positions per second.
            report.tokens_by_kind = lambda: {
                "video": 20,
                "audio": report.total_tokens - 40,
                "image": 0,
            }
            return report

    result = run("video", tmp_path, load=FixedFrames.load(), max_amount=8)
    assert result.at_max.frames == 4 and result.at_max.total_tokens == 260
    assert result.capped_from is None


def test_frames_that_shrink(tmp_path) -> None:
    from rich.console import Console

    from mllm_tokens.display import render_fit

    class PixelBudget(FakeAnalyzer):
        """Media tokens capped, but two frames per second at any length."""

        caps_frames = False

    report = fit(
        ["budget"],
        "video",
        workdir=tmp_path,
        load_analyzer=lambda model_id, **_: PixelBudget(model_id, cap=100),
        max_amount=50,
    )
    result = report.results[0]
    console = Console(width=400, record=True, color_system=None)
    console.print(render_fit(report))
    output = console.export_text()

    assert result.capped_from is None  # more frames at every length
    first, last = result.shrinking_frames
    assert (first.amount, first.tokens_per_frame) == (1, 15)
    assert (last.amount, last.frames, last.tokens_per_frame) == (50, 100, 1)
    assert "frames get smaller as the video grows: 15 tokens per frame at 1 s" in output


def test_memory_budget_follows_the_layer_layout(tmp_path) -> None:
    class SlidingWindow(FakeAnalyzer):
        """10 bytes per position up to a 100-position window, 2 beyond it."""

        def kv_cache_bytes(self, tokens, dtype="bfloat16"):
            return 10 * min(tokens, 100) + 2 * max(0, tokens - 100)

    result = run(
        "image", tmp_path, load=SlidingWindow.load(context=10**6), memory_bytes=2000
    )

    # 1,000 + 2 x 500 = 2,000 bytes at 600 tokens; 10 bytes per token, the
    # average of a one-image prompt, would allow only 200.
    assert result.budget["memory"] == 600
    assert result.max_amount == 5  # 20 + 5 x 100 = 520 tokens


def test_analyzer_kv_cache_bytes() -> None:
    from mllm_tokens.analyzer import Analyzer

    class Adapter:
        def _kv_cache_bytes(self, tokens, dtype):
            if dtype != "bfloat16":
                raise ValueError(dtype)
            return 4 * tokens

    assert Analyzer(Adapter()).kv_cache_bytes(10) == 40
    assert Analyzer(Adapter()).kv_cache_bytes(10, "fp4") is None
    assert Analyzer(object()).kv_cache_bytes(10) is None
