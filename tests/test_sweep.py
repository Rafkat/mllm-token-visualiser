import csv
import io
import json
import wave
from dataclasses import replace

import pytest
from typer.testing import CliRunner

from mllm_tokens import Audio, Image, MediaDetail, TokenReport, Video, analyzer
from mllm_tokens.cli import app
from mllm_tokens.sweep import (
    SweepResult,
    make_audio,
    make_image,
    make_video,
    parse_size,
    sweep,
)


def media_report(model_id: str, item) -> TokenReport:
    """Fake counts derived from the generated file's real properties."""
    counts = dict.fromkeys(("text", "image", "video", "audio"), 0)
    properties = {}
    if isinstance(item, Image):
        from PIL import Image as PILImage

        with PILImage.open(item.path) as image:
            counts["image"] = image.width * image.height // 256
    elif isinstance(item, Video):
        import av

        with av.open(str(item.path)) as container:
            frames = sum(1 for _ in container.decode(video=0))
        counts["video"] = frames * 10
        properties["frames_sampled"] = frames
    else:
        with wave.open(str(item.path)) as audio:
            counts["audio"] = audio.getnframes() // 640
    total = sum(counts.values()) + 6
    modality = next(k for k, v in counts.items() if v)
    return TokenReport(
        model_id=model_id,
        total_tokens=total,
        text_tokens=2,
        image_tokens=counts["image"],
        video_tokens=counts["video"],
        audio_tokens=counts["audio"],
        template_tokens=4,
        token_id_bytes=total * 8,
        kv_cache_bytes=total * 1024,
        kv_cache_bytes_per_token=1024,
        media=(
            MediaDetail(
                0, 0, "user", modality, str(item.path), 1, properties=properties
            ),
        ),
    )


class FakeAnalyzer:
    def __init__(self, model_id):
        self.model_id = model_id

    @classmethod
    def from_pretrained(cls, model_id, *, trust_remote_code=False):
        if model_id == "broken/model":
            raise ValueError("Unsupported model")
        return cls(model_id)

    def analyze(self, messages, *, kv_cache_dtype="bfloat16", **_):
        item = messages[0].content[0]
        if self.model_id == "no-audio/model" and isinstance(item, Audio):
            raise ValueError("Not supported input type: audio")
        return media_report(self.model_id, item)


def test_parse_size() -> None:
    assert parse_size("1280x720") == (1280, 720)
    assert parse_size("512") == (512, 512)
    assert parse_size(" 64×48 ") == (64, 48)
    with pytest.raises(ValueError, match="WIDTHxHEIGHT"):
        parse_size("12x")
    with pytest.raises(ValueError, match="WIDTHxHEIGHT"):
        parse_size("0x10")


def test_generated_media_have_the_requested_shape(tmp_path) -> None:
    import av
    from PIL import Image as PILImage

    make_image(tmp_path / "a.png", 96, 40)
    make_video(tmp_path / "v.mp4", 1.5, 64, 48, 8)
    make_audio(tmp_path / "a.wav", 2.0)

    with PILImage.open(tmp_path / "a.png") as image:
        assert image.size == (96, 40)
    with av.open(str(tmp_path / "v.mp4")) as container:
        stream = container.streams.video[0]
        frames = sum(1 for _ in container.decode(video=0))
        codec = stream.codec_context
        assert (codec.width, codec.height, frames) == (64, 48, 12)
        assert not container.streams.audio
    with wave.open(str(tmp_path / "a.wav")) as audio:
        assert (audio.getframerate(), audio.getnframes()) == (16_000, 32_000)


def test_video_size_must_be_even(tmp_path) -> None:
    with pytest.raises(ValueError, match="even"):
        make_video(tmp_path / "v.mp4", 1, 63, 48, 8)


def test_image_sweep_points_per_model_and_size() -> None:
    result = sweep(
        ["org/a", "org/b"],
        "image",
        sizes=[(64, 64), (128, 64)],
        load_analyzer=FakeAnalyzer.from_pretrained,
    )

    assert result.models() == ["org/a", "org/b"]
    assert result.labels() == ["64×64", "128×64"]
    point = result.point("org/b", "128×64")
    assert (point.media_tokens, point.width, point.height) == (32, 128, 64)
    assert point.x == pytest.approx(0.008192)
    assert point.kv_cache_bytes == point.total_tokens * 1024


def test_video_sweep_records_frames_and_settings() -> None:
    result = sweep(
        ["org/a"],
        "video",
        seconds=[0.5, 1],
        video_size=(32, 24),
        fps=4,
        load_analyzer=FakeAnalyzer.from_pretrained,
    )

    assert [(p.seconds, p.frames, p.media_tokens) for p in result.points] == [
        (0.5, 2, 20),
        (1.0, 4, 40),
    ]
    assert result.settings == {
        "kv_cache_dtype": "bfloat16",
        "width": 32,
        "height": 24,
        "fps": 4,
    }
    assert result.points[0].tokens_per_frame == 10
    assert result.points[0].effective_fps == 4
    assert result.points[0].processed_width is None


def test_video_sweep_tracks_changes_across_sizes_and_errors() -> None:
    class Rounded(FakeAnalyzer):
        def analyze(self, messages, **options):
            report = super().analyze(messages, **options)
            video = report.media[0]
            frames = video.properties["frames_sampled"]
            if frames == 8:
                raise ValueError("input failed")
            video.properties.update(
                processed_width=32 if frames == 4 else 16,
                processed_height=16,
                frames_sampled=4,
            )
            # Soundtrack properties must never replace video metrics.
            audio = replace(video, modality="audio", properties={"frames_sampled": 99})
            return replace(report, media=(video, audio))

    result = sweep(
        ["org/a", "broken/model"],
        "video",
        seconds=[4, 2, 1],
        video_size=(32, 24),
        fps=4,
        load_analyzer=Rounded.from_pretrained,
    )
    point = result.points[0]
    assert point.effective_fps == 1
    assert point.tokens_per_frame == 40
    assert (point.processed_width, point.processed_height) == (16, 16)
    assert result.points[1].error and result.points[1].effective_fps is None
    assert result.video_changes() == [
        "org/a · 1 s → 4 s · pixels per frame fell from 512 to 256",
        "org/a · 1 s → 4 s · effective fps fell from 4 to 1",
    ]
    assert json.loads(result.to_json())["points"][0]["tokens_per_frame"] == 40
    rows = list(csv.DictReader(io.StringIO(result.to_csv())))
    assert rows[0]["processed_width"] == "16" and rows[1]["effective_fps"] == ""
    page = result.to_html()
    assert 'id="detail-chart"' in page and '"processed_width": 16' in page
    assert "pixels per frame fell from 512 to 256" in page


def test_fractional_duration_uses_encoded_frames() -> None:
    result = sweep(
        ["org/a"],
        "video",
        seconds=[0.1, 0.6],
        video_size=(32, 24),
        fps=4,
        load_analyzer=FakeAnalyzer.from_pretrained,
    )
    assert [p.effective_fps for p in result.points] == [4, 4]
    assert result.video_changes() == []
    with pytest.raises(ValueError, match="durations"):
        sweep(["org/a"], "video", seconds=[float("nan")])


def test_failures_become_error_points_and_others_continue() -> None:
    seen = []
    result = sweep(
        ["broken/model", "no-audio/model", "org/a"],
        "audio",
        seconds=[1],
        load_analyzer=FakeAnalyzer.from_pretrained,
        on_point=seen.append,
    )

    errors = {p.model_id: p.error for p in result.points}
    assert errors["broken/model"] == "ValueError: Unsupported model"
    assert errors["no-audio/model"] == "ValueError: Not supported input type: audio"
    assert errors["org/a"] is None
    assert result.point("org/a", "1 s").media_tokens == 25
    assert len(seen) == 3


def test_sweep_rejects_unknown_modality_and_no_models() -> None:
    with pytest.raises(ValueError, match="modality"):
        sweep(["org/a"], "text")
    with pytest.raises(ValueError, match="at least one model"):
        sweep([], "image")


def make_result() -> SweepResult:
    return sweep(
        ["org/a", "broken/model"],
        "image",
        sizes=[(32, 32), (64, 64)],
        load_analyzer=FakeAnalyzer.from_pretrained,
    )


def test_exports() -> None:
    result = make_result()

    rows = list(csv.DictReader(io.StringIO(result.to_csv())))
    payload = json.loads(result.to_json())
    page = result.to_html()

    assert rows[1]["label"] == "64×64" and rows[1]["media_tokens"] == "16"
    assert rows[2]["error"] == "ValueError: Unsupported model"
    assert payload["x_label"] == "Image size (megapixels)"
    assert len(payload["points"]) == 4
    assert page.startswith("<!doctype html>")
    assert "<title>Token growth: image</title>" in page
    assert '"models": ["org/a", "broken/model"]' in page.replace("\\u0026", "&")
    assert "<link" not in page and "https://" not in page


runner = CliRunner()


@pytest.fixture
def fake_analyzer(monkeypatch):
    monkeypatch.setattr(analyzer, "Analyzer", FakeAnalyzer)


def test_cli_sweep_table(fake_analyzer) -> None:
    result = runner.invoke(
        app,
        ["sweep", "image", "-m", "org/a", "-m", "broken/model", "--sizes", "32x32,64"],
    )

    assert result.exit_code == 0, result.output
    assert "Image tokens" in result.output
    assert "KV cache (est.), whole prompt" in result.output
    assert "64×64" in result.output and "16" in result.output
    assert "Error: broken/model, 32×32: ValueError" in result.output


def test_cli_sweep_video_detail(fake_analyzer) -> None:
    result = runner.invoke(
        app,
        [
            "sweep",
            "video",
            "-m",
            "org/a",
            "--seconds",
            "1",
            "--video-size",
            "32x24",
            "--fps",
            "4",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Video detail · source 32×24 at 4 fps" in result.output
    assert "Tok/frame" in result.output


def test_cli_sweep_html_from_suffix(fake_analyzer, tmp_path) -> None:
    output = tmp_path / "curve.html"
    result = runner.invoke(
        app,
        ["sweep", "audio", "-m", "org/a", "--seconds", "1,2", "-o", str(output)],
    )

    assert result.exit_code == 0, result.output
    assert "Token growth: audio" in output.read_text()


def test_cli_sweep_bad_values_and_all_errors(fake_analyzer) -> None:
    bad = runner.invoke(app, ["sweep", "video", "-m", "org/a", "--seconds", "a,b"])
    negative = runner.invoke(app, ["sweep", "audio", "-m", "org/a", "--seconds", "-1"])
    failed = runner.invoke(
        app, ["sweep", "image", "-m", "broken/model", "--sizes", "32", "-f", "json"]
    )

    assert bad.exit_code != 0 and "invalid --seconds" in bad.output
    assert negative.exit_code != 0
    assert failed.exit_code == 1
