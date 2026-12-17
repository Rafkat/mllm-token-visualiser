from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_options import PlainAdapter
from typer.testing import CliRunner

from mllm_tokens import Message, Text, Video, analyzer
from mllm_tokens.adapters.base import VIDEO_SAMPLING_OPTIONS
from mllm_tokens.adapters.gemma4 import Gemma4Adapter
from mllm_tokens.adapters.minicpmo45 import MiniCPMo45Adapter, video_frame_times
from mllm_tokens.adapters.nemotron import NemotronAdapter
from mllm_tokens.adapters.qwen3omni import Qwen3OmniAdapter
from mllm_tokens.adapters.qwen3vl import Qwen3VLAdapter
from mllm_tokens.adapters.wemm import WeMMVideoAdapter
from mllm_tokens.analyzer import Analyzer
from mllm_tokens.cli import app

VIDEO_CHAT = [{"role": "user", "content": [{"type": "video", "video": "v.mp4"}]}]
TEXT_CHAT = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]


def adapter(cls, **options):
    return cls("m", None, None, options)


def test_each_family_maps_the_options_to_its_processor() -> None:
    qwen = adapter(Qwen3VLAdapter, num_frames=16)
    omni = adapter(Qwen3OmniAdapter, num_frames=16)
    omni_default = adapter(Qwen3OmniAdapter)
    wemm = adapter(WeMMVideoAdapter, video_fps=1)

    # Qwen3-VL's default fps=2 excludes num_frames, so it is cleared.
    assert qwen._video_processor_kwargs(VIDEO_CHAT) == {"num_frames": 16, "fps": None}
    assert adapter(Qwen3VLAdapter, video_fps=1)._video_processor_kwargs(VIDEO_CHAT) == {
        "fps": 1.0
    }
    assert wemm._video_processor_kwargs(VIDEO_CHAT) == {"fps": 1.0}
    # Qwen3-Omni's processor samples only when asked; 2 fps by default.
    assert omni._video_template_kwargs(VIDEO_CHAT) == {
        "processor_kwargs": {"do_sample_frames": True, "num_frames": 16}
    }
    assert omni_default._video_template_kwargs(VIDEO_CHAT) == {
        "processor_kwargs": {"do_sample_frames": True, "fps": 2.0}
    }
    omni_rate = adapter(Qwen3OmniAdapter, video_fps=1)
    assert omni_rate._video_template_kwargs(VIDEO_CHAT) == {
        "processor_kwargs": {"do_sample_frames": True, "fps": 1.0}
    }
    # apply_chat_template takes them in processor_kwargs, except WeMM's.
    assert qwen._video_template_kwargs(VIDEO_CHAT) == {
        "processor_kwargs": {"num_frames": 16, "fps": None}
    }
    assert wemm._video_template_kwargs(VIDEO_CHAT) == {"fps": 1.0}
    # Nothing is passed without video, or without the options.
    assert qwen._video_processor_kwargs(TEXT_CHAT) == {}
    assert omni._video_template_kwargs(TEXT_CHAT) == {}
    assert adapter(Qwen3VLAdapter)._video_processor_kwargs(VIDEO_CHAT) == {}


def test_which_adapters_accept_which_option() -> None:
    gemma = adapter(Gemma4Adapter, num_frames=16, video_fps=1)

    # Gemma 4's fixed num_frames=32 overrides fps: only a frame count applies.
    assert gemma.options == {"num_frames": 16}
    assert gemma.ignored_options == ("video_fps",)
    for cls in (Qwen3VLAdapter, Qwen3OmniAdapter, NemotronAdapter, WeMMVideoAdapter):
        assert set(VIDEO_SAMPLING_OPTIONS) <= set(cls.OPTIONS)
    assert set(VIDEO_SAMPLING_OPTIONS) <= set(MiniCPMo45Adapter.OPTIONS)


def test_invalid_options() -> None:
    with pytest.raises(ValueError, match="not both"):
        adapter(Qwen3VLAdapter, num_frames=16, video_fps=1)
    with pytest.raises(ValueError, match="num_frames"):
        adapter(Qwen3VLAdapter, num_frames=0)
    with pytest.raises(ValueError, match="num_frames"):
        adapter(Qwen3VLAdapter, num_frames=2.5)
    with pytest.raises(ValueError, match="video_fps"):
        adapter(Qwen3VLAdapter, video_fps=0)
    for bad in (True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="video_fps"):
            adapter(Qwen3VLAdapter, video_fps=bad)
        with pytest.raises(ValueError, match="num_frames"):
            adapter(Qwen3VLAdapter, num_frames=bad)


def test_minicpm_frame_times() -> None:
    # Default: one frame per started second, or 64 spread over a 0.1 s grid.
    assert video_frame_times(10.5) == [float(i) for i in range(11)]
    assert len(video_frame_times(100.0)) == 64
    # num_frames: exactly that many over the grid, no cap.
    assert video_frame_times(10.0, num_frames=4) == [0.0, 3.3, 6.6, 9.9]
    assert len(video_frame_times(600.0, num_frames=128)) == 128
    # video_fps: another rate, with the same 64-frame cap.
    assert video_frame_times(10.0, fps=2) == [i / 2 for i in range(20)]
    assert len(video_frame_times(60.0, fps=2)) == 64


def test_nemotron_samples_an_exact_frame_count(tmp_path: Path) -> None:
    from mllm_tokens.sweep import make_video

    path = tmp_path / "v.mp4"
    make_video(path, 10, 64, 48, 4)  # 40 frames

    video, metadata = NemotronAdapter.load_video(path, num_frames=5)
    repeated, _ = NemotronAdapter.load_video(path, num_frames=50)
    default, default_metadata = NemotronAdapter.load_video(path)

    assert video.shape[0] == 5
    assert metadata.frames_indices == [0, 10, 20, 29, 39]
    assert metadata.fps == pytest.approx(5 * 4 / 40)  # frames spread over 10 s
    assert repeated.shape[0] == 50  # more than the source: frames repeat
    assert default.shape[0] == 20 and default_metadata.fps == 2


def test_report_warns_about_non_default_sampling() -> None:
    class VideoAdapter(PlainAdapter):
        OPTIONS = VIDEO_SAMPLING_OPTIONS

        def analyze(self, messages, **options):
            return replace(super().analyze(messages, **options), video_tokens=10)

    message = [Message.user(Video("v.mp4"), Text("hi"))]
    report = Analyzer(VideoAdapter("m", None, None, {"num_frames": 8})).analyze(message)
    text_only = Analyzer(PlainAdapter("m", None, None)).analyze(message)

    assert report.metadata["options"] == {"num_frames": 8}
    assert "num_frames=8 instead of the model's default" in report.warnings[0]
    assert text_only.warnings == ()


def test_cli_flags(monkeypatch) -> None:
    calls = []

    def from_pretrained(model_id, *, trust_remote_code=False, options=None):
        calls.append(options)
        return Analyzer(PlainAdapter(model_id, None, None, options))

    monkeypatch.setattr(
        analyzer, "Analyzer", SimpleNamespace(from_pretrained=from_pretrained)
    )
    runner = CliRunner()

    frames = runner.invoke(app, ["analyze", "m", "hi", "--num-frames", "16"])
    rate = runner.invoke(app, ["analyze", "m", "hi", "--video-fps", "0.5"])
    both = runner.invoke(
        app, ["analyze", "m", "hi", "--num-frames", "16", "--video-fps", "1"]
    )

    assert frames.exit_code == 0 and rate.exit_code == 0, frames.output
    assert calls == [{"num_frames": 16}, {"video_fps": 0.5}]
    assert both.exit_code == 2 and "not both" in both.output
