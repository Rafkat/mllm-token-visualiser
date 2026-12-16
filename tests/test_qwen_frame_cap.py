from types import SimpleNamespace

import pytest
from test_options import PlainAdapter
from typer.testing import CliRunner

from mllm_tokens import analyzer
from mllm_tokens.adapters.qwen3_5 import Qwen3_5Adapter, Qwen4Adapter
from mllm_tokens.adapters.qwen3omni import Qwen3OmniAdapter
from mllm_tokens.adapters.qwen3vl import FRAME_CAP_OPTION, Qwen3VLAdapter
from mllm_tokens.adapters.wemm import WeMMVideoAdapter
from mllm_tokens.analyzer import Analyzer
from mllm_tokens.cli import _options, app

VIDEO_CHAT = [{"role": "user", "content": [{"type": "video", "video": "v.mp4"}]}]
TEXT_CHAT = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]

# Transformers 5.26's Qwen3-VL video processor has the class attribute.
WITH_CAP = SimpleNamespace(video_processor=SimpleNamespace(cap_pixels_per_frame=None))
WITHOUT_CAP = SimpleNamespace(video_processor=SimpleNamespace())


class CapAdapter(PlainAdapter):
    OPTIONS = (FRAME_CAP_OPTION,)


def adapter(processor, **options):
    return Qwen3VLAdapter("m", processor, None, options)


def test_cap_is_on_by_default_for_video() -> None:
    assert adapter(WITH_CAP)._video_processor_kwargs(VIDEO_CHAT) == {
        "cap_pixels_per_frame": True
    }
    assert adapter(WITH_CAP, num_frames=8)._video_template_kwargs(VIDEO_CHAT) == {
        "processor_kwargs": {"num_frames": 8, "fps": None, "cap_pixels_per_frame": True}
    }
    assert adapter(WITH_CAP)._frame_cap_warnings(VIDEO_CHAT) == ()
    # Nothing without video.
    assert adapter(WITH_CAP)._video_processor_kwargs(TEXT_CHAT) == {}


def test_cap_can_be_turned_off_with_a_warning() -> None:
    off = adapter(WITH_CAP, cap_pixels_per_frame=False)
    assert off._video_processor_kwargs(VIDEO_CHAT) == {"cap_pixels_per_frame": False}
    (warning,) = off._frame_cap_warnings(VIDEO_CHAT)
    assert "cap_pixels_per_frame is off" in warning
    assert off._frame_cap_warnings(TEXT_CHAT) == ()


def test_older_processors_without_the_cap_get_a_warning() -> None:
    old = adapter(WITHOUT_CAP)
    assert old._video_processor_kwargs(VIDEO_CHAT) == {}
    (warning,) = old._frame_cap_warnings(VIDEO_CHAT)
    assert "no per-frame pixel cap" in warning


def test_option_must_be_a_bool_and_only_qwen3_vl_family_takes_it() -> None:
    with pytest.raises(ValueError, match="True or False"):
        adapter(WITH_CAP, cap_pixels_per_frame="yes")
    for cls in (Qwen3VLAdapter, Qwen3_5Adapter, Qwen4Adapter):
        assert FRAME_CAP_OPTION in cls.OPTIONS
    # Qwen3-Omni uses its own video processor defaults.
    omni = Qwen3OmniAdapter("m", None, None, {FRAME_CAP_OPTION: False})
    assert omni.ignored_options == (FRAME_CAP_OPTION,)
    wemm = WeMMVideoAdapter("m", WITH_CAP, None, {FRAME_CAP_OPTION: False})
    assert wemm.ignored_options == (FRAME_CAP_OPTION,)
    assert wemm._video_template_kwargs(VIDEO_CHAT) == {}
    assert not any(FRAME_CAP_OPTION in note for note in wemm.ASSUMPTIONS)


def test_cli_flag_turns_the_cap_off(monkeypatch) -> None:
    assert _options(frame_cap=False) == {"cap_pixels_per_frame": False}
    assert _options(frame_cap=True) is None

    seen = {}

    def fake_from_pretrained(model_id, *, trust_remote_code=False, options=None):
        seen["options"] = options
        return Analyzer(CapAdapter(model_id, None, None, options))

    monkeypatch.setattr(
        analyzer, "Analyzer", SimpleNamespace(from_pretrained=fake_from_pretrained)
    )
    result = CliRunner().invoke(app, ["analyze", "m", "hi", "--no-frame-cap"])
    assert result.exit_code == 0, result.output
    assert seen["options"] == {"cap_pixels_per_frame": False}
