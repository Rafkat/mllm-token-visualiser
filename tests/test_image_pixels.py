from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_options import PlainAdapter
from typer.testing import CliRunner

from mllm_tokens import Image, Message, Text, analyzer
from mllm_tokens.adapters.base import IMAGE_PIXEL_OPTIONS
from mllm_tokens.adapters.gemma4 import Gemma4Adapter
from mllm_tokens.adapters.lfm3_omni import Lfm3OmniAdapter
from mllm_tokens.adapters.minicpmo45 import MiniCPMo45Adapter
from mllm_tokens.adapters.qwen3_5 import Qwen3_5Adapter
from mllm_tokens.adapters.qwen3omni import Qwen3OmniAdapter
from mllm_tokens.adapters.qwen3vl import Qwen3VLAdapter
from mllm_tokens.adapters.wemm import WeMMVideoAdapter
from mllm_tokens.analyzer import Analyzer, _with_options
from mllm_tokens.cli import _options, app

IMAGE_CHAT = [{"role": "user", "content": [{"type": "image", "image": "a.jpg"}]}]
VIDEO_CHAT = [{"role": "user", "content": [{"type": "video", "video": "v.mp4"}]}]
DEFAULT_SIZE = {"shortest_edge": 65_536, "longest_edge": 16_777_216}


def qwen(cls=Qwen3VLAdapter, size=DEFAULT_SIZE, **options):
    processor = SimpleNamespace(image_processor=SimpleNamespace(size=size))
    return cls("m", processor, None, options)


def test_qwen_adapters_pass_the_bounds_as_image_size() -> None:
    assert qwen(max_pixels=1_000_000)._image_processor_kwargs(IMAGE_CHAT) == {
        "images_kwargs": {"size": {"shortest_edge": 65_536, "longest_edge": 1_000_000}}
    }
    both = qwen(Qwen3_5Adapter, min_pixels=4_096, max_pixels=200_000)
    assert both._video_template_kwargs(IMAGE_CHAT) == {
        "processor_kwargs": {
            "images_kwargs": {"size": {"shortest_edge": 4_096, "longest_edge": 200_000}}
        }
    }
    # Not without images, and not without the options; video is unchanged.
    assert qwen(max_pixels=1_000_000)._image_processor_kwargs(VIDEO_CHAT) == {}
    assert qwen()._image_processor_kwargs(IMAGE_CHAT) == {}


def test_the_missing_bound_must_fit_the_default() -> None:
    with pytest.raises(ValueError, match="larger than max_pixels"):
        qwen(min_pixels=20_000_000)._image_processor_kwargs(IMAGE_CHAT)
    # A size object with attributes (Transformers' SizeDict) works too.
    size = SimpleNamespace(shortest_edge=3_136, longest_edge=1_003_520)
    assert qwen(size=size, min_pixels=10_000)._image_processor_kwargs(IMAGE_CHAT) == {
        "images_kwargs": {"size": {"shortest_edge": 10_000, "longest_edge": 1_003_520}}
    }
    with pytest.raises(ValueError, match="give both"):
        qwen(size=None, max_pixels=10_000)._image_processor_kwargs(IMAGE_CHAT)


def test_invalid_values() -> None:
    for bad in (0, 2.5, True, -1):
        with pytest.raises(ValueError, match="whole number"):
            qwen(max_pixels=bad)
    with pytest.raises(ValueError, match="not be larger"):
        qwen(min_pixels=10, max_pixels=5)


def test_only_qwen_family_accepts_the_options() -> None:
    for cls in (Qwen3VLAdapter, Qwen3_5Adapter, Qwen3OmniAdapter):
        assert set(IMAGE_PIXEL_OPTIONS) <= set(cls.OPTIONS)
    for cls in (Gemma4Adapter, MiniCPMo45Adapter, Lfm3OmniAdapter, WeMMVideoAdapter):
        assert not set(IMAGE_PIXEL_OPTIONS) & set(cls.OPTIONS)
    gemma = Gemma4Adapter("m", None, None, {"max_pixels": 1_000})
    assert gemma.ignored_options == ("max_pixels",)


def test_qwen3_omni_merges_image_size_with_its_sampling() -> None:
    calls = {}

    def apply_chat_template(messages, **kwargs):
        calls.update(kwargs)
        raise RuntimeError("stop")

    processor = SimpleNamespace(
        image_processor=SimpleNamespace(size=DEFAULT_SIZE),
        apply_chat_template=apply_chat_template,
    )
    adapter = Qwen3OmniAdapter("m", processor, None, {"max_pixels": 500_000})
    with pytest.raises(RuntimeError, match="stop"):
        adapter.analyze([Message.user(Image("a.jpg"), Text("x"))])
    assert calls["processor_kwargs"] == {
        "images_kwargs": {"size": {"shortest_edge": 65_536, "longest_edge": 500_000}}
    }


def test_report_warns_when_images_use_other_bounds() -> None:
    report = PlainAdapter("m", None, None).analyze([])
    with_images = replace(report, image_tokens=4)
    adapter = SimpleNamespace(options={"max_pixels": 1_000_000}, ignored_options=())
    (warning,) = _with_options(with_images, adapter).warnings
    assert "max_pixels=1,000,000" in warning
    # Text only: nothing was resized, so no warning.
    assert _with_options(report, adapter).warnings == ()


class PixelAdapter(PlainAdapter):
    OPTIONS = IMAGE_PIXEL_OPTIONS


def test_cli_flags_set_the_options(monkeypatch) -> None:
    assert _options(min_pixels=4_096, max_pixels=10_000) == {
        "min_pixels": 4_096,
        "max_pixels": 10_000,
    }
    seen = {}

    def fake_from_pretrained(model_id, *, trust_remote_code=False, options=None):
        seen["options"] = options
        return Analyzer(PixelAdapter(model_id, None, None, options))

    monkeypatch.setattr(
        analyzer, "Analyzer", SimpleNamespace(from_pretrained=fake_from_pretrained)
    )
    runner = CliRunner()
    result = runner.invoke(app, ["analyze", "m", "hi", "--max-pixels", "200000"])
    assert result.exit_code == 0, result.output
    assert seen["options"] == {"max_pixels": 200_000}
    result = runner.invoke(
        app, ["analyze", "m", "hi", "--min-pixels", "9", "--max-pixels", "5"]
    )
    assert result.exit_code != 0
