from types import SimpleNamespace

from mllm_tokens import Audio, Message, Text
from mllm_tokens.adapters.qwen3_5 import Qwen3_5Adapter
from mllm_tokens.adapters.wemm import WeMMVideoAdapter
from mllm_tokens.registry import get_adapter_class, resolve_adapter_class


def test_architecture_comes_before_model_type() -> None:
    wemm = SimpleNamespace(
        model_type="qwen3_5", architectures=["WeMMVideoForConditionalGeneration"]
    )
    qwen = SimpleNamespace(
        model_type="qwen3_5", architectures=["Qwen3_5ForConditionalGeneration"]
    )

    assert resolve_adapter_class("local/path", wemm) is WeMMVideoAdapter
    assert resolve_adapter_class("local/path", qwen) is Qwen3_5Adapter
    assert get_adapter_class("tencent/WeMM-Video-9B") is WeMMVideoAdapter


def test_audio_tokens_come_from_media_metadata() -> None:
    adapter = WeMMVideoAdapter("tencent/WeMM-Video-9B", None, None)
    messages = [
        Message.user(Audio("a.wav"), Text("and"), Audio("b.wav")),
    ]
    # Prompt order: the processor splits each clip into per-second runs, so
    # the per-item counts come from its metadata.
    inputs = SimpleNamespace(
        media_metadata=[
            {"type": "audio", "audio_tokens": 300},
            {"type": "image"},
            {"type": "audio", "audio_tokens": 120},
        ]
    )

    segments = adapter._build_audio_segments(messages, inputs)

    assert [(s.content_index, s.tokens) for s in segments] == [(0, 300), (2, 120)]
