"""The decoder guard must leave unrelated Torch operations alone."""

import pytest
import torch

from mllm_tokens import Analyzer, Message, Text, Video
from mllm_tokens._video import SingleThreadVideoDecode


@pytest.mark.parametrize(
    "name", ["add_video_stream.default", "_add_video_stream.default"]
)
@pytest.mark.parametrize("requested", [0, 2])
def test_only_cpu_torchcodec_video_streams_use_one_thread(name, requested):
    def op(handle, **kwargs):
        return handle, kwargs

    op.__name__ = name
    op.namespace = "torchcodec_ns"
    mode = SingleThreadVideoDecode()
    options = dict(num_threads=requested, device="cpu", width=128)
    assert mode.__torch_function__(op, (), (5,), options) == (
        5,
        {**options, "num_threads": 1},
    )
    assert options["num_threads"] == requested
    gpu = {**options, "device": "cuda:0"}
    assert mode.__torch_function__(op, (), (5,), gpu) == (5, gpu)
    op.namespace = "another_library"
    assert mode.__torch_function__(op, (), (5,), options) == (5, options)
    op.namespace = "torchcodec_ns"
    op.__name__ = "add_audio_stream.default"
    assert mode.__torch_function__(op, (), (5,), options) == (5, options)


def test_analyzer_scopes_decode_mode_to_video_even_on_error(monkeypatch):
    calls = []
    original = SingleThreadVideoDecode.__torch_function__

    def observe(self, func, types, args=(), kwargs=None):
        if func is torch.zeros:
            calls.append(func)
        return original(self, func, types, args, kwargs)

    monkeypatch.setattr(SingleThreadVideoDecode, "__torch_function__", observe)

    class Adapter:
        def analyze(self, messages, **options):
            torch.zeros(1)
            raise ValueError("invalid input")

    analyzer = Analyzer(Adapter())
    for item in (Video("missing.mp4"), Text("hello")):
        with pytest.raises(ValueError, match="invalid input"):
            analyzer.analyze([Message.user(item)])
        torch.zeros(1)
    assert calls == [torch.zeros]
