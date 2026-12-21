from contextlib import nullcontext
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
from fakes import FakeTokenizer
from test_options import PlainAdapter
from typer.testing import CliRunner

from mllm_tokens import Audio, Message, Text, Video, analyzer
from mllm_tokens.adapters.base import SOUNDTRACK_OPTION
from mllm_tokens.adapters.gemma4 import Gemma4Adapter
from mllm_tokens.adapters.lfm3_omni import Lfm3OmniAdapter
from mllm_tokens.adapters.minicpmo45 import (
    AUDIO_SAMPLE_RATE,
    MiniCPMo45Adapter,
    soundtrack_pieces,
)
from mllm_tokens.adapters.nemotron import NemotronAdapter
from mllm_tokens.adapters.qwen3omni import Qwen3OmniAdapter
from mllm_tokens.adapters.qwen3vl import Qwen3VLAdapter
from mllm_tokens.adapters.wemm import WeMMVideoAdapter
from mllm_tokens.analyzer import Analyzer
from mllm_tokens.cli import _options, app
from mllm_tokens.media import has_audio_stream, load_soundtrack
from mllm_tokens.report import TokenSegment, TokenSpan
from mllm_tokens.sweep import make_video

VOCAB = {"<a>": 1, "<v>": 2, "x": 3}


class SoundAdapter(PlainAdapter):
    OPTIONS = (SOUNDTRACK_OPTION,)


def sound_adapter(**options):
    processor = SimpleNamespace(tokenizer=FakeTokenizer(VOCAB))
    return SoundAdapter("m", processor, None, options)


def ids(*parts: str) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = [VOCAB[part] for part in " ".join(parts).split()]
    row = torch.tensor([tokens])
    return row, torch.ones_like(row)


@pytest.fixture(scope="module")
def sound_video(tmp_path_factory):
    path = tmp_path_factory.mktemp("media") / "sound.mp4"
    make_video(path, 2, 32, 32, 4, soundtrack=True)
    return path


def test_only_omni_adapters_accept_the_option() -> None:
    accepting = (Qwen3OmniAdapter, Lfm3OmniAdapter, WeMMVideoAdapter, MiniCPMo45Adapter)
    for cls in accepting:
        assert SOUNDTRACK_OPTION in cls.OPTIONS
    for cls in (Qwen3VLAdapter, Gemma4Adapter, NemotronAdapter):
        assert SOUNDTRACK_OPTION not in cls.OPTIONS
    ignored = Qwen3VLAdapter("m", None, None, {"soundtrack": True})
    assert ignored.ignored_options == ("soundtrack",)


def test_option_must_be_a_bool() -> None:
    with pytest.raises(ValueError, match="True or False"):
        sound_adapter(soundtrack="yes")
    assert sound_adapter(soundtrack=True)._soundtrack() is True
    assert sound_adapter()._soundtrack() is False


def test_generated_video_has_a_soundtrack(tmp_path, sound_video) -> None:
    silent = tmp_path / "silent.mp4"
    make_video(silent, 1, 32, 32, 4)
    assert has_audio_stream(sound_video)
    assert not has_audio_stream(silent)

    samples = load_soundtrack(sound_video, 16_000)
    assert samples.dtype == np.float32 and samples.ndim == 1
    # 2 s at 16 kHz, give or take the encoder's padding
    assert abs(len(samples) - 32_000) < 2_048
    assert 0.05 < np.abs(samples).max() < 0.2  # the quiet tone


def test_unreadable_media_is_not_silent(tmp_path) -> None:
    path = tmp_path / "broken.mp4"
    with pytest.raises(FileNotFoundError):
        has_audio_stream(path)
    path.write_bytes(b"invalid container")
    with pytest.raises(av.error.InvalidDataError):
        has_audio_stream(path)
    with pytest.raises(av.error.InvalidDataError):
        load_soundtrack(path, 16_000)


def test_resample_first_stereo_track_and_flush(tmp_path) -> None:
    # Lossless PCM avoids encoder padding. Only the left channel of the
    # first track has a signal, so selecting either channel alone is wrong.
    path = tmp_path / "tracks.mka"
    with av.open(str(path), "w") as container:
        tracks = [
            container.add_stream("pcm_s16le", rate=48_000, layout="stereo")
            for _ in range(2)
        ]
        for track, left in zip(tracks, (8192, 0), strict=True):
            samples = np.zeros((1, 4800 * 2), dtype=np.int16)
            samples[0, ::2] = left
            frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="stereo")
            frame.sample_rate = 48_000
            for packet in track.encode(frame):
                container.mux(packet)
            for packet in track.encode():
                container.mux(packet)

    assert has_audio_stream(path)
    audio = load_soundtrack(path, 16_000)
    assert audio.shape == (1600,)  # includes the resampler's delayed tail
    assert audio.dtype == np.float32
    # FFmpeg's float mono mix weights each stereo channel by 1/sqrt(2).
    np.testing.assert_allclose(audio, (8192 / 32768) / np.sqrt(2), atol=1e-4)


def test_empty_audio_stream_and_decode_failure(monkeypatch) -> None:
    stream = object()

    def decode(selected):
        assert selected is stream
        return iter(())

    container = SimpleNamespace(streams=SimpleNamespace(audio=[stream]), decode=decode)
    monkeypatch.setattr(av, "open", lambda path: nullcontext(container))
    assert has_audio_stream("empty.mp4")
    audio = load_soundtrack("empty.mp4", 16_000)
    assert audio.dtype == np.float32 and audio.shape == (0,)

    def broken_decode(selected):
        raise OSError("broken packet")

    container.decode = broken_decode
    with pytest.raises(OSError, match="broken packet"):
        load_soundtrack("broken.mp4", 16_000)


def test_lfm3_rejects_mixed_video_tracks(tmp_path, sound_video) -> None:
    silent = tmp_path / "silent.mp4"
    make_video(silent, 1, 32, 32, 4)
    adapter = Lfm3OmniAdapter("m", None, None, {"soundtrack": True})
    with pytest.raises(ValueError, match="all videos or none.*silent.mp4"):
        adapter.analyze([Message.user(Video(sound_video), Video(silent))])


def test_soundtrack_keys_skip_silent_videos(tmp_path, sound_video) -> None:
    silent = tmp_path / "silent.mp4"
    make_video(silent, 1, 32, 32, 4)
    messages = [Message.user(Video(sound_video), Text("x"), Video(silent))]

    keys, warnings = sound_adapter(soundtrack=True)._soundtrack_keys(messages)
    assert keys == {(0, 0)}
    assert len(warnings) == 1 and "silent.mp4 has no audio track" in warnings[0]
    assert sound_adapter()._soundtrack_keys(messages) == (set(), ())


def test_soundtrack_runs_go_to_their_video_and_audio_items() -> None:
    # audio item, video with soundtrack (interleaved), audio item,
    # silent video, audio item, video with soundtrack
    messages = [
        Message.user(
            Audio("a1.wav"),
            Video("v1.mp4"),
            Audio("a2.wav"),
            Video("v2.mp4"),
            Audio("a3.wav"),
            Video("v3.mp4"),
            Text("x"),
        )
    ]
    input_ids, mask = ids(
        "<a> <a>",  # a1
        "<v> <v> <a> <v> <v> <a> <a>",  # v1: 4 video, 3 soundtrack
        "x <a> <a> <a> x",  # a2
        "<v> <v>",  # v2: silent
        "<a>",  # a3
        "<v> <a> <a> <v> <a>",  # v3: 2 video, 3 soundtrack
        "x",
    )
    segments = sound_adapter(soundtrack=True)._soundtrack_audio_segments(
        messages,
        input_ids,
        mask,
        audio_token="<a>",
        video_counts=[4, 2, 2],
        video_token="<v>",
        keys={(0, 1), (0, 5)},
    )
    assert [(s.content_index, s.tokens) for s in segments] == [
        (0, 2),
        (1, 3),
        (2, 3),
        (4, 1),
        (5, 3),
    ]
    assert {s.modality for s in segments} == {"audio"}


def test_soundtrack_runs_must_all_be_matched() -> None:
    messages = [Message.user(Video("v.mp4"))]
    input_ids, mask = ids("<v> <a> <v>")
    with pytest.raises(ValueError, match="left over"):
        sound_adapter(soundtrack=True)._soundtrack_audio_segments(
            messages,
            input_ids,
            mask,
            audio_token="<a>",
            video_counts=[2],
            video_token="<v>",
            keys=set(),
        )


def test_missing_soundtrack_cannot_steal_standalone_audio() -> None:
    messages = [Message.user(Video("v.mp4"), Audio("a.wav"))]
    input_ids, mask = ids("<v> <v> x <a> <a>")
    with pytest.raises(ValueError, match="soundtrack"):
        sound_adapter(soundtrack=True)._soundtrack_audio_segments(
            messages,
            input_ids,
            mask,
            audio_token="<a>",
            video_counts=[2],
            video_token="<v>",
            keys={(0, 0)},
        )


def test_soundtrack_collector_is_local_to_each_call() -> None:
    class Processor:
        feature_extractor = SimpleNamespace(sampling_rate=16000)

        def _multimodal_inputs_from_conversations(self, *args):
            raise AssertionError("unexpected call")

        def apply_chat_template(self, *args, **kwargs):
            assert self is not shared
            assert "_multimodal_inputs_from_conversations" not in vars(shared)
            raise ValueError("decode failed")

    shared = Processor()
    adapter = Qwen3OmniAdapter("m", shared, None)
    with pytest.raises(ValueError, match="decode failed"):
        adapter._apply_with_soundtracks([])
    assert "_multimodal_inputs_from_conversations" not in vars(shared)


def test_soundtrack_detail_has_the_video_length(sound_video) -> None:
    adapter = sound_adapter(soundtrack=True)
    messages = [Message.user(Video(sound_video))]
    segments = [
        TokenSegment(0, 0, "user", "video", 8),
        TokenSegment(0, 0, "user", "audio", 4),
    ]
    video, sound = adapter._build_media_details(
        messages,
        segments,
        (TokenSpan(2, 5, "template", message_index=0, content_index=0),),
        {(0, 0): {"frames_sampled": 8}},
    )
    assert video.modality == "video" and video.properties["frames_sampled"] == 8
    assert (video.overhead_tokens, sound.overhead_tokens) == (3, 0)
    assert sound.modality == "audio" and sound.source == str(sound_video)
    assert sound.properties["soundtrack"] is True
    assert "frames_sampled" not in sound.properties
    assert sound.properties["tokens_per_second"] == pytest.approx(
        4 / sound.properties["duration_seconds"], abs=0.01
    )


def test_minicpm_cuts_the_soundtrack_at_frame_times() -> None:
    audio = np.arange(3 * AUDIO_SAMPLE_RATE, dtype=np.float32)
    pieces = soundtrack_pieces(audio, [0.0, 1.0, 2.0], 2.5)
    assert [len(p) for p in pieces] == [16_000, 16_000, 8_000]
    assert pieces[1][0] == 16_000
    # the last piece is padded to 0.1 s
    short = soundtrack_pieces(audio, [0.0, 2.99], 3.0)
    assert len(short[-1]) == 1_600 and short[-1][-1] == 0


def test_wemm_counts_soundtracks_from_media_metadata() -> None:
    adapter = WeMMVideoAdapter("m", None, None, {"soundtrack": True})
    messages = [Message.user(Video("v1.mp4"), Audio("a.wav"), Video("v2.mp4"))]
    inputs = SimpleNamespace(
        media_metadata=[
            {"type": "video_audio", "audio_tokens": 30},
            {"type": "audio", "audio_tokens": 20},
            {"type": "video", "audio_tokens": 0},
        ]
    )
    segments = adapter._build_audio_segments(messages, inputs)
    assert [(s.content_index, s.modality, s.tokens) for s in segments] == [
        (0, "audio", 30),
        (1, "audio", 20),
    ]


def test_cli_flag_sets_the_option(monkeypatch) -> None:
    assert _options(soundtrack=True) == {"soundtrack": True}
    assert _options() is None

    seen = {}

    def fake_from_pretrained(model_id, *, trust_remote_code=False, options=None):
        seen["options"] = options
        return Analyzer(SoundAdapter(model_id, None, None, options))

    monkeypatch.setattr(
        analyzer, "Analyzer", SimpleNamespace(from_pretrained=fake_from_pretrained)
    )
    result = CliRunner().invoke(app, ["analyze", "m", "hi", "--soundtrack"])
    assert result.exit_code == 0, result.output
    assert seen["options"] == {"soundtrack": True}
