"""Opt-in checks against real Hugging Face processors.

Downloads processor and configuration files (no model weights). Enable with
``MLLM_TOKENS_INTEGRATION=1``; remote-code models additionally require
``MLLM_TOKENS_TRUST_REMOTE_CODE=1``.
"""

import os
from pathlib import Path

import pytest

from mllm_tokens import Analyzer, Audio, Image, Message, Text, Video
from mllm_tokens._video import SingleThreadVideoDecode

ASSETS = Path(__file__).resolve().parents[2] / "examples" / "assets"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.media,
    pytest.mark.skipif(
        os.environ.get("MLLM_TOKENS_INTEGRATION") != "1",
        reason="set MLLM_TOKENS_INTEGRATION=1 to run real-processor checks",
    ),
]

IMAGE = Image(ASSETS / "image_sample.jpg")
AUDIO = Audio(ASSETS / "audio_sample.wav")
VIDEO = Video(ASSETS / "video_sample.mp4")

CASES = [
    ("Qwen/Qwen3-VL-8B-Instruct", False, [IMAGE, VIDEO]),
    ("Qwen/Qwen3.5-9B", False, [IMAGE, VIDEO]),
    ("Qwen/Qwen3.8-27B", False, [IMAGE, VIDEO]),
    ("Qwen/Qwen3-Omni-30B-A3B-Instruct", False, [IMAGE, AUDIO, VIDEO]),
    ("google/gemma-4-e4b-it", False, [IMAGE, AUDIO, VIDEO]),
    ("google/gemma-4-12B-it", False, [IMAGE, AUDIO, VIDEO]),
    ("openbmb/MiniCPM-o-4_5", True, [IMAGE, AUDIO, VIDEO]),
    ("nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8", True, [IMAGE, AUDIO]),
    ("LiquidAI/LFM3-Omni-2B", True, [IMAGE, AUDIO, VIDEO]),
    ("tencent/WeMM-Video-2B", True, [IMAGE, AUDIO, VIDEO]),
    ("jdopensource/JoyAI-VL-Interaction", False, [IMAGE, VIDEO]),
    ("MuyeHuang/DuplexOmni", False, [IMAGE, AUDIO, VIDEO]),
    ("internlm/Sage-Interaction", True, [IMAGE, AUDIO, VIDEO]),
]


@pytest.mark.parametrize(("model_id", "remote_code", "media"), CASES)
def test_real_processor_report_is_consistent(model_id, remote_code, media) -> None:
    if remote_code and os.environ.get("MLLM_TOKENS_TRUST_REMOTE_CODE") != "1":
        pytest.skip("set MLLM_TOKENS_TRUST_REMOTE_CODE=1 for remote-code processors")

    analyzer = Analyzer.from_pretrained(model_id, trust_remote_code=remote_code)
    report = analyzer.analyze(
        [Message.user(Text("First look:"), *media, Text("Describe everything."))]
    )

    assert report.warnings == ()
    assert sum(span.tokens for span in report.spans) == report.total_tokens
    for kind, tokens in report.tokens_by_kind().items():
        if kind in ("image", "video", "audio"):
            assert sum(s.tokens for s in report.spans if s.kind == kind) == tokens

    assert len(report.media) == len(media)
    for detail in report.media:
        assert detail.tokens > 0
        assert "probe_error" not in detail.properties


def test_cpu_video_thread_count_and_indexed_frames() -> None:
    import torch
    from torch.overrides import TorchFunctionMode
    from torchcodec.decoders import VideoDecoder

    counts = []

    class RecordThreads(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if (
                getattr(func, "namespace", None) == "torchcodec_ns"
                and "num_threads" in kwargs
            ):
                counts.append(kwargs["num_threads"])
            return func(*args, **kwargs)

    path = str(ASSETS / "video_sample.mp4")
    reference = VideoDecoder(path, num_ffmpeg_threads=1)
    indices = (
        torch.linspace(0, reference.metadata.num_frames - 1, 50).round().long().tolist()
    )
    expected = reference.get_frames_at(indices=indices).data
    for requested in (0, 2):
        with RecordThreads(), SingleThreadVideoDecode():
            decoder = VideoDecoder(path, num_ffmpeg_threads=requested)
        assert counts.pop() == 1
        assert torch.equal(decoder.get_frames_at(indices=indices).data, expected)


def test_nemotron_video_layout_matches_model() -> None:
    if os.environ.get("MLLM_TOKENS_TRUST_REMOTE_CODE") != "1":
        pytest.skip("set MLLM_TOKENS_TRUST_REMOTE_CODE=1 for remote-code processors")

    analyzer = Analyzer.from_pretrained(
        "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8", trust_remote_code=True
    )
    report = analyzer.analyze([Message.user(VIDEO, Text("Describe the video."))])

    (detail,) = report.media
    frames = detail.properties["frames_sampled"]
    assert report.video_tokens == frames * 256
    assert detail.properties["tokens_after_evs"] < report.video_tokens
    assert sum(span.tokens for span in report.spans) == report.total_tokens

    # Timestamps follow the 2 fps sampling rate, not the source frame rate.
    template = "".join(span.text or "" for span in report.spans)
    assert "Frame 2 sampled at 0.50 seconds" in template
    assert f"Frame {frames} sampled at {(frames - 1) / 2:.2f} seconds" in template


def test_qwen3omni_samples_video_at_two_fps() -> None:
    analyzer = Analyzer.from_pretrained("Qwen/Qwen3-Omni-30B-A3B-Instruct")
    report = analyzer.analyze([Message.user(VIDEO, Text("Describe the video."))])

    (detail,) = report.media
    # 25.1 s at 2 fps -> 50 frames -> 25 groups of two (temporal patch size 2).
    assert detail.properties["frame_groups"] == 25
    assert report.total_tokens < 20_000


def test_gemma4_audio_support_follows_config_not_model_id(tmp_path) -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig

    from mllm_tokens.adapters.gemma4 import Gemma4Adapter

    # A local copy under a name without "e4b", as a fine-tune would have.
    snapshot = snapshot_download(
        "google/gemma-4-e4b-it", allow_patterns=["*.json", "*.jinja", "*.model"]
    )
    local = tmp_path / "my-gemma-finetune"
    local.symlink_to(snapshot)

    analyzer = Analyzer.from_pretrained(str(local))
    report = analyzer.analyze([Message.user(Text("Transcribe."), AUDIO)])

    assert report.metadata["adapter"] == "Gemma4Adapter"
    assert report.audio_tokens > 0
    assert report.warnings == ()

    # 26B-A4B and 31B have no audio encoder: config.audio_config is null.
    config = AutoConfig.from_pretrained("google/gemma-4-31B-it")
    adapter = Gemma4Adapter("google/gemma-4-31B-it", None, config)
    with pytest.raises(ValueError, match="config.audio_config is null"):
        adapter.analyze([Message.user(AUDIO)])


def test_gemma4_12b_counts_match_processor_placeholders() -> None:
    analyzer = Analyzer.from_pretrained("google/gemma-4-12B-it")

    report = analyzer.analyze([Message.user(IMAGE, AUDIO, VIDEO, Text("Describe."))])

    assert report.metadata["adapter"] == "Gemma4UnifiedAdapter"
    # 280 pooled patches at most per image, 70 per video frame (32 frames);
    # 25 audio tokens per second (640 samples at 16 kHz).
    assert (report.image_tokens, report.video_tokens) == (266, 32 * 60)
    assert report.audio_tokens == 625
    assert report.warnings == ()


def test_minicpmo45_slices_large_images_like_model_chat(tmp_path) -> None:
    if os.environ.get("MLLM_TOKENS_TRUST_REMOTE_CODE") != "1":
        pytest.skip("set MLLM_TOKENS_TRUST_REMOTE_CODE=1 for MiniCPM-o")
    import PIL.Image as PImage

    analyzer = Analyzer.from_pretrained("openbmb/MiniCPM-o-4_5", trust_remote_code=True)
    counts = {}
    for size in [(448, 448), (1280, 720), (1920, 1080)]:
        path = tmp_path / f"{size[0]}x{size[1]}.png"
        PImage.new("RGB", size).save(path)
        report = analyzer.analyze([Message.user(Image(path), Text("What is it?"))])
        counts[size] = (report.image_tokens, report.media[0].properties["slices"])
    with_video = analyzer.analyze([Message.user(VIDEO, Image(path))])

    # The source image plus a grid of slices, 64 tokens each.
    assert counts == {
        (448, 448): (64, 1),
        (1280, 720): (448, 7),
        (1920, 1080): (576, 9),
    }
    assert with_video.image_tokens == 64  # max_slice_nums=1 with video


def _reference_video_inputs(processor, *args, **kwargs):
    # These direct calls bypass Analyzer and need the same safe FFmpeg
    # threading setting. Sampling and tokenisation stay with the processor.
    with SingleThreadVideoDecode():
        return processor.apply_chat_template(*args, **kwargs)


def test_qwen3_5_counts_like_its_processor() -> None:
    analyzer = Analyzer.from_pretrained("Qwen/Qwen3.5-9B")
    report = analyzer.analyze([Message.user(IMAGE, VIDEO, Text("Describe both."))])
    config = analyzer._adapter.config

    inputs = _reference_video_inputs(
        analyzer._adapter.processor,
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "path": str(IMAGE.path)},
                    {"type": "video", "path": str(VIDEO.path)},
                    {"type": "text", "text": "Describe both."},
                ],
            }
        ],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    ids = inputs["input_ids"][0].tolist()

    assert report.total_tokens == len(ids)
    assert report.image_tokens == ids.count(config.image_token_id) == 192
    assert report.video_tokens == ids.count(config.video_token_id)
    # 8 of 32 layers are full attention: 2 x 8 x 4 KV heads x 256 x 2 bytes.
    assert report.kv_cache_bytes_per_token == 32_768
    assert report.warnings == ()


def test_qwen4_counts_like_its_processor() -> None:
    import importlib.util

    import transformers
    from packaging.version import Version

    if os.environ.get("MLLM_TOKENS_TRUST_REMOTE_CODE") != "1":
        pytest.skip("set MLLM_TOKENS_TRUST_REMOTE_CODE=1 for Qwen4's processor")
    if Version(transformers.__version__) < Version("5.26"):
        pytest.skip("Qwen4 needs Transformers 5.26 or newer")
    if not all(importlib.util.find_spec(n) for n in ("tiktoken", "xgrammar")):
        pytest.skip("Qwen4's processor needs tiktoken and xgrammar")

    analyzer = Analyzer.from_pretrained("Qwen/Qwen4-35B-A3B", trust_remote_code=True)
    report = analyzer.analyze([Message.user(IMAGE, VIDEO, Text("Describe both."))])
    processor = analyzer._adapter.processor
    config = analyzer._adapter.config
    inputs = _reference_video_inputs(
        processor,
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "path": str(IMAGE.path)},
                    {"type": "video", "path": str(VIDEO.path)},
                    {"type": "text", "text": "Describe both."},
                ],
            }
        ],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    ids = inputs["input_ids"][0].tolist()

    assert report.total_tokens == len(ids)
    assert report.image_tokens == ids.count(config.image_token_id) == 192
    assert report.video_tokens == ids.count(config.video_token_id)
    # 10 of 40 layers are indexed attention: 10 x (2 x 2 x 256 x 2) bytes,
    # plus 10 x 128 x 2 bytes of indexer keys per 4 positions.
    assert report.kv_cache_bytes_per_token == 20_480 + 640
    assert report.metadata["max_position_embeddings"] == 1_048_576
    assert report.warnings == ()


def test_lfm3_omni_counts_like_its_processor() -> None:
    if os.environ.get("MLLM_TOKENS_TRUST_REMOTE_CODE") != "1":
        pytest.skip("set MLLM_TOKENS_TRUST_REMOTE_CODE=1 for LFM3-Omni")

    analyzer = Analyzer.from_pretrained("LiquidAI/LFM3-Omni-2B", trust_remote_code=True)
    processor = analyzer._adapter.processor
    config = analyzer._adapter.config
    report = analyzer.analyze([Message.user(IMAGE, VIDEO, AUDIO, Text("Describe."))])
    content = [
        {"type": "image", "path": str(IMAGE.path)},
        {"type": "video", "path": str(VIDEO.path)},
        {"type": "audio", "path": str(AUDIO.path)},
        {"type": "text", "text": "Describe."},
    ]
    ids = _reference_video_inputs(
        processor,
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )["input_ids"][0].tolist()

    # No audio-output codec (and none of its weights) is loaded.
    assert getattr(processor, "audio_tokenizer", None) is None
    assert report.total_tokens == len(ids)
    assert report.image_tokens == ids.count(config.image_token_id) == 192
    assert report.video_tokens == ids.count(config.video_token_id) == 11_200
    assert report.audio_tokens == ids.count(config.audio_token_id) == 313
    assert report.warnings == ()


def test_wemm_video_counts_like_its_processor() -> None:
    if os.environ.get("MLLM_TOKENS_TRUST_REMOTE_CODE") != "1":
        pytest.skip("set MLLM_TOKENS_TRUST_REMOTE_CODE=1 for WeMM-Video")

    analyzer = Analyzer.from_pretrained("tencent/WeMM-Video-9B", trust_remote_code=True)
    processor = analyzer._adapter.processor
    config = analyzer._adapter.config
    report = analyzer.analyze([Message.user(IMAGE, VIDEO, AUDIO, Text("Describe."))])
    content = [
        {"type": "image", "path": str(IMAGE.path)},
        {"type": "video", "path": str(VIDEO.path)},
        {"type": "audio", "path": str(AUDIO.path)},
        {"type": "text", "text": "Describe."},
    ]
    ids = _reference_video_inputs(
        processor,
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )["input_ids"][0].tolist()

    assert type(analyzer._adapter).__name__ == "WeMMVideoAdapter"
    assert report.total_tokens == len(ids)
    assert report.image_tokens == ids.count(config.image_token_id) == 192
    assert report.video_tokens == ids.count(config.video_token_id) == 11_200
    # 25 s of audio: 250 tokens plus padding to the encoder's 30 s window.
    assert report.audio_tokens == ids.count(config.audio_token_id) == 300
    assert report.warnings == ()


def test_minicpmo45_samples_video_like_minicpmo_utils() -> None:
    if os.environ.get("MLLM_TOKENS_TRUST_REMOTE_CODE") != "1":
        pytest.skip("set MLLM_TOKENS_TRUST_REMOTE_CODE=1 for MiniCPM-o")

    analyzer = Analyzer.from_pretrained("openbmb/MiniCPM-o-4_5", trust_remote_code=True)
    report = analyzer.analyze([Message.user(VIDEO, Text("Describe."))])
    video = report.media[0]

    # 25.1 s clip: ceil(duration) = 26 frames, one image of 64 tokens each.
    assert video.properties["frames_sampled"] == 26
    assert video.properties["last_frame_seconds"] == 25.0
    assert report.video_tokens == 26 * 64


def test_gemma4_conversation_set_statistics() -> None:
    from mllm_tokens import analyze_conversations, load_conversations

    analyzer = Analyzer.from_pretrained("google/gemma-4-e4b-it")
    stats = analyze_conversations(
        analyzer, load_conversations(ASSETS / "conversations.jsonl")
    )

    assert stats.failed() == []
    assert stats.total_tokens == 3_900
    for conversation in stats.conversations:
        assert sum(m.tokens for m in conversation.messages) == conversation.total_tokens
    top = stats.largest_messages(1)[0]
    assert (top.conversation_id, top.message.message_index) == ("video-follow-up", 0)
    assert top.message.by_kind["video"] == 1_920
    assert {r.role: r.largest_in for r in stats.by_role()} == {
        "system": 0,
        "user": 4,
        "assistant": 1,
    }


@pytest.mark.parametrize(
    ("model_id", "breaks", "dropped"),
    [("google/gemma-4-e4b-it", [], 0), ("google/gemma-4-12B-it", [3, 5], 35)],
)
def test_gemma4_turns_cache_reuse(model_id, breaks, dropped) -> None:
    from mllm_tokens.cli import load_messages
    from mllm_tokens.turns import analyze_turns

    analyzer = Analyzer.from_pretrained(model_id)
    growth = analyze_turns(analyzer, load_messages(ASSETS / "conversation.json"))

    assert [s.message_index for s in growth.broken_steps()] == breaks
    assert growth.discarded_tokens == dropped
    assert growth.generated_tokens == 27
    # Without breaks, the final cache is the final prompt.
    assert growth.final.total_tokens == (3_186 if not breaks else 3_190)


@pytest.mark.parametrize(
    ("model_id", "base_id", "remote_code", "media"),
    [
        (
            "jdopensource/JoyAI-VL-Interaction",
            "Qwen/Qwen3-VL-8B-Instruct",
            False,
            [IMAGE, VIDEO],
        ),
        (
            "MuyeHuang/DuplexOmni",
            "Qwen/Qwen3-Omni-30B-A3B-Instruct",
            False,
            [IMAGE, AUDIO, VIDEO],
        ),
        (
            "internlm/Sage-Interaction",
            "openbmb/MiniCPM-o-4_5",
            True,
            [IMAGE, AUDIO, VIDEO],
        ),
    ],
)
def test_interaction_models_count_media_as_their_base(
    model_id, base_id, remote_code, media
) -> None:
    if remote_code and os.environ.get("MLLM_TOKENS_TRUST_REMOTE_CODE") != "1":
        pytest.skip("set MLLM_TOKENS_TRUST_REMOTE_CODE=1 for remote-code processors")

    def media_tokens(model):
        analyzer = Analyzer.from_pretrained(model, trust_remote_code=remote_code)
        report = analyzer.analyze([Message.user(*media, Text("Describe."))])
        return [(detail.modality, detail.tokens) for detail in report.media]

    assert media_tokens(model_id) == media_tokens(base_id)


def test_sage_interaction_duplex_stream_matches_minicpmo() -> None:
    if os.environ.get("MLLM_TOKENS_TRUST_REMOTE_CODE") != "1":
        pytest.skip("set MLLM_TOKENS_TRUST_REMOTE_CODE=1 for remote-code processors")
    from mllm_tokens.streaming import duplex_timeline

    def units(model):
        timeline = duplex_timeline(
            model, seconds=30, speak=[(10, 20)], trust_remote_code=True
        )
        return [(unit.unit_tokens, unit.cache_tokens) for unit in timeline.units]

    sage = units("internlm/Sage-Interaction")
    assert sage == units("openbmb/MiniCPM-o-4_5")
    assert sage[1][0] == 79 and sage[15][0] == 98


def test_minicpmo45_duplex_stream_units() -> None:
    if os.environ.get("MLLM_TOKENS_TRUST_REMOTE_CODE") != "1":
        pytest.skip("set MLLM_TOKENS_TRUST_REMOTE_CODE=1 for remote-code processors")
    from mllm_tokens.streaming import duplex_timeline

    analyzer = Analyzer.from_pretrained("openbmb/MiniCPM-o-4_5", trust_remote_code=True)
    off = duplex_timeline(analyzer, seconds=600, speak=[(20, 40)])
    basic = duplex_timeline(analyzer, seconds=600, window="basic")
    with_voice = duplex_timeline(analyzer, seconds=2, ref_audio_seconds=5)
    asked = duplex_timeline(
        analyzer, seconds=3, text={1: "What is the person holding?"}
    )
    typed = duplex_timeline(analyzer, video=False, audio=False, text={4: "Hello"})

    assert off.system_tokens == 8
    assert {u.tokens["audio"] for u in off.units} == {10}
    assert (off.tokens_per_second(False), off.tokens_per_second(True)) == (79, 98)
    assert off.max_position_embeddings == 40_960
    # 8 + 79 x 514 units + 19 x 20 speaking extra = 40,994 > 40,960
    assert off.first_over_context().index == 513
    assert 8_000 < basic.peak_tokens <= 8_000 + 79
    assert all(u.cache_tokens <= 8_000 for u in basic.units)
    assert with_voice.settings["system_parts"] == {"text": 10, "ref_audio": 50}
    assert asked.units[1].tokens["text"] == 6 and asked.units[1].unit_tokens == 85
    assert [(u.index, u.unit_tokens) for u in typed.units] == [(4, 4)]


VIDEO_MODELS = [
    ("Qwen/Qwen3-VL-8B-Instruct", False),
    ("Qwen/Qwen3.5-9B", False),
    ("Qwen/Qwen3-Omni-30B-A3B-Instruct", False),
    ("google/gemma-4-e4b-it", False),
    ("google/gemma-4-12B-it", False),
    ("openbmb/MiniCPM-o-4_5", True),
    ("nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8", True),
    ("LiquidAI/LFM3-Omni-2B", True),
    ("tencent/WeMM-Video-2B", True),
]


@pytest.mark.parametrize(("model_id", "remote_code"), VIDEO_MODELS)
def test_video_sampling_options(model_id, remote_code) -> None:
    if remote_code and os.environ.get("MLLM_TOKENS_TRUST_REMOTE_CODE") != "1":
        pytest.skip("set MLLM_TOKENS_TRUST_REMOTE_CODE=1 for remote-code processors")

    def frames(**options):
        analyzer = Analyzer.from_pretrained(
            model_id, trust_remote_code=remote_code, options=options
        )
        report = analyzer.analyze([Message.user(VIDEO, Text("Describe."))])
        assert sum(span.tokens for span in report.spans) == report.total_tokens
        (detail,) = report.media
        return detail.properties["frames_sampled"], report.video_tokens

    default = frames()
    sixteen = frames(num_frames=16)
    assert sixteen[0] == 16
    assert sixteen[1] != default[1]
    if not model_id.startswith("google/gemma-4"):
        # 1 fps over the 25 s sample: 25 frames; processors that pair frames
        # round to an even count, up (Qwen3-VL: 26) or down (Qwen3-Omni,
        # WeMM-Video: 24).
        assert frames(video_fps=1)[0] in (24, 25, 26)


@pytest.mark.parametrize("model_id", ["Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen3.5-9B"])
def test_qwen_frame_cap_matches_qwen_vl_utils(model_id, tmp_path) -> None:
    from mllm_tokens.sweep import make_video

    path = tmp_path / "short.mp4"
    make_video(path, 2, 1280, 720, 4)
    messages = [Message.user(Video(path), Text("Describe."))]

    def video_tokens(**options):
        report = Analyzer.from_pretrained(model_id, options=options).analyze(messages)
        (detail,) = report.media
        return report.video_tokens, detail.properties["frame_groups"], report.warnings

    # 4 frames at 2 fps, 2 groups. qwen-vl-utils resizes each frame to
    # 1152x640 (720 tokens a group; measured for Qwen3-VL-8B); uncapped, the
    # processor keeps them at 1280x704 (880).
    assert video_tokens() == (1_440, 2, ())
    tokens, groups, warnings = video_tokens(cap_pixels_per_frame=False)
    assert (tokens, groups) == (1_760, 2)
    assert "cap_pixels_per_frame is off" in warnings[0]


@pytest.mark.parametrize(
    "model_id",
    [
        "Qwen/Qwen3-VL-8B-Instruct",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    ],
)
def test_image_pixel_bounds_change_images_only(model_id) -> None:
    messages = [Message.user(IMAGE, VIDEO, Text("Describe."))]

    def counts(**options):
        analyzer = Analyzer.from_pretrained(model_id, options=options)
        report = analyzer.analyze(messages)
        assert sum(span.tokens for span in report.spans) == report.total_tokens
        image_processor = analyzer._adapter.processor.image_processor
        factor = image_processor.patch_size * image_processor.merge_size
        return report.image_tokens, report.video_tokens, factor, report.warnings

    image, video, factor, _ = counts()
    small, small_video, _, warnings = counts(max_pixels=100_000)
    large, large_video, _, _ = counts(min_pixels=4_000_000)

    assert small * factor**2 <= 100_000 < image * factor**2
    assert large * factor**2 >= 4_000_000 > image * factor**2
    # images_kwargs leaves the video processor's own size alone
    assert small_video == large_video == video
    assert any("max_pixels=100,000" in warning for warning in warnings)


SOUNDTRACK_MODELS = [
    ("Qwen/Qwen3-Omni-30B-A3B-Instruct", False),
    ("openbmb/MiniCPM-o-4_5", True),
    ("LiquidAI/LFM3-Omni-2B", True),
    ("tencent/WeMM-Video-2B", True),
]


@pytest.mark.parametrize(("model_id", "remote_code"), SOUNDTRACK_MODELS)
def test_soundtrack_option(model_id, remote_code, tmp_path) -> None:
    if remote_code and os.environ.get("MLLM_TOKENS_TRUST_REMOTE_CODE") != "1":
        pytest.skip("set MLLM_TOKENS_TRUST_REMOTE_CODE=1 for remote-code processors")
    from mllm_tokens.sweep import make_video

    path = tmp_path / "sound.mp4"
    make_video(path, 6, 320, 240, 8, soundtrack=True)
    messages = [Message.user(AUDIO, Video(path), Text("Describe."))]

    plain = Analyzer.from_pretrained(model_id, trust_remote_code=remote_code)
    sound = Analyzer.from_pretrained(
        model_id, trust_remote_code=remote_code, options={"soundtrack": True}
    )
    without, report = plain.analyze(messages), sound.analyze(messages)

    assert report.warnings == ()
    assert sum(span.tokens for span in report.spans) == report.total_tokens
    assert sum(s.tokens for s in report.spans if s.kind == "audio") == (
        report.audio_tokens
    )
    assert report.video_tokens == without.video_tokens
    standalone, video, soundtrack = report.media
    assert (standalone.modality, video.modality, soundtrack.modality) == (
        "audio",
        "video",
        "audio",
    )
    assert standalone.tokens == without.audio_tokens
    assert soundtrack.properties["soundtrack"] is True
    assert soundtrack.placeholder_groups > 1  # interleaved with the frames
    if model_id.startswith("tencent/WeMM"):
        # Whisper pads each clip to a 30 s window: 300 tokens, as standalone
        assert soundtrack.tokens == 300
    else:
        # about 10-13 audio tokens per second of soundtrack
        assert 6 * 9 <= soundtrack.tokens <= 6 * 14
    assert report.total_tokens > without.total_tokens + soundtrack.tokens - 1


@pytest.mark.parametrize(
    ("cap", "seconds", "per_frame", "total", "next_total"),
    [(True, 9, 360, 6563, 7291), (False, 8, 440, 7115, 8003)],
)
def test_qwen_fit_video_budget(cap, seconds, per_frame, total, next_total):
    from mllm_tokens.fit import fit

    (result,) = fit(
        ["Qwen/Qwen3-VL-8B-Instruct"],
        "video",
        memory_bytes=2**30,
        options=None if cap else {"cap_pixels_per_frame": False},
        max_amount=10,
    ).results
    assert result.error is None
    assert result.budget_tokens == 2**30 // 147456
    assert result.max_amount == seconds
    assert result.at_max.frames == 2 * seconds
    assert result.at_max.effective_fps == 2
    assert (result.at_max.processed_width, result.at_max.processed_height) == (
        (1152, 640) if cap else (1280, 704)
    )
    assert result.at_max.tokens_per_frame == per_frame
    assert result.at_max.total_tokens == total
    assert result.at_max.kv_cache_bytes == total * 147456
    assert result.over.amount == seconds + 1
    assert result.over.total_tokens == next_total


def test_omni_frame_experiment_matches_analyzer(tmp_path) -> None:
    from mllm_tokens.sweep import make_video

    path = tmp_path / "frames.mp4"
    make_video(path, 6, 320, 240, 8)
    messages = [Message.user(Video(path), Text("Describe."))]
    for options, expected in (({}, 12), ({"num_frames": 8}, 8)):
        analyzer = Analyzer.from_pretrained(
            "Qwen/Qwen3-Omni-30B-A3B-Instruct", options=options
        )
        report = analyzer.analyze(messages)
        assert report.media[0].properties["frames_sampled"] == expected
        # Reproduce the input construction in scripts/frame_count_check.py.
        adapter = analyzer._adapter
        normalized = adapter._normalize_messages(messages)
        inputs = _reference_video_inputs(
            adapter.processor,
            normalized,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **adapter._video_template_kwargs(normalized),
        )
        assert report.token_ids == tuple(inputs["input_ids"][0].tolist())


def test_mixed_soundtracks_and_standalone_audio(tmp_path) -> None:
    import av

    from mllm_tokens.sweep import make_video

    silent, sound = tmp_path / "silent.mp4", tmp_path / "sound.mp4"
    make_video(silent, 3, 320, 240, 8)
    make_video(sound, 6, 320, 240, 8, soundtrack=True)
    # Decode the mono 16 kHz fixture independently. Some FFmpeg builds
    # retain 256 samples of AAC padding. In this padded batch that gives
    # 602 active feature frames instead of 600 and one extra Omni token.
    with av.open(str(sound)) as container:
        samples = sum(frame.samples for frame in container.decode(audio=0))
    assert samples in (96_000, 96_256)
    track_tokens = 78 if samples == 96_000 else 79
    analyzer = Analyzer.from_pretrained(
        "Qwen/Qwen3-Omni-30B-A3B-Instruct", options={"soundtrack": True}
    )
    report = analyzer.analyze(
        [Message.user(Video(silent), Video(sound), AUDIO, Video(sound), Text("Hi"))]
    )
    audio = [d for d in report.media if d.modality == "audio"]
    assert [(d.content_index, d.tokens) for d in audio] == [
        (1, track_tokens),
        (2, 325),
        (3, track_tokens),
    ]
    assert sum(d.tokens for d in audio) == report.audio_tokens
    assert len(report.warnings) == 1 and "silent.mp4" in report.warnings[0]


@pytest.mark.filterwarnings("error:__array__ implementation:DeprecationWarning")
def test_omni_batched_soundtracks_follow_the_feature_mask(tmp_path) -> None:
    from mllm_tokens.media import load_soundtrack
    from mllm_tokens.sweep import make_audio, make_video

    short, long, audio = tmp_path / "s.mp4", tmp_path / "l.mp4", tmp_path / "a.wav"
    make_video(short, 3, 320, 240, 8, soundtrack=True)
    make_video(long, 6, 480, 320, 8, soundtrack=True)
    make_audio(audio, 2)
    analyzer = Analyzer.from_pretrained(
        "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        options={"num_frames": 8, "max_pixels": 100_000, "soundtrack": True},
    )
    processor = analyzer._adapter.processor
    for left, right in ((short, long), (long, short)):
        items = [IMAGE, Video(left), Audio(audio), Video(right), Text("Describe.")]
        report = analyzer.analyze([Message.user(*items)])
        # A short clip can have one more active feature frame in a padded
        # batch. Use the actual batch order, not sums of isolated prompts.
        samples = [load_soundtrack(path, 16_000) for path in (left, audio, right)]
        features, _ = processor._process_audio(samples, **processor.audio_kwargs)
        expected = list(map(int, features["num_audio_tokens"]))
        tracks = [d for d in report.media if d.modality == "audio"]
        assert [d.content_index for d in tracks] == [1, 2, 3]
        assert [d.tokens for d in tracks] == expected
        assert report.audio_tokens == sum(expected)
        assert report.image_tokens == 88
        videos = [d for d in report.media if d.modality == "video"]
        assert [d.properties["frames_sampled"] for d in videos] == [8, 8]
        assert sum(report.tokens_by_kind().values()) == len(report.token_ids)


def test_joyai_live_loop_counts_with_its_processor() -> None:
    from mllm_tokens.live_loop import live_timeline

    timeline = live_timeline("jdopensource/JoyAI-VL-Interaction", seconds=300)
    # 1280x720 frames are sent at 682x384: 21 x 12 tokens of 32 px.
    assert timeline.frame_tokens == 252
    first, second = timeline.requests[:2]
    assert first.prompt_tokens > timeline.system_tokens + 252
    # One more second: the reply, the frame, and its time marker.
    assert 252 < second.prompt_tokens - first.prompt_tokens < 252 + 30
    assert second.cached_tokens >= first.prompt_tokens - 16
    # The first summary enters at 100 s, with 9 frames carried over.
    assert timeline.requests[100].event == "summary"
    assert timeline.requests[100].frames == 10
    assert 0.9 < timeline.cache_hit_rate < 1
