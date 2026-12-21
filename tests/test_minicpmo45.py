from unittest.mock import Mock

import PIL.Image as PImage
import pytest
import torch
from test_nemotron import write_test_video

from mllm_tokens import Audio, Image, Message, Text, TokenSegment, Video
from mllm_tokens.adapters.base import MediaSource
from mllm_tokens.adapters.minicpmo45 import (
    MAX_NUM_FRAMES,
    MiniCPMo45Adapter,
    uniform_sample,
    video_frame_times,
)


class ProcessorOutput(dict):
    def __getattr__(self, key):
        return self[key]


BIG = PImage.new("RGB", (2000, 1000))


class FakeImageProcessor:
    """Slices like MiniCPM-o: no grid when the limit is 1 or the image is small."""

    slice_mode = True
    max_slice_nums = 9

    def get_sliced_grid(self, image_size, max_slice_nums, nerver_split=False):
        width, height = image_size
        if max_slice_nums <= 1 or width * height <= 448 * 448:
            return None
        return [3, 2] if max_slice_nums >= 6 else [max_slice_nums, 1]


def sliced_adapter(options, images, sources, frame_times, pieces):
    processor = Mock(tokenizer=Mock(), image_processor=FakeImageProcessor())
    bounds = [[4 + 6 * i, 8 + 6 * i] for i in range(pieces)]
    processor.return_value = ProcessorOutput(
        input_ids=torch.zeros((1, 6 * pieces + 10), dtype=torch.int64),
        attention_mask=torch.ones((1, 6 * pieces + 10), dtype=torch.int64),
        image_bound=[torch.tensor(bounds)],
        audio_bounds=[torch.zeros((0, 2), dtype=torch.int64)],
    )
    adapter = MiniCPMo45Adapter("openbmb/MiniCPM-o-4_5", processor, Mock(), options)
    adapter._to_minicpm_messages = Mock(
        return_value=({"text": "prompt", "images": images}, sources, [], frame_times)
    )
    adapter._kv_cache_bytes_per_token = Mock(return_value=1024)
    return adapter, processor


def test_minicpmo45_max_slice_nums_option() -> None:
    image = MediaSource(0, 0, "user", "image")
    counts = {}
    for limit in (1, 2, 4):
        adapter, processor = sliced_adapter(
            {"max_slice_nums": limit}, [BIG], [image], {}, 1 + (limit > 1) * limit
        )
        report = adapter.analyze([Message.user(Image("big.jpg"))])
        assert processor.call_args.kwargs["max_slice_nums"] == limit
        counts[limit] = report.image_tokens

    # More slices, more tokens: the source image plus 0, 2, or 4 slices.
    assert counts == {1: 4, 2: 12, 4: 20}


def test_minicpmo45_option_applies_to_video_frames() -> None:
    frame = MediaSource(0, 0, "user", "video")
    small = PImage.new("RGB", (64, 64))
    adapter, processor = sliced_adapter(
        {"max_slice_nums": 4}, [small, small], [frame, frame], {(0, 0): [0.0, 1.0]}, 2
    )

    adapter.analyze([Message.user(Video("clip.mp4"))])

    assert processor.call_args.kwargs["max_slice_nums"] == 4


def test_minicpmo45_image_chat_uses_default_slicing() -> None:
    processor = Mock(tokenizer=Mock(), image_processor=FakeImageProcessor())
    # A large image: the source image and 3 x 2 slices, 4 tokens each; then
    # a small image without slices.
    bounds = [[4 + 6 * i, 8 + 6 * i] for i in range(7)] + [[50, 54]]
    processor.return_value = ProcessorOutput(
        input_ids=torch.zeros((1, 60), dtype=torch.int64),
        attention_mask=torch.ones((1, 60), dtype=torch.int64),
        image_bound=[torch.tensor(bounds)],
        audio_bounds=[torch.zeros((0, 2), dtype=torch.int64)],
    )
    adapter = MiniCPMo45Adapter("openbmb/MiniCPM-o-4_5", processor, Mock())
    adapter._to_minicpm_messages = Mock(
        return_value=(
            {"text": "prompt", "images": [BIG, PImage.new("RGB", (64, 64))]},
            [MediaSource(0, 0, "user", "image"), MediaSource(0, 1, "user", "image")],
            [],
            {},
        )
    )
    adapter._kv_cache_bytes_per_token = Mock(return_value=1024)

    report = adapter.analyze(
        [Message.user(Image("big.jpg"), Image("small.jpg"))], kv_cache_dtype="bfloat16"
    )

    assert processor.call_args.kwargs["max_slice_nums"] == 9
    assert "use_image_id" not in processor.call_args.kwargs
    assert [s.tokens for s in report.segments if s.modality == "image"] == [28, 4]
    assert report.image_tokens == 32
    assert report.media[0].properties == {"slices": 7, "max_slice_nums": 9}
    assert report.media[1].properties == {"slices": 1, "max_slice_nums": 9}


def test_minicpmo45_builds_all_modality_segments() -> None:
    tokenizer = Mock()
    tokenizer.encode.side_effect = lambda text, **_: text.split()
    processor = Mock(tokenizer=tokenizer, image_processor=FakeImageProcessor())
    processor.return_value = ProcessorOutput(
        input_ids=torch.zeros((1, 50), dtype=torch.int64),
        attention_mask=torch.ones((1, 50), dtype=torch.int64),
        image_bound=[torch.tensor([[5, 9], [12, 18], [20, 27]])],
        audio_bounds=[torch.tensor([[30, 40]])],
    )
    adapter = MiniCPMo45Adapter("openbmb/MiniCPM-o-4_5", processor, Mock())
    adapter._to_minicpm_messages = Mock(
        return_value=(
            {"text": "prompt", "images": [BIG] * 3},
            [
                MediaSource(0, 1, "user", "image"),
                MediaSource(0, 3, "user", "video"),
                MediaSource(0, 3, "user", "video"),
            ],
            [MediaSource(0, 2, "user", "audio")],
            {(0, 3): [0.0, 1.0]},
        )
    )
    adapter._kv_cache_bytes_per_token = Mock(return_value=1024)

    report = adapter.analyze(
        [
            Message.user(
                Text("Describe everything"),
                Image("image.jpg"),
                Audio("audio.wav"),
                Video("video.mp4"),
            )
        ],
        add_generation_prompt=True,
        kv_cache_dtype="bfloat16",
    )

    assert report.segments == (
        TokenSegment(0, 0, "user", "text", 2),
        TokenSegment(0, 1, "user", "image", 4),
        TokenSegment(0, 2, "user", "audio", 10),
        TokenSegment(0, 3, "user", "video", 13),
    )
    assert report.template_tokens == 21
    # Video present: frame placeholders without image IDs, as the model card.
    assert processor.call_args.kwargs["use_image_id"] is False
    # ... and no slicing, even for the large image.
    assert processor.call_args.kwargs["max_slice_nums"] == 1
    assert report.media[0].properties == {"slices": 1, "max_slice_nums": 1}
    assert report.media[-1].properties["last_frame_seconds"] == 1.0
    assert report.total_tokens == (
        report.text_tokens
        + report.image_tokens
        + report.video_tokens
        + report.audio_tokens
        + report.template_tokens
    )


def test_minicpmo45_bound_masks_and_properties() -> None:
    input_ids = torch.zeros((1, 12), dtype=torch.int64)
    image = MediaSource(0, 1, "user", "image")
    frame = MediaSource(0, 2, "user", "video")
    audio = MediaSource(0, 3, "user", "audio")

    masks = MiniCPMo45Adapter._bound_masks(
        input_ids,
        [
            (image, torch.tensor([1, 3])),
            (frame, torch.tensor([4, 6])),
            (frame, torch.tensor([7, 8])),
            (audio, torch.tensor([9, 12])),
        ],
    )

    assert masks["image"].nonzero().flatten().tolist() == [1, 2]
    assert masks["video"].nonzero().flatten().tolist() == [4, 5, 7]
    assert masks["audio"].nonzero().flatten().tolist() == [9, 10, 11]
    assert MiniCPMo45Adapter._bound_properties([image, frame, frame]) == {
        (0, 1): {"slices": 1, "max_slice_nums": 1},
        (0, 2): {"frames_sampled": 2, "sample_fps": 1.0},
    }


def test_frame_times_take_one_frame_per_started_second() -> None:
    # minicpmo-utils: ceil(duration) frames at 0, 1, 2, ... seconds.
    assert video_frame_times(25.108) == [float(i) for i in range(26)]
    assert video_frame_times(3.0) == [0.0, 1.0, 2.0]
    assert video_frame_times(0.4) == [0.0]
    assert video_frame_times(0.0) == []


def test_frame_times_cap_long_videos_at_max_frames() -> None:
    assert len(video_frame_times(float(MAX_NUM_FRAMES))) == MAX_NUM_FRAMES

    times = video_frame_times(600.0)

    assert len(times) == MAX_NUM_FRAMES
    assert times[0] == 0.0
    assert times[-1] == 599.9
    assert times == sorted(times)


def test_explicit_frame_grid_at_tenth_second_boundaries(tmp_path) -> None:
    from mllm_tokens.sweep import make_video

    assert video_frame_times(0.3, num_frames=3) == [0.0, 0.1, 0.2]
    assert video_frame_times(0.299, num_frames=3) == [0.0, 0.1]
    assert video_frame_times(0.301, num_frames=3) == [0.0, 0.1, 0.2]
    assert video_frame_times(0.3) == [0.0]
    path = tmp_path / "short.mp4"
    make_video(path, 0.3, 64, 48, 10)
    frames, times = MiniCPMo45Adapter.load_video_frames(path, num_frames=3)
    assert len(frames) == 3 and times == [0.0, 0.1, 0.2]


def test_uniform_sample_matches_numpy_linspace_indices() -> None:
    values = list(range(10))

    assert uniform_sample(values, 4) == [0, 3, 6, 9]
    assert uniform_sample(values, 20) == values


def test_bound_properties_describe_uniform_sampling() -> None:
    frame = MediaSource(0, 0, "user", "video")
    times = video_frame_times(600.0)

    properties = MiniCPMo45Adapter._bound_properties(
        [frame] * len(times), {(0, 0): times}
    )

    assert properties[(0, 0)] == {
        "frames_sampled": MAX_NUM_FRAMES,
        "frame_sampling": f"uniform, at most {MAX_NUM_FRAMES} frames",
        "last_frame_seconds": 599.9,
    }


@pytest.mark.media
@pytest.mark.parametrize(
    ("fps", "frames", "expected_times"),
    [
        (10, 35, [0.0, 1.0, 2.0, 3.0]),  # 3.5 s
        (2, 140, video_frame_times(70.0)),  # 70 s: capped at 64 frames
    ],
)
def test_load_video_frames_follows_reference_sampling(
    tmp_path, fps, frames, expected_times
) -> None:
    path = tmp_path / "clip.mp4"
    write_test_video(path, fps=fps, frames=frames)

    images, times = MiniCPMo45Adapter.load_video_frames(path)

    assert times == expected_times
    assert len(images) == len(times)
    assert images[0].size == (32, 32)
