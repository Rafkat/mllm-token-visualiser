import math
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import PIL.Image as PImage
import torch

from mllm_tokens.adapters.base import MediaSource, ModelAdapter
from mllm_tokens.inputs import Message
from mllm_tokens.report import TokenReport, TokenSegment

# Frame sampling of minicpmo-utils 1.0.6 ``get_video_frame_audio_segments``
# (default decord path), which the model card uses for video chat: one frame
# per second, or MAX_NUM_FRAMES frames spread uniformly over a 0.1 s grid when
# the video is longer than MAX_NUM_FRAMES seconds.
VIDEO_SAMPLE_FPS = 1.0
MAX_NUM_FRAMES = 64


class MiniCPMo45Adapter(ModelAdapter):
    # max_slice_nums: as model.chat(max_slice_nums=...), for every image and
    # video frame; without it, the defaults below apply.
    # num_frames / video_fps replace minicpmo-utils' sampling (1 fps, at most
    # 64 frames): an exact count spread over the video, or another rate with
    # the same 64-frame cap.
    OPTIONS = ("max_slice_nums", "num_frames", "video_fps")

    ASSUMPTIONS = (
        "Images in a chat without video use the processor's default "
        "max_slice_nums (9 in MiniCPM-o 4.5's preprocessor_config.json), as "
        "model.chat() does when it is not given one (the model card's image "
        "chat examples): a large image is encoded as the source image plus a "
        "grid of slices, 64 tokens each. With video present, every image and "
        "frame uses max_slice_nums=1, as in the model card's video example. "
        "The max_slice_nums option overrides both, for every image and frame, "
        "as model.chat(max_slice_nums=...) does.",
        f"Videos are sampled like minicpmo-utils 1.0.6: {VIDEO_SAMPLE_FPS:g} frame "
        f"per second (ceil(duration) frames), or {MAX_NUM_FRAMES} uniformly "
        f"spaced frames for videos longer than {MAX_NUM_FRAMES} s. Each frame is "
        "one image; with video present, use_image_id=False as in the model "
        "card's video example. MAX_NUM_FRAMES overrides from the environment "
        "and the stack_frames high-refresh mode are not modelled.",
    )

    def analyze(
        self,
        messages: list[Message],
        *,
        add_generation_prompt: bool = True,
        kv_cache_dtype: str = "bfloat16",
    ) -> TokenReport:
        normalized_messages = self._normalize_messages(messages)

        minicpm_messages, visual_sources, audio_sources, frame_times = (
            self._to_minicpm_messages(normalized_messages, add_generation_prompt)
        )

        # The model card's video chat passes use_image_id=False and
        # max_slice_nums=1; image-only chats keep the processor defaults
        # (use_image_id True, max_slice_nums from the image processor).
        image_id_kwargs = {"use_image_id": False} if frame_times else {}
        max_slice_nums = self.options.get("max_slice_nums") or (
            1 if frame_times else self._default_max_slice_nums()
        )
        if int(max_slice_nums) < 1:
            raise ValueError("max_slice_nums must be at least 1")
        max_slice_nums = int(max_slice_nums)
        inputs = self.processor(
            **minicpm_messages,
            max_slice_nums=max_slice_nums,
            return_tensors="pt",
            **image_id_kwargs,
        )
        # The processor returns one bound per <image> and per <slice>, in
        # order: repeat each image's source once per encoded piece.
        visual_sources = [
            source
            for source, image in zip(
                visual_sources, minicpm_messages["images"] or [], strict=True
            )
            for _ in range(self._image_pieces(image, max_slice_nums))
        ]

        segments = self._sort_segments(
            self._build_text_segments(messages),
            self._build_bound_segments(
                visual_sources,
                inputs.image_bound[0],
                bound_name="visual",
            ),
            self._build_bound_segments(
                audio_sources,
                inputs.audio_bounds[0],
                bound_name="audio",
            ),
        )

        input_ids = inputs["input_ids"]
        bounded = [
            *zip(visual_sources, inputs.image_bound[0], strict=False),
            *zip(audio_sources, inputs.audio_bounds[0], strict=False),
        ]

        return self._build_report(
            input_ids=input_ids,
            attention_mask=inputs["attention_mask"],
            segments=segments,
            kv_cache_dtype=kv_cache_dtype,
            messages=messages,
            media_masks=self._bound_masks(input_ids, bounded),
            media_properties=self._bound_properties(
                visual_sources, frame_times, max_slice_nums, self._video_sampling()
            ),
            add_generation_prompt=add_generation_prompt,
        )

    def _to_minicpm_messages(
        self,
        messages: list[dict[str, Any]],
        add_generation_prompt: bool,
        enable_thinking: bool = False,
        omni: bool = True,
        use_tts_template: bool = False,
    ) -> tuple[
        dict[str, Any],
        list[MediaSource],
        list[MediaSource],
        dict[tuple[int, int], list[float]],
    ]:
        images = []
        audios = []
        visual_sources = []
        audio_sources = []
        frame_times: dict[tuple[int, int], list[float]] = {}

        for message_index, message in enumerate(messages):
            content = message["content"]
            cur_msgs = []
            for content_index, c in enumerate(content):
                source_kwargs = {
                    "message_index": message_index,
                    "content_index": content_index,
                    "role": message["role"],
                }

                if c["type"] == "image":
                    if not Path(c["image"]).is_file():
                        raise FileNotFoundError(f"Image not found: {c['image']}")

                    image = PImage.open(c["image"])
                    images.append(image)
                    cur_msgs.append("<image>./</image>")
                    visual_sources.append(
                        MediaSource(**source_kwargs, modality="image")
                    )
                elif c["type"] == "audio":
                    if not Path(c["audio"]).is_file():
                        raise FileNotFoundError(f"Audio not found: {c['audio']}")
                    audio, _ = librosa.load(c["audio"], sr=16000, mono=True)
                    audios.append(audio)
                    cur_msgs.append("<audio>./</audio>")
                    audio_sources.append(MediaSource(**source_kwargs, modality="audio"))
                    use_tts_template = True
                elif c["type"] == "text":
                    cur_msgs.append(c["text"])
                elif c["type"] == "video":
                    if not Path(c["video"]).is_file():
                        raise FileNotFoundError(f"Video not found: {c['video']}")

                    num_frames, fps = self._video_sampling()
                    video_segments, times = self.load_video_frames(
                        c["video"], num_frames=num_frames, fps=fps
                    )
                    frame_times[(message_index, content_index)] = times
                    cur_msgs.append("<image>./</image>" * len(video_segments))
                    images.extend(video_segments)
                    visual_sources.extend(
                        MediaSource(**source_kwargs, modality="video")
                        for _ in video_segments
                    )
                else:
                    raise ValueError(f"Unknown message type: {c['type']}")

            message["content"] = "\n".join(cur_msgs) if omni else "".join(cur_msgs)

        text = self.processor.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            use_tts_template=use_tts_template,
            enable_thinking=enable_thinking,
        )

        processor_kwargs = {
            "text": text,
            "images": images if images else None,
            "audios": audios if audios else None,
        }

        return processor_kwargs, visual_sources, audio_sources, frame_times

    def _default_max_slice_nums(self) -> int:
        image_processor = getattr(self.processor, "image_processor", None)
        return int(getattr(image_processor, "max_slice_nums", 9))

    def _image_pieces(self, image: Any, max_slice_nums: int) -> int:
        """Encoded pieces of one image: the source image and its slices."""
        image_processor = getattr(self.processor, "image_processor", None)
        if image_processor is None or not getattr(image_processor, "slice_mode", True):
            return 1
        grid = image_processor.get_sliced_grid(image.size, max_slice_nums)
        return 1 + (grid[0] * grid[1] if grid else 0)

    @staticmethod
    def _bound_masks(
        input_ids: Any, bounded: list[tuple[MediaSource, Any]]
    ) -> dict[str, torch.Tensor]:
        length = input_ids.shape[-1]
        masks: dict[str, torch.Tensor] = {}

        for source, (start, end) in bounded:
            mask = masks.setdefault(
                source.modality, torch.zeros(length, dtype=torch.bool)
            )
            mask[int(start) : int(end)] = True

        return masks

    @staticmethod
    def _bound_properties(
        visual_sources: list[MediaSource],
        frame_times: dict[tuple[int, int], list[float]] | None = None,
        max_slice_nums: int = 1,
        sampling: tuple[int | None, float | None] = (None, None),
    ) -> dict[tuple[int, int], dict[str, Any]]:
        """``slices`` counts an image's encoded pieces: the source image and,
        when it is sliced, each slice."""
        counts: dict[MediaSource, int] = {}
        for source in visual_sources:
            counts[source] = counts.get(source, 0) + 1

        properties = {}
        for source, count in counts.items():
            key = (source.message_index, source.content_index)
            if source.modality == "image":
                properties[key] = {"slices": count, "max_slice_nums": max_slice_nums}
                continue

            item: dict[str, Any] = {"frames_sampled": count}
            times = (frame_times or {}).get(key)
            num_frames, fps = sampling
            rate = fps or VIDEO_SAMPLE_FPS
            if num_frames is not None:
                item["frame_sampling"] = f"uniform, num_frames={num_frames}"
            elif times and times != [i / rate for i in range(len(times))]:
                item["frame_sampling"] = f"uniform, at most {MAX_NUM_FRAMES} frames"
            else:
                item["sample_fps"] = rate
            if times:
                item["last_frame_seconds"] = times[-1]
            properties[key] = item

        return properties

    def _kv_cache_config(self) -> Any:
        return self.config.get_text_config()

    @staticmethod
    def load_video_frames(
        video_path: str | Path,
        *,
        max_frames: int = MAX_NUM_FRAMES,
        num_frames: int | None = None,
        fps: float | None = None,
    ) -> tuple[list[PImage.Image], list[float]]:
        """Decode the frames minicpmo-utils samples; return them and their times.

        Mirrors the default decord path of ``get_video_frame_audio_segments``:
        duration is frame count / average fps and frame ``i`` of a timestamp
        ``t`` is ``int(t * fps)``.
        """
        import av

        path = str(video_path)
        with av.open(path) as container:
            stream = container.streams.video[0]
            rate = stream.average_rate or stream.base_rate
            total = stream.frames or sum(
                1 for packet in container.demux(stream) if packet.size
            )
        if not rate or total <= 0:
            raise ValueError(f"Cannot read frame rate or frame count: {path}")

        source_fps = float(rate)
        times = video_frame_times(
            total / source_fps, max_frames, num_frames=num_frames, fps=fps
        )
        indices = [min(int(t * source_fps), total - 1) for t in times]
        wanted = set(indices)

        decoded: dict[int, PImage.Image] = {}
        if wanted:
            with av.open(path) as container:
                last = max(wanted)
                for index, frame in enumerate(container.decode(video=0)):
                    if index in wanted:
                        decoded[index] = frame.to_image().convert("RGB")
                    if index >= last:
                        break

        kept = [(t, i) for t, i in zip(times, indices, strict=True) if i in decoded]
        return [decoded[i] for _, i in kept], [t for t, _ in kept]

    @staticmethod
    def _build_bound_segments(
        sources: list[MediaSource],
        bounds: Any,
        *,
        bound_name: str,
    ) -> tuple[TokenSegment, ...]:
        if len(bounds) != len(sources):
            raise ValueError(
                f"Cannot match {bound_name} bounds with input items: "
                f"processor returned {len(bounds)} bounds, "
                f"but {len(sources)} sources were provided."
            )

        token_counts: dict[MediaSource, int] = {}
        for source, (start, end) in zip(sources, bounds, strict=True):
            token_counts[source] = token_counts.get(source, 0) + int(
                (end - start).item()
            )

        return tuple(
            TokenSegment(
                message_index=source.message_index,
                content_index=source.content_index,
                role=source.role,
                modality=source.modality,
                tokens=tokens,
            )
            for source, tokens in token_counts.items()
        )


def uniform_sample(values: list, count: int) -> list:
    """Pick ``count`` evenly spaced items, as minicpmo-utils ``uniform_sample``."""
    if len(values) <= count:
        return list(values)
    positions = np.linspace(0, len(values) - 1, count, dtype=int)
    return [values[int(position)] for position in positions]


def video_frame_times(
    duration: float,
    max_frames: int = MAX_NUM_FRAMES,
    *,
    num_frames: int | None = None,
    fps: float | None = None,
) -> list[float]:
    """Timestamps (seconds) minicpmo-utils samples from a video of ``duration``.

    By default one frame per started second, or ``max_frames`` spread over a
    0.1 s grid when that is more. ``fps`` changes the rate (same cap);
    ``num_frames`` spreads exactly that many over the grid (at most one per
    0.1 s), with no cap.
    """
    grid = [round(i * 0.1, 1) for i in range(max(1, int(duration / 0.1)))]
    if num_frames is not None:
        return uniform_sample(grid, num_frames)
    if fps is not None:
        count = math.ceil(duration * fps)
        if count > max_frames:
            return uniform_sample(grid, max_frames)
        return [i / fps for i in range(count)]
    if duration > max_frames:
        return uniform_sample(grid, max_frames)
    return [float(i) for i in range(math.ceil(duration))]
