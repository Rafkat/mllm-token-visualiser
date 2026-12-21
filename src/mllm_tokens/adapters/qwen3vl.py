from typing import Any

from mllm_tokens.adapters.base import IMAGE_PIXEL_OPTIONS, _has_video
from mllm_tokens.adapters.qwen_adapter import QwenAdapter
from mllm_tokens.inputs import Message
from mllm_tokens.report import TokenReport

# Cap each video frame's resolution the way the reference pipeline
# (qwen-vl-utils) does. Transformers' Qwen3-VL video processor leaves it off
# unless asked and plans to make it the default; this package turns it on.
FRAME_CAP_OPTION = "cap_pixels_per_frame"


class Qwen3VLAdapter(QwenAdapter):
    OPTIONS = (*QwenAdapter.OPTIONS, *IMAGE_PIXEL_OPTIONS, FRAME_CAP_OPTION)
    # Measured on Qwen3-VL-2B-Instruct (scripts/frame_count_check.py).
    ACTIVATION_VECTORS_PER_TOKEN = 28.0
    ASSUMPTIONS = QwenAdapter.ASSUMPTIONS + (
        "By default, processors supporting cap_pixels_per_frame use the "
        "reference cap (qwen-vl-utils) unless disabled: "
        "at most max_video_tokens (768) tokens per two frames and the "
        "processor's pixel budget (size.longest_edge) shared evenly between "
        "frames (cap_pixels_per_frame=True). The budget is the processor's, "
        "about 12,288 merged positions after temporal pairing. The default "
        "budget of qwen-vl-utils is about 115,000, so it can count more "
        "for long videos.",
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._frame_cap()  # fail early on invalid values

    def _frame_cap(self) -> bool:
        """The ``cap_pixels_per_frame`` option, on by default."""
        value = self.options.get(FRAME_CAP_OPTION, True)
        if not isinstance(value, bool):
            raise ValueError("cap_pixels_per_frame must be True or False")
        return value

    def _processor_has_frame_cap(self) -> bool:
        video_processor = getattr(self.processor, "video_processor", None)
        return hasattr(video_processor, FRAME_CAP_OPTION)

    def _video_processor_kwargs(self, messages):
        kwargs = super()._video_processor_kwargs(messages)
        # The video processor's default fps=2 excludes num_frames: clear it.
        if "num_frames" in kwargs:
            kwargs = {**kwargs, "fps": None}
        if (
            FRAME_CAP_OPTION in self.OPTIONS
            and _has_video(messages)
            and self._processor_has_frame_cap()
        ):
            kwargs = {**kwargs, FRAME_CAP_OPTION: self._frame_cap()}
        return kwargs

    def _frame_cap_warnings(self, messages: list[Message]) -> tuple[str, ...]:
        if not _has_video(messages):
            return ()
        if not self._processor_has_frame_cap():
            return (
                "This Transformers version's Qwen3-VL video processor has no "
                "per-frame pixel cap (cap_pixels_per_frame), so short videos "
                "count more tokens than the reference pipeline (qwen-vl-utils) "
                "gives them.",
            )
        if not self._frame_cap():
            return (
                "cap_pixels_per_frame is off: short videos keep near-native "
                "frame resolution and count more tokens than the reference "
                "pipeline (qwen-vl-utils) gives them.",
            )
        return ()

    def analyze(
        self,
        messages: list[Message],
        *,
        add_generation_prompt: bool = True,
        kv_cache_dtype: str = "bfloat16",
    ) -> TokenReport:
        normalized_messages = self._normalize_messages(messages)

        self._check_audio_input(normalized_messages)

        inputs = self.processor.apply_chat_template(
            normalized_messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
            return_tensors="pt",
            **self._video_template_kwargs(normalized_messages),
        )

        segments = self._sort_segments(
            self._build_text_segments(messages),
            self._build_grid_segments(messages, inputs, "image"),
            self._build_grid_segments(messages, inputs, "video"),
        )

        input_ids = inputs["input_ids"]

        return self._build_report(
            input_ids=input_ids,
            attention_mask=inputs["attention_mask"].bool(),
            segments=segments,
            kv_cache_dtype=kv_cache_dtype,
            messages=messages,
            media_masks=self._qwen_media_masks(input_ids, ("image", "video")),
            media_properties={
                **self._grid_properties(messages, inputs, "image"),
                **self._grid_properties(messages, inputs, "video"),
            },
            add_generation_prompt=add_generation_prompt,
            warnings=self._frame_cap_warnings(normalized_messages),
        )
