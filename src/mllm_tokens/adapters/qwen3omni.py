from copy import copy
from typing import Any

from mllm_tokens.adapters.base import IMAGE_PIXEL_OPTIONS, SOUNDTRACK_OPTION, _has_video
from mllm_tokens.adapters.qwen_adapter import QWEN_PLACEHOLDERS, QwenAdapter
from mllm_tokens.inputs import Message
from mllm_tokens.media import has_audio_stream, load_soundtrack
from mllm_tokens.report import TokenReport

# The model card's qwen-omni-utils pipeline samples videos at 2 fps. The
# processor's own default (do_sample_frames=False) keeps every source frame,
# which for a 25 s, 24 fps clip is ~12x more tokens than the model sees in
# the reference pipeline and can exceed the context window.
VIDEO_SAMPLE_FPS = 2.0


class Qwen3OmniAdapter(QwenAdapter):
    OPTIONS = (*QwenAdapter.OPTIONS, *IMAGE_PIXEL_OPTIONS, SOUNDTRACK_OPTION)
    ASSUMPTIONS = QwenAdapter.ASSUMPTIONS + (
        "KV cache covers the Thinker text decoder only; Talker generation "
        "memory is not included.",
        f"Videos are sampled at {VIDEO_SAMPLE_FPS:g} fps, as in the model card's "
        "qwen-omni-utils pipeline; its per-frame pixel limits are not applied, "
        "so the processor's resize defaults decide the frame resolution.",
        "With the soundtrack option, each video's audio track is decoded at "
        "the feature extractor's rate (PyAV) and given to the processor as "
        "the video's audio (load_audio_from_video), which interleaves it with "
        "the frames by time; the count equals Transformers' own decoding "
        "(torchcodec 0.17) on the sample checked.",
    )

    def analyze(
        self,
        messages: list[Message],
        *,
        add_generation_prompt: bool = True,
        kv_cache_dtype: str = "bfloat16",
    ) -> TokenReport:
        normalized_messages = self._normalize_messages(messages)
        soundtracks, soundtrack_warnings = self._soundtrack_keys(messages)

        template_kwargs = self._video_template_kwargs(normalized_messages)
        if soundtracks:
            inputs = self._apply_with_soundtracks(
                normalized_messages,
                add_generation_prompt=add_generation_prompt,
                **template_kwargs,
            )
        else:
            inputs = self.processor.apply_chat_template(
                normalized_messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                return_dict=True,
                return_tensors="pt",
                **template_kwargs,
            )

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"].bool()

        audio_token = getattr(self.processor, "audio_token", QWEN_PLACEHOLDERS["audio"])
        video_segments = self._build_grid_segments(messages, inputs, "video")
        if soundtracks:
            audio_segments = self._soundtrack_audio_segments(
                messages,
                input_ids,
                attention_mask,
                audio_token=audio_token,
                video_counts=[segment.tokens for segment in video_segments],
                video_token=getattr(
                    self.processor, "video_token", QWEN_PLACEHOLDERS["video"]
                ),
                keys=soundtracks,
            )
        else:
            audio_segments = self._build_placeholder_segments(
                messages,
                input_ids,
                attention_mask,
                modality="audio",
                token=audio_token,
            )

        segments = self._sort_segments(
            self._build_text_segments(messages),
            self._build_grid_segments(messages, inputs, "image"),
            video_segments,
            audio_segments,
        )

        return self._build_report(
            input_ids=input_ids,
            attention_mask=attention_mask,
            segments=segments,
            kv_cache_dtype=kv_cache_dtype,
            messages=messages,
            media_masks=self._qwen_media_masks(input_ids, ("image", "video", "audio")),
            media_properties={
                **self._grid_properties(messages, inputs, "image"),
                **self._grid_properties(messages, inputs, "video"),
            },
            add_generation_prompt=add_generation_prompt,
            warnings=soundtrack_warnings,
        )

    def _apply_with_soundtracks(
        self, normalized_messages: list[dict[str, Any]], **kwargs: Any
    ) -> Any:
        """``apply_chat_template`` with ``load_audio_from_video``, the
        soundtracks decoded here.

        Transformers decodes them with torchcodec 0.17 or later; this hands
        the processor the decoded samples instead (the ``audio`` list with
        one entry per audio slot, which it accepts in place of decoding), so
        the count does not depend on torchcodec. Videos without an audio
        track get no slot.
        """
        # Override the collector only for this call. Other analyses may use
        # the same processor concurrently, including without a soundtrack.
        processor = copy(self.processor)
        collect = self.processor._multimodal_inputs_from_conversations
        rate = processor.feature_extractor.sampling_rate

        def with_soundtracks(
            conversations, audio_loading_params, load_audio_from_video
        ):
            images, videos, audios, extra = collect(
                conversations, audio_loading_params, load_audio_from_video
            )
            slots = extra.get("audio_from_video_indices")
            if slots is None:
                raise ValueError(
                    "The soundtrack option needs a Transformers version whose "
                    "omni processors take audio_from_video_indices (checked "
                    "with 5.26)."
                )
            flat_videos = [video for batch in videos for video in batch]
            standalone = iter(audios)
            resolved_audio, resolved_slots = [], []
            for slot in slots:
                if slot is None:
                    resolved_audio.append(next(standalone))
                elif has_audio_stream(flat_videos[slot]):
                    resolved_audio.append(load_soundtrack(flat_videos[slot], rate))
                else:
                    continue
                resolved_slots.append(slot)
            extra = {**extra, "audio_from_video_indices": resolved_slots}
            return images, videos, resolved_audio, extra

        # Transformers 5.26/5.27 call np.arange on scalar PyTorch tensors
        # while interleaving. Convert only the small integer metadata on
        # this copy. Keep the original features and their tensors intact.
        interleave = getattr(processor, "replace_video_with_audio_token", None)
        if callable(interleave):

            def with_lengths(video_inputs, video_idx, audio_inputs, audio_idx, **kw):
                video = dict(video_inputs)
                audio = dict(audio_inputs)
                for data, key in (
                    (video, "video_grid_thw"),
                    (audio, "num_audio_tokens"),
                ):
                    if hasattr(data[key], "tolist"):
                        data[key] = data[key].tolist()
                return interleave(video, video_idx, audio, audio_idx, **kw)

            processor.replace_video_with_audio_token = with_lengths

        processor._multimodal_inputs_from_conversations = with_soundtracks
        return processor.apply_chat_template(
            normalized_messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            load_audio_from_video=True,
            **kwargs,
        )

    def _kv_cache_config(self) -> Any:
        # The Thinker decoder holds the autoregressive multimodal context.
        # Talker-generation memory is not part of the input-context estimate.
        return self.config.thinker_config.text_config

    def _video_processor_kwargs(self, messages):
        if not _has_video(messages):
            return {}
        # The processor alone keeps every source frame; sample as the model
        # card does (2 fps) unless num_frames or video_fps is given.
        sampling = super()._video_processor_kwargs(messages) or {
            "fps": VIDEO_SAMPLE_FPS
        }
        return {"do_sample_frames": True, **sampling}
