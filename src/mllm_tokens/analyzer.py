from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, Self

from transformers import AutoConfig, AutoProcessor

from mllm_tokens._video import SingleThreadVideoDecode
from mllm_tokens.inputs import (
    Audio,
    Image,
    Message,
    Text,
    Video,
)
from mllm_tokens.registry import resolve_adapter_class
from mllm_tokens.report import TokenReport


class Analyzer:
    def __init__(self, adapter) -> None:
        self._adapter = adapter

    @property
    def model_id(self) -> str:
        """Model identifier or checkpoint path used by the active adapter."""
        return self._adapter.model_id

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        *,
        trust_remote_code: bool = False,
        options: Mapping[str, Any] | None = None,
        **processor_kwargs,
    ) -> Self:
        """Load the config and processor of ``model_id`` (no weights).

        ``options`` are processing settings for model families that have them,
        such as ``{"max_slice_nums": 4}`` for MiniCPM-o's image slicing. An
        option the model does not use is ignored with a report warning.
        ``processor_kwargs`` go to ``AutoProcessor.from_pretrained``.
        """
        config = AutoConfig.from_pretrained(
            model_id, trust_remote_code=trust_remote_code
        )

        # Resolve before loading the processor so unsupported models fail fast.
        adapter_class = resolve_adapter_class(model_id, config)

        processor = adapter_class.load_processor(
            model_id, trust_remote_code=trust_remote_code, **processor_kwargs
        )
        if processor is None:
            processor = AutoProcessor.from_pretrained(
                model_id, trust_remote_code=trust_remote_code, **processor_kwargs
            )

        adapter = adapter_class(
            model_id=model_id,
            processor=processor,
            config=config,
            options=dict(options or {}),
        )

        return cls(adapter)

    def analyze(
        self,
        messages: list[Message],
        *,
        add_generation_prompt: bool = True,
        kv_cache_dtype: str = "bfloat16",
    ) -> TokenReport:
        has_video = any(isinstance(item, Video) for m in messages for item in m.content)
        with SingleThreadVideoDecode() if has_video else nullcontext():
            report = self._adapter.analyze(
                messages,
                add_generation_prompt=add_generation_prompt,
                kv_cache_dtype=kv_cache_dtype,
            )
        return _with_options(report, self._adapter)

    def kv_cache_bytes(self, tokens: int, dtype: str = "bfloat16") -> int | None:
        """Estimated KV-cache bytes for a context of ``tokens`` positions,
        with the model's layer layout (sliding windows, shared or linear
        layers), or ``None`` when the config does not say."""
        try:
            return int(self._adapter._kv_cache_bytes(tokens, dtype))
        except (AttributeError, TypeError, ValueError, KeyError):
            return None

    def estimate_gpu_memory(
        self,
        prompt: TokenReport | int,
        *,
        new_tokens: int = 0,
        weights_dtype: str | None = None,
        kv_cache_dtype: str = "bfloat16",
        gpu_margin_bytes: int = 0,
    ) -> Any:
        """Weights + KV cache + activations to run ``prompt`` (a report or a
        token count) and generate ``new_tokens``; a
        ``mllm_tokens.gpu_memory.GpuMemoryEstimate``. Looks up the
        checkpoint's parameter counts on the Hub (no weights downloaded).
        The optional margin adds headroom to ``required_bytes`` only."""
        from mllm_tokens.gpu_memory import estimate_gpu_memory

        return estimate_gpu_memory(
            self,
            prompt,
            new_tokens=new_tokens,
            weights_dtype=weights_dtype,
            kv_cache_dtype=kv_cache_dtype,
            gpu_margin_bytes=gpu_margin_bytes,
        )

    def analyze_prompt(
        self,
        text: str,
        *,
        images: Sequence[str | Path] = (),
        videos: Sequence[str | Path] = (),
        audios: Sequence[str | Path] = (),
        add_generation_prompt: bool = True,
        kv_cache_dtype: str = "bfloat16",
    ) -> TokenReport:
        content = [
            *(Image(path) for path in images),
            *(Video(path) for path in videos),
            *(Audio(path) for path in audios),
            Text(text),
        ]

        return self.analyze(
            [Message.user(*content)],
            add_generation_prompt=add_generation_prompt,
            kv_cache_dtype=kv_cache_dtype,
        )


def analyze(
    model_id: str,
    messages: list[Message],
    *,
    add_generation_prompt: bool = True,
    kv_cache_dtype: str = "bfloat16",
    trust_remote_code: bool = False,
) -> TokenReport:
    analyzer = Analyzer.from_pretrained(
        model_id,
        trust_remote_code=trust_remote_code,
    )

    return analyzer.analyze(
        messages,
        add_generation_prompt=add_generation_prompt,
        kv_cache_dtype=kv_cache_dtype,
    )


def _with_options(report: TokenReport, adapter: Any) -> TokenReport:
    """Record the adapter's options in the report, and warn about ignored ones."""
    options = getattr(adapter, "options", None)
    ignored = getattr(adapter, "ignored_options", None)
    options = options if isinstance(options, dict) else {}
    ignored = ignored if isinstance(ignored, tuple) else ()
    if not options and not ignored:
        return report
    metadata = dict(report.metadata)
    if options:
        metadata["options"] = dict(options)
    warnings = tuple(report.warnings)
    sampling = {k: v for k, v in options.items() if k in ("num_frames", "video_fps")}
    if sampling and report.video_tokens:
        setting = ", ".join(f"{k}={v}" for k, v in sampling.items())
        warnings += (
            f"Video sampled with {setting} instead of the model's default "
            "sampling: the counts are exact for this input, but the model may "
            "not have been trained on it.",
        )
    pixels = {
        k: v
        for k, v in options.items()
        if k in ("min_pixels", "max_pixels") and v is not None
    }
    if pixels and report.image_tokens:
        setting = ", ".join(f"{k}={v:,}" for k, v in pixels.items())
        warnings += (
            f"Images resized with {setting} instead of the processor's default "
            "range: the counts are exact for this input, but the model may "
            "behave differently at this resolution.",
        )
    if ignored:
        warnings += (
            f"Option(s) {', '.join(ignored)} do not apply to "
            f"{type(adapter).__name__} and were ignored.",
        )
    return replace(report, metadata=metadata, warnings=warnings)
