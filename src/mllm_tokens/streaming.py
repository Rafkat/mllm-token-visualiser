"""Full-duplex streaming timeline for MiniCPM-o 4.5.

MiniCPM-o 4.5's duplex mode (``model.as_duplex()``, ``MiniCPMODuplex`` in the
model's ``modeling_minicpmo.py``) processes live input as one *unit* per
second. ``streaming_prefill`` feeds ``<unit>``, each video frame as
``<image>`` + query embeddings + ``</image>`` (plus ``<slice>`` groups for HD
slicing), the second's audio embeddings, and any text sent in that second
(``text_list``, tokenized without markers). ``streaming_generate`` then
either listens (feeds ``<|listen|>``) or speaks (up to
``max_new_speak_tokens_per_chunk`` tokens, the last being ``<|chunk_eos|>``),
and feeds ``</unit>``. Every unit stays in the LLM's KV cache unless a
sliding window is enabled (``sliding_window_mode``):

- ``off`` (the default): the cache grows by one unit per second.
- ``basic``: when the cache exceeds ``basic_window_high_tokens`` (8,000), the
  oldest units are dropped until it is at most ``basic_window_low_tokens``
  (6,000). The system prompt is kept.
- ``context``: when there are more than ``context_max_units`` (24) units, the
  oldest are dropped; text they generated is kept in a "previous" block
  after the system prompt, up to ``context_previous_max_tokens`` (500).

``duplex_timeline()`` computes each unit's tokens with the model's own
processor (frame slicing, streaming audio chunks) and simulates the window.
``simulate_duplex()`` is the window simulation alone. Whether the model
speaks in a unit depends on the model's output, so it is an input here:
``speak`` lists the time ranges in which it speaks at the per-unit cap.
``text`` maps seconds to text sent in them; a stream of text alone has a
unit only in the seconds that have text, as the model skips empty seconds.
"""

import csv
import io
import json
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from importlib import resources
from pathlib import Path
from typing import Any

from mllm_tokens.report import REPORT_SCHEMA_VERSION

WINDOW_MODES = ("off", "basic", "context")
UNIT_KINDS = ("image", "audio", "text", "template", "generated")

# MiniCPMODuplex defaults (modeling_minicpmo.py, _default_duplex_params).
DEFAULT_SYSTEM_PROMPT = "Streaming Omni Conversation."
MAX_SPEAK_TOKENS = 20
WINDOW_HIGH_TOKENS = 8000
WINDOW_LOW_TOKENS = 6000
CONTEXT_MAX_UNITS = 24
CONTEXT_PREVIOUS_MAX_TOKENS = 500
CONTEXT_PREVIOUS_MARKER = "\n\nprevious: "
SAMPLE_RATE = 16_000
CHUNK_MS = 1000
FIRST_CHUNK_MS = 1035
CNN_REDUNDANCY_MS = 20


@dataclass(frozen=True, slots=True)
class UnitInput:
    """Tokens one unit adds before eviction, by kind (see ``UNIT_KINDS``).

    ``previous_tokens`` is the generated text the unit leaves in the
    ``context`` window's previous block when it is dropped (only generated
    text moves there, not text sent in). ``index`` is the unit's second;
    ``None`` means its position in the stream.
    """

    tokens: dict[str, int]
    speaking: bool = False
    previous_tokens: int = 0
    index: int | None = None
    generated_audio_tokens: int | None = None

    @property
    def total(self) -> int:
        return sum(self.tokens.values())


@dataclass(frozen=True, slots=True)
class StreamUnit:
    """The cache after unit ``index`` (second ``index`` to ``index + 1``).

    ``cache_tokens`` is the cache length after the window ran;
    ``peak_tokens`` is the larger of the lengths before and after the step.
    ``evicted_units`` and ``evicted_tokens`` count evictions and net loss.
    """

    index: int
    speaking: bool
    tokens: dict[str, int]
    unit_tokens: int
    peak_tokens: int
    cache_tokens: int
    units_in_cache: int
    evicted_units: int = 0
    evicted_tokens: int = 0
    previous_tokens: int = 0
    kv_cache_bytes: int | None = None
    over_context: bool = False
    input_tokens: int = 0
    generated_text_tokens: int = 0
    generated_control_tokens: int = 0
    generated_audio_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class StreamTimeline:
    model_id: str
    system_tokens: int
    units: tuple[StreamUnit, ...]
    settings: dict[str, Any] = field(default_factory=dict)
    kv_cache_bytes_per_token: int | None = None
    kv_cache_dtype: str = "bfloat16"
    max_position_embeddings: int | None = None
    assumptions: tuple[str, ...] = ()
    modeled_peak_bytes: int | None = None

    @property
    def peak_kv_cache_bytes(self) -> int | None:
        if self.modeled_peak_bytes is not None:
            return self.modeled_peak_bytes
        return _kv(self.peak_tokens, self.kv_cache_bytes_per_token)

    def with_cache(self, analyzer: Any) -> "StreamTimeline":
        """Estimate the KV cache at each retained length using the named model."""
        if analyzer.model_id != self.model_id:
            raise ValueError("the cache model must match the stream model_id")
        if self.kv_cache_bytes_per_token is not None:
            raise ValueError("choose a model cache or a fixed byte stride")

        def cost(length):
            value = analyzer.kv_cache_bytes(length, self.kv_cache_dtype)
            if value is None:
                raise ValueError(f"unknown KV layout or dtype for {self.model_id}")
            return value

        return replace(
            self,
            units=tuple(
                replace(u, kv_cache_bytes=cost(u.cache_tokens)) for u in self.units
            ),
            modeled_peak_bytes=cost(self.peak_tokens),
            settings={**self.settings, "cache_model": self.model_id},
        )

    @property
    def peak_tokens(self) -> int:
        return max((u.peak_tokens for u in self.units), default=self.system_tokens)

    @property
    def final_tokens(self) -> int:
        return self.units[-1].cache_tokens if self.units else self.system_tokens

    @property
    def evicted_tokens(self) -> int:
        return sum(u.evicted_tokens for u in self.units)

    @property
    def window_events(self) -> int:
        return sum(1 for u in self.units if u.evicted_units)

    def totals(self) -> dict[str, int | None]:
        """Cumulative traffic, including evicted positions, by generation stage."""
        known = all(u.generated_audio_tokens is not None for u in self.units)
        return {
            "input_tokens": self.system_tokens
            + sum(u.input_tokens for u in self.units),
            "generated_text_tokens": sum(u.generated_text_tokens for u in self.units),
            "generated_control_tokens": sum(
                u.generated_control_tokens for u in self.units
            ),
            "generated_audio_tokens": (
                sum(u.generated_audio_tokens for u in self.units) if known else None
            ),
        }

    def first_over_context(self) -> StreamUnit | None:
        return next((u for u in self.units if u.over_context), None)

    def tokens_per_second(self, speaking: bool = False) -> int | None:
        """Tokens of a steady-state unit (not the first, without text), listening
        or speaking."""
        if self.settings.get("trace"):
            return None
        units = self.units[1:] or self.units
        plain = [u for u in units if not u.tokens.get("text")] or units
        for unit in plain:
            if unit.speaking == speaking:
                return unit.unit_tokens
        return None

    def to_dict(self) -> dict[str, Any]:
        over = self.first_over_context()
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "report_type": "stream",
            "model_id": self.model_id,
            "settings": self.settings,
            "kv_cache_dtype": self.kv_cache_dtype,
            "kv_cache_bytes_per_token": self.kv_cache_bytes_per_token,
            "max_position_embeddings": self.max_position_embeddings,
            "system_tokens": self.system_tokens,
            "summary": {
                **self.totals(),
                "units": len(self.units),
                "peak_tokens": self.peak_tokens,
                "final_tokens": self.final_tokens,
                "peak_kv_cache_bytes": self.peak_kv_cache_bytes,
                "listening_tokens_per_second": self.tokens_per_second(False),
                "speaking_tokens_per_second": self.tokens_per_second(True),
                "window_events": self.window_events,
                "evicted_tokens": self.evicted_tokens,
                "over_context_at_second": over.index if over else None,
            },
            "assumptions": list(self.assumptions),
            "units": [asdict(unit) for unit in self.units],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_csv(self) -> str:
        columns = (
            "index",
            "speaking",
            *UNIT_KINDS,
            "unit_tokens",
            "peak_tokens",
            "cache_tokens",
            "units_in_cache",
            "evicted_units",
            "evicted_tokens",
            "previous_tokens",
            "kv_cache_bytes",
            "over_context",
            "input_tokens",
            "generated_text_tokens",
            "generated_control_tokens",
            "generated_audio_tokens",
        )
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for unit in self.units:
            writer.writerow(asdict(unit) | unit.tokens)
        return buffer.getvalue()

    def show(self, **options: Any) -> None:
        from mllm_tokens.display import print_stream

        print_stream(self, **options)

    def _repr_html_(self) -> str:
        """The HTML page, for notebooks (see ``mllm_tokens.notebook``)."""
        from mllm_tokens.notebook import iframe

        return iframe(self.to_html())

    def to_html(self, *, title: str | None = None) -> str:
        import html as html_module

        from mllm_tokens.html_report import _script_json

        page_title = title or f"Streaming timeline: {self.model_id}"
        template = resources.files("mllm_tokens").joinpath("templates/stream.html")
        return (
            template.read_text(encoding="utf-8")
            .replace("__TITLE__", html_module.escape(page_title))
            .replace("__PAYLOAD__", _script_json(self.to_dict()))
        )

    def save_html(self, path: str | Path, **options: Any) -> Path:
        path = Path(path)
        path.write_text(self.to_html(**options), encoding="utf-8")
        return path


def simulate_duplex(
    system_tokens: int,
    units: Sequence[UnitInput],
    *,
    window: str = "off",
    high_tokens: int = WINDOW_HIGH_TOKENS,
    low_tokens: int = WINDOW_LOW_TOKENS,
    max_units: int = CONTEXT_MAX_UNITS,
    previous_max_tokens: int = CONTEXT_PREVIOUS_MAX_TOKENS,
    previous_marker_tokens: int = 0,
    kv_cache_bytes_per_token: int | None = None,
    max_position_embeddings: int | None = None,
) -> list[StreamUnit]:
    """Run the duplex sliding window over ``units`` (see the module docstring).

    Mirrors ``StreamDecoder.enforce_window`` (``basic``) and
    ``enforce_window_with_context`` (``context``), which run after each
    unit's ``</unit>``. In ``context`` mode the previous block is
    ``previous_marker_tokens`` plus at most ``previous_max_tokens`` of text,
    created the first time a dropped unit has text.
    """
    if window not in WINDOW_MODES:
        raise ValueError(f"window must be one of {', '.join(WINDOW_MODES)}")
    if window == "basic" and low_tokens > high_tokens:
        raise ValueError("the low watermark must not exceed the high watermark")

    if window == "basic" and (low_tokens < 0 or high_tokens < 1):
        raise ValueError("the low watermark must be non-negative and high positive")
    if window == "context" and (
        max_units < 1 or previous_max_tokens < 0 or previous_marker_tokens < 0
    ):
        raise ValueError("invalid context window limits")
    cached: deque[int] = deque()
    cached_tokens = 0
    previous: int | None = None  # previous-block text tokens, once created
    texts = [u.previous_tokens for u in units]

    def length() -> int:
        block = 0 if previous is None else previous_marker_tokens + previous
        return system_tokens + block + cached_tokens

    timeline = []
    for index, unit in enumerate(units):
        cached.append(unit.total)
        cached_tokens += unit.total
        first_cached = index + 1 - len(cached)
        peak = length()
        evicted_units = 0
        if window == "basic" and peak > high_tokens:
            while cached and length() > low_tokens:
                cached_tokens -= cached.popleft()
                evicted_units += 1
        elif window == "context" and len(cached) > max_units:
            while len(cached) > max_units:
                text = texts[first_cached + evicted_units]
                cached_tokens -= cached.popleft()
                evicted_units += 1
                if text:
                    previous = min(previous_max_tokens, (previous or 0) + text)
        after = length()
        generated = unit.tokens.get("generated", 0)
        text_output = min(generated, unit.previous_tokens)
        timeline.append(
            StreamUnit(
                index=index if unit.index is None else unit.index,
                speaking=unit.speaking,
                tokens=dict(unit.tokens),
                unit_tokens=unit.total,
                input_tokens=unit.total - generated,
                generated_text_tokens=text_output,
                generated_control_tokens=generated - text_output,
                generated_audio_tokens=unit.generated_audio_tokens,
                peak_tokens=max(peak, after),
                cache_tokens=after,
                units_in_cache=len(cached),
                evicted_units=evicted_units,
                evicted_tokens=max(0, peak - after),
                previous_tokens=previous or 0,
                kv_cache_bytes=_kv(after, kv_cache_bytes_per_token),
                over_context=max_position_embeddings is not None
                and max(peak, after) > max_position_embeddings,
            )
        )
    return timeline


def parse_ranges(values: Sequence[str]) -> list[tuple[float, float]]:
    """Parse ``START-END`` second ranges (``END`` is exclusive)."""
    ranges = []
    for value in values:
        start, separator, end = value.partition("-")
        try:
            low, high = float(start), float(end)
        except ValueError:
            low = high = -1.0
        if not separator or not (
            math.isfinite(low) and math.isfinite(high) and 0 <= low < high
        ):
            raise ValueError(f"invalid range {value!r}; use START-END in seconds")
        ranges.append((low, high))
    return ranges


def parse_texts(values: Sequence[str]) -> dict[int, str]:
    """Parse ``SECOND:TEXT`` values; text sent twice in a second is joined."""
    texts: dict[int, str] = {}
    for value in values:
        second, separator, text = value.partition(":")
        try:
            index = math.floor(float(second))
        except (ValueError, OverflowError):
            index = -1
        if not separator or index < 0 or not text:
            raise ValueError(f"invalid text {value!r}; use SECOND:TEXT")
        texts[index] = texts.get(index, "") + text
    return texts


def replay_stream(
    model_id: str,
    units: Sequence[Mapping[str, int]],
    *,
    system_tokens: int = 0,
    kv_cache_bytes_per_token: int | None = None,
    kv_cache_dtype: str = "bfloat16",
    max_position_embeddings: int | None = None,
    window: str = "off",
    high_tokens: int = WINDOW_HIGH_TOKENS,
    low_tokens: int = WINDOW_LOW_TOKENS,
    max_units: int = CONTEXT_MAX_UNITS,
    previous_max_tokens: int = CONTEXT_PREVIOUS_MAX_TOKENS,
    previous_marker_tokens: int = 0,
) -> StreamTimeline:
    """Replay one-second counts from an append-only decoder with separate TTS.

    Input counts include new positions only. Pass generated text and control
    counts for the LLM, and optionally separate audio codec counts. A missing
    audio count stays unknown. No checkpoint is loaded.
    """
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("give a model_id")
    if not isinstance(units, (list, tuple)) or not units:
        raise ValueError("units must be a non-empty list of one-second records")
    if not isinstance(kv_cache_dtype, str) or not kv_cache_dtype.strip():
        raise ValueError("give a cache dtype")
    for value in (
        system_tokens,
        high_tokens,
        low_tokens,
        max_units,
        previous_max_tokens,
        previous_marker_tokens,
    ):
        if type(value) is not int or value < 0:
            raise ValueError("cache settings must be non-negative integers")
    for value in (kv_cache_bytes_per_token, max_position_embeddings):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("cache stride and context must be positive integers")
    inputs = ("image", "audio", "text", "template")
    outputs = ("generated_text", "generated_control", "generated_audio")
    rows = []
    for i, record in enumerate(units):
        if not isinstance(record, Mapping) or not record:
            raise ValueError(f"unit {i} must contain token counts")
        for key, value in record.items():
            if key not in (*inputs, *outputs):
                raise ValueError(f"unknown unit {i} field {key!r}")
            if type(value) is not int or value < 0:
                raise ValueError(f"unit {i} {key} must be a non-negative integer")
        text = record.get("generated_text", 0)
        tokens = {k: record.get(k, 0) for k in inputs}
        tokens["generated"] = text + record.get("generated_control", 0)
        rows.append(
            UnitInput(
                tokens=tokens,
                speaking=bool(text or record.get("generated_audio")),
                previous_tokens=text,
                generated_audio_tokens=record.get("generated_audio"),
            )
        )
    limits = dict(
        window=window,
        high_tokens=high_tokens,
        low_tokens=low_tokens,
        max_units=max_units,
        previous_max_tokens=previous_max_tokens,
        previous_marker_tokens=previous_marker_tokens,
    )
    timeline = simulate_duplex(
        system_tokens,
        rows,
        **limits,
        kv_cache_bytes_per_token=kv_cache_bytes_per_token,
        max_position_embeddings=max_position_embeddings,
    )
    return StreamTimeline(
        model_id=model_id,
        system_tokens=system_tokens,
        units=tuple(timeline),
        settings={"trace": True, "seconds": len(rows), **limits},
        kv_cache_bytes_per_token=kv_cache_bytes_per_token,
        kv_cache_dtype=kv_cache_dtype,
        max_position_embeddings=max_position_embeddings,
        assumptions=(
            "User-supplied one-second deltas. Only generated text and control "
            "positions enter the LLM alongside its inputs.",
            "Codec tokens belong to a separate decoder. Missing counts remain "
            "unknown. Window evictions simulate the selected policy.",
        ),
    )


def duplex_timeline(
    model: Any,
    *,
    seconds: float | None = None,
    media: str | Path | None = None,
    video: bool = True,
    audio: bool = True,
    frame_size: tuple[int, int] = (1280, 720),
    frames_per_unit: int = 1,
    max_slice_nums: int = 1,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ref_audio_seconds: float | None = None,
    window: str = "off",
    high_tokens: int = WINDOW_HIGH_TOKENS,
    low_tokens: int = WINDOW_LOW_TOKENS,
    max_units: int = CONTEXT_MAX_UNITS,
    previous_max_tokens: int = CONTEXT_PREVIOUS_MAX_TOKENS,
    speak: Sequence[tuple[float, float]] = (),
    max_speak_tokens: int = MAX_SPEAK_TOKENS,
    text: Mapping[int, str] | None = None,
    kv_cache_dtype: str = "bfloat16",
    trust_remote_code: bool = True,
) -> StreamTimeline:
    """Timeline of MiniCPM-o 4.5's duplex KV cache, one unit per second.

    ``model`` is an ``Analyzer`` for MiniCPM-o 4.5 or its model ID. The
    stream is ``media`` (a video, with its audio track if it has one, or an
    audio file) or ``seconds`` of synthetic input with ``video`` frames of
    ``frame_size`` and/or ``audio``. Counts depend on durations and frame
    sizes, not content. ``ref_audio_seconds`` adds a reference voice to the
    system prompt, as in the model card's duplex example. ``text`` maps a
    second to text sent in it (``streaming_prefill``'s ``text_list``); with
    neither video nor audio the stream is text alone and, without
    ``seconds``, lasts until the last text.
    """
    adapter = _minicpmo_adapter(model, trust_remote_code)
    processor, config = adapter.processor, adapter.config
    tokenizer = processor.tokenizer

    if media is not None:
        seconds, video, audio, frame_size = _probe_stream(Path(media), frame_size)
    texts = dict(text or {})
    if any(second < 0 for second in texts):
        raise ValueError("text seconds must not be negative")
    streamed = video or audio
    if not (streamed or texts):
        raise ValueError("the stream needs video frames, audio or text")
    if seconds is None and texts and not streamed:
        seconds = max(texts) + 1
    if seconds is None or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("give a positive duration or a media file")
    if frames_per_unit < 1 or max_slice_nums < 1:
        raise ValueError("frames_per_unit and max_slice_nums must be at least 1")
    if not 2 <= max_speak_tokens:
        raise ValueError("max_speak_tokens must be at least 2")

    count = math.ceil(seconds)
    late = [second for second in texts if second >= count]
    if late:
        raise ValueError(
            f"text at second {min(late)} is after the stream ends ({seconds:g} s)"
        )
    system_tokens, system_parts = _system_tokens(
        processor, config, system_prompt, ref_audio_seconds
    )
    query = int(getattr(config, "query_num", 64))
    image_tokens = image_markers = 0
    if video:
        slices = _slices(processor, frame_size, max_slice_nums)
        image_tokens = frames_per_unit * slices * query
        image_markers = frames_per_unit * slices * 2
    audio_tokens = _audio_chunk_tokens(processor, config, count) if audio else []

    units = []
    text_tokens = {
        second: len(tokenizer.encode(value, add_special_tokens=False))
        for second, value in texts.items()
    }
    for index in range(count):
        if not streamed and index not in texts:
            continue  # nothing to prefill: the model makes no unit
        speaking = any(low <= index < high for low, high in speak)
        units.append(
            UnitInput(
                tokens={
                    "image": image_tokens,
                    "audio": audio_tokens[index] if audio else 0,
                    "text": text_tokens.get(index, 0),
                    # <unit>, </unit>, and the image and slice markers.
                    "template": 2 + image_markers,
                    # Listening feeds <|listen|>; speaking feeds up to
                    # max_speak_tokens tokens, the last being <|chunk_eos|>.
                    "generated": max_speak_tokens if speaking else 1,
                },
                speaking=speaking,
                # Speaking text after the first decoded token, without the
                # <|chunk_eos|> terminator (special tokens are filtered).
                previous_tokens=max_speak_tokens - 2 if speaking else 0,
                index=index,
            )
        )

    marker = len(tokenizer.encode(CONTEXT_PREVIOUS_MARKER, add_special_tokens=False))
    per_token = adapter._kv_cache_bytes_per_token(kv_cache_dtype)
    limit = getattr(adapter._kv_cache_config(), "max_position_embeddings", None)
    timeline = simulate_duplex(
        system_tokens,
        units,
        window=window,
        high_tokens=high_tokens,
        low_tokens=low_tokens,
        max_units=max_units,
        previous_max_tokens=previous_max_tokens,
        previous_marker_tokens=marker,
        kv_cache_bytes_per_token=per_token,
        max_position_embeddings=limit if isinstance(limit, int) else None,
    )
    settings = {
        "seconds": seconds,
        "video": video,
        "audio": audio,
        "frame_size": list(frame_size) if video else None,
        "frames_per_unit": frames_per_unit if video else 0,
        "max_slice_nums": max_slice_nums,
        "system_prompt": system_prompt,
        "system_parts": system_parts,
        "ref_audio_seconds": ref_audio_seconds,
        "window": window,
        "high_tokens": high_tokens,
        "low_tokens": low_tokens,
        "max_units": max_units,
        "previous_max_tokens": previous_max_tokens,
        "speak": [list(r) for r in speak],
        "max_speak_tokens": max_speak_tokens,
        "text": {str(second): texts[second] for second in sorted(texts)},
        "media": str(media) if media is not None else None,
    }
    return StreamTimeline(
        model_id=adapter.model_id,
        system_tokens=system_tokens,
        units=tuple(timeline),
        settings=settings,
        kv_cache_bytes_per_token=per_token,
        kv_cache_dtype=kv_cache_dtype,
        max_position_embeddings=limit if isinstance(limit, int) else None,
        assumptions=ASSUMPTIONS,
    )


ASSUMPTIONS = (
    "Follows MiniCPMODuplex in modeling_minicpmo.py (MiniCPM-o 4.5, revision "
    "fb09628): one unit per second, chunk_ms 1000, first_chunk_ms 1035, "
    "cnn_redundancy_ms 20, ls_mode explicit.",
    "Audio tokens per unit come from the processor's streaming mel processor "
    "and the audio encoder's length formula (CNN stride 2, pooling 5).",
    "Frame tokens are query_num embeddings per image or slice, with <image> "
    "and </image> (or <slice> and </slice>) around each; the number of slices "
    "comes from the image processor's get_sliced_grid.",
    "A listening unit generates <|listen|>; a speaking unit generates "
    "max_new_speak_tokens_per_chunk tokens (the cap, the last being "
    "<|chunk_eos|>). Real speaking units can end earlier.",
    "In the context window, a dropped speaking unit leaves max_speak_tokens - 2 "
    "text tokens in the previous block (an estimate: special tokens are "
    "filtered out of the generated tokens).",
    "Text sent in a second is tokenized without special tokens and fed after "
    "the audio, as streaming_prefill does with text_list. With text alone, "
    "seconds without text have no unit.",
    "Generated text excludes the estimated control positions. The TTS "
    "output length is unknown and does not add LLM cache positions.",
    "The stream has ceil(duration) units; the last second is padded.",
    "KV cache: per-token bytes of the Qwen3 decoder; the audio encoder's own "
    "streaming cache and the TTS cache are not included.",
)


def _kv(tokens: int, per_token: int | None) -> int | None:
    return None if per_token is None else tokens * per_token


def _minicpmo_adapter(model: Any, trust_remote_code: bool) -> Any:
    from mllm_tokens.adapters.minicpmo45 import MiniCPMo45Adapter

    if isinstance(model, str):
        from mllm_tokens.analyzer import Analyzer

        model = Analyzer.from_pretrained(model, trust_remote_code=trust_remote_code)
    adapter = getattr(model, "_adapter", model)
    if not isinstance(adapter, MiniCPMo45Adapter):
        name = getattr(adapter, "model_id", type(adapter).__name__)
        raise ValueError(
            "streaming timelines support MiniCPM-o 4.5 and models built on it "
            f"(Sage-Interaction) only, not {name}"
        )
    return adapter


def _probe_stream(path: Path, frame_size: tuple[int, int]):
    from mllm_tokens.media import probe_media

    if not path.is_file():
        raise ValueError(f"{path}: no such file")
    properties = probe_media(path, "video")
    if "probe_error" not in properties and properties.get("width"):
        import av

        with av.open(str(path)) as container:
            has_audio = bool(container.streams.audio)
        size = (properties["width"], properties["height"])
        return properties.get("duration_seconds"), True, has_audio, size
    properties = probe_media(path, "audio")
    if "probe_error" in properties:
        raise ValueError(f"{path}: not a readable video or audio file")
    return properties.get("duration_seconds"), False, True, frame_size


def _system_tokens(processor, config, prompt: str, ref_seconds: float | None):
    """Tokens of the prefilled system prompt (MiniCPMODuplex.prepare)."""
    tokenizer = processor.tokenizer
    prefix = "<|im_start|>system\n" + prompt
    suffix = "<|im_end|>"
    ref = 0
    if ref_seconds:
        prefix += "\n<|audio_start|>"
        suffix = "<|audio_end|>" + suffix
        placeholder = processor.get_audio_placeholder(
            round(ref_seconds * SAMPLE_RATE),
            chunk_input=True,
            chunk_length=getattr(config, "audio_chunk_length", 1.0),
        )
        ref = placeholder.count("<unk>")
    text = len(tokenizer.encode(prefix, add_special_tokens=False)) + len(
        tokenizer.encode(suffix, add_special_tokens=False)
    )
    return text + ref, {"text": text, "ref_audio": ref}


def _slices(processor, size: tuple[int, int], max_slice_nums: int) -> int:
    if max_slice_nums <= 1:
        return 1
    grid = processor.image_processor.get_sliced_grid(
        size, max_slice_nums, nerver_split=False
    )
    return 1 + grid[0] * grid[1] if grid is not None else 1


def _audio_chunk_tokens(processor, config, count: int) -> list[int]:
    """Audio tokens of each one-second chunk, as MiniCPMODuplex feeds them."""
    import numpy as np

    pool = int(getattr(config, "audio_pool_step", 5))
    processor.set_streaming_mode(
        mode="exact",
        chunk_ms=CHUNK_MS,
        first_chunk_ms=FIRST_CHUNK_MS,
        cnn_redundancy_ms=CNN_REDUNDANCY_MS,
        enable_sliding_window=True,
        slide_trigger_seconds=30.0,
        slide_stride_seconds=10.0,
    )
    processor.reset_streaming()
    try:
        second = np.zeros(SAMPLE_RATE, dtype=np.float32)
        buffer = np.zeros(0, dtype=np.float32)
        tokens = []
        for index in range(count):
            buffer = np.concatenate([buffer, second])
            if index == 0:
                required = int(FIRST_CHUNK_MS * SAMPLE_RATE / 1000)
                if len(buffer) < required:
                    pad = np.zeros(required - len(buffer), dtype=np.float32)
                    buffer = np.concatenate([pad, buffer])
            need = processor.get_streaming_chunk_size()
            if len(buffer) < need:  # MiniCPMODuplex skips the unit's audio
                tokens.append(0)
                continue
            feature = processor.process_audio_streaming(
                buffer[:need], reset=False, return_batch_feature=True
            )
            frames = int(feature["audio_feature_lens"][0][0])
            after_cnn = (frames - 1) // 2 + 1
            tokens.append((after_cnn - pool) // pool + 1)
            if index == 0:
                settings = processor._streaming_mel_processor.get_config()
                used_ms = int(settings.get("effective_first_chunk_ms", FIRST_CHUNK_MS))
                buffer = buffer[int(used_ms * SAMPLE_RATE / 1000) :]
            else:
                buffer = buffer[int(CHUNK_MS * SAMPLE_RATE / 1000) :]
        return tokens
    finally:
        processor.reset_streaming()
