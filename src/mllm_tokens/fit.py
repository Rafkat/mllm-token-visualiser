"""How much media fits in a model's context or a KV-cache memory budget.

``fit`` works backwards from ``sweep``: given a budget, it finds the
largest input that fits, as a number of images of one size in one prompt,
or seconds of video or audio. The budget is the model's context length
(``max_position_embeddings``), a ``context`` override, the most tokens
whose KV cache fits in ``memory_bytes`` (from the model's layer layout, see
``Analyzer.kv_cache_bytes``), or the most tokens whose weights, KV cache, and
activations fit in ``gpu_memory_bytes`` (see ``mllm_tokens.gpu_memory``),
whichever is smallest, minus ``reserve`` tokens kept for the answer.

Each probe is an exact analysis of a synthetic input (see ``sweep``). The
default search assumes the prompt does not shrink as the input grows. Images grow
linearly, so a guess from one and two images is checked at the guess and
one more image. For video and audio, the duration doubles from 1 s until the
prompt no longer fits, then a bisection finds the longest whole second that
fits. If even ``max_amount`` fits (some models cap the frames or audio they
sample), the result says so. For video, each probe records the frames the
processor sampled, which shows how sparsely a long video is seen.
For processors whose counts can decrease, ``exhaustive=True`` checks every
amount through an explicit ``max_amount``.
"""

import json
import re
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from mllm_tokens.gpu_memory import activation_confidence, validate_gpu_margin
from mllm_tokens.inputs import Audio, Image, Message, Text, Video
from mllm_tokens.report import REPORT_SCHEMA_VERSION
from mllm_tokens.sweep import (
    DEFAULT_VIDEO_SIZE,
    make_audio,
    make_image,
    make_video,
    video_metrics,
)

FitModality = Literal["image", "video", "audio"]
UNITS = {"image": "images", "video": "seconds", "audio": "seconds"}
DEFAULT_IMAGE_SIZE = (1280, 720)
DEFAULT_FIT_FPS = 4
DEFAULT_MAX = {"image": 1024, "video": 3600, "audio": 3600}

_SIZE_UNITS = {
    "": 1,
    "b": 1,
    "kb": 10**3,
    "mb": 10**6,
    "gb": 10**9,
    "tb": 10**12,
    "kib": 2**10,
    "mib": 2**20,
    "gib": 2**30,
    "tib": 2**40,
}


@dataclass(frozen=True, slots=True)
class FitProbe:
    """One exact analysis: ``amount`` images or seconds.

    ``frames`` is how many video frames the processor sampled (``None`` for
    images and audio, or when the adapter does not report it).
    """

    amount: int
    total_tokens: int
    media_tokens: int
    kv_cache_bytes: int | None
    fits: bool
    frames: int | None = None
    processed_width: int | None = None
    processed_height: int | None = None
    effective_fps: float | None = None

    @property
    def seconds_per_frame(self) -> float | None:
        return self.amount / self.frames if self.frames else None

    @property
    def tokens_per_frame(self) -> float | None:
        return self.media_tokens / self.frames if self.frames else None


@dataclass(frozen=True, slots=True)
class FitResult:
    """The largest input of one model that fits the budget.

    ``max_amount`` is the most images or whole seconds that fit, or ``0``
    when not even one does. ``at_max`` is the probe at ``max_amount`` and
    ``over`` the first failing probe above it; ``over`` is ``None`` when
    ``max_amount`` reached the search limit (``limited``). ``min_amount`` is
    the smallest input the processor could analyse; ``shorter_error`` is why a
    shorter one failed (Gemma 4, for example, needs at least 32 video frames).
    """

    model_id: str
    modality: str
    budget_tokens: int | None = None
    budget: dict[str, int] = field(default_factory=dict)
    reserve_tokens: int = 0
    max_amount: int = 0
    at_max: FitProbe | None = None
    over: FitProbe | None = None
    limited: bool = False
    search_limit: int = 0
    min_amount: int = 1
    shorter_error: str | None = None
    probes: tuple[FitProbe, ...] = ()
    kv_cache_bytes_per_token: int | None = None
    weights_bytes: int | None = None
    activation_bytes_per_token: int | None = None
    activation_calibrated: bool | None = None
    error: str | None = None
    accepted_options: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    fixed_state_bytes: int | None = None

    @property
    def activation_confidence(self) -> str | None:
        if self.activation_calibrated is None:
            return None
        return activation_confidence(
            self.activation_calibrated, self.modality == "video"
        )

    @property
    def unit(self) -> str:
        return UNITS[self.modality]

    @property
    def capped_from(self) -> int | None:
        """The shortest input from which the model takes no more of it, when
        that is at most half of ``max_amount``: as many video frames as at
        ``at_max`` (Gemma 4 takes 32 frames at any length), or for audio as
        many audio tokens. Longer inputs fit only because the rest is skipped."""
        at_max = self.at_max
        if at_max is None or self.modality == "image":
            return None
        if self.modality == "video" and at_max.frames:
            # With a soundtrack, audio can grow after frame sampling stops.
            same = [
                p.amount
                for p in self.probes
                if p.frames == at_max.frames and p.total_tokens == at_max.total_tokens
            ]
        else:
            same = [
                p.amount for p in self.probes if p.media_tokens == at_max.media_tokens
            ]
        first = min((a for a in same if a <= self.max_amount), default=None)
        return first if first is not None and 2 * first <= self.max_amount else None

    @property
    def shrinking_frames(self) -> tuple[FitProbe, FitProbe] | None:
        """The first probe and ``at_max`` when a frame takes less than half as
        many tokens at ``at_max``: the processor bounds the pixels of the
        whole video (Qwen3.5's video ``size.longest_edge``), so a longer video
        gets more frames at a lower resolution."""
        first, last = (self.probes[0] if self.probes else None), self.at_max
        if self.modality != "video" or first is None or last is None:
            return None
        if not (first.tokens_per_frame and last.tokens_per_frame):
            return None
        if 2 * last.tokens_per_frame < first.tokens_per_frame:
            return first, last
        return None


@dataclass(frozen=True, slots=True)
class FitReport:
    modality: str
    results: tuple[FitResult, ...]
    settings: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "report_type": "fit",
            "modality": self.modality,
            "unit": UNITS[self.modality],
            "settings": self.settings,
            "results": [
                {**asdict(r), "activation_confidence": r.activation_confidence}
                for r in self.results
            ],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def show(self, **options: Any) -> None:
        from mllm_tokens.display import print_fit

        print_fit(self, **options)


def parse_bytes(value: str) -> int:
    """Parse a size such as ``8GiB``, ``512 MiB``, or ``2e9``."""
    number = r"([0-9]*\.?[0-9]+(?:e[0-9]+)?)"
    match = re.fullmatch(rf"\s*{number}\s*([a-z]*)\s*", value.lower())
    if not match or match.group(2) not in _SIZE_UNITS:
        raise ValueError(f"invalid size {value!r}; use e.g. 8GiB or 512MB")
    try:
        amount = int(float(match.group(1)) * _SIZE_UNITS[match.group(2)])
    except OverflowError:
        raise ValueError(f"invalid size {value!r}; too large") from None
    if amount <= 0:
        raise ValueError(f"invalid size {value!r}; it must be positive")
    return amount


def fit(
    models: Sequence[str],
    modality: FitModality,
    *,
    context: int | None = None,
    memory_bytes: int | None = None,
    gpu_memory_bytes: int | None = None,
    gpu_margin_bytes: int = 0,
    weights_dtype: str | None = None,
    reserve: int = 0,
    size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    video_size: tuple[int, int] = DEFAULT_VIDEO_SIZE,
    fps: int = DEFAULT_FIT_FPS,
    max_amount: int | None = None,
    exhaustive: bool = False,
    descending: bool = False,
    prompt: str = "Describe this.",
    kv_cache_dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    workdir: str | Path | None = None,
    options: dict[str, Any] | None = None,
    load_analyzer: Callable[..., Any] | None = None,
    on_probe: Callable[[str, FitProbe], None] | None = None,
) -> FitReport:
    """Find the most images (of ``size``), or seconds of video or audio, that
    fit each model's budget. See the module docstring for the budget and the
    search; a model that fails gets an error result."""
    if modality not in UNITS:
        raise ValueError(f"modality must be image, video, or audio, not {modality!r}")
    if not models:
        raise ValueError("give at least one model")
    if reserve < 0:
        raise ValueError("reserve must not be negative")
    validate_gpu_margin(gpu_margin_bytes)
    if gpu_margin_bytes and gpu_memory_bytes is None:
        raise ValueError("gpu_margin_bytes requires gpu_memory_bytes")
    if descending and exhaustive:
        raise ValueError("choose either descending or exhaustive")
    if descending and max_amount is None:
        raise ValueError("descending search requires an explicit max_amount")
    if exhaustive and max_amount is None:
        raise ValueError("exhaustive search requires an explicit max_amount")
    limit = DEFAULT_MAX[modality] if max_amount is None else max_amount
    for name, value in (("context", context), ("max_amount", limit)):
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer")
    if load_analyzer is None:
        from mllm_tokens.analyzer import Analyzer

        load_analyzer = Analyzer.from_pretrained

    settings: dict[str, Any] = {
        "context": context,
        "memory_bytes": memory_bytes,
        "gpu_memory_bytes": gpu_memory_bytes,
        "gpu_margin_bytes": gpu_margin_bytes,
        "weights_dtype": weights_dtype,
        "reserve": reserve,
        "max_amount": limit,
        "exhaustive": exhaustive,
        "prompt": prompt,
        "kv_cache_dtype": kv_cache_dtype,
    }
    if descending:
        settings["descending"] = True
    if modality == "image":
        settings["size"] = list(size)
    if modality == "video":
        settings |= {"video_size": list(video_size), "fps": fps}
    if options:
        settings["options"] = dict(options)

    results = []
    with tempfile.TemporaryDirectory(prefix="mllm-tokens-fit-") as tmp:
        folder = Path(workdir) if workdir is not None else Path(tmp)
        folder.mkdir(parents=True, exist_ok=True)
        soundtrack = bool((options or {}).get("soundtrack"))
        media = _MediaMaker(folder, modality, size, video_size, fps, soundtrack)
        for model_id in models:
            try:
                analyzer = load_analyzer(
                    model_id,
                    trust_remote_code=trust_remote_code,
                    **({"options": options} if options else {}),
                )
                result = _fit_one(
                    analyzer,
                    model_id,
                    modality,
                    media,
                    limit=limit,
                    exhaustive=exhaustive,
                    descending=descending,
                    context=context,
                    memory_bytes=memory_bytes,
                    gpu_memory_bytes=(
                        gpu_memory_bytes - gpu_margin_bytes
                        if gpu_memory_bytes is not None
                        else None
                    ),
                    weights_dtype=weights_dtype,
                    reserve=reserve,
                    prompt=prompt,
                    kv_cache_dtype=kv_cache_dtype,
                    on_probe=on_probe,
                )
            except Exception as error:  # noqa: BLE001 - reported per model
                message = str(error)  # an _AnalysisError names its cause
                if not isinstance(error, _AnalysisError):
                    message = f"{type(error).__name__}: {message}"
                result = FitResult(model_id, modality, error=message)
            results.append(result)
    return FitReport(modality, tuple(results), settings)


class _MediaMaker:
    """Synthetic inputs, one file per size or duration, made once."""

    def __init__(self, folder, modality, size, video_size, fps, soundtrack=False):
        self.folder, self.modality = folder, modality
        self.size, self.video_size, self.fps = size, video_size, fps
        self.soundtrack = soundtrack
        self._made: dict[int, Any] = {}

    def content(self, amount: int) -> list[Any]:
        if self.modality == "image":
            if 1 not in self._made:
                width, height = self.size
                path = self.folder / f"image_{width}x{height}.png"
                make_image(path, width, height)
                self._made[1] = Image(path)
            return [self._made[1]] * amount
        if amount not in self._made:
            if self.modality == "video":
                width, height = self.video_size
                sound = "_sound" if self.soundtrack else ""
                name = f"video_{amount}s_{width}x{height}_{self.fps}fps{sound}.mp4"
                path = self.folder / name
                make_video(
                    path, amount, width, height, self.fps, soundtrack=self.soundtrack
                )
                self._made[amount] = Video(path)
            else:
                path = self.folder / f"audio_{amount}s.wav"
                make_audio(path, amount)
                self._made[amount] = Audio(path)
        return [self._made[amount]]


def _fit_one(
    analyzer,
    model_id,
    modality,
    media,
    *,
    limit,
    context,
    memory_bytes,
    reserve,
    prompt,
    kv_cache_dtype,
    on_probe,
    gpu_memory_bytes=None,
    weights_dtype=None,
    exhaustive=False,
    descending=False,
) -> FitResult:
    probes: dict[int, FitProbe] = {}
    budget: dict[str, int] = {}
    state: dict[str, Any] = {}
    warnings: dict[str, None] = {}

    def probe(amount: int) -> FitProbe:
        if amount in probes:
            return probes[amount]
        message = Message.user(*media.content(amount), Text(prompt))
        try:
            report = analyzer.analyze([message], kv_cache_dtype=kv_cache_dtype)
        except Exception as error:  # noqa: BLE001 - see _AnalysisError
            raise _AnalysisError(f"{type(error).__name__}: {error}") from error
        for warning in getattr(report, "warnings", ()):
            warnings[warning] = None
        if not state:
            state["accepted_options"] = dict(report.metadata.get("options", {}))
            state["per_token"] = report.kv_cache_bytes_per_token
            limit_tokens = context or report.metadata.get("max_position_embeddings")
            if isinstance(limit_tokens, int):
                budget["context"] = limit_tokens
            if memory_bytes is not None:
                budget["memory"] = _memory_tokens(
                    analyzer, memory_bytes, state["per_token"], kv_cache_dtype
                )
            if gpu_memory_bytes is not None:
                gpu = _gpu_budget(
                    analyzer,
                    model_id,
                    gpu_memory_bytes,
                    weights_dtype,
                    kv_cache_dtype,
                    reserve,
                )
                budget["gpu"] = gpu.pop("tokens")
                state.update(gpu)
            if not budget:
                raise ValueError("unknown context length: give a context or memory")
            state["budget"] = max(0, min(budget.values()) - reserve)
        total = report.total_tokens
        result = FitProbe(
            amount,
            total,
            report.tokens_by_kind()[modality],
            report.kv_cache_bytes,
            total <= state["budget"],
            **(video_metrics(report, amount) if modality == "video" else {}),
        )
        probes[amount] = result
        if on_probe is not None:
            on_probe(model_id, result)
        return result

    # Skip a leading run of inputs too short for the processor.
    start, failed, shorter_error = 1, 0, None
    while True:
        try:
            probe(start)
            break
        except _AnalysisError as error:
            if start >= limit:
                raise
            shorter_error = str(error)
            failed = start
            start = start + 1 if exhaustive or descending else min(limit, start * 2)
    # A non-power-of-two minimum may be the only duration that fits.
    while start - failed > 1:
        middle = (start + failed) // 2
        try:
            probe(middle)
            start = middle
        except _AnalysisError as error:
            failed, shorter_error = middle, str(error)
    if descending:
        # Keep the first probe for diagnostics. A fit at N needs no
        # lower probes once every amount above N has been ruled out.
        best = next((n for n in range(limit, start - 1, -1) if probe(n).fits), 0)
    elif exhaustive:
        # Rounding to a smaller patch grid can bring later durations back
        # under budget. Never treat a failed analysis as a failed budget.
        best = max((n for n in range(start, limit + 1) if probe(n).fits), default=0)
    else:
        best = _search(
            probe,
            limit,
            linear=modality == "image",
            budget=lambda: state["budget"],
            start=start,
        )
    over = next(
        (probes[a] for a in sorted(probes) if a > best and not probes[a].fits), None
    )
    return FitResult(
        model_id=model_id,
        modality=modality,
        budget_tokens=state["budget"],
        budget=budget,
        reserve_tokens=reserve,
        max_amount=best,
        at_max=probes.get(best),
        over=over,
        limited=best == limit,
        search_limit=limit,
        min_amount=start,
        shorter_error=shorter_error,
        probes=tuple(probes[a] for a in sorted(probes)),
        kv_cache_bytes_per_token=state["per_token"],
        weights_bytes=state.get("weights_bytes"),
        fixed_state_bytes=state.get("fixed_state_bytes"),
        activation_bytes_per_token=state.get("activation_bytes_per_token"),
        activation_calibrated=state.get("activation_calibrated"),
        accepted_options=state["accepted_options"],
        warnings=tuple(warnings),
    )


def _search(
    probe: Callable[[int], FitProbe],
    limit: int,
    *,
    linear: bool,
    budget: Callable[[], int],
    start: int = 1,
) -> int:
    """The largest amount in [start, limit] that fits, or 0; assumes monotony.

    With ``linear``, one and two units give a guess, checked at the guess and
    one more unit; when the check fails, the search falls back to doubling
    and bisection.
    """
    first = probe(start)
    if not first.fits:
        return 0
    if start >= limit:
        return limit
    if linear and start == 1:
        step = probe(2).total_tokens - first.total_tokens
        if step > 0:
            guess = 1 + (budget() - first.total_tokens) // step
            guess = max(1, min(limit, guess))
            if probe(guess).fits and (guess == limit or not probe(guess + 1).fits):
                return guess
    low, high = start, None  # low fits; high, once known, does not
    while high is None:
        amount = min(limit, low * 2)
        if probe(amount).fits:
            low = amount
            if amount == limit:
                return limit
        else:
            high = amount
    while high - low > 1:
        middle = (low + high) // 2
        if probe(middle).fits:
            low = middle
        else:
            high = middle
    return low


def _memory_tokens(
    analyzer: Any, memory_bytes: int, per_token: int | None, dtype: str
) -> int:
    """The most context positions whose KV cache fits in ``memory_bytes``.

    With the analyzer's ``kv_cache_bytes`` this follows the model's layer
    layout: sliding-window layers stop growing at their window, so an average
    per token taken from one prompt would understate longer ones. Otherwise
    the cache is taken to grow by ``per_token`` bytes per position.
    """
    size = getattr(analyzer, "kv_cache_bytes", None)
    if callable(size) and size(1, dtype):
        return _most_tokens(lambda tokens: size(tokens, dtype), memory_bytes)
    if not per_token:
        raise ValueError("no KV-cache size per token for a memory budget")
    return memory_bytes // per_token


def model_weights_bytes(model_id: str, weights_dtype: str | None) -> int:
    """The checkpoint's weight bytes (Hub metadata; no weights downloaded)."""
    from mllm_tokens.gpu_memory import parameter_counts, weights_bytes

    return weights_bytes(parameter_counts(model_id), weights_dtype=weights_dtype)


def _gpu_budget(
    analyzer: Any,
    model_id: str,
    gpu_memory_bytes: int,
    weights_dtype: str | None,
    dtype: str,
    reserve: int,
) -> dict[str, Any]:
    """The most tokens whose KV cache and activations fit in the GPU memory
    left after the weights, with the parts of the estimate."""
    from mllm_tokens.gpu_memory import activation_bytes_per_token, fixed_state_bytes

    weights = model_weights_bytes(model_id, weights_dtype)
    per_token, calibrated = activation_bytes_per_token(analyzer)
    size = getattr(analyzer, "kv_cache_bytes", None)
    if not callable(size) or not size(1, dtype):
        raise ValueError("no KV-cache layout for a GPU memory budget")
    fixed = fixed_state_bytes(analyzer)
    left = gpu_memory_bytes - weights - (fixed or 0)
    # The answer occupies cache positions but is outside the prefill.
    tokens = _most_tokens(
        lambda t: size(t, dtype) + per_token * max(0, t - reserve), left
    )
    return {
        "tokens": tokens,
        "weights_bytes": weights,
        "fixed_state_bytes": fixed,
        "activation_bytes_per_token": per_token,
        "activation_calibrated": calibrated,
    }


def _most_tokens(cost: Callable[[int], int], limit: int) -> int:
    """The largest token count whose ``cost`` (growing with the count) is at
    most ``limit``; 0 when one token is over it."""
    if cost(1) > limit:
        return 0
    low, high = 1, 2
    while cost(high) <= limit:
        low, high = high, high * 2
        if high > 2**40:  # the cost stops growing: no limit
            return low
    while high - low > 1:
        middle = (low + high) // 2
        if cost(middle) <= limit:
            low = middle
        else:
            high = middle
    return low


class _AnalysisError(Exception):
    """The processor could not analyse a probe (as opposed to a budget error)."""
