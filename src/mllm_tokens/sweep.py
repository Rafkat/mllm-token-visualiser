"""Token growth over synthetic inputs: what-if curves.

``sweep()`` generates synthetic images of several sizes, or videos or audio
clips of several durations, analyses each with one or more models, and
returns one point per model and input. Processors size their output from the
media's dimensions, duration, and frame rate, not its content, so plain
generated media give the same counts as real files of the same shape. The
exception is content-dependent pruning such as Nemotron's Efficient Video
Sampling (``tokens_after_evs``), which is not meaningful for synthetic video.
"""

import csv
import io
import json
import math
import tempfile
import wave
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from mllm_tokens.inputs import Audio, Image, Message, Text, Video
from mllm_tokens.report import REPORT_SCHEMA_VERSION

SweepModality = Literal["image", "video", "audio"]

DEFAULT_IMAGE_SIZES = (
    (256, 256),
    (512, 512),
    (768, 768),
    (1024, 1024),
    (1536, 1536),
    (2048, 2048),
)
DEFAULT_SECONDS = (5.0, 10.0, 20.0, 30.0, 60.0, 120.0)
DEFAULT_VIDEO_SIZE = (1280, 720)
DEFAULT_FPS = 24
AUDIO_SAMPLE_RATE = 16_000

X_LABELS = {
    "image": "Image size (megapixels)",
    "video": "Video duration (seconds)",
    "audio": "Audio duration (seconds)",
}


@dataclass(frozen=True, slots=True)
class SweepPoint:
    """One model's counts for one synthetic input.

    ``x`` is megapixels for images and seconds for video and audio.
    ``media_tokens`` counts the swept modality only; ``total_tokens`` and
    ``kv_cache_bytes`` cover the whole prompt (input plus a short text
    instruction and the chat template). ``error`` is set, and the counts are
    ``None``, when the model could not analyse the input.
    """

    model_id: str
    modality: str
    label: str
    x: float
    width: int | None = None
    height: int | None = None
    seconds: float | None = None
    media_tokens: int | None = None
    total_tokens: int | None = None
    kv_cache_bytes: int | None = None
    frames: int | None = None
    warnings: tuple[str, ...] = ()
    error: str | None = None
    processed_width: int | None = None
    processed_height: int | None = None
    effective_fps: float | None = None
    tokens_per_frame: float | None = None

    @property
    def processed_pixels(self) -> int | None:
        if self.processed_width and self.processed_height:
            return self.processed_width * self.processed_height
        return None


@dataclass(frozen=True, slots=True)
class SweepResult:
    modality: str
    points: tuple[SweepPoint, ...]
    prompt: str
    settings: dict[str, Any]

    @property
    def x_label(self) -> str:
        return X_LABELS[self.modality]

    def models(self) -> list[str]:
        return list(dict.fromkeys(point.model_id for point in self.points))

    def labels(self) -> list[str]:
        return list(dict.fromkeys(point.label for point in self.points))

    def point(self, model_id: str, label: str) -> SweepPoint | None:
        for point in self.points:
            if point.model_id == model_id and point.label == label:
                return point
        return None

    def video_changes(self) -> list[str]:
        """First observed reductions per model, in increasing duration order."""
        notes = []
        if self.modality != "video":
            return notes
        for model in self.models():
            points = sorted(
                (p for p in self.points if p.model_id == model and not p.error),
                key=lambda p: p.x,
            )
            for metric, label in (
                ("processed_pixels", "pixels per frame"),
                ("effective_fps", "effective fps"),
            ):
                known = [p for p in points if getattr(p, metric) is not None]
                for a, b in zip(known, known[1:], strict=False):
                    before, after = getattr(a, metric), getattr(b, metric)
                    if b.x > a.x and after < before and not math.isclose(before, after):
                        fmt = ",d" if metric == "processed_pixels" else ".6g"
                        notes.append(
                            f"{model} · {a.label} → {b.label} · "
                            f"{label} fell from {before:{fmt}} to {after:{fmt}}"
                        )
                        break
        return notes

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "report_type": "sweep",
            "modality": self.modality,
            "x_label": self.x_label,
            "prompt": self.prompt,
            "settings": self.settings,
            "points": [asdict(point) for point in self.points],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_csv(self) -> str:
        columns = (
            "model_id",
            "modality",
            "label",
            "x",
            "width",
            "height",
            "seconds",
            "media_tokens",
            "total_tokens",
            "kv_cache_bytes",
            "frames",
            "error",
        )
        if self.modality == "video":
            columns += (
                "processed_width",
                "processed_height",
                "effective_fps",
                "tokens_per_frame",
            )
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(asdict(point) for point in self.points)
        return buffer.getvalue()

    def _repr_html_(self) -> str:
        """The HTML page, for notebooks (see ``mllm_tokens.notebook``)."""
        from mllm_tokens.notebook import iframe

        return iframe(self.to_html())

    def to_html(self, *, title: str | None = None) -> str:
        """Self-contained page with line charts and table views."""
        import html as html_module

        from mllm_tokens.html_report import _script_json

        payload = self.to_dict() | {"models": self.models()}
        if self.modality == "video":
            payload["video_changes"] = self.video_changes()
        page_title = title or f"Token growth: {self.modality}"
        template = resources.files("mllm_tokens").joinpath("templates/sweep.html")
        return (
            template.read_text(encoding="utf-8")
            .replace("__TITLE__", html_module.escape(page_title))
            .replace("__PAYLOAD__", _script_json(payload))
        )

    def save_html(self, path: str | Path, **options: Any) -> Path:
        path = Path(path)
        path.write_text(self.to_html(**options), encoding="utf-8")
        return path


def sweep(
    models: Sequence[str],
    modality: SweepModality,
    *,
    sizes: Sequence[tuple[int, int]] = DEFAULT_IMAGE_SIZES,
    seconds: Sequence[float] = DEFAULT_SECONDS,
    video_size: tuple[int, int] = DEFAULT_VIDEO_SIZE,
    fps: int = DEFAULT_FPS,
    prompt: str = "Describe this.",
    kv_cache_dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    workdir: str | Path | None = None,
    options: dict[str, Any] | None = None,
    load_analyzer: Callable[..., Any] | None = None,
    on_point: Callable[[SweepPoint], None] | None = None,
) -> SweepResult:
    """Analyse synthetic inputs of growing size with each model.

    Images use ``sizes`` (width, height). Video uses ``seconds`` at
    ``video_size`` and ``fps``; audio uses ``seconds`` at 16 kHz. Each input is
    sent as one user message followed by ``prompt``. Generated files go to
    ``workdir`` (a temporary directory by default, removed afterwards).
    A model that fails to load or to analyse an input gets error points; the
    other points are still computed. ``on_point`` is called after each point.
    """
    if modality not in X_LABELS:
        raise ValueError(f"modality must be image, video, or audio, not {modality!r}")
    if not models:
        raise ValueError("give at least one model")
    if modality != "image" and any(not math.isfinite(s) or s <= 0 for s in seconds):
        raise ValueError("durations must be positive and finite")

    if load_analyzer is None:
        from mllm_tokens.analyzer import Analyzer

        load_analyzer = Analyzer.from_pretrained

    settings: dict[str, Any] = {"kv_cache_dtype": kv_cache_dtype}
    if modality == "video":
        settings |= {"width": video_size[0], "height": video_size[1], "fps": fps}
    if modality == "audio":
        settings["sample_rate"] = AUDIO_SAMPLE_RATE

    with tempfile.TemporaryDirectory(prefix="mllm-tokens-sweep-") as tmp:
        folder = Path(workdir) if workdir is not None else Path(tmp)
        folder.mkdir(parents=True, exist_ok=True)
        soundtrack = bool((options or {}).get("soundtrack"))
        inputs = _make_inputs(
            modality, folder, sizes, seconds, video_size, fps, soundtrack
        )

        points = []
        for model_id in models:
            message = None
            try:
                analyzer = load_analyzer(
                    model_id,
                    trust_remote_code=trust_remote_code,
                    **({"options": options} if options else {}),
                )
            except Exception as error:  # noqa: BLE001 - reported per point
                message = f"{type(error).__name__}: {error}"
                analyzer = None
            for item, base in inputs:
                if analyzer is None:
                    point = SweepPoint(model_id, modality, **base, error=message)
                else:
                    point = _analyze_point(
                        analyzer,
                        model_id,
                        modality,
                        item,
                        base,
                        prompt,
                        kv_cache_dtype,
                        fps,
                    )
                points.append(point)
                if on_point is not None:
                    on_point(point)

    return SweepResult(modality, tuple(points), prompt, settings)


def _make_inputs(modality, folder, sizes, seconds, video_size, fps, soundtrack=False):
    inputs = []
    if modality == "image":
        for width, height in sizes:
            path = folder / f"image_{width}x{height}.png"
            make_image(path, width, height)
            base = {
                "label": f"{width}×{height}",
                "x": round(width * height / 1e6, 6),
                "width": width,
                "height": height,
            }
            inputs.append((Image(path), base))
        return inputs

    for duration in seconds:
        label = f"{duration:g} s"
        base = {"label": label, "x": float(duration), "seconds": float(duration)}
        if modality == "video":
            width, height = video_size
            sound = "_sound" if soundtrack else ""
            path = folder / f"video_{duration:g}s_{width}x{height}_{fps}fps{sound}.mp4"
            make_video(path, duration, width, height, fps, soundtrack=soundtrack)
            inputs.append((Video(path), base | {"width": width, "height": height}))
        else:
            path = folder / f"audio_{duration:g}s.wav"
            make_audio(path, duration)
            inputs.append((Audio(path), base))
    return inputs


def video_metrics(report: Any, seconds: float) -> dict[str, Any]:
    """Sampling and spatial grid for the single video in a sweep or fit probe."""
    videos = [d for d in getattr(report, "media", ()) if d.modality == "video"]
    if not videos:
        return {}
    metrics = {}
    if len(videos) == 1:
        props = videos[0].properties
        width, height = props.get("processed_width"), props.get("processed_height")
        if all(isinstance(n, int) and n > 0 for n in (width, height)):
            metrics.update(processed_width=width, processed_height=height)
    counts = [d.properties.get("frames_sampled") for d in videos]
    if all(isinstance(n, int) and n > 0 for n in counts):
        frames = sum(counts)
        metrics.update(frames=frames, effective_fps=frames / seconds)
    return metrics


def _analyze_point(analyzer, model_id, modality, item, base, prompt, kv_dtype, fps):
    try:
        report = analyzer.analyze(
            [Message.user(item, Text(prompt))], kv_cache_dtype=kv_dtype
        )
    except Exception as error:  # noqa: BLE001 - reported per point
        return SweepPoint(
            model_id, modality, **base, error=f"{type(error).__name__}: {error}"
        )

    tokens = report.tokens_by_kind()[modality]
    metrics = {}
    if modality == "video":
        # A fractional request is encoded as a whole number of source frames.
        metrics = video_metrics(report, _video_frames(base["seconds"], fps) / fps)
        if metrics.get("frames"):
            metrics["tokens_per_frame"] = tokens / metrics["frames"]
    return SweepPoint(
        model_id,
        modality,
        **base,
        media_tokens=tokens,
        total_tokens=report.total_tokens,
        kv_cache_bytes=report.kv_cache_bytes,
        **metrics,
        warnings=tuple(report.warnings),
    )


def parse_size(value: str) -> tuple[int, int]:
    """Parse ``WIDTHxHEIGHT`` (or a single number for a square)."""
    text = value.strip().lower().replace("×", "x")
    parts = text.split("x")
    try:
        numbers = [int(part) for part in parts]
    except ValueError:
        raise ValueError(f"invalid size {value!r}; use WIDTHxHEIGHT") from None
    if len(numbers) == 1:
        numbers *= 2
    if len(numbers) != 2 or min(numbers) <= 0:
        raise ValueError(f"invalid size {value!r}; use WIDTHxHEIGHT")
    return numbers[0], numbers[1]


def make_image(path: Path, width: int, height: int) -> None:
    """Write a PNG with a simple gradient (content does not affect counts)."""
    import numpy as np
    from PIL import Image as PILImage

    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[..., 0] = x[None, :]
    pixels[..., 1] = y[:, None]
    pixels[..., 2] = 128
    PILImage.fromarray(pixels).save(path)


def _video_frames(seconds: float, fps: int) -> int:
    return max(1, round(seconds * fps))


def make_video(
    path: Path,
    seconds: float,
    width: int,
    height: int,
    fps: int,
    *,
    soundtrack: bool = False,
) -> None:
    """Write an MPEG-4 video with a moving bar; with ``soundtrack``, also an
    AAC audio track with a quiet 440 Hz tone (16 kHz mono)."""
    import av
    import numpy as np

    if width % 2 or height % 2:
        raise ValueError("video width and height must be even")
    frames = _video_frames(seconds, fps)
    base = np.zeros((height, width, 3), dtype=np.uint8)
    base[..., 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    bar = max(2, width // 16)

    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
        sound = (
            container.add_stream("aac", rate=AUDIO_SAMPLE_RATE, layout="mono")
            if soundtrack
            else None
        )
        for index in range(frames):
            frame = base.copy()
            left = (index * 8) % max(1, width - bar)
            frame[height // 3 : 2 * height // 3, left : left + bar] = 255
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, "rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        if sound is not None:
            _encode_tone(container, sound, frames / fps)


def _encode_tone(container: Any, stream: Any, seconds: float) -> None:
    import av
    import numpy as np

    samples = round(seconds * AUDIO_SAMPLE_RATE)
    times = np.arange(samples) / AUDIO_SAMPLE_RATE
    tone = (0.1 * np.sin(2 * np.pi * 440 * times)).astype(np.float32)
    chunk = 1024
    for start in range(0, samples, chunk):
        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(tone[None, start : start + chunk]),
            format="flt",
            layout="mono",
        )
        frame.sample_rate = AUDIO_SAMPLE_RATE
        frame.pts = start
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)


def make_audio(
    path: Path, seconds: float, sample_rate: int = AUDIO_SAMPLE_RATE
) -> None:
    """Write a 16-bit mono WAV with a quiet 440 Hz tone."""
    import numpy as np

    samples = max(1, round(seconds * sample_rate))
    t = np.arange(samples) / sample_rate
    tone = (0.1 * 32767 * np.sin(2 * math.pi * 440 * t)).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(tone.tobytes())
