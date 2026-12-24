"""Compare measured video configurations under a prompt and reply budget."""

import json
import math
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path
from typing import Any

from mllm_tokens.report import REPORT_SCHEMA_VERSION
from mllm_tokens.sweep import SweepPoint, _analyze_point, _make_inputs

PRIORITIES = ("duration", "spatial", "temporal")


@dataclass(frozen=True, slots=True)
class VideoChoice:
    requested_fps: float
    point: SweepPoint
    fits: bool | None

    @property
    def detail(self) -> tuple[float, int, float] | None:
        p = self.point
        if not (p.seconds and p.processed_pixels and p.effective_fps):
            return None
        return p.seconds, p.processed_pixels, p.effective_fps


@dataclass(frozen=True, slots=True)
class VideoPlan:
    model_id: str
    context: int
    reserve: int
    source_fps: int
    priority: str
    choices: tuple[VideoChoice, ...]
    prompt: str

    def frontier(self) -> tuple[VideoChoice, ...]:
        """Keep trade-offs. Break equivalent outcomes by lower token cost."""
        index = PRIORITIES.index(self.priority)

        def rank(choice):
            detail = choice.detail
            return detail[index], *detail, -choice.point.total_tokens

        ranked = sorted(
            (c for c in self.choices if c.fits and c.detail), key=rank, reverse=True
        )
        best: list[VideoChoice] = []
        for candidate in ranked:
            if not any(
                all(a >= b for a, b in zip(other.detail, candidate.detail, strict=True))
                for other in best
            ):
                best.append(candidate)
        return tuple(best)

    @property
    def recommendation(self) -> VideoChoice | None:
        return next(iter(self.frontier()), None)

    def to_dict(self) -> dict[str, Any]:
        indices = {id(c): i for i, c in enumerate(self.choices)}
        frontier = [indices[id(c)] for c in self.frontier()]
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "report_type": "plan-video",
            **asdict(self),
            "frontier": frontier,
            "recommended_index": frontier[0] if frontier else None,
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def rows(self):
        frontier = self.frontier()
        for choice in self.choices:
            p = choice.point
            if p.error:
                status = "Error"
            elif not choice.fits:
                status = "Over budget"
            elif not choice.detail:
                status = "Fits, detail unknown"
            elif choice is frontier[0]:
                status = "Recommended"
            else:
                status = "Alternative" if choice in frontier else "Fits"
            shape = (
                f"{p.processed_width}×{p.processed_height}"
                if p.processed_pixels
                else "?"
            )
            yield (
                f"{p.seconds:g}s",
                f"{p.width}×{p.height}",
                f"{choice.requested_fps:g}",
                shape,
                f"{p.effective_fps:.2f}" if p.effective_fps else "?",
                str(p.total_tokens) if p.total_tokens is not None else "—",
                status,
                p.error or " ".join(p.warnings),
            )

    def to_html(self) -> str:
        """Self-contained table with spatial and temporal bars on independent scales."""
        maxima = [
            max((c.detail[i] for c in self.choices if c.detail), default=1)
            for i in (1, 2)
        ]
        rows = []
        for c, row in zip(self.choices, self.rows(), strict=True):
            cells = []
            for i, text in enumerate(row):
                bar = ""
                if c.detail and i in (3, 4):
                    width = 100 * c.detail[i - 2] / maxima[i - 3]
                    bar = f'<div class="bar b{i}" style="width:{width:.2f}%"></div>'
                cells.append(f"<td>{escape(text)}{bar}</td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")
        headers = "".join(f"<th>{h}</th>" for h in HEADERS)
        return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Video plan</title><style>
body{{font:16px system-ui;color:#172e43;margin:4%;background:#f6fafb}}
table{{background:white;border-collapse:collapse;width:100%}}
th,td{{padding:.75rem;text-align:left;border-bottom:1px solid #d6dee7}}
th{{background:#16334d;color:white}} .bar{{height:6px;border-radius:4px;
background:#148377;margin-top:.4rem}}.b4{{background:#5462bd}}
tr:hover{{background:#e5efef}}section{{overflow:auto}}</style>
<h1>Video plan · {escape(self.model_id)}</h1>
<p>{self.context - self.reserve:,} prompt tokens · {self.reserve:,} reserved ·
{self.source_fps} source fps · priority {escape(self.priority)}</p>
<p>Bars compare processed pixels per frame and effective fps to the largest
observed value in each column. Padded frames may repeat.</p>
<section><table><thead><tr>{headers}</tr></thead>
<tbody>{"".join(rows)}</tbody></table></section></html>"""


HEADERS = (
    "Time",
    "Source",
    "Ask fps",
    "Processed",
    "Eff. fps",
    "Tokens",
    "Status",
    "Notes",
)


def plan_video(
    model_id: str,
    *,
    context: int,
    seconds: Sequence[int],
    sizes: Sequence[tuple[int, int]],
    rates: Sequence[float],
    source_fps: int = 4,
    reserve: int = 0,
    priority: str = "duration",
    prompt: str = "Describe this.",
    trust_remote_code: bool = False,
    load_analyzer: Callable[..., Any] | None = None,
) -> VideoPlan:
    """Rank the supplied grid only. Rates request processor sampling in fps."""
    if (
        type(context) is not int
        or type(reserve) is not int
        or not 0 <= reserve < context
    ):
        raise ValueError("context must be positive and 0 <= reserve < context")
    if priority not in PRIORITIES:
        raise ValueError("priority must be duration, spatial or temporal")
    if not seconds or any(type(n) is not int or n < 1 for n in seconds):
        raise ValueError("give positive whole seconds")
    if not sizes or any(
        len(size) != 2 or any(type(x) is not int or x < 2 or x % 2 for x in size)
        for size in sizes
    ):
        raise ValueError("give positive even video sizes")
    if (
        type(source_fps) is not int
        or source_fps <= 0
        or not rates
        or any(
            type(r) not in (int, float)
            or not math.isfinite(r)
            or not 0 < r <= source_fps
            for r in rates
        )
    ):
        raise ValueError("sampling rates must be positive and at most source_fps")
    if load_analyzer is None:
        from mllm_tokens import Analyzer

        load_analyzer = Analyzer.from_pretrained
    analyzers = {}
    for rate in dict.fromkeys(rates):
        analyzers[rate] = load_analyzer(
            model_id, options={"video_fps": rate}, trust_remote_code=trust_remote_code
        )
    choices = []
    for size in dict.fromkeys(map(tuple, sizes)):
        for duration in dict.fromkeys(seconds):
            with tempfile.TemporaryDirectory(prefix="mllm-plan-") as folder:
                ((item, base),) = _make_inputs(
                    "video", Path(folder), (), [duration], size, source_fps
                )
                for rate, analyzer in analyzers.items():
                    p = _analyze_point(
                        analyzer,
                        model_id,
                        "video",
                        item,
                        base,
                        prompt,
                        "bfloat16",
                        source_fps,
                    )
                    fits = None if p.error else p.total_tokens + reserve <= context
                    choices.append(VideoChoice(rate, p, fits))
    return VideoPlan(
        model_id, context, reserve, source_fps, priority, tuple(choices), prompt
    )
