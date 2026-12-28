"""Terminal rendering of a ``TokenReport`` with ``rich``.

Every token kind has a colour *and* a glyph, so the output stays readable
without colour (``NO_COLOR``, logs, colour-vision deficiencies). Colours are
the first four categorical slots of the project's reference chart palette,
dark-surface steps; template overhead is a neutral gray.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rich.console import Console, Group, RenderableType
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from mllm_tokens.report import (
    TOKEN_KINDS,
    MediaDetail,
    MessageTokens,
    TokenReport,
    TokenSpan,
)


@dataclass(frozen=True, slots=True)
class KindStyle:
    color: str
    glyph: str


KIND_STYLES = {
    "text": KindStyle("#3987e5", "█"),
    "image": KindStyle("#d95926", "▓"),
    "video": KindStyle("#199e70", "▒"),
    "audio": KindStyle("#c98500", "░"),
    "template": KindStyle("#8a8984", "·"),
}


def render_report(
    report: TokenReport,
    *,
    width: int = 100,
    map_rows: int = 6,
    show_template: bool = False,
    max_template_spans: int = 40,
) -> RenderableType:
    """Build a renderable overview of ``report``.

    ``width`` is the number of cells in the composition bar and token map.
    ``show_template`` adds the decoded template spans (chat-template overhead).
    """
    parts: list[RenderableType] = [
        Rule(Text(report.model_id, style="bold"), align="left"),
        _summary(report),
        Text(),
        Text("Composition", style="bold"),
        _composition_bar(report, width),
        _composition_table(report),
        Text(),
        Text("Input items", style="bold"),
        _items_table(report),
        Text(),
    ]

    messages = report.tokens_by_message()
    if sum(entry.message_index is not None for entry in messages) > 1:
        parts += [
            Text("Messages", style="bold"),
            _messages_table(report, messages),
            Text(),
        ]

    parts += [
        Text("Token map", style="bold"),
        _token_map(report, width, map_rows),
    ]

    if show_template:
        parts += [
            Text(),
            Text("Template spans", style="bold"),
            _template_table(report, max_template_spans),
        ]

    if report.warnings:
        parts += [Text(), Text("Warnings", style="bold")]
        parts += [Text(f"⚠ Warning: {warning}") for warning in report.warnings]

    if report.assumptions:
        parts += [Text(), Text("Assumptions", style="bold")]
        parts += [Text(f"• {item}", style="dim") for item in report.assumptions]

    return Group(*parts)


def print_report(
    report: TokenReport, *, console: Console | None = None, **options: Any
) -> None:
    """Print ``report`` to the terminal. Options are passed to ``render_report``."""
    console = console or Console()
    options.setdefault("width", max(20, min(console.width - 2, 120)))
    console.print(render_report(report, **options))


def _summary(report: TokenReport) -> Table:
    table = Table.grid(padding=(0, 3))
    table.add_column(style="dim")
    table.add_column()

    table.add_row("Total tokens", f"{report.total_tokens:,}")
    table.add_row("input_ids", format_bytes(report.token_id_bytes))

    if report.kv_cache_bytes is not None:
        dtype = report.metadata.get("kv_cache_dtype", "")
        table.add_row(
            "KV cache (estimate)",
            f"{format_bytes(report.kv_cache_bytes)}  "
            f"({format_bytes(report.kv_cache_bytes_per_token)} per token, {dtype})",
        )

    adapter = report.metadata.get("adapter")
    if adapter:
        table.add_row(
            "Adapter", f"{adapter} / {report.metadata.get('processor_class')}"
        )

    return table


def _composition_bar(report: TokenReport, width: int) -> Text:
    counts = report.tokens_by_kind()
    cells = allocate_cells(counts, width)
    bar = Text()

    for kind in TOKEN_KINDS:
        style = KIND_STYLES[kind]
        bar.append(style.glyph * cells[kind], style=style.color)

    return bar


def _composition_table(report: TokenReport) -> Table:
    table = Table(box=None, padding=(0, 2), show_edge=False)
    table.add_column("Kind")
    table.add_column("Tokens", justify="right")
    table.add_column("Share", justify="right")
    table.add_column("KV cache", justify="right")

    shares = report.token_shares()
    kv_bytes = report.kv_cache_bytes_by_kind() or {}

    for kind, tokens in report.tokens_by_kind().items():
        table.add_row(
            _swatch(kind),
            f"{tokens:,}",
            f"{shares[kind]:.1%}",
            format_bytes(kv_bytes[kind]) if kind in kv_bytes else "—",
        )

    return table


def _items_table(report: TokenReport) -> Table:
    table = Table(box=None, padding=(0, 2), show_edge=False)
    table.add_column("Msg", justify="right")
    table.add_column("Role")
    table.add_column("Item")
    table.add_column("Tokens", justify="right")
    table.add_column("Share", justify="right")
    table.add_column("Details", overflow="fold")

    media = {(m.message_index, m.content_index, m.modality): m for m in report.media}
    text_previews = _text_previews(report.spans)
    total = report.total_tokens or 1

    for segment in report.segments:
        key = (segment.message_index, segment.content_index)
        detail = media.get((*key, segment.modality))

        if detail is not None:
            details = describe_media(detail)
        else:
            details = repr(_shorten(text_previews.get(key, ""), 48))

        table.add_row(
            str(segment.message_index),
            segment.role,
            _swatch(segment.modality),
            f"{segment.tokens:,}",
            f"{segment.tokens / total:.1%}",
            details,
        )

    return table


MESSAGE_BAR_WIDTH = 24


def _messages_table(
    report: TokenReport, messages: Sequence[MessageTokens]
) -> RenderableType:
    """One row per message with a bar scaled to the largest message."""
    table = Table(box=None, padding=(0, 2), show_edge=False)
    table.add_column("Msg", justify="right")
    table.add_column("Role")
    table.add_column("Tokens", justify="right")
    table.add_column("Share", justify="right")
    table.add_column("Composition")
    table.add_column("By kind", overflow="fold")
    show_kv = report.kv_cache_bytes is not None
    if show_kv:
        table.add_column("KV cache", justify="right")

    largest = max(entry.tokens for entry in messages) or 1
    for entry in messages:
        cells = round(entry.tokens / largest * MESSAGE_BAR_WIDTH)
        if entry.tokens and not cells:
            cells = 1
        allocation = allocate_cells(entry.by_kind, cells)
        bar = Text()
        for kind in TOKEN_KINDS:
            style = KIND_STYLES[kind]
            bar.append(style.glyph * allocation[kind], style=style.color)

        row = [
            "—" if entry.message_index is None else str(entry.message_index),
            entry.role or "after last message",
            f"{entry.tokens:,}",
            f"{entry.share:.1%}",
            bar,
            ", ".join(
                f"{kind} {entry.by_kind[kind]:,}"
                for kind in TOKEN_KINDS
                if entry.by_kind.get(kind)
            ),
        ]
        if show_kv:
            row.append(format_bytes(entry.kv_cache_bytes))
        table.add_row(*row)

    messages_only = [e for e in messages if e.message_index is not None]
    top = max(messages_only, key=lambda entry: entry.tokens)
    notes = [
        Text(
            f"Largest: message {top.message_index} ({top.role}), "
            f"{top.tokens:,} tokens, {top.share:.1%} of the sequence."
        ),
        Text(
            "A message includes its role header and the previous end-of-turn "
            "marker; the last row is the closing template and generation prompt.",
            style="dim",
        ),
    ]
    if not report.spans:
        notes.append(
            Text(
                "No spans: template tokens are not split between messages.",
                style="dim",
            )
        )
    return Group(table, *notes)


def _token_map(report: TokenReport, width: int, rows: int) -> RenderableType:
    if not report.spans:
        return Text("Token map unavailable (no spans; see warnings).", style="dim")

    total = report.spans[-1].end
    cells = min(width * rows, total)
    kinds = bucket_kinds(report.spans, cells)
    per_cell = total / cells
    label_width = len(f"{total:,}")

    lines = Text()
    for row_start in range(0, cells, width):
        position = int(row_start * per_cell)
        lines.append(f"{position:>{label_width},} ", style="dim")
        for kind, count in _runs(kinds[row_start : row_start + width]):
            style = KIND_STYLES[kind]
            lines.append(style.glyph * count, style=style.color)
        lines.append("\n")

    legend = Text("  ".join(f"{KIND_STYLES[k].glyph} {k}" for k in TOKEN_KINDS))
    scale = Text(
        f"1 cell ≈ {per_cell:,.1f} tokens; each cell shows its majority kind, "
        "so short spans may be hidden.",
        style="dim",
    )
    return Group(lines, legend, scale)


def _template_table(report: TokenReport, limit: int) -> RenderableType:
    template_spans = [span for span in report.spans if span.kind == "template"]
    if not template_spans:
        return Text("No template spans.", style="dim")

    table = Table(box=None, padding=(0, 2), show_edge=False)
    table.add_column("Positions", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Belongs to")
    table.add_column("Decoded text", overflow="fold")

    for span in template_spans[:limit]:
        owner = (
            "conversation"
            if span.message_index is None
            else f"item {span.message_index}.{span.content_index}"
        )
        table.add_row(
            f"{span.start:,}–{span.end:,}",
            f"{span.tokens:,}",
            owner,
            repr(_shorten(span.text or "", 60)),
        )

    hidden = len(template_spans) - limit
    if hidden > 0:
        return Group(table, Text(f"… {hidden} more template spans", style="dim"))

    return table


def allocate_cells(counts: dict[str, int], width: int) -> dict[str, int]:
    """Split ``width`` cells between kinds proportionally.

    Uses largest remainders, and gives every non-zero kind at least one cell
    when the width allows it, so small kinds stay visible in the bar.
    """
    total = sum(counts.values())
    if total == 0 or width <= 0:
        return dict.fromkeys(counts, 0)

    exact = {kind: count * width / total for kind, count in counts.items()}
    cells = {kind: int(value) for kind, value in exact.items()}

    nonzero = [kind for kind, count in counts.items() if count > 0]
    if len(nonzero) <= width:
        for kind in nonzero:
            cells[kind] = max(cells[kind], 1)

    while sum(cells.values()) > width:
        largest = max(cells, key=lambda kind: (cells[kind], -exact[kind]))
        cells[largest] -= 1

    remainders = sorted(
        counts, key=lambda kind: exact[kind] - int(exact[kind]), reverse=True
    )
    index = 0
    while sum(cells.values()) < width:
        kind = remainders[index % len(remainders)]
        if counts[kind] > 0:
            cells[kind] += 1
        index += 1

    return cells


def bucket_kinds(spans: Sequence[TokenSpan], cells: int) -> list[str]:
    """Return the majority token kind of each of ``cells`` equal buckets."""
    if not spans or cells <= 0:
        return []

    total = spans[-1].end
    result = []
    span_index = 0

    for cell in range(cells):
        start = cell * total / cells
        end = (cell + 1) * total / cells
        weights: dict[str, float] = {}

        while span_index < len(spans) and spans[span_index].end <= start:
            span_index += 1

        index = span_index
        while index < len(spans) and spans[index].start < end:
            span = spans[index]
            overlap = min(end, span.end) - max(start, span.start)
            if overlap > 0:
                weights[span.kind] = weights.get(span.kind, 0.0) + overlap
            index += 1

        result.append(max(weights, key=weights.get) if weights else "template")

    return result


def describe_media(detail: MediaDetail) -> str:
    """Summarise a media item's properties in one line."""
    props = detail.properties
    parts = []

    if "width" in props and "height" in props:
        size = f"{props['width']}×{props['height']}"
        if "processed_width" in props and "processed_height" in props:
            size += f" → {props['processed_width']}×{props['processed_height']}"
        parts.append(size)

    if props.get("duration_seconds") is not None:
        parts.append(f"{props['duration_seconds']:g} s")

    if "sample_rate" in props:
        parts.append(f"{props['sample_rate']:,} Hz")

    if "frames_sampled" in props:
        parts.append(f"{props['frames_sampled']} frames")
    if "effective_fps" in props:
        source = props.get("source_fps")
        prefix = f"{source:g} → " if source else ""
        parts.append(f"{prefix}{props['effective_fps']:.4g} fps effective")

    if "slices" in props:
        parts.append(f"{props['slices']} slice(s)")

    if "grid_thw" in props:
        parts.append("grid " + "×".join(str(v) for v in props["grid_thw"]))

    if "tokens_per_second" in props:
        parts.append(f"{props['tokens_per_second']:g} tok/s")

    if "tokens_per_frame" in props:
        parts.append(f"{props['tokens_per_frame']:g} tok/frame")

    if "tokens_after_evs" in props:
        parts.append(f"{props['tokens_after_evs']:,} after EVS")

    if detail.overhead_tokens:
        parts.append(f"+{detail.overhead_tokens:,} overhead")

    if "probe_error" in props:
        parts.append(f"unreadable: {props['probe_error']}")

    return ", ".join(parts) or detail.source


def format_bytes(value: int | None) -> str:
    if value is None:
        return "—"

    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:,.0f} {unit}" if unit == "B" else f"{size:,.2f} {unit}"
        size /= 1024

    raise AssertionError("unreachable")


def _swatch(kind: str) -> Text:
    style = KIND_STYLES.get(kind, KIND_STYLES["template"])
    swatch = Text(style.glyph * 2, style=style.color)
    swatch.append(f" {kind}")
    return swatch


def _text_previews(spans: Sequence[TokenSpan]) -> dict[tuple[int, int], str]:
    previews: dict[tuple[int, int], str] = {}
    for span in spans:
        if span.kind == "text" and span.message_index is not None:
            key = (span.message_index, span.content_index)
            previews[key] = previews.get(key, "") + (span.text or "")
    return previews


def _runs(kinds: Sequence[str]) -> list[tuple[str, int]]:
    runs: list[tuple[str, int]] = []
    for kind in kinds:
        if runs and runs[-1][0] == kind:
            runs[-1] = (kind, runs[-1][1] + 1)
        else:
            runs.append((kind, 1))
    return runs


def _shorten(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[: limit - 1] + "…"


# Conversation sets -------------------------------------------------------

CONVERSATION_BAR_WIDTH = 20


def render_conversations(
    report: Any,
    *,
    top: int = 20,
    max_positions: int = 12,
    bar_width: int = CONVERSATION_BAR_WIDTH,
) -> RenderableType:
    """Overview of a ``ConversationSetReport``.

    ``top`` limits the conversation tables to the largest conversations
    (0 shows all); ``max_positions`` limits the per-message columns.
    """
    analysed = sorted(
        report.analysed(), key=lambda c: c.total_tokens or 0, reverse=True
    )
    shown = analysed[:top] if top else analysed
    parts: list[RenderableType] = [
        Rule(Text(report.model_id, style="bold"), align="left"),
        _conversation_summary(report),
        Text(),
    ]

    if analysed:
        parts += [
            Text("Tokens by kind, all conversations", style="bold"),
            _set_kinds_table(report),
            Text(),
            Text("Conversations", style="bold"),
            _conversations_table(report, shown, bar_width),
        ]
        if len(shown) < len(analysed):
            parts.append(
                Text(
                    f"Showing the {len(shown)} largest of {len(analysed)}.",
                    style="dim",
                )
            )
        parts += [
            Text(),
            Text("Tokens per message", style="bold"),
            _message_matrix(shown, max_positions),
            Text(),
            Text("By role", style="bold"),
            _roles_table(report),
            Text(),
            Text("By message position", style="bold"),
            _positions_table(report, max_positions),
            Text(),
            Text("By turn", style="bold"),
            _turns_table(report, max_positions),
            Text(),
            Text("Largest messages", style="bold"),
            _largest_messages_table(report),
            Text(),
            Text(
                "A message includes its role header and the previous end-of-turn "
                "marker; 'end' is the closing template and generation prompt. "
                "Each conversation is a separate prompt: the KV-cache total is "
                "the memory to hold all of their caches at once. Reused prefix: "
                "the longest prefix shared with an earlier conversation (in "
                "order), which a server with prefix caching does not prefill "
                "again; media match only when the file content is the same.",
                style="dim",
            ),
        ]

    for conversation in report.failed():
        parts.append(
            Text(f"✗ Error: {conversation.conversation_id}: {conversation.error}")
        )
    warned = sum(1 for c in analysed if c.warnings)
    if warned:
        parts.append(
            Text(
                f"⚠ Warning: {warned} conversation(s) have warnings; "
                "see the JSON output."
            )
        )
    return Group(*parts)


def print_conversations(
    report: Any, *, console: Console | None = None, **options: Any
) -> None:
    """Print a ``ConversationSetReport``; options go to ``render_conversations``."""
    console = console or Console()
    console.print(render_conversations(report, **options))


def _conversation_summary(report: Any) -> Table:
    table = Table.grid(padding=(0, 3))
    table.add_column(style="dim")
    table.add_column()
    count = len(report.conversations)
    failed = len(report.failed())
    table.add_row(
        "Conversations",
        f"{count:,}" + (f" ({failed:,} failed)" if failed else ""),
    )
    table.add_row("Messages", f"{report.message_count:,}")
    table.add_row("Total tokens", f"{report.total_tokens:,}")
    per_conversation = report.conversation_tokens()
    if per_conversation.count:
        table.add_row("Per conversation", _distribution_text(per_conversation))
        table.add_row("Per message", _distribution_text(report.message_tokens()))
        largest = report.largest_conversation()
        table.add_row(
            "Largest conversation",
            f"{largest.conversation_id}: {largest.total_tokens:,} tokens "
            f"({largest.share:.1%} of all)",
        )
    table.add_row(
        "KV cache, all (est.)",
        f"{format_bytes(report.kv_cache_bytes)} ({report.kv_cache_dtype})",
    )
    sharing = report.prefix_sharing
    if sharing is not None:
        size = sharing.block_size
        blocks = f", {size}-token blocks" if size > 1 else ""
        table.add_row(
            "Prefix cache",
            f"{sharing.shared_tokens:,} of {sharing.total_tokens:,} tokens "
            f"({sharing.share:.1%}) reused from earlier conversations; "
            f"{sharing.prefilled_tokens:,} prefilled{blocks}",
        )
        if sharing.compared > 1:
            table.add_row(
                "Common prefix",
                f"{sharing.common_tokens:,} "
                + ("token starts" if sharing.common_tokens == 1 else "tokens start")
                + " every conversation",
            )
        if sharing.unavailable:
            table.add_row(
                "",
                f"{sharing.unavailable:,} conversation(s) without token IDs "
                "not compared",
            )
    return table


def _distribution_text(d: Any) -> str:
    return (
        f"median {_stat(d.median)} · mean {_stat(d.mean)} · "
        f"p90 {_stat(d.p90)} · max {d.max:,}"
    )


def _stat(value: float) -> str:
    """A statistic with one decimal, without a trailing ``.0``."""
    text = f"{value:,.1f}"
    return text[:-2] if text.endswith(".0") else text


def _set_kinds_table(report: Any) -> Table:
    table = Table(box=None, padding=(0, 2), show_edge=False)
    table.add_column("Kind")
    table.add_column("Tokens", justify="right")
    table.add_column("Share", justify="right")
    total = report.total_tokens
    for kind, tokens in report.tokens_by_kind().items():
        if tokens:
            share = tokens / total if total else 0.0
            table.add_row(_swatch(kind), f"{tokens:,}", f"{share:.1%}")
    return table


def _kind_bar(by_kind: dict[str, int], tokens: int, largest: int, width: int) -> Text:
    cells = round(tokens / largest * width) if largest else 0
    if tokens and not cells:
        cells = 1
    allocation = allocate_cells(by_kind, cells)
    bar = Text()
    for kind in TOKEN_KINDS:
        style = KIND_STYLES[kind]
        bar.append(style.glyph * allocation.get(kind, 0), style=style.color)
    return bar


def _conversations_table(report: Any, shown: Sequence[Any], width: int) -> Table:
    table = Table(box=None, padding=(0, 2), show_edge=False)
    table.add_column("Conversation", overflow="fold")
    table.add_column("Msgs", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Share", justify="right")
    table.add_column("Composition")
    table.add_column("Largest message", overflow="fold")
    show_kv = report.kv_cache_bytes is not None
    if show_kv:
        table.add_column("KV cache", justify="right")
    show_shared = report.prefix_sharing is not None
    if show_shared:
        table.add_column("Reused prefix", justify="right")

    largest = max((c.total_tokens or 0 for c in shown), default=0)
    for c in shown:
        top = c.largest_message
        top_text = (
            f"#{top.message_index} {top.role}: {top.tokens:,} ({top.share:.0%})"
            if top
            else "—"
        )
        row = [
            c.conversation_id,
            f"{c.message_count:,}",
            f"{c.total_tokens:,}",
            f"{c.share:.1%}",
            _kind_bar(c.by_kind, c.total_tokens or 0, largest, width),
            top_text,
        ]
        if show_kv:
            row.append(format_bytes(c.kv_cache_bytes))
        if show_shared:
            reused = c.shared_prefix_tokens
            row.append("—" if reused is None else f"{reused:,}")
        table.add_row(*row)
    return table


def _message_matrix(shown: Sequence[Any], max_positions: int) -> RenderableType:
    positions = max((c.message_count for c in shown), default=0)
    columns = min(positions, max_positions)
    table = Table(box=None, padding=(0, 2), show_edge=False)
    table.add_column("Conversation", overflow="fold")
    for index in range(columns):
        table.add_column(f"#{index}", justify="right")
    if positions > columns:
        table.add_column("more", justify="right")
    table.add_column("end", justify="right")

    for c in shown:
        tokens = {m.message_index: m for m in c.messages}
        top = c.largest_message
        cells = []
        for index in range(columns):
            entry = tokens.get(index)
            if entry is None:
                cells.append("")
                continue
            mark = "*" if top and index == top.message_index else ""
            cells.append(
                f"{entry.role[:1] if entry.role else '?'} {entry.tokens:,}{mark}"
            )
        if positions > columns:
            rest = [
                m
                for m in c.messages
                if m.message_index is not None and m.message_index >= columns
            ]
            star = "*" if top and top.message_index >= columns else ""
            cells.append(f"{sum(m.tokens for m in rest):,}{star}" if rest else "")
        cells.append(f"{c.closing_tokens:,}")
        table.add_row(c.conversation_id, *cells)

    caption = (
        "Cells are role initial and tokens; * marks each conversation's "
        "largest message."
    )
    if positions > columns:
        caption += f" 'more' sums messages #{columns} and later."
    return Group(table, Text(caption, style="dim"))


def _roles_table(report: Any) -> Table:
    analysed = len([c for c in report.analysed() if c.largest_message])
    table = Table(box=None, padding=(0, 2), show_edge=False)
    table.add_column("Role")
    table.add_column("Messages", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Share", justify="right")
    table.add_column("Median", justify="right")
    table.add_column("Mean", justify="right")
    table.add_column("Max", justify="right")
    table.add_column("Largest in", justify="right")
    table.add_column("By kind", overflow="fold")
    for entry in report.by_role():
        d = entry.distribution
        table.add_row(
            entry.role,
            f"{entry.messages:,}",
            f"{entry.tokens:,}",
            f"{entry.share:.1%}",
            _stat(d.median),
            _stat(d.mean),
            f"{d.max:,}",
            f"{entry.largest_in:,} of {analysed:,}",
            _kinds_text(entry.by_kind),
        )
    return table


def _positions_table(report: Any, max_positions: int) -> RenderableType:
    positions = report.by_position()
    table = Table(box=None, padding=(0, 2), show_edge=False)
    table.add_column("Msg", justify="right")
    table.add_column("Roles")
    table.add_column("Count", justify="right")
    table.add_column("Median", justify="right")
    table.add_column("Mean", justify="right")
    table.add_column("Max", justify="right")
    table.add_column("Largest in", justify="right")
    for entry in positions[:max_positions]:
        d = entry.distribution
        roles = ", ".join(
            f"{role} {count}" if len(entry.roles) > 1 else role
            for role, count in entry.roles.items()
        )
        table.add_row(
            f"#{entry.message_index}",
            roles,
            f"{d.count:,}",
            _stat(d.median),
            _stat(d.mean),
            f"{d.max:,}",
            f"{entry.largest_in:,}",
        )
    if len(positions) > max_positions:
        return Group(
            table,
            Text(
                f"{len(positions) - max_positions} more positions in the JSON output.",
                style="dim",
            ),
        )
    return table


def _turns_table(report: Any, max_rows: int) -> RenderableType:
    turns = report.by_turn()
    table = Table(box=None, padding=(0, 2), show_edge=False)
    table.add_column("Turn")
    table.add_column("Convs", justify="right")
    table.add_column("Median", justify="right")
    table.add_column("Mean", justify="right")
    table.add_column("Max", justify="right")
    table.add_column("Largest in", justify="right")
    for entry in turns[:max_rows]:
        d = entry.distribution
        name = entry.turn
        if entry.messages > entry.conversations:
            name += f" ({entry.messages} msgs)"
        table.add_row(
            name,
            f"{entry.conversations:,}",
            _stat(d.median),
            _stat(d.mean),
            f"{d.max:,}",
            f"{entry.largest_in:,}",
        )
    note = Text(
        "A turn starts at each user message, so turns line up across "
        "conversations with and without a system prompt; several messages "
        "with one label in a conversation are added together.",
        style="dim",
    )
    if len(turns) > max_rows:
        more = f"{len(turns) - max_rows} more turns in the JSON output."
        return Group(table, Text(more, style="dim"), note)
    return Group(table, note)


def _largest_messages_table(report: Any) -> Table:
    table = Table(box=None, padding=(0, 2), show_edge=False)
    table.add_column("Conversation", overflow="fold")
    table.add_column("Msg", justify="right")
    table.add_column("Role")
    table.add_column("Tokens", justify="right")
    table.add_column("Of its conversation", justify="right")
    table.add_column("By kind", overflow="fold")
    for entry in report.largest_messages():
        m = entry.message
        table.add_row(
            entry.conversation_id,
            f"#{m.message_index}",
            m.role or "?",
            f"{m.tokens:,}",
            f"{m.share:.1%}",
            _kinds_text(m.by_kind),
        )
    return table


def _kinds_text(by_kind: dict[str, int]) -> str:
    return ", ".join(
        f"{kind} {by_kind[kind]:,}" for kind in TOKEN_KINDS if by_kind.get(kind)
    )


# Turn-by-turn growth -----------------------------------------------------

TURN_BAR_WIDTH = 24


def render_turns(growth: Any, *, bar_width: int = TURN_BAR_WIDTH) -> RenderableType:
    """Overview of a ``TurnGrowth``: one row per step."""
    final = growth.final
    parts: list[RenderableType] = [
        Rule(Text(growth.model_id, style="bold"), align="left"),
    ]
    summary = Table.grid(padding=(0, 3))
    summary.add_column(style="dim")
    summary.add_column()
    summary.add_row("Steps", f"{len(growth.steps):,}")
    if final is not None:
        summary.add_row("Final context", f"{final.total_tokens:,} tokens")
        summary.add_row(
            "Final KV cache (est.)",
            f"{format_bytes(final.kv_cache_bytes)} ({growth.kv_cache_dtype})",
        )
    if growth.max_position_embeddings:
        summary.add_row("Context limit", f"{growth.max_position_embeddings:,} tokens")
    without = growth.prefilled_without_cache
    saved = 1 - growth.prefilled_tokens / without if without else 0.0
    summary.add_row(
        "Prefilled, cache kept",
        f"{growth.prefilled_tokens:,} tokens "
        f"(from scratch every turn: {without:,}; {saved:.0%} fewer)",
    )
    summary.add_row("Generated", f"{growth.generated_tokens:,} tokens")
    broken = growth.broken_steps()
    summary.add_row(
        "Cache prefix kept",
        "every step"
        if not broken
        else f"not at {len(broken)} step(s); "
        f"{growth.discarded_tokens:,} cached tokens dropped",
    )
    parts += [summary, Text()]

    table = Table(box=None, padding=(0, 2), show_edge=False)
    table.add_column("Msg", justify="right")
    table.add_column("Role")
    table.add_column("Context", justify="right")
    table.add_column("Growth")
    table.add_column("Added", justify="right")
    table.add_column("Reused", justify="right")
    table.add_column("New", justify="right")
    table.add_column("Added by kind", overflow="fold")
    table.add_column("KV cache", justify="right")
    table.add_column("Notes", overflow="fold")

    largest = max((s.total_tokens or 0 for s in growth.analysed()), default=0)
    for step in growth.steps:
        if step.error:
            table.add_row(
                str(step.message_index), step.role, *[""] * 7, f"✗ {step.error}"
            )
            continue
        notes = []
        if not step.prefix_kept:
            notes.append(f"⚠ cache valid only before {step.divergence_note}")
        if step.over_context:
            notes.append("⚠ over the context limit")
        new = f"{step.new_tokens:,} " + ("gen" if step.generated else "prefill")
        table.add_row(
            str(step.message_index),
            step.role,
            f"{step.total_tokens:,}",
            _kind_bar(step.by_kind, step.total_tokens, largest, bar_width),
            f"+{step.added_tokens:,}",
            f"{step.reused_tokens:,}",
            new,
            _kinds_text({k: v for k, v in step.added_by_kind.items() if v > 0}),
            format_bytes(step.kv_cache_bytes),
            "; ".join(notes),
        )
    parts += [
        Text("Steps", style="bold"),
        table,
        Text(
            "One step per message. A user or system message is prefilled: "
            "Reused is its common token prefix with the cache, New is "
            "prefilled. An assistant message is generated: its text and "
            "end-of-turn tokens are appended to the cache.",
            style="dim",
        ),
    ]
    warned = [s for s in growth.analysed() if s.warnings]
    if warned:
        parts.append(
            Text(
                f"⚠ Warning: {len(warned)} step(s) have warnings; see the JSON output."
            )
        )
    return Group(*parts)


def print_turns(growth: Any, *, console: Console | None = None, **options: Any) -> None:
    """Print a ``TurnGrowth``; options go to ``render_turns``."""
    console = console or Console()
    console.print(render_turns(growth, **options))


# Streaming timeline -------------------------------------------------------


def render_stream(timeline: Any, *, rows: int = 24) -> RenderableType:
    """Overview of a ``StreamTimeline``; ``rows`` limits the unit table."""
    settings = timeline.settings
    summary = Table.grid(padding=(0, 3))
    summary.add_column(style="dim")
    summary.add_column()
    inputs = []
    if settings.get("video"):
        width, height = settings["frame_size"]
        inputs.append(
            f"{settings['frames_per_unit']} frame(s)/s at {width}×{height}, "
            f"max_slice_nums {settings['max_slice_nums']}"
        )
    if settings.get("audio"):
        inputs.append("audio")
    if settings.get("text"):
        inputs.append(f"text in {len(settings['text'])} second(s)")
    if settings.get("trace"):
        inputs.append("recorded token counts")
    summary.add_row("Stream", f"{settings['seconds']:g} s: " + " + ".join(inputs))
    parts = settings.get("system_parts", {})
    system = f"{timeline.system_tokens:,} tokens"
    if parts.get("ref_audio"):
        system += f" (text {parts['text']:,}, reference voice {parts['ref_audio']:,})"
    summary.add_row("System prompt", system)
    listening = timeline.tokens_per_second(False)
    speaking = timeline.tokens_per_second(True)
    rates = []
    if listening:
        rates.append(f"{listening:,} listening")
    if speaking:
        rates.append(f"{speaking:,} speaking")
    if rates:
        summary.add_row("Tokens per second", ", ".join(rates))
    totals = timeline.totals()
    summary.add_row("LLM input", f"{totals['input_tokens']:,} incl. system")
    summary.add_row(
        "LLM output",
        f"{totals['generated_text_tokens']:,} text, "
        f"{totals['generated_control_tokens']:,} control",
    )
    audio_out = totals["generated_audio_tokens"]
    summary.add_row(
        "Audio output",
        "unknown"
        if audio_out is None
        else f"{audio_out:,} codec tokens (separate decoder)",
    )
    window = settings["window"]
    if window == "basic":
        window += f" ({settings['high_tokens']:,} → {settings['low_tokens']:,} tokens)"
    elif window == "context":
        window += (
            f" ({settings['max_units']} units, previous up to "
            f"{settings['previous_max_tokens']} tokens)"
        )
    summary.add_row("Sliding window", window)
    summary.add_row(
        "Peak cache",
        f"{timeline.peak_tokens:,} tokens, "
        f"{format_bytes(timeline.peak_kv_cache_bytes)} "
        f"({timeline.kv_cache_dtype})",
    )
    summary.add_row("Final cache", f"{timeline.final_tokens:,} tokens")
    if timeline.window_events:
        summary.add_row(
            "Evictions",
            f"{timeline.window_events:,} window step(s), "
            f"{timeline.evicted_tokens:,} tokens dropped",
        )
    over = timeline.first_over_context()
    if timeline.max_position_embeddings:
        summary.add_row(
            "Context limit",
            f"{timeline.max_position_embeddings:,} tokens"
            + (f": exceeded at second {over.index}" if over else ": not reached"),
        )

    table = Table(box=None, padding=(0, 2), show_edge=False)
    table.add_column("Second", justify="right")
    table.add_column("State")
    table.add_column("Unit", justify="right")
    table.add_column("By kind", overflow="fold")
    table.add_column("Cache", justify="right")
    table.add_column("Units", justify="right")
    table.add_column("KV cache", justify="right")
    table.add_column("Notes", overflow="fold")
    units = timeline.units
    shown = _sample_units(units, rows)
    last = -1
    for position, unit in enumerate(units):
        if unit.index not in shown:
            continue
        if last >= 0 and position - last > 1:
            table.add_row("…", "", "", "", "", "", "", "")
        last = position
        notes = []
        if unit.evicted_units:
            notes.append(
                f"window: dropped {unit.evicted_units} unit(s), "
                f"{unit.evicted_tokens:,} tokens (peak {unit.peak_tokens:,})"
            )
        if unit.over_context:
            notes.append("⚠ over the context limit")
        table.add_row(
            str(unit.index),
            "speak" if unit.speaking else "listen",
            f"{unit.unit_tokens:,}",
            ", ".join(f"{k} {v:,}" for k, v in unit.tokens.items() if v),
            f"{unit.cache_tokens:,}",
            f"{unit.units_in_cache:,}",
            format_bytes(unit.kv_cache_bytes),
            "; ".join(notes),
        )

    return Group(
        Rule(
            Text(
                timeline.model_id
                + (
                    " · stream trace"
                    if settings.get("trace")
                    else " · duplex streaming"
                ),
                style="bold",
            ),
            align="left",
        ),
        summary,
        Text(),
        Text("Units", style="bold"),
        table,
        Text(
            "One record per second. Codec output is separate from LLM cache positions."
            if settings.get("trace")
            else "One unit per second: <unit>, the frame(s), audio and text of that "
            "second, "
            "the generated tokens (<|listen|>, or speech up to the per-unit "
            "cap), and </unit>. Cache is the LLM KV cache length after the "
            "sliding window.",
            style="dim",
        ),
    )


def _sample_units(units: Sequence[Any], rows: int) -> set[int]:
    """Indices to show: the first and last units, window events, and an even spread."""
    if len(units) <= rows:
        return {u.index for u in units}
    keep = {units[0].index, units[1].index, units[-1].index}
    keep |= {u.index for u in units if u.evicted_units or u.over_context}
    keep |= {
        u.index
        for i, u in enumerate(units)
        if i and units[i - 1].speaking != u.speaking
    }
    keep = set(sorted(keep)[: rows // 2])
    step = max(1, len(units) // max(1, rows - len(keep)))
    keep |= {u.index for u in units[::step]}
    return keep


def print_stream(
    timeline: Any, *, console: Console | None = None, **options: Any
) -> None:
    """Print a ``StreamTimeline``; options go to ``render_stream``."""
    console = console or Console()
    console.print(render_stream(timeline, **options))


def render_live(timeline: Any) -> RenderableType:
    """Summary and per-chunk table of a ``LiveTimeline`` (JoyAI live loop)."""
    requests = timeline.requests
    settings = timeline.settings
    size = settings.get("sent_frame_size")
    frame = f"each frame sent at {size[0]}×{size[1]} =" if size else "each frame:"
    memory_note = "Memory: summary and long-term memory tokens"
    if "summary_tokens" in settings and "memory_tokens" in settings:
        memory_note += (
            f" ({settings['summary_tokens']:,} per summary, "
            f"{settings['memory_tokens']:,} per memory block)"
        )
    lines = [
        f"{len(requests):,} requests, one per second; {frame} "
        f"{timeline.frame_tokens:,} image tokens; system "
        f"prompt {timeline.system_tokens:,} tokens.",
    ]
    if requests:
        peak = max(requests, key=lambda r: r.prompt_tokens)
        lines.append(
            f"Longest request: {peak.prompt_tokens:,} tokens at {peak.index:,} s "
            f"({peak.frames:,} frames, {peak.memory_tokens:,} memory tokens). "
            f"Peak KV cache including replies: "
            f"{format_bytes(timeline.peak_kv_cache_bytes)}."
        )
        rate = timeline.cache_hit_rate or 0
        lines.append(
            f"Prompt tokens over all requests: {timeline.prompt_tokens:,}; "
            f"computed with prefix caching: {timeline.new_tokens:,} "
            f"({rate:.0%} reused)."
        )
    over = timeline.first_over_context()
    if over is not None:
        lines.append(
            f"⚠ Passes the {timeline.max_position_embeddings:,}-token context "
            f"at {over.index:,} s."
        )

    table = Table(box=None, padding=(0, 2), show_edge=False)
    for column in ("Chunk", "Seconds", "Frames", "Memory", "First", "Last"):
        table.add_column(column, justify="right")
    table.add_column("Computed", justify="right")
    table.add_column("Events")
    chunks: dict[int, list[Any]] = {}
    for request in requests:
        chunks.setdefault(request.chunk, []).append(request)
    for index, group in chunks.items():
        events = sorted({r.event for r in group if r.event and r.event != "chunk"})
        memory = sorted({r.memory_tokens for r in group})
        table.add_row(
            str(index),
            f"{group[0].index:,}–{group[-1].index + 1:,}",
            f"{group[0].frames}–{group[-1].frames}",
            (
                "–".join(f"{m:,}" for m in memory)
                if len(memory) < 3
                else f"≤{memory[-1]:,}"
            ),
            f"{group[0].prompt_tokens:,}",
            f"{group[-1].prompt_tokens:,}",
            f"{sum(r.new_tokens for r in group):,}",
            ", ".join(events),
        )
    return Group(
        Rule(
            Text(f"Live request loop: {timeline.model_id}", style="bold"),
            align="left",
        ),
        *(Text(line) for line in lines),
        table,
        Text(
            "First/Last: prompt tokens of the chunk's first and last request. "
            "Computed: prompt tokens not in the prefix cache, summed over the "
            f"chunk. {memory_note}.",
            style="dim",
        ),
    )


def print_live(timeline: Any, *, console: Console | None = None) -> None:
    """Print a ``LiveTimeline``."""
    console = console or Console()
    console.print(render_live(timeline))


def render_gpu_memory(estimate: Any, gpu_bytes: int | None = None) -> RenderableType:
    """Table of a ``GpuMemoryEstimate``: weights, KV cache, activations."""
    table = Table(box=None, padding=(0, 2), show_edge=False)
    table.add_column("Part")
    table.add_column("Memory", justify="right")
    table.add_column("How", overflow="fold")
    weights = "checkpoint parameter counts"
    if estimate.weights_dtype:
        weights += f", floating point at {estimate.weights_dtype}"
    tokens = estimate.prompt_tokens + estimate.new_tokens
    rows = (
        ("Weights", estimate.weights_bytes, weights),
        ("KV cache", estimate.kv_cache_bytes, f"{tokens:,} positions"),
        (
            "Activations",
            estimate.activation_bytes,
            f"{estimate.prompt_tokens:,} prompt tokens × "
            f"{estimate.activation_vectors_per_token:g} hidden-size vectors "
            f"({estimate.activation_confidence})"
            + (
                f" + {format_bytes(estimate.activation_overhead_bytes)} overhead"
                if estimate.activation_overhead_bytes
                else ""
            ),
        ),
    )
    for name, value, how in rows:
        table.add_row(name, format_bytes(value), how)
    if estimate.fixed_state_bytes:
        table.add_row(
            "Fixed state",
            format_bytes(estimate.fixed_state_bytes),
            "convolution and recurrent tensors",
        )
    table.add_row(Text("Total", style="bold"), format_bytes(estimate.total_bytes), "")
    if estimate.gpu_margin_bytes:
        table.add_row("GPU margin", format_bytes(estimate.gpu_margin_bytes), "headroom")
        table.add_row(
            Text("Required", style="bold"), format_bytes(estimate.required_bytes), ""
        )
    parts: list[RenderableType] = [
        Rule(Text(f"GPU memory: {estimate.model_id}", style="bold"), align="left"),
        table,
    ]
    if gpu_bytes is not None:
        left = gpu_bytes - estimate.required_bytes
        if left >= 0:
            parts.append(
                Text(f"✓ Fits in {format_bytes(gpu_bytes)}: {format_bytes(left)} left.")
            )
        else:
            parts.append(
                Text(
                    f"✗ Over {format_bytes(gpu_bytes)} by {format_bytes(-left)}.",
                    style="bold",
                )
            )
    parts.append(
        Text(
            "An estimate: the weights are the whole checkpoint (parts a run "
            "does not load, such as a speech decoder, are included); the "
            "activation factors come from video prompts on 2B-class models "
            "(bfloat16, batch 1, SDPA). Other inputs use extrapolation. "
            "Families without measurements use a fallback. Leave room for "
            "the CUDA context and cached allocator memory.",
            style="dim",
        )
    )
    return Group(*parts)


def render_fit(report: Any) -> RenderableType:
    """Table of a ``FitReport``: the largest input per model."""
    unit = {"image": "images", "video": "s", "audio": "s"}[report.modality]
    settings = report.settings
    if report.modality == "image":
        width, height = settings["size"]
        what = f"images of {width}×{height} in one prompt"
    elif report.modality == "video":
        width, height = settings["video_size"]
        what = f"seconds of {width}×{height} video ({settings['fps']} fps source)"
    else:
        what = "seconds of audio"

    table = Table(box=None, padding=(0, 2), show_edge=False)
    table.add_column("Model", overflow="fold")
    table.add_column("Budget", justify="right")
    table.add_column("Fits", justify="right")
    video = report.modality == "video"
    if video:
        table.add_column("Frames", justify="right")
        table.add_column("Tokens/frame", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("KV cache", justify="right")
    table.add_column("Next", overflow="fold")
    notes: list[Text] = []
    for result in report.results:
        if result.error:
            table.add_row(result.model_id, "—", "error", *[""] * (5 if video else 3))
            notes.append(Text(f"✗ Error: {result.model_id}: {result.error}"))
            continue
        for warning in result.warnings:
            notes.append(Text(f"⚠ {result.model_id}: {warning}"))
        binding = min(result.budget, key=result.budget.__getitem__)
        budget = f"{result.budget_tokens:,} ({binding}"
        if result.reserve_tokens:
            budget += f" − {result.reserve_tokens:,}"
        budget += ")"
        at_max = result.at_max
        fits = f"{result.max_amount:,} {unit}" + ("+" if result.limited else "")
        if result.over is not None:
            over = result.over
            following = f"{over.amount:,} {unit}: {over.total_tokens:,} tokens"
        elif result.limited:
            following = f"search limit ({result.search_limit:,} {unit}) reached"
        else:
            following = ""
        frames = []
        if video:
            per_frame = at_max.tokens_per_frame if at_max else None
            frames = [_frames_cell(at_max), f"{per_frame:,.0f}" if per_frame else "—"]
        table.add_row(
            result.model_id,
            budget,
            fits,
            *frames,
            f"{at_max.total_tokens:,}" if at_max else "—",
            format_bytes(at_max.kv_cache_bytes) if at_max else "—",
            following,
        )
        if result.shorter_error:
            notes.append(
                Text(
                    f"ⓘ {result.model_id}: shortest input analysed is "
                    f"{result.min_amount:,} {unit}; shorter ones fail: "
                    f"{result.shorter_error}",
                    style="dim",
                )
            )
        if video and at_max and at_max.effective_fps is not None:
            size = (
                f"{at_max.processed_width}×{at_max.processed_height}, "
                if at_max.processed_width and at_max.processed_height
                else ""
            )
            notes.append(
                Text(
                    f"{result.model_id} at {at_max.amount:,} s uses "
                    f"{size}{at_max.effective_fps:.4g} fps effective."
                )
            )
        capped = result.capped_from
        if capped is not None:
            sampled = (
                f"{at_max.frames:,} frames"
                if video and at_max.frames
                else f"{at_max.media_tokens:,} {report.modality} tokens"
            )
            note = (
                f"ⓘ {result.model_id}: the input stops growing by {capped:,} {unit} "
                f"(the shortest length tried that reaches it): the model takes "
                f"{sampled} at any longer length, so the rest is skipped, not "
                "held in memory."
            )
            if video and at_max.seconds_per_frame:
                note += (
                    f" At {result.max_amount:,} s that is one frame every "
                    f"{_seconds(at_max.seconds_per_frame)} s."
                )
            notes.append(Text(note))
        shrinking = result.shrinking_frames
        if shrinking is not None:
            first, last = shrinking
            notes.append(
                Text(
                    f"ⓘ {result.model_id}: frames get smaller as the video grows: "
                    f"{first.tokens_per_frame:,.0f} tokens per frame at "
                    f"{first.amount:,} s, {last.tokens_per_frame:,.0f} at "
                    f"{last.amount:,} s, as the processor bounds the pixels of "
                    "the whole video."
                )
            )
        if result.fixed_state_bytes:
            notes.append(
                Text(
                    f"{result.model_id} fixed state "
                    f"{format_bytes(result.fixed_state_bytes)}"
                )
            )
        if result.weights_bytes is not None:
            notes.append(
                Text(
                    f"ⓘ {result.model_id}: GPU budget after "
                    f"{format_bytes(result.weights_bytes)} of weights; "
                    f"activations {format_bytes(result.activation_bytes_per_token)} "
                    f"per prompt token ({result.activation_confidence}).",
                    style="dim",
                )
            )
        if result.max_amount == 0 and result.probes:
            first = result.probes[0]
            notes.append(
                Text(
                    f"⚠ {result.model_id}: {first.amount:,} {unit} already needs "
                    f"{first.total_tokens:,} tokens."
                )
            )

    if settings.get("gpu_margin_bytes"):
        margin = settings["gpu_margin_bytes"]
        available = max(0, settings["gpu_memory_bytes"] - margin)
        notes.append(
            Text(
                f"GPU margin of {format_bytes(margin)} leaves "
                f"{format_bytes(available)} for weights, KV cache and activations."
            )
        )
    if settings.get("exhaustive"):
        notes.append(Text("Exhaustive search checks each amount through --max."))
    elif video:
        notes.append(
            Text(
                "Fast search assumes token counts never decrease. Pixel rounding "
                "can hide later fits. Use --exhaustive with a small --max to check."
            )
        )
    return Group(
        Rule(Text(f"What fits: {what}", style="bold"), align="left"),
        table,
        *notes,
        Text(
            "Budget: the smallest of the context (overridden by --context), the "
            "tokens whose KV cache fits in --memory, and the tokens whose "
            "weights, KV cache, and activations fit in --gpu-memory (named in "
            "brackets), minus "
            "--reserve; the JSON output has each limit. Tokens and "
            "KV cache are for the whole prompt at the largest input that fits; "
            "'+' means the search limit (--max) still fits. Each count is an "
            "exact analysis of a synthetic input."
            + (
                " Frames: what the model's processor samples from the video "
                f"({_sampling(settings)}), and the seconds between them; "
                "Tokens/frame: video tokens per sampled frame."
                if video
                else ""
            )
            + (
                " --soundtrack: each video has a quiet tone as its audio track, "
                "counted in Tokens on supported models (Tokens/frame counts "
                "video tokens only)."
                if video and (settings.get("options") or {}).get("soundtrack")
                else ""
            ),
            style="dim",
        ),
    )


def _sampling(settings: dict[str, Any]) -> str:
    options = settings.get("options") or {}
    if options.get("num_frames"):
        return f"--num-frames {options['num_frames']}"
    if options.get("video_fps"):
        return f"--video-fps {options['video_fps']:g}"
    return "its default sampling"


def _frames_cell(probe: Any) -> str:
    if probe is None or not probe.frames:
        return "—"
    return f"{probe.frames:,} (1 per {_seconds(probe.seconds_per_frame)} s)"


def _seconds(value: float) -> str:
    """Two significant digits below 10 s (0.25, 8.3), whole seconds above."""
    return f"{value:.2g}" if value < 10 else f"{value:,.0f}"


def print_fit(report: Any, *, console: Console | None = None) -> None:
    (console or Console()).print(render_fit(report))
