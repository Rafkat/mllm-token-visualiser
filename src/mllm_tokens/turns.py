"""Turn-by-turn growth of a conversation's context and KV cache.

``analyze_turns()`` follows a chat session that keeps the KV cache between
turns. For each user (or system) message it processes the conversation up
to that message with the generation prompt, as a chat application sends it
to the model: the server keeps the common token prefix with its cache and
prefills the rest. For each assistant message it assumes the model
generated exactly that text and the template's end-of-turn tokens, after
the prompt it was given, and appends them to the cache.

When a chat template renders earlier turns differently from how they were
generated (for example, a generation prompt that opens an empty reasoning
block that later turns drop), the next prompt differs from the cache before
its end. The cache is then valid only up to the first differing token, and
the rest is prefilled again. Counts are exact for the processor and chat
template; the generated tokens follow the assumption above.
"""

import csv
import io
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from mllm_tokens.inputs import Message
from mllm_tokens.report import REPORT_SCHEMA_VERSION, TOKEN_KINDS, TokenReport


@dataclass(frozen=True, slots=True)
class TurnStep:
    """The cache after message ``message_index``.

    ``total_tokens`` and ``by_kind`` describe the cached context after the
    step. For a user or system message (``generation_prompt``), it is the
    processed prompt: ``reused_tokens`` is its common prefix with the
    previous cache and ``new_tokens`` are prefilled. ``prefix_kept`` is false
    when the prompt differs from the cache before the cache's end;
    ``divergence`` is the first differing position, ``divergence_note`` says
    what the cache and the prompt hold there, and ``discarded_tokens`` were
    cached after it. For an assistant message, ``new_tokens`` are generated
    and appended to the whole previous cache.
    """

    message_index: int
    role: str
    generation_prompt: bool
    total_tokens: int | None = None
    by_kind: dict[str, int] = field(default_factory=dict)
    added_tokens: int | None = None
    added_by_kind: dict[str, int] = field(default_factory=dict)
    reused_tokens: int | None = None
    new_tokens: int | None = None
    prefix_kept: bool = True
    divergence: int | None = None
    divergence_note: str | None = None
    discarded_tokens: int = 0
    kv_cache_bytes: int | None = None
    kv_added_bytes: int | None = None
    over_context: bool = False
    warnings: tuple[str, ...] = ()
    error: str | None = None

    @property
    def generated(self) -> bool:
        return not self.generation_prompt


@dataclass(frozen=True, slots=True)
class TurnGrowth:
    model_id: str
    steps: tuple[TurnStep, ...]
    kv_cache_dtype: str = "bfloat16"
    max_position_embeddings: int | None = None

    def analysed(self) -> list[TurnStep]:
        return [step for step in self.steps if step.error is None]

    @property
    def final(self) -> TurnStep | None:
        analysed = self.analysed()
        return analysed[-1] if analysed else None

    @property
    def prefilled_tokens(self) -> int:
        """Tokens prefilled over all steps when the cache is kept."""
        return sum(s.new_tokens or 0 for s in self.analysed() if not s.generated)

    @property
    def prefilled_without_cache(self) -> int:
        """Tokens prefilled when every prompt is processed from scratch."""
        return sum(s.total_tokens or 0 for s in self.analysed() if not s.generated)

    @property
    def generated_tokens(self) -> int:
        return sum(s.new_tokens or 0 for s in self.analysed() if s.generated)

    @property
    def discarded_tokens(self) -> int:
        """Cached tokens dropped because a prompt differed from the cache."""
        return sum(s.discarded_tokens for s in self.analysed())

    def broken_steps(self) -> list[TurnStep]:
        return [s for s in self.analysed() if not s.prefix_kept]

    def to_dict(self) -> dict[str, Any]:
        final = self.final
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "report_type": "turns",
            "model_id": self.model_id,
            "kv_cache_dtype": self.kv_cache_dtype,
            "max_position_embeddings": self.max_position_embeddings,
            "summary": {
                "steps": len(self.steps),
                "final_tokens": final.total_tokens if final else None,
                "final_kv_cache_bytes": final.kv_cache_bytes if final else None,
                "prefilled_tokens": self.prefilled_tokens,
                "prefilled_without_cache": self.prefilled_without_cache,
                "generated_tokens": self.generated_tokens,
                "discarded_tokens": self.discarded_tokens,
                "broken_steps": [s.message_index for s in self.broken_steps()],
            },
            "steps": [asdict(step) for step in self.steps],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_csv(self) -> str:
        columns = (
            "message_index",
            "role",
            "generation_prompt",
            "total_tokens",
            *TOKEN_KINDS,
            "added_tokens",
            "reused_tokens",
            "new_tokens",
            "prefix_kept",
            "divergence",
            "discarded_tokens",
            "kv_cache_bytes",
            "kv_added_bytes",
            "over_context",
            "error",
        )
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for step in self.steps:
            writer.writerow(asdict(step) | step.by_kind)
        return buffer.getvalue()

    def show(self, **options: Any) -> None:
        from mllm_tokens.display import print_turns

        print_turns(self, **options)

    def _repr_html_(self) -> str:
        """The HTML page, for notebooks (see ``mllm_tokens.notebook``)."""
        from mllm_tokens.notebook import iframe

        return iframe(self.to_html())

    def to_html(self, *, title: str | None = None) -> str:
        """Self-contained page with charts and a table view."""
        import html as html_module

        from mllm_tokens.html_report import _script_json

        page_title = title or f"Turn-by-turn growth: {self.model_id}"
        template = resources.files("mllm_tokens").joinpath("templates/turns.html")
        return (
            template.read_text(encoding="utf-8")
            .replace("__TITLE__", html_module.escape(page_title))
            .replace("__PAYLOAD__", _script_json(self.to_dict()))
        )

    def save_html(self, path: str | Path, **options: Any) -> Path:
        path = Path(path)
        path.write_text(self.to_html(**options), encoding="utf-8")
        return path


def step_indices(messages: Sequence[Message]) -> list[int]:
    """Indices of the messages after which a step is taken.

    Every message except a system message that is followed by another
    message: a prompt never ends with only the system prompt.
    """
    last = len(messages) - 1
    return [
        index
        for index, message in enumerate(messages)
        if message.role != "system" or index == last
    ]


def analyze_turns(
    model: Any,
    messages: Sequence[Message],
    *,
    kv_cache_dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    on_step: Callable[[TurnStep], None] | None = None,
    options: dict[str, Any] | None = None,
) -> TurnGrowth:
    """Analyse each prefix of ``messages`` (see the module docstring).

    ``model`` is an ``Analyzer`` or a model ID. A step that fails gets an
    error and the next step is compared with the last successful one.
    """
    if isinstance(model, str):
        from mllm_tokens.analyzer import Analyzer

        analyzer = Analyzer.from_pretrained(
            model,
            trust_remote_code=trust_remote_code,
            **({"options": options} if options else {}),
        )
        model_id: str | None = model
    else:
        analyzer = model
        model_id = getattr(getattr(analyzer, "_adapter", None), "model_id", None)
    if not messages:
        raise ValueError("give at least one message")

    steps: list[TurnStep] = []
    cache = _Cache()
    context_limit = None
    for index in step_indices(messages):
        role = messages[index].role
        generation_prompt = role != "assistant"
        try:
            report = analyzer.analyze(
                list(messages[: index + 1]),
                add_generation_prompt=generation_prompt,
                kv_cache_dtype=kv_cache_dtype,
            )
        except Exception as error:  # noqa: BLE001 - reported per step
            step = TurnStep(
                index, role, generation_prompt, error=f"{type(error).__name__}: {error}"
            )
        else:
            model_id = model_id or report.model_id
            limit = report.metadata.get("max_position_embeddings")
            context_limit = limit if isinstance(limit, int) else context_limit
            step = cache.advance(index, role, generation_prompt, report, limit)
        steps.append(step)
        if on_step is not None:
            on_step(step)

    return TurnGrowth(
        model_id=model_id or "?",
        steps=tuple(steps),
        kv_cache_dtype=kv_cache_dtype,
        max_position_embeddings=context_limit,
    )


@dataclass
class _Cache:
    """The simulated server cache: token IDs and where each part came from."""

    ids: tuple[int, ...] = ()
    by_kind: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(TOKEN_KINDS, 0)
    )
    kv_cache_bytes: int | None = None
    # (start in the cache, report, start in that report)
    sources: list[tuple[int, TokenReport, int]] = field(default_factory=list)
    started: bool = False

    def advance(
        self,
        index: int,
        role: str,
        generation_prompt: bool,
        report: TokenReport,
        limit: Any,
    ) -> TurnStep:
        warnings = list(report.warnings)
        ids = report.token_ids
        if self.started and (not ids or not self.ids):
            warnings.append(
                "Token IDs unavailable: cache reuse was not checked and the "
                "previous cache is assumed to be a prefix."
            )
            common = (
                len(self.ids)
                if generation_prompt
                else min(len(self.ids), report.total_tokens)
            )
        else:
            common = _common_prefix(self.ids, ids)
        if not ids:
            ids = self.ids[:common] + (0,) * (report.total_tokens - common)

        old_total, old_kinds, old_kv = len(self.ids), self.by_kind, self.kv_cache_bytes
        divergence = note = None
        discarded = 0
        if generation_prompt:
            # The prompt replaces the cache from the first differing token.
            reused = common
            if common < old_total:
                divergence, discarded = common, old_total - common
                note = self._describe(common, report)
            self.ids = tuple(ids)
            self.by_kind = report.tokens_by_kind()
            self.sources = [(0, report, 0)]
            self.kv_cache_bytes = report.kv_cache_bytes
        else:
            # Generation appends the answer, as rendered after the common
            # prefix, to the whole cache.
            reused = old_total
            generated = _kinds_between(report, common, report.total_tokens)
            self.sources.append((old_total, report, common))
            self.ids = self.ids + tuple(ids[common:])
            self.by_kind = {k: old_kinds[k] + generated[k] for k in TOKEN_KINDS}
            self.kv_cache_bytes = _scaled_kv(report, len(self.ids))
        self.started = True

        total = len(self.ids)
        return TurnStep(
            message_index=index,
            role=role,
            generation_prompt=generation_prompt,
            total_tokens=total,
            by_kind=dict(self.by_kind),
            added_tokens=total - old_total,
            added_by_kind={k: self.by_kind[k] - old_kinds[k] for k in TOKEN_KINDS},
            reused_tokens=reused,
            new_tokens=total - reused,
            prefix_kept=divergence is None,
            divergence=divergence,
            divergence_note=note,
            discarded_tokens=discarded,
            kv_cache_bytes=self.kv_cache_bytes,
            kv_added_bytes=(
                self.kv_cache_bytes - (old_kv or 0)
                if self.kv_cache_bytes is not None
                else None
            ),
            over_context=isinstance(limit, int) and total > limit,
            warnings=tuple(warnings),
        )

    def _describe(self, position: int, prompt: TokenReport) -> str:
        cached = "?"
        for start, report, offset in reversed(self.sources):
            if position >= start:
                cached = _span_text(report, position - start + offset)
                break
        now = _span_text(prompt, position)
        return f"position {position}: cached {cached}, now {now}"


def _common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    length = min(len(a), len(b))
    for position in range(length):
        if a[position] != b[position]:
            return position
    return length


def _kinds_between(report: TokenReport, start: int, end: int) -> dict[str, int]:
    """Tokens of each kind in positions ``start``..``end`` of ``report``."""
    kinds = dict.fromkeys(TOKEN_KINDS, 0)
    if not report.spans:
        kinds["template"] = end - start
        return kinds
    for span in report.spans:
        overlap = min(span.end, end) - max(span.start, start)
        if overlap > 0:
            kinds[span.kind] = kinds.get(span.kind, 0) + overlap
    return kinds


def _scaled_kv(report: TokenReport, tokens: int) -> int | None:
    if report.kv_cache_bytes is None or not report.total_tokens:
        return report.kv_cache_bytes
    return report.kv_cache_bytes * tokens // report.total_tokens


def _span_text(report: TokenReport, position: int) -> str:
    """What ``report`` holds at ``position``, for a note."""
    for span in report.spans:
        if span.start <= position < span.end:
            owner = (
                "" if span.message_index is None else f"message {span.message_index} "
            )
            text = f" {span.text!r}" if span.text else ""
            if len(text) > 48:
                text = text[:45] + "…'"
            return f"{owner}{span.kind}{text}"
    return "token"
