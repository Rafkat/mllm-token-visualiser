"""Statistics over many conversations, and per message inside each one.

``load_conversations()`` reads conversations from chat-format JSON or JSONL
files (or a directory of them). ``analyze_conversations()`` analyses each one
with one model and returns a ``ConversationSetReport``: per-conversation
totals and per-message counts (``TokenReport.tokens_by_message``), plus
statistics across the set: token distributions per conversation and per
message, totals by role and by message position, and the largest
conversations and messages.

Every conversation is a separate prompt with its own context. Totals across
the set add those prompts up; the summed KV cache is the memory needed to hold
all of their caches at once, not the cache of one long sequence.
"""

import csv
import io
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from importlib import resources
from pathlib import Path
from typing import Any

from mllm_tokens.inputs import Audio, Content, Image, Message, Text, Video
from mllm_tokens.prefix import MediaKeys, cache_keys, common_prefix, shared_prefixes
from mllm_tokens.report import (
    REPORT_SCHEMA_VERSION,
    TOKEN_KINDS,
    MessageTokens,
    TokenReport,
)

CONTENT_TYPES: dict[str, type] = {
    "text": Text,
    "image": Image,
    "video": Video,
    "audio": Audio,
}


@dataclass(frozen=True, slots=True)
class Conversation:
    """A named list of messages. ``source`` is the file it was read from."""

    conversation_id: str
    messages: tuple[Message, ...]
    source: str | None = None


@dataclass(frozen=True, slots=True)
class Distribution:
    """Summary of a list of token counts. Empty lists give zeros.

    ``median`` and ``p90`` interpolate linearly between ranks, like
    ``numpy.percentile``'s default.
    """

    count: int
    total: int
    min: int
    mean: float
    median: float
    p90: float
    max: int

    @classmethod
    def of(cls, values: Iterable[int]) -> "Distribution":
        ordered = sorted(values)
        if not ordered:
            return cls(0, 0, 0, 0.0, 0.0, 0.0, 0)
        total = sum(ordered)
        return cls(
            count=len(ordered),
            total=total,
            min=ordered[0],
            mean=total / len(ordered),
            median=_percentile(ordered, 0.5),
            p90=_percentile(ordered, 0.9),
            max=ordered[-1],
        )


@dataclass(frozen=True, slots=True)
class ConversationStats:
    """One conversation's counts, or its error.

    ``messages`` comes from ``TokenReport.tokens_by_message``: one entry per
    message, then the closing template (``message_index`` ``None``) when it
    has tokens. ``share`` is the conversation's fraction of the tokens of all
    analysed conversations.
    """

    conversation_id: str
    source: str | None = None
    total_tokens: int | None = None
    by_kind: dict[str, int] = field(default_factory=dict)
    kv_cache_bytes: int | None = None
    messages: tuple[MessageTokens, ...] = ()
    share: float = 0.0
    warnings: tuple[str, ...] = ()
    error: str | None = None
    shared_prefix_tokens: int | None = None

    @property
    def message_count(self) -> int:
        return sum(1 for m in self.messages if m.message_index is not None)

    @property
    def largest_message(self) -> MessageTokens | None:
        real = [m for m in self.messages if m.message_index is not None]
        return max(real, key=lambda m: m.tokens) if real else None

    @property
    def closing_tokens(self) -> int:
        return sum(m.tokens for m in self.messages if m.message_index is None)


@dataclass(frozen=True, slots=True)
class RoleStats:
    """Messages of one role across all analysed conversations.

    ``largest_in`` counts the conversations whose largest message has this
    role.
    """

    role: str
    messages: int
    tokens: int
    share: float
    by_kind: dict[str, int]
    distribution: Distribution
    largest_in: int


@dataclass(frozen=True, slots=True)
class PositionStats:
    """Messages at one position (``message_index``) across conversations.

    ``roles`` maps each role seen at this position to its count.
    ``largest_in`` counts the conversations whose largest message is here.
    """

    message_index: int
    roles: dict[str, int]
    distribution: Distribution
    by_kind: dict[str, int]
    largest_in: int


@dataclass(frozen=True, slots=True)
class TurnStats:
    """Messages of one turn label (``user 2``, ``assistant 2``) across
    conversations.

    A turn starts at each user message, so labels line up across
    conversations of different shapes: ``system``, ``user 1``,
    ``assistant 1``, ``user 2``, ... Messages before the first user message
    are turn 0 (``system`` for a system prompt). When a conversation has
    several messages with one label (two assistant messages in a turn), their
    tokens are added: ``distribution`` has one value per conversation.
    ``largest_in`` counts the conversations whose largest message has this
    label.
    """

    turn: str
    number: int
    role: str
    conversations: int
    messages: int
    distribution: Distribution
    by_kind: dict[str, int]
    largest_in: int


@dataclass(frozen=True, slots=True)
class LargestMessage:
    conversation_id: str
    message: MessageTokens


@dataclass(frozen=True, slots=True)
class PrefixSharing:
    """What a server with prefix caching reuses across the conversations.

    Each conversation's prompt, processed in order, reuses its longest
    common prefix with any earlier prompt (``shared_tokens`` in total);
    the rest is prefilled (``prefilled_tokens``). Media positions are keyed
    by file content, so two different images never match. ``common_tokens``
    is the prefix every compared prompt starts with (a shared system prompt,
    for example). ``unavailable`` counts conversations without token IDs.
    """

    compared: int
    total_tokens: int
    shared_tokens: int
    common_tokens: int
    block_size: int = 1
    unavailable: int = 0

    @property
    def prefilled_tokens(self) -> int:
        return self.total_tokens - self.shared_tokens

    @property
    def share(self) -> float:
        return self.shared_tokens / self.total_tokens if self.total_tokens else 0.0


@dataclass(frozen=True, slots=True)
class ConversationSetReport:
    model_id: str
    conversations: tuple[ConversationStats, ...]
    kv_cache_dtype: str = "bfloat16"
    add_generation_prompt: bool = True
    prefix_sharing: PrefixSharing | None = None

    def analysed(self) -> list[ConversationStats]:
        return [c for c in self.conversations if c.error is None]

    def failed(self) -> list[ConversationStats]:
        return [c for c in self.conversations if c.error is not None]

    @property
    def total_tokens(self) -> int:
        return sum(c.total_tokens or 0 for c in self.analysed())

    @property
    def message_count(self) -> int:
        return sum(c.message_count for c in self.analysed())

    @property
    def kv_cache_bytes(self) -> int | None:
        """Sum of the conversations' estimates (all caches held at once)."""
        values = [c.kv_cache_bytes for c in self.analysed()]
        if not values or any(v is None for v in values):
            return None
        return sum(values)

    def tokens_by_kind(self) -> dict[str, int]:
        totals = dict.fromkeys(TOKEN_KINDS, 0)
        for conversation in self.analysed():
            for kind, tokens in conversation.by_kind.items():
                totals[kind] = totals.get(kind, 0) + tokens
        return totals

    def conversation_tokens(self) -> Distribution:
        return Distribution.of(c.total_tokens or 0 for c in self.analysed())

    def message_tokens(self, role: str | None = None) -> Distribution:
        """Tokens per message, for all roles or one role."""
        return Distribution.of(
            m.tokens for m in self._real_messages() if role is None or m.role == role
        )

    def largest_conversation(self) -> ConversationStats | None:
        analysed = self.analysed()
        return max(analysed, key=lambda c: c.total_tokens or 0) if analysed else None

    def largest_messages(self, count: int = 5) -> list[LargestMessage]:
        """The ``count`` largest messages over all conversations."""
        pairs = [
            LargestMessage(c.conversation_id, m)
            for c in self.analysed()
            for m in c.messages
            if m.message_index is not None
        ]
        pairs.sort(key=lambda pair: pair.message.tokens, reverse=True)
        return pairs[:count]

    def by_role(self) -> tuple[RoleStats, ...]:
        """Per-role totals, in order of first appearance."""
        grouped: dict[str, list[MessageTokens]] = {}
        for message in self._real_messages():
            grouped.setdefault(message.role or "?", []).append(message)
        largest = Counter(
            (c.largest_message.role or "?")
            for c in self.analysed()
            if c.largest_message is not None
        )
        total = self.total_tokens
        result = []
        for role, messages in grouped.items():
            tokens = sum(m.tokens for m in messages)
            result.append(
                RoleStats(
                    role=role,
                    messages=len(messages),
                    tokens=tokens,
                    share=tokens / total if total else 0.0,
                    by_kind=_sum_kinds(messages),
                    distribution=Distribution.of(m.tokens for m in messages),
                    largest_in=largest[role],
                )
            )
        return tuple(result)

    def by_position(self) -> tuple[PositionStats, ...]:
        """Per-position statistics, for message 0, 1, 2, ..."""
        grouped: dict[int, list[MessageTokens]] = {}
        for message in self._real_messages():
            grouped.setdefault(message.message_index, []).append(message)
        largest = Counter(
            c.largest_message.message_index
            for c in self.analysed()
            if c.largest_message is not None
        )
        return tuple(
            PositionStats(
                message_index=index,
                roles=dict(Counter(m.role or "?" for m in grouped[index])),
                distribution=Distribution.of(m.tokens for m in grouped[index]),
                by_kind=_sum_kinds(grouped[index]),
                largest_in=largest[index],
            )
            for index in sorted(grouped)
        )

    def by_turn(self) -> tuple[TurnStats, ...]:
        """Per-turn statistics (see ``TurnStats``), in turn order."""
        grouped: dict[str, list[list[MessageTokens]]] = {}
        keys: dict[str, tuple[int, int, str]] = {}
        largest: Counter[str] = Counter()
        for conversation in self.analysed():
            labels = turn_labels(conversation.messages)
            per_label: dict[str, list[MessageTokens]] = {}
            for message in conversation.messages:
                if message.message_index is None:
                    continue
                label, key = labels[message.message_index]
                per_label.setdefault(label, []).append(message)
                keys[label] = key
            for label, messages in per_label.items():
                grouped.setdefault(label, []).append(messages)
            top = conversation.largest_message
            if top is not None:
                largest[labels[top.message_index][0]] += 1
        result = []
        for label in sorted(grouped, key=keys.__getitem__):
            groups = grouped[label]
            number, _, role = keys[label]
            flat = [m for group in groups for m in group]
            result.append(
                TurnStats(
                    turn=label,
                    number=number,
                    role=role,
                    conversations=len(groups),
                    messages=len(flat),
                    distribution=Distribution.of(
                        sum(m.tokens for m in group) for group in groups
                    ),
                    by_kind=_sum_kinds(flat),
                    largest_in=largest[label],
                )
            )
        return tuple(result)

    def closing_tokens(self) -> Distribution:
        """Tokens after each conversation's last message (generation prompt)."""
        return Distribution.of(c.closing_tokens for c in self.analysed())

    def _real_messages(self) -> list[MessageTokens]:
        return [
            m
            for c in self.analysed()
            for m in c.messages
            if m.message_index is not None
        ]

    # Serialisation -------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        largest = self.largest_conversation()
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "report_type": "conversations",
            "model_id": self.model_id,
            "kv_cache_dtype": self.kv_cache_dtype,
            "add_generation_prompt": self.add_generation_prompt,
            "summary": {
                "conversations": len(self.conversations),
                "analysed": len(self.analysed()),
                "failed": len(self.failed()),
                "messages": self.message_count,
                "total_tokens": self.total_tokens,
                "kv_cache_bytes": self.kv_cache_bytes,
                "tokens_by_kind": self.tokens_by_kind(),
                "largest_conversation": largest.conversation_id if largest else None,
            },
            "conversation_tokens": asdict(self.conversation_tokens()),
            "message_tokens": asdict(self.message_tokens()),
            "closing_tokens": asdict(self.closing_tokens()),
            "by_role": [asdict(entry) for entry in self.by_role()],
            "by_position": [asdict(entry) for entry in self.by_position()],
            "by_turn": [asdict(entry) for entry in self.by_turn()],
            "largest_messages": [asdict(entry) for entry in self.largest_messages()],
            "prefix_sharing": _sharing_dict(self.prefix_sharing),
            "conversations": [asdict(c) for c in self.conversations],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def conversations_csv(self) -> str:
        """One row per conversation."""
        columns = (
            "conversation_id",
            "messages",
            "total_tokens",
            "share",
            *TOKEN_KINDS,
            "kv_cache_bytes",
            "largest_message_index",
            "largest_message_role",
            "largest_message_tokens",
            "largest_message_share",
            "shared_prefix_tokens",
            "warnings",
            "error",
            "source",
        )
        rows = []
        for c in self.conversations:
            top = c.largest_message
            rows.append(
                {
                    "conversation_id": c.conversation_id,
                    "messages": c.message_count if c.error is None else None,
                    "total_tokens": c.total_tokens,
                    "share": round(c.share, 6) if c.error is None else None,
                    **{kind: c.by_kind.get(kind) for kind in TOKEN_KINDS},
                    "kv_cache_bytes": c.kv_cache_bytes,
                    "largest_message_index": top.message_index if top else None,
                    "largest_message_role": top.role if top else None,
                    "largest_message_tokens": top.tokens if top else None,
                    "largest_message_share": round(top.share, 6) if top else None,
                    "shared_prefix_tokens": c.shared_prefix_tokens,
                    "warnings": len(c.warnings),
                    "error": c.error,
                    "source": c.source,
                }
            )
        return _csv(columns, rows)

    def messages_csv(self) -> str:
        """One row per message of every analysed conversation.

        ``share`` is the fraction of its own conversation; the closing
        template has an empty ``message_index``.
        """
        columns = (
            "conversation_id",
            "message_index",
            "role",
            "turn",
            "tokens",
            "share",
            *TOKEN_KINDS,
            "kv_cache_bytes",
            "largest",
        )
        rows = []
        for c in self.analysed():
            top = c.largest_message
            labels = turn_labels(c.messages)
            for m in c.messages:
                rows.append(
                    {
                        "conversation_id": c.conversation_id,
                        "message_index": m.message_index,
                        "role": m.role,
                        "turn": labels[m.message_index][0]
                        if m.message_index is not None
                        else None,
                        "tokens": m.tokens,
                        "share": round(m.share, 6),
                        **m.by_kind,
                        "kv_cache_bytes": m.kv_cache_bytes,
                        "largest": top is not None
                        and m.message_index == top.message_index,
                    }
                )
        return _csv(columns, rows)

    def show(self, **options: Any) -> None:
        from mllm_tokens.display import print_conversations

        print_conversations(self, **options)

    def _repr_html_(self) -> str:
        """The HTML page, for notebooks (see ``mllm_tokens.notebook``)."""
        from mllm_tokens.notebook import iframe

        return iframe(self.to_html())

    def to_html(self, *, title: str | None = None) -> str:
        """Self-contained page with charts and table views."""
        import html as html_module

        from mllm_tokens.html_report import _script_json

        page_title = title or f"Conversations: {self.model_id}"
        template = resources.files("mllm_tokens").joinpath(
            "templates/conversations.html"
        )
        return (
            template.read_text(encoding="utf-8")
            .replace("__TITLE__", html_module.escape(page_title))
            .replace("__PAYLOAD__", _script_json(self.to_dict()))
        )

    def save_html(self, path: str | Path, **options: Any) -> Path:
        path = Path(path)
        path.write_text(self.to_html(**options), encoding="utf-8")
        return path


ConversationsInput = (
    Sequence[Conversation]
    | Mapping[str, Sequence[Message]]
    | Sequence[Sequence[Message]]
)


def analyze_conversations(
    model: Any,
    conversations: ConversationsInput,
    *,
    add_generation_prompt: bool = True,
    kv_cache_dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    on_conversation: Callable[[ConversationStats], None] | None = None,
    options: dict[str, Any] | None = None,
    block_size: int = 1,
) -> ConversationSetReport:
    """Analyse each conversation with one model.

    ``model`` is an ``Analyzer`` or a model ID. ``conversations`` is a list of
    ``Conversation``, a mapping of ID to messages, or a list of message lists
    (named ``1``, ``2``, ...). A conversation that cannot be analysed gets an
    error entry and the others are still analysed. ``on_conversation`` is
    called after each one. ``block_size`` rounds the prefix-cache reuse down
    to whole blocks (see ``PrefixSharing``).
    """
    if isinstance(model, str):
        from mllm_tokens.analyzer import Analyzer

        analyzer = Analyzer.from_pretrained(
            model,
            trust_remote_code=trust_remote_code,
            **({"options": options} if options else {}),
        )
        model_id = model
    else:
        analyzer = model
        model_id = getattr(getattr(analyzer, "_adapter", None), "model_id", None)

    items = _as_conversations(conversations)
    if not items:
        raise ValueError("give at least one conversation")

    analysed: list[tuple[Conversation, TokenReport | str]] = []
    for conversation in items:
        try:
            report = analyzer.analyze(
                list(conversation.messages),
                add_generation_prompt=add_generation_prompt,
                kv_cache_dtype=kv_cache_dtype,
            )
        except Exception as error:  # noqa: BLE001 - reported per conversation
            result: TokenReport | str = f"{type(error).__name__}: {error}"
        else:
            result = report
            model_id = model_id or report.model_id
        analysed.append((conversation, result))
        if on_conversation is not None:
            on_conversation(_stats(conversation, result, 1))

    grand_total = sum(r.total_tokens for _, r in analysed if isinstance(r, TokenReport))
    keys = _prefix_keys(analysed)
    shared = shared_prefixes(keys, block_size=block_size)
    stats = tuple(
        replace(_stats(c, r, grand_total), shared_prefix_tokens=reused)
        for (c, r), reused in zip(analysed, shared, strict=True)
    )
    compared = [k for k in keys if k is not None]
    sharing = None
    if compared:
        sharing = PrefixSharing(
            compared=len(compared),
            total_tokens=sum(len(k) for k in compared),
            shared_tokens=sum(n for n in shared if n is not None),
            common_tokens=common_prefix(compared) if len(compared) > 1 else 0,
            block_size=block_size,
            unavailable=sum(
                1
                for (_, r), k in zip(analysed, keys, strict=True)
                if isinstance(r, TokenReport) and k is None
            ),
        )
    return ConversationSetReport(
        model_id=model_id or "?",
        conversations=stats,
        kv_cache_dtype=kv_cache_dtype,
        add_generation_prompt=add_generation_prompt,
        prefix_sharing=sharing,
    )


def _prefix_keys(
    analysed: Sequence[tuple[Conversation, TokenReport | str]],
) -> list[tuple[int, ...] | None]:
    media = MediaKeys()
    keys: list[tuple[int, ...] | None] = []
    for conversation, result in analysed:
        if not isinstance(result, TokenReport):
            keys.append(None)
            continue
        try:
            keys.append(cache_keys(result, conversation.messages, media))
        except (OSError, IndexError, AttributeError):
            keys.append(None)  # media not readable or spans not mapped
    return keys


def _sharing_dict(sharing: PrefixSharing | None) -> dict[str, Any] | None:
    if sharing is None:
        return None
    return asdict(sharing) | {
        "prefilled_tokens": sharing.prefilled_tokens,
        "share": round(sharing.share, 6),
    }


def _stats(
    conversation: Conversation, result: TokenReport | str, grand_total: int
) -> ConversationStats:
    if isinstance(result, str):
        return ConversationStats(
            conversation.conversation_id, conversation.source, error=result
        )
    return ConversationStats(
        conversation_id=conversation.conversation_id,
        source=conversation.source,
        total_tokens=result.total_tokens,
        by_kind=result.tokens_by_kind(),
        kv_cache_bytes=result.kv_cache_bytes,
        messages=result.tokens_by_message(),
        share=result.total_tokens / grand_total if grand_total else 0.0,
        warnings=tuple(result.warnings),
    )


def _as_conversations(conversations: ConversationsInput) -> list[Conversation]:
    if isinstance(conversations, Mapping):
        return [
            Conversation(str(key), tuple(messages))
            for key, messages in conversations.items()
        ]
    result = []
    for number, item in enumerate(conversations, start=1):
        if isinstance(item, Conversation):
            result.append(item)
        else:
            result.append(Conversation(str(number), tuple(item)))
    return result


# Loading -----------------------------------------------------------------


def load_conversations(*paths: str | Path) -> list[Conversation]:
    """Read conversations from JSON or JSONL files, or directories of them.

    - ``.jsonl``: one conversation per line.
    - ``.json``: one conversation (a list of messages, or an object with
      ``messages``), or several (a list of those, or an object with
      ``conversations``).
    - A directory: its ``*.json`` and ``*.jsonl`` files, sorted by name.

    A conversation is a list of ``{"role": ..., "content": ...}`` messages or
    an object ``{"id": ..., "messages": [...]}``. ``content`` is a string or
    a list of ``{"type": "text", "text": ...}`` and
    ``{"type": "image"|"video"|"audio", "path": ...}`` items (the modality
    name may be used instead of ``path``). Relative media paths are resolved
    against the file's directory. Conversations without an ``id`` are named
    after the file, with ``:N`` (from 1) when the file holds several. Raises
    ``ValueError`` with the file and position of the first problem.
    """
    if not paths:
        raise ValueError("give at least one file or directory")

    files: list[Path] = []
    for value in paths:
        path = Path(value).expanduser()
        if path.is_dir():
            found = sorted(
                p for p in path.iterdir() if p.suffix.lower() in {".json", ".jsonl"}
            )
            if not found:
                raise ValueError(f"{path}: no .json or .jsonl files")
            files.extend(found)
        elif path.is_file():
            files.append(path)
        else:
            raise ValueError(f"{path}: no such file or directory")

    conversations: list[Conversation] = []
    for path in files:
        conversations.extend(_read_file(path))

    seen: Counter[str] = Counter()
    unique = []
    for conversation in conversations:
        seen[conversation.conversation_id] += 1
        if seen[conversation.conversation_id] > 1:
            new_id = (
                f"{conversation.conversation_id}#{seen[conversation.conversation_id]}"
            )
            conversation = Conversation(
                new_id, conversation.messages, conversation.source
            )
        unique.append(conversation)
    return unique


def _read_file(path: Path) -> list[Conversation]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"cannot read {path}: {error}") from None

    if path.suffix.lower() == ".jsonl":
        entries = []
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                entries.append((f"line {number}", json.loads(line)))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}: line {number}: {error}") from None
        if not entries:
            raise ValueError(f"{path}: no conversations")
        return [
            _conversation(data, path, where, f"{path.stem}:{index}")
            for index, (where, data) in enumerate(entries, start=1)
        ]

    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"cannot read {path}: {error}") from None

    if isinstance(data, dict) and "conversations" in data:
        data = data["conversations"]
        if not isinstance(data, list) or not data:
            raise ValueError(f"{path}: 'conversations' must be a non-empty list")
        many = True
    else:
        many = isinstance(data, list) and bool(data) and not _is_message(data[0])

    if not many:
        return [_conversation(data, path, None, path.stem)]
    return [
        _conversation(item, path, f"conversation {index}", f"{path.stem}:{index}")
        for index, item in enumerate(data, start=1)
    ]


def _is_message(value: object) -> bool:
    return isinstance(value, dict) and ("role" in value or "content" in value)


def _conversation(
    data: object, path: Path, where: str | None, default_id: str
) -> Conversation:
    prefix = f"{path}: {where}" if where else str(path)
    conversation_id = default_id
    if isinstance(data, dict):
        if isinstance(data.get("id"), str | int):
            conversation_id = str(data["id"])
        data = data.get("messages")
    messages = parse_messages(data, path.parent, prefix)
    return Conversation(conversation_id, tuple(messages), str(path))


def parse_messages(data: object, base: Path, where: str) -> list[Message]:
    """Turn a chat-format list of messages into ``Message`` objects.

    Raises ``ValueError`` naming ``where`` and the message number.
    """
    if isinstance(data, dict):
        data = data.get("messages")
    if not isinstance(data, list) or not data:
        raise ValueError(f"{where}: expected a non-empty list of messages")

    messages = []
    for number, entry in enumerate(data):
        at = f"{where}: message {number}"
        if not isinstance(entry, dict) or not isinstance(entry.get("role"), str):
            raise ValueError(f"{at}: needs a string 'role'")
        content = entry.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        if not isinstance(content, list) or not content:
            raise ValueError(f"{at}: needs non-empty 'content'")
        items = tuple(_content_item(item, base, at) for item in content)
        messages.append(Message(entry["role"], items))
    return messages


def _content_item(item: object, base: Path, where: str) -> Content:
    if isinstance(item, str):
        return Text(item)
    if not isinstance(item, dict) or item.get("type") not in CONTENT_TYPES:
        raise ValueError(
            f"{where}: each item needs 'type' text, image, video, or audio"
        )

    kind = item["type"]
    if kind == "text":
        if not isinstance(item.get("text"), str):
            raise ValueError(f"{where}: text item needs 'text'")
        return Text(item["text"])

    value = item.get("path", item.get(kind))
    if not isinstance(value, str):
        raise ValueError(f"{where}: {kind} item needs 'path'")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    if not path.is_file():
        raise ValueError(f"{where}: {kind} file not found: {path}")
    return CONTENT_TYPES[kind](path)


# Helpers -----------------------------------------------------------------


ROLE_ORDER = {"system": 0, "user": 1, "assistant": 2}


def turn_labels(
    messages: Iterable[MessageTokens],
) -> dict[int, tuple[str, tuple[int, int, str]]]:
    """Turn label and sort key for each message index.

    A turn starts at each user message: ``user 1`` is the first user
    message, ``assistant 1`` an answer to it. Messages before the first user
    message are turn 0; a system prompt there is ``system``.
    """
    labels: dict[int, tuple[str, tuple[int, int, str]]] = {}
    number = 0
    for message in messages:
        if message.message_index is None:
            continue
        role = message.role or "?"
        if role == "user":
            number += 1
        label = "system" if role == "system" and number == 0 else f"{role} {number}"
        labels[message.message_index] = (label, (number, ROLE_ORDER.get(role, 3), role))
    return labels


def _percentile(ordered: Sequence[int], fraction: float) -> float:
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return float(ordered[low])
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _sum_kinds(messages: Iterable[MessageTokens]) -> dict[str, int]:
    totals = dict.fromkeys(TOKEN_KINDS, 0)
    for message in messages:
        for kind, tokens in message.by_kind.items():
            totals[kind] = totals.get(kind, 0) + tokens
    return totals


def _csv(columns: Sequence[str], rows: Iterable[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()
