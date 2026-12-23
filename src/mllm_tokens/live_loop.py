"""Per-request live loop of JoyAI-VL-Interaction.

JoyAI-VL-Interaction serves live video with a stateless loop
(``services/webinfer/live_adapter.py`` in its GitHub repository): every
second, one frame arrives and a fresh chat request goes to a vLLM server
with prefix caching. The request holds the system prompt and the current
*chunk*: each earlier second of the chunk as a user message (``<T.0
seconds>`` and the frame, resized to at most ``max_pixels``) followed by the
model's reply (``</silence>``, or ``</response>`` and a sentence). After
``chunk`` frames, a summary model (Qwen3-VL-4B) writes a text summary of the
chunk and the chunk starts again empty. Summaries go at the start of the
first user message under a ``[Video History]`` header; every
``compress_every`` summaries are compressed into one long-term memory block
(the last ``memory_window`` blocks are kept), which the requests include
only once the user has asked something. With ``async_lead`` frames the
summary is written in the background: the first chunk's last
``async_lead - 1`` frames carry over to the next chunk, and each later
summary enters the requests ``async_lead - 1`` seconds after its chunk
ends.

``live_timeline()`` simulates that loop and counts each request with the
model's processor. Frame, template, and reply-marker tokens are exact; the
summaries' and replies' lengths are inputs, as they depend on what the
summary model and the model write (defaults: the targets in the repository's
start script). With prefix caching, each request reuses the previous one
(its prompt and reply) while the chunk and the memory are unchanged, so
only the new second is computed; a new chunk or a new summary changes the
first user message, and everything after the system prompt is computed
again.
"""

import csv
import io
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from mllm_tokens.report import REPORT_SCHEMA_VERSION

# Defaults of services/webinfer/scripts/start_adapter.sh.
CHUNK = 100
COMPRESS_EVERY = 5
ASYNC_LEAD = 10
SUMMARY_TOKENS = 3000  # MID_TERM_TARGET_TOKEN_COUNT
MEMORY_TOKENS = 2000  # LONG_TERM_TARGET_TOKEN_COUNT, per compressed block
MEMORY_WINDOW = 15  # LONG_TERM_MEMORY_WINDOW blocks
REPLY_TOKENS = 256  # MAIN_MAX_TOKENS, the cap of a spoken reply
MAX_PIXELS = 262144  # AdapterConfig.max_pixels
BLOCK_SIZE = 16  # vLLM's default KV-cache block

SYSTEM_PROMPT = """You are a real-time video streaming assistant observing a continuous camera feed frame by frame. The last frame represents the current moment.
## Action Format
At every inference step you MUST choose exactly one of the following three actions:
**Stay silent** — output ONLY:
</silence>
Choose this when nothing noteworthy has changed in the scene, no user query is pending, or there is nothing useful to say.
**Speak** — output the token followed by a concise reply:
</response> Your reply here.
Choose this when you observe something worth reporting or a significant state change, or when you can answer a user question based on available evidence.

**Delegate** — when a question is too hard or error-prone to answer reliably yourself, speak a brief note that you're delegating, then hand the question to the background solver:
</response> Brief note that you're delegating. </delegation> <the question>"""  # noqa: E501
USER_QUERY_HEADER = "[User Query (IMPORTANT — follow this instruction)]"
VIDEO_HISTORY_HEADER = (
    "[Video History]\n"
    "The following are summaries of earlier video segments you can no longer see. "
    "Use them as background context, but always prioritize the current visual frames "
    "and the User Query below when making decisions.\n"
    "IMPORTANT: These summaries are written by an external system in a descriptive "
    "style. Do NOT imitate their writing style in your responses.\n"
)
SILENCE = "</silence>"
RESPONSE = "</response>"

ASSUMPTIONS = (
    "One frame per second (FRAME_SECONDS=1), each sent in its own request "
    "with one image resized to at most max_pixels, as live_adapter.py does.",
    "Summary and memory text are counted at the given lengths "
    "(summary_tokens per chunk summary, memory_tokens per long-term block): "
    "their content depends on the summary model. Spoken replies are counted "
    "at reply_tokens; silent seconds reply </silence>.",
    "The latest query is repeated after its turn leaves the chunk. Q&A "
    "history and the background solver (</delegation>) are omitted, as are "
    "the summary model's own requests.",
    "Prefix caching: a request reuses the previous request's prompt and reply "
    "when the chunk and memory are unchanged, rounded down to whole "
    "block_size blocks; otherwise only the system prompt.",
    "Text pieces are tokenized on their own, so a token can shift where they "
    "meet the template.",
)


@dataclass(frozen=True, slots=True)
class LiveRequest:
    """The request sent at second ``index``.

    ``prompt_tokens`` is its length; ``cached_tokens`` the part a prefix
    cache already holds from the previous request, so ``new_tokens`` are
    computed. ``memory_tokens`` is the summary and long-term memory text
    in it, ``frames`` the frames of the current chunk. ``event`` names what
    changed the start of the request: ``"chunk"`` (a new chunk),
    ``"summary"`` (a summary entered), or ``"compress"`` (summaries became
    one long-term block).
    """

    index: int
    chunk: int
    frames: int
    speaking: bool
    prompt_tokens: int
    cached_tokens: int
    memory_tokens: int
    reply_tokens: int
    kv_cache_bytes: int | None = None
    event: str | None = None
    over_context: bool = False

    @property
    def new_tokens(self) -> int:
        return self.prompt_tokens - self.cached_tokens


@dataclass(frozen=True, slots=True)
class LiveTimeline:
    model_id: str
    system_tokens: int
    frame_tokens: int
    requests: tuple[LiveRequest, ...]
    settings: dict[str, Any] = field(default_factory=dict)
    kv_cache_dtype: str = "bfloat16"
    max_position_embeddings: int | None = None
    assumptions: tuple[str, ...] = ASSUMPTIONS

    @property
    def peak_tokens(self) -> int:
        return max((r.prompt_tokens for r in self.requests), default=0)

    @property
    def prompt_tokens(self) -> int:
        """Prompt tokens over all requests."""
        return sum(r.prompt_tokens for r in self.requests)

    @property
    def new_tokens(self) -> int:
        """Prompt tokens computed over all requests, with prefix caching."""
        return sum(r.new_tokens for r in self.requests)

    @property
    def cache_hit_rate(self) -> float | None:
        total = self.prompt_tokens
        return None if not total else 1 - self.new_tokens / total

    @property
    def peak_kv_cache_bytes(self) -> int | None:
        """Largest prompt-plus-reply cache, including spoken replies."""
        return max(
            (r.kv_cache_bytes for r in self.requests if r.kv_cache_bytes is not None),
            default=None,
        )

    def first_over_context(self) -> LiveRequest | None:
        return next((r for r in self.requests if r.over_context), None)

    def to_dict(self) -> dict[str, Any]:
        peak = max(self.requests, key=lambda r: r.prompt_tokens, default=None)
        over = self.first_over_context()
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "report_type": "live",
            "model_id": self.model_id,
            "settings": self.settings,
            "kv_cache_dtype": self.kv_cache_dtype,
            "max_position_embeddings": self.max_position_embeddings,
            "system_tokens": self.system_tokens,
            "frame_tokens": self.frame_tokens,
            "summary": {
                "requests": len(self.requests),
                "peak_tokens": self.peak_tokens,
                "peak_at_second": peak.index if peak else None,
                "peak_kv_cache_bytes": self.peak_kv_cache_bytes,
                "prompt_tokens": self.prompt_tokens,
                "new_tokens": self.new_tokens,
                "cache_hit_rate": self.cache_hit_rate,
                "over_context_at_second": over.index if over else None,
            },
            "assumptions": list(self.assumptions),
            "requests": [
                asdict(r) | {"new_tokens": r.new_tokens} for r in self.requests
            ],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_csv(self) -> str:
        columns = (
            "index",
            "chunk",
            "frames",
            "speaking",
            "prompt_tokens",
            "cached_tokens",
            "new_tokens",
            "memory_tokens",
            "reply_tokens",
            "kv_cache_bytes",
            "event",
            "over_context",
        )
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for request in self.requests:
            writer.writerow(asdict(request) | {"new_tokens": request.new_tokens})
        return buffer.getvalue()

    def show(self, **options: Any) -> None:
        from mllm_tokens.display import print_live

        print_live(self, **options)


@dataclass(frozen=True, slots=True)
class LivePieces:
    """Token counts of the pieces a request is made of (see ``count_pieces``).

    ``first`` is a request with the system prompt and one silent frame;
    ``turn`` what one more second adds (the previous reply and the next
    frame), with the time marker ``<1.0 seconds>``. ``marker`` gives the
    tokens of a second's time marker, ``text`` of any text.
    """

    system: int
    first: int
    turn: int
    frame: int
    silence: int
    response: int
    history_header: int
    query_header: int
    tokenize: Any

    def marker(self, second: int) -> int:
        return self.tokenize(_marker(second))

    def text(self, value: str) -> int:
        return self.tokenize(value)


def count_pieces(
    analyzer: Any,
    frame_size: tuple[int, int],
    *,
    max_pixels: int = MAX_PIXELS,
    system_prompt: str = SYSTEM_PROMPT,
    workdir: str | Path | None = None,
) -> LivePieces:
    """Count the request pieces with the model's processor, on a synthetic
    frame of ``frame_size`` resized as the live adapter resizes it."""
    import tempfile

    from mllm_tokens.inputs import Image, Message, Text
    from mllm_tokens.sweep import make_image

    adapter = getattr(analyzer, "_adapter", analyzer)
    tokenizer = adapter.processor.tokenizer

    def tokenize(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    with tempfile.TemporaryDirectory(prefix="mllm-tokens-live-") as tmp:
        folder = Path(workdir) if workdir is not None else Path(tmp)
        width, height = resized_frame(frame_size, max_pixels)
        path = folder / f"frame_{width}x{height}.png"
        make_image(path, width, height)
        frame = Image(path)
        system = Message.system(Text(system_prompt))
        one = [system, Message.user(Text(_marker(0)), frame)]
        two = [
            *one,
            Message.assistant(Text(SILENCE)),
            Message.user(Text(_marker(1)), frame),
        ]
        first = analyzer.analyze(one)
        second = analyzer.analyze(two)
    by_message = first.tokens_by_message()
    return LivePieces(
        system=by_message[0].tokens,
        first=first.total_tokens,
        turn=second.total_tokens - first.total_tokens,
        frame=first.image_tokens,
        silence=tokenize(SILENCE),
        response=tokenize(RESPONSE + " "),
        history_header=tokenize(VIDEO_HISTORY_HEADER),
        query_header=tokenize(USER_QUERY_HEADER + "\n"),
        tokenize=tokenize,
    )


def resized_frame(size: tuple[int, int], max_pixels: int) -> tuple[int, int]:
    """The frame size live_adapter.py sends (``_resize_image_if_needed``)."""
    width, height = size
    if max_pixels <= 0 or width * height <= max_pixels:
        return width, height
    scale = (max_pixels / (width * height)) ** 0.5
    return max(1, int(width * scale)), max(1, int(height * scale))


def simulate_live(
    pieces: LivePieces,
    seconds: int,
    *,
    chunk: int = CHUNK,
    compress_every: int = COMPRESS_EVERY,
    async_lead: int = ASYNC_LEAD,
    summary_tokens: int = SUMMARY_TOKENS,
    memory_tokens: int = MEMORY_TOKENS,
    memory_window: int = MEMORY_WINDOW,
    reply_tokens: int = REPLY_TOKENS,
    speak: Sequence[tuple[float, float]] = (),
    text: Mapping[int, str] | None = None,
    block_size: int = BLOCK_SIZE,
    kv_cache_bytes: Any = None,
    max_position_embeddings: int | None = None,
) -> list[LiveRequest]:
    """The requests of a ``seconds``-long stream, following live_adapter.py's
    chunk, summary, and memory state (see the module docstring)."""
    if seconds < 1:
        raise ValueError("seconds must be positive")
    if min(summary_tokens, memory_tokens, memory_window, reply_tokens) < 0:
        raise ValueError("token counts and memory_window must be non-negative")
    if chunk < 1 or compress_every < 1 or block_size < 1:
        raise ValueError("chunk, compress_every, and block_size must be at least 1")
    if async_lead < 0 or async_lead > chunk:
        raise ValueError("async_lead must be between 0 and chunk")
    if any(
        not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end)
        for start, end in speak
    ):
        raise ValueError("invalid speaking range")
    texts = dict(text or {})
    for index in texts:
        if type(index) is not int or not 0 <= index < seconds:
            raise ValueError(
                f"text at second {index!r} requires an index from 0 to {seconds - 1}"
            )
    first_target = chunk - async_lead + 1 if async_lead else chunk

    turns: list[tuple[int, bool, str | None]] = []  # (second, speaking, query)
    summaries = 0  # mid-term summaries in the requests
    blocks = 0  # total number of long-term blocks written
    pending: list[int] = []  # turn counts by which async summaries enter
    segment, target = 0, first_target
    query = None
    query_at = None
    chunk_index = 0
    turn_count = 0
    previous: tuple[Any, int, int] | None = None  # (start key, prompt, reply)
    requests = []
    # Each marker occurs in many successive prompts within a chunk.
    markers = [pieces.marker(i) for i in range(max(seconds, 2))]

    def commit(upto: int) -> str | None:
        nonlocal summaries, blocks
        event = None
        while pending and pending[0] <= upto:
            pending.pop(0)
            summaries += 1
            event = "summary"
            if summaries >= compress_every:
                summaries, blocks = 0, blocks + 1
                event = "compress"
        return event

    for second in range(seconds):
        asked = texts.get(second)
        if asked:
            query, query_at = asked, second
        event = commit(turn_count)
        if len(turns) >= chunk:
            if async_lead:
                turns = turns[len(turns) - segment :] if segment else []
            else:
                pending.append(turn_count)
                event = commit(turn_count) or event
                turns = []
            chunk_index += 1
            event = event or "chunk"
        speaking = any(start <= second < end for start, end in speak)
        turns.append((second, speaking, asked))
        turn_count += 1
        segment += 1

        memory = 0
        prefix = 0
        visible = min(memory_window, blocks) if query else 0
        if summaries or visible:
            memory = summaries * summary_tokens + visible * memory_tokens
            entries = summaries + visible
            # "<0.0 seconds ~ 99.0 seconds>\n" per entry, "\n\n" between.
            range_marker = pieces.text("<0.0 seconds ~ 99.0 seconds>\n")
            prefix = memory + pieces.history_header + entries * (range_marker + 1)
        repeat_query = query_at is not None and query_at < turns[0][0]
        if repeat_query:
            prefix += pieces.query_header + pieces.text(query) + 1

        prompt = pieces.first + prefix + markers[turns[0][0]] - markers[0]
        for position, (at, _, sent) in enumerate(turns):
            if position:
                prompt += pieces.turn + markers[at] - markers[1]
                if turns[position - 1][1]:  # the reply before it was spoken
                    prompt += pieces.response + reply_tokens - pieces.silence
            if sent:
                prompt += pieces.query_header + pieces.text(sent)
        reply = (pieces.response + reply_tokens if speaking else pieces.silence) + 1

        # The first user message: which chunk start and which memory.
        # A rotating memory window may replace text without changing its size.
        start_key = (
            chunk_index,
            summaries,
            blocks if visible else 0,
            query if repeat_query else None,
        )
        if previous is None:
            cached = 0  # a new session: nothing cached yet
        elif previous[0] == start_key:
            cached = min(prompt, previous[1] + previous[2])
        else:
            cached = pieces.system
        cached -= cached % block_size
        previous = (start_key, prompt, reply)

        kv = kv_cache_bytes(prompt + reply) if kv_cache_bytes else None
        requests.append(
            LiveRequest(
                index=second,
                chunk=chunk_index,
                frames=len(turns),
                speaking=speaking,
                prompt_tokens=prompt,
                cached_tokens=cached,
                memory_tokens=memory,
                reply_tokens=reply,
                kv_cache_bytes=kv,
                event=event,
                over_context=bool(
                    max_position_embeddings and prompt + reply > max_position_embeddings
                ),
            )
        )
        if async_lead and segment >= target:
            pending.append(turn_count + async_lead - 1)
            segment, target = 0, chunk
    return requests


def live_timeline(
    model: Any,
    *,
    seconds: float | None = None,
    media: str | Path | None = None,
    frame_size: tuple[int, int] = (1280, 720),
    max_pixels: int = MAX_PIXELS,
    chunk: int = CHUNK,
    compress_every: int = COMPRESS_EVERY,
    async_lead: int = ASYNC_LEAD,
    summary_tokens: int = SUMMARY_TOKENS,
    memory_tokens: int = MEMORY_TOKENS,
    memory_window: int = MEMORY_WINDOW,
    reply_tokens: int = REPLY_TOKENS,
    speak: Sequence[tuple[float, float]] = (),
    text: Mapping[int, str] | None = None,
    block_size: int = BLOCK_SIZE,
    system_prompt: str = SYSTEM_PROMPT,
    kv_cache_dtype: str = "bfloat16",
) -> LiveTimeline:
    """Timeline of JoyAI-VL-Interaction's live requests, one per second.

    ``model`` is an ``Analyzer`` for a Qwen3-VL-family model (JoyAI is built
    on Qwen3-VL-8B) or its model ID. The stream is ``media`` (a video: its
    length and frame size) or ``seconds`` of frames of ``frame_size``.
    """
    from mllm_tokens.adapters.qwen3vl import Qwen3VLAdapter

    if isinstance(model, str):
        from mllm_tokens.analyzer import Analyzer

        model = Analyzer.from_pretrained(model)
    adapter = getattr(model, "_adapter", model)
    if not isinstance(adapter, Qwen3VLAdapter):
        name = getattr(adapter, "model_id", type(adapter).__name__)
        raise ValueError(
            "the live request loop is JoyAI-VL-Interaction's and needs a "
            f"Qwen3-VL-family model, not {name}"
        )
    if media is not None:
        from mllm_tokens.media import probe_media

        properties = probe_media(Path(media), "video")
        if "probe_error" in properties or not properties.get("width"):
            raise ValueError(f"{media}: not a readable video file")
        frame_size = (properties["width"], properties["height"])
        seconds = properties.get("duration_seconds")
    if not seconds or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("give seconds or a video with a known duration")
    if min(*frame_size, max_pixels) < 1:
        raise ValueError("frame dimensions and max_pixels must be positive")
    count = math.ceil(seconds)

    pieces = count_pieces(
        model, frame_size, max_pixels=max_pixels, system_prompt=system_prompt
    )
    max_positions = getattr(adapter._kv_cache_config(), "max_position_embeddings", None)
    requests = simulate_live(
        pieces,
        count,
        chunk=chunk,
        compress_every=compress_every,
        async_lead=async_lead,
        summary_tokens=summary_tokens,
        memory_tokens=memory_tokens,
        memory_window=memory_window,
        reply_tokens=reply_tokens,
        speak=speak,
        text=text,
        block_size=block_size,
        kv_cache_bytes=lambda tokens: model.kv_cache_bytes(tokens, kv_cache_dtype),
        max_position_embeddings=max_positions,
    )
    settings = {
        "seconds": count,
        "media": str(media) if media is not None else None,
        "frame_size": list(frame_size),
        "sent_frame_size": list(resized_frame(frame_size, max_pixels)),
        "max_pixels": max_pixels,
        "chunk": chunk,
        "compress_every": compress_every,
        "async_lead": async_lead,
        "summary_tokens": summary_tokens,
        "memory_tokens": memory_tokens,
        "memory_window": memory_window,
        "reply_tokens": reply_tokens,
        "speak": [list(r) for r in speak],
        "text": {str(k): v for k, v in (text or {}).items()},
        "block_size": block_size,
    }
    return LiveTimeline(
        model_id=adapter.model_id,
        system_tokens=pieces.system,
        frame_tokens=pieces.frame,
        requests=tuple(requests),
        settings=settings,
        kv_cache_dtype=kv_cache_dtype,
        max_position_embeddings=max_positions,
    )


def _marker(second: int) -> str:
    """The time marker of a frame (live_adapter.py ``_time_range_for_frame``)."""
    return f"<{float(second):.1f} seconds>"
