"""Command-line interface: ``mllm-tokens analyze``, ``compare``, ``conversations``,
``turns``, ``stream``, and ``sweep``.

Content is given as positional arguments in conversation order. Each argument
is ``image:PATH``, ``video:PATH``, ``audio:PATH``, ``text:TEXT``, a path to an
existing file whose extension identifies the modality, or otherwise text.
The arguments ``system:``, ``user:``, and ``assistant:`` start a new message
with that role; content before the first of them is a user message. A whole
conversation can instead be read from a JSON file with ``--messages``.
"""

import json
import math
from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from mllm_tokens.display import format_bytes
from mllm_tokens.inputs import Audio, Image, Message, Text, Video
from mllm_tokens.report import REPORT_SCHEMA_VERSION, TOKEN_KINDS, TokenReport

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus"}
MEDIA_SUFFIXES = IMAGE_SUFFIXES | VIDEO_SUFFIXES | AUDIO_SUFFIXES
PREFIXES = {"text": Text, "image": Image, "video": Video, "audio": Audio}
ROLE_MARKERS = {"system:": "system", "user:": "user", "assistant:": "assistant"}


class AnalyzeFormat(StrEnum):
    table = "table"
    json = "json"
    html = "html"
    spans_csv = "spans-csv"
    segments_csv = "segments-csv"
    messages_csv = "messages-csv"


class CompareFormat(StrEnum):
    table = "table"
    json = "json"
    csv = "csv"


class SweepFormat(StrEnum):
    table = "table"
    json = "json"
    csv = "csv"
    html = "html"


class ConversationsFormat(StrEnum):
    table = "table"
    json = "json"
    csv = "csv"
    messages_csv = "messages-csv"
    html = "html"


class TurnsFormat(StrEnum):
    table = "table"
    json = "json"
    csv = "csv"
    html = "html"


class LiveFormat(StrEnum):
    table = "table"
    json = "json"
    csv = "csv"


class WindowArg(StrEnum):
    off = "off"
    basic = "basic"
    context = "context"


class MemoryFormat(StrEnum):
    table = "table"
    json = "json"


class PlanFormat(StrEnum):
    table = "table"
    json = "json"
    html = "html"


class FitFormat(StrEnum):
    table = "table"
    json = "json"


class SweepModalityArg(StrEnum):
    image = "image"
    video = "video"
    audio = "audio"


app = typer.Typer(
    help="Token accounting for multimodal language models.",
    no_args_is_help=True,
    add_completion=False,
)

ContentArg = Annotated[
    list[str] | None,
    typer.Argument(
        help=(
            "Content in conversation order: image:PATH, video:PATH, audio:PATH, "
            "text:TEXT, a media file path (modality from its extension), or text. "
            "system:, user:, and assistant: start a new message."
        ),
        show_default=False,
    ),
]
MessagesOpt = Annotated[
    Path | None,
    typer.Option(
        "--messages",
        help=(
            "Read the conversation from a JSON file: a list of "
            '{"role": ..., "content": TEXT or [{"type": "text", "text": ...}, '
            '{"type": "image", "path": ...}, ...]}. Relative media paths are '
            "resolved against the file's directory."
        ),
        exists=True,
        dir_okay=False,
    ),
]
SystemOpt = Annotated[str | None, typer.Option("--system", help="System prompt text.")]
RemoteCodeOpt = Annotated[
    bool,
    typer.Option(
        "--trust-remote-code",
        help="Allow processors that run code from the model repository.",
    ),
]
NumFramesOpt = Annotated[
    int | None,
    typer.Option(
        "--num-frames",
        min=1,
        help="Video: request N frames, subject to processor limits.",
    ),
]
VideoFpsOpt = Annotated[
    float | None,
    typer.Option(
        "--video-fps",
        min=0.001,
        help="Video: sample N frames per second instead of the model's default "
        "(not Gemma 4).",
    ),
]
SoundtrackOpt = Annotated[
    bool,
    typer.Option(
        "--soundtrack",
        help="Video: count each video's audio track too, interleaved with its "
        "frames (Qwen3-Omni, LFM3-Omni, WeMM-Video, MiniCPM-o).",
    ),
]
FrameCapOpt = Annotated[
    bool,
    typer.Option(
        "--frame-cap/--no-frame-cap",
        help="Qwen3-VL, Qwen3.5, Qwen4: cap each video frame's resolution as "
        "qwen-vl-utils does (default on).",
    ),
]
MinPixelsOpt = Annotated[
    int | None,
    typer.Option(
        "--min-pixels",
        min=1,
        help="Images: resize to at least N pixels (Qwen family; default: the "
        "processor's).",
    ),
]
MaxPixelsOpt = Annotated[
    int | None,
    typer.Option(
        "--max-pixels",
        min=1,
        help="Images: resize to at most N pixels (Qwen family; default: the "
        "processor's).",
    ),
]
MaxSlicesOpt = Annotated[
    int | None,
    typer.Option(
        "--max-slice-nums",
        min=1,
        help="MiniCPM-o: most slices per image (processor default 9; 1: none).",
    ),
]
GpuMarginOpt = Annotated[
    str | None,
    typer.Option(
        "--gpu-margin",
        help="Set aside this much extra GPU memory, e.g. 512MiB (default none).",
    ),
]
WeightsDtypeOpt = Annotated[
    str | None,
    typer.Option(
        "--weights-dtype",
        help="Count floating-point weights at this dtype (bfloat16, float16, "
        "float32, float8) instead of the checkpoint's.",
    ),
]
DtypeOpt = Annotated[
    str, typer.Option("--kv-dtype", help="KV-cache dtype for the estimate.")
]
GenerationOpt = Annotated[
    bool,
    typer.Option(
        "--generation-prompt/--no-generation-prompt",
        help="Append the assistant generation prompt.",
    ),
]
OutputOpt = Annotated[
    Path | None,
    typer.Option(
        "--output", "-o", help="Write to this file instead of standard output."
    ),
]


@app.command()
def analyze(
    model: Annotated[str, typer.Argument(help="Hugging Face model ID or path.")],
    content: ContentArg = None,
    system: SystemOpt = None,
    messages_file: MessagesOpt = None,
    output_format: Annotated[
        AnalyzeFormat | None,
        typer.Option(
            "--format",
            "-f",
            help="Output format. Defaults to the --output suffix, else table.",
        ),
    ] = None,
    output: OutputOpt = None,
    trust_remote_code: RemoteCodeOpt = False,
    max_slice_nums: MaxSlicesOpt = None,
    num_frames: NumFramesOpt = None,
    video_fps: VideoFpsOpt = None,
    soundtrack: SoundtrackOpt = False,
    frame_cap: FrameCapOpt = True,
    min_pixels: MinPixelsOpt = None,
    max_pixels: MaxPixelsOpt = None,
    kv_dtype: DtypeOpt = "bfloat16",
    generation_prompt: GenerationOpt = True,
    show_template: Annotated[
        bool,
        typer.Option("--show-template", help="Table format: list template spans."),
    ] = False,
    embed_media: Annotated[
        bool,
        typer.Option(
            "--embed-media", help="HTML format: embed image thumbnails in the file."
        ),
    ] = False,
) -> None:
    """Analyze one conversation with one model."""
    messages = build_messages(content, system, messages_file)
    report = _load_and_analyze(
        model,
        messages,
        trust_remote_code,
        kv_dtype,
        generation_prompt,
        _options(
            max_slice_nums,
            num_frames,
            video_fps,
            soundtrack,
            frame_cap,
            min_pixels,
            max_pixels,
        ),
    )
    fmt = output_format or _format_from_suffix(output) or AnalyzeFormat.table

    if fmt is AnalyzeFormat.table:
        _print_table_report(report, output, show_template=show_template)
        return

    renderers = {
        AnalyzeFormat.json: report.to_json,
        AnalyzeFormat.html: lambda: report.to_html(embed_media=embed_media),
        AnalyzeFormat.spans_csv: report.spans_csv,
        AnalyzeFormat.segments_csv: report.segments_csv,
        AnalyzeFormat.messages_csv: report.messages_csv,
    }
    _emit(renderers[fmt](), output)


@app.command()
def compare(
    models: Annotated[
        list[str],
        typer.Option("--model", "-m", help="Model to compare; repeat for each model."),
    ],
    content: ContentArg = None,
    system: SystemOpt = None,
    messages_file: MessagesOpt = None,
    output_format: Annotated[
        CompareFormat, typer.Option("--format", "-f", help="Output format.")
    ] = CompareFormat.table,
    output: OutputOpt = None,
    trust_remote_code: RemoteCodeOpt = False,
    max_slice_nums: MaxSlicesOpt = None,
    num_frames: NumFramesOpt = None,
    video_fps: VideoFpsOpt = None,
    soundtrack: SoundtrackOpt = False,
    frame_cap: FrameCapOpt = True,
    min_pixels: MinPixelsOpt = None,
    max_pixels: MaxPixelsOpt = None,
    kv_dtype: DtypeOpt = "bfloat16",
    generation_prompt: GenerationOpt = True,
) -> None:
    """Analyze the same conversation with several models.

    A model that fails (unsupported modality, download error) is reported as
    an error row; the others are still compared.
    """
    if len(models) < 2:
        raise typer.BadParameter("give at least two --model options", param_hint="-m")

    messages = build_messages(content, system, messages_file)
    results: list[tuple[str, TokenReport | str]] = []
    for model in models:
        try:
            report = _load_and_analyze(
                model,
                messages,
                trust_remote_code,
                kv_dtype,
                generation_prompt,
                _options(
                    max_slice_nums,
                    num_frames,
                    video_fps,
                    soundtrack,
                    frame_cap,
                    min_pixels,
                    max_pixels,
                ),
            )
        except Exception as error:  # noqa: BLE001 - shown per model, run continues
            results.append((model, f"{type(error).__name__}: {error}"))
        else:
            results.append((model, report))

    rows = comparison_rows(results)
    if output_format is CompareFormat.json:
        _emit(json.dumps(rows, indent=2, ensure_ascii=False), output)
    elif output_format is CompareFormat.csv:
        _emit(_rows_csv(rows), output)
    else:
        _print_comparison(results, rows, output)

    if all(row["error"] for row in rows):
        raise typer.Exit(code=1)


@app.command()
def conversations(
    model: Annotated[str, typer.Argument(help="Hugging Face model ID or path.")],
    paths: Annotated[
        list[Path],
        typer.Argument(
            help=(
                "Conversation files: .jsonl (one conversation per line), .json "
                "(one conversation or a list of them), or directories of them."
            ),
            show_default=False,
        ),
    ],
    output_format: Annotated[
        ConversationsFormat | None,
        typer.Option(
            "--format",
            "-f",
            help="Output format. Defaults to the --output suffix, else table.",
        ),
    ] = None,
    output: OutputOpt = None,
    top: Annotated[
        int,
        typer.Option(
            "--top",
            min=0,
            help="Table format: show the N largest conversations (0 for all).",
        ),
    ] = 20,
    block_size: Annotated[
        int,
        typer.Option(
            "--block-size",
            min=1,
            help="Prefix cache: reuse whole blocks of N tokens (vLLM: 16).",
        ),
    ] = 1,
    trust_remote_code: RemoteCodeOpt = False,
    max_slice_nums: MaxSlicesOpt = None,
    num_frames: NumFramesOpt = None,
    video_fps: VideoFpsOpt = None,
    soundtrack: SoundtrackOpt = False,
    frame_cap: FrameCapOpt = True,
    min_pixels: MinPixelsOpt = None,
    max_pixels: MaxPixelsOpt = None,
    kv_dtype: DtypeOpt = "bfloat16",
    generation_prompt: GenerationOpt = True,
) -> None:
    """Statistics across many conversations and per message inside each one.

    Each conversation is analysed separately with one model. A conversation
    that fails is reported as an error; the others are still analysed. The
    prefix-cache rows show how much of each prompt a server with prefix
    caching reuses from earlier conversations.
    """
    from mllm_tokens.analyzer import Analyzer
    from mllm_tokens.conversations import analyze_conversations, load_conversations

    try:
        items = load_conversations(*paths)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None

    analyzer = Analyzer.from_pretrained(
        model,
        trust_remote_code=trust_remote_code,
        **_load_options(
            max_slice_nums,
            num_frames,
            video_fps,
            soundtrack,
            frame_cap,
            min_pixels,
            max_pixels,
        ),
    )
    total = len(items)
    done = 0

    def progress(stats) -> None:
        nonlocal done
        done += 1
        status = "error" if stats.error else f"{stats.total_tokens:,} tokens"
        typer.echo(f"[{done}/{total}] {stats.conversation_id}: {status}", err=True)

    report = analyze_conversations(
        analyzer,
        items,
        add_generation_prompt=generation_prompt,
        kv_cache_dtype=kv_dtype,
        on_conversation=progress,
        block_size=block_size,
    )
    report = replace(report, model_id=model)

    suffix = output.suffix.lower() if output else ""
    fmt = output_format or {
        ".json": ConversationsFormat.json,
        ".csv": ConversationsFormat.csv,
        ".html": ConversationsFormat.html,
        ".htm": ConversationsFormat.html,
    }.get(suffix, ConversationsFormat.table)
    if fmt is ConversationsFormat.table:
        console = _file_console(output) if output else Console()
        try:
            report.show(console=console, top=top)
        finally:
            if output:
                console.file.close()
                typer.echo(f"Wrote {output}", err=True)
    else:
        renderers = {
            ConversationsFormat.json: report.to_json,
            ConversationsFormat.csv: report.conversations_csv,
            ConversationsFormat.messages_csv: report.messages_csv,
            ConversationsFormat.html: report.to_html,
        }
        _emit(renderers[fmt](), output)

    if not report.analysed():
        raise typer.Exit(code=1)


@app.command()
def turns(
    model: Annotated[str, typer.Argument(help="Hugging Face model ID or path.")],
    content: ContentArg = None,
    system: SystemOpt = None,
    messages_file: MessagesOpt = None,
    output_format: Annotated[
        TurnsFormat | None,
        typer.Option(
            "--format",
            "-f",
            help="Output format. Defaults to the --output suffix, else table.",
        ),
    ] = None,
    output: OutputOpt = None,
    trust_remote_code: RemoteCodeOpt = False,
    max_slice_nums: MaxSlicesOpt = None,
    num_frames: NumFramesOpt = None,
    video_fps: VideoFpsOpt = None,
    soundtrack: SoundtrackOpt = False,
    frame_cap: FrameCapOpt = True,
    min_pixels: MinPixelsOpt = None,
    max_pixels: MaxPixelsOpt = None,
    kv_dtype: DtypeOpt = "bfloat16",
) -> None:
    """Show how the context and KV cache grow message by message.

    Each step processes the conversation up to one message and compares its
    tokens with the previous step: how many a server can keep in the cache,
    and how many it prefills or generates.
    """
    from mllm_tokens.analyzer import Analyzer
    from mllm_tokens.turns import analyze_turns, step_indices

    messages = build_messages(content, system, messages_file)
    analyzer = Analyzer.from_pretrained(
        model,
        trust_remote_code=trust_remote_code,
        **_load_options(
            max_slice_nums,
            num_frames,
            video_fps,
            soundtrack,
            frame_cap,
            min_pixels,
            max_pixels,
        ),
    )
    count = len(step_indices(messages))
    done = 0

    def progress(step) -> None:
        nonlocal done
        done += 1
        status = "error" if step.error else f"{step.total_tokens:,} tokens"
        typer.echo(
            f"[{done}/{count}] message {step.message_index} ({step.role}): {status}",
            err=True,
        )

    growth = analyze_turns(
        analyzer, messages, kv_cache_dtype=kv_dtype, on_step=progress
    )
    growth = replace(growth, model_id=model)

    suffix = output.suffix.lower() if output else ""
    fmt = output_format or {
        ".json": TurnsFormat.json,
        ".csv": TurnsFormat.csv,
        ".html": TurnsFormat.html,
        ".htm": TurnsFormat.html,
    }.get(suffix, TurnsFormat.table)
    if fmt is TurnsFormat.table:
        console = _file_console(output) if output else Console()
        try:
            growth.show(console=console)
        finally:
            if output:
                console.file.close()
                typer.echo(f"Wrote {output}", err=True)
    else:
        renderers = {
            TurnsFormat.json: growth.to_json,
            TurnsFormat.csv: growth.to_csv,
            TurnsFormat.html: growth.to_html,
        }
        _emit(renderers[fmt](), output)

    if not growth.analysed():
        raise typer.Exit(code=1)


@app.command()
def stream(
    model: Annotated[
        str,
        typer.Argument(
            help="MiniCPM-o 4.5 (or Sage-Interaction, built on it) model ID or path."
        ),
    ] = "openbmb/MiniCPM-o-4_5",
    media: Annotated[
        Path | None,
        typer.Option(
            "--media",
            help="Video (with its audio track, if any) or audio file to stream.",
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    seconds: Annotated[
        float | None,
        typer.Option("--seconds", min=0, help="Stream length without --media."),
    ] = None,
    no_video: Annotated[
        bool, typer.Option("--no-video", help="Without --media: audio only.")
    ] = False,
    no_audio: Annotated[
        bool, typer.Option("--no-audio", help="Without --media: frames only.")
    ] = False,
    frame_size: Annotated[
        str, typer.Option("--frame-size", help="Without --media: WIDTHxHEIGHT.")
    ] = "1280x720",
    max_slice_nums: Annotated[
        int,
        typer.Option("--max-slice-nums", min=1, help="HD slicing per frame (1: off)."),
    ] = 1,
    system: Annotated[
        str, typer.Option("--system", help="Duplex system prompt.")
    ] = "Streaming Omni Conversation.",
    ref_seconds: Annotated[
        float | None,
        typer.Option(
            "--ref-seconds",
            min=0,
            help="Length of a reference voice in the system prompt.",
        ),
    ] = None,
    window: Annotated[
        WindowArg, typer.Option("--window", help="Sliding window mode.")
    ] = WindowArg.off,
    high: Annotated[
        int, typer.Option("--high", min=1, help="basic: high watermark (tokens).")
    ] = 8000,
    low: Annotated[
        int, typer.Option("--low", min=0, help="basic: low watermark (tokens).")
    ] = 6000,
    max_units: Annotated[
        int, typer.Option("--max-units", min=1, help="context: units kept.")
    ] = 24,
    speak: Annotated[
        list[str] | None,
        typer.Option(
            "--speak",
            help="START-END seconds in which the model speaks; repeat for more.",
        ),
    ] = None,
    text: Annotated[
        list[str] | None,
        typer.Option(
            "--text",
            help="SECOND:TEXT sent to the model in that second; repeat for more.",
        ),
    ] = None,
    output_format: Annotated[
        TurnsFormat | None,
        typer.Option(
            "--format",
            "-f",
            help="Output format. Defaults to the --output suffix, else table.",
        ),
    ] = None,
    output: OutputOpt = None,
    rows: Annotated[
        int, typer.Option("--rows", min=4, help="Table format: units to list.")
    ] = 24,
    kv_dtype: DtypeOpt = "bfloat16",
) -> None:
    """Simulate MiniCPM-o 4.5's full-duplex streaming KV cache, second by second.

    Each second is one unit: its frame(s), its audio, and the tokens the
    model generates (listening, or speaking in the --speak ranges), plus any
    --text sent in it. Shows
    the cache over time with the chosen sliding window. Downloads and runs
    the model's processor code (trust remote code); no weights.
    """
    from mllm_tokens.streaming import duplex_timeline, parse_ranges, parse_texts
    from mllm_tokens.sweep import parse_size

    try:
        size = parse_size(frame_size)
        ranges = parse_ranges(speak or [])
        texts = parse_texts(text or [])
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None
    text_only = no_video and no_audio and texts
    if media is None and not seconds and not text_only:
        raise typer.BadParameter("give --media or --seconds")
    try:
        timeline = duplex_timeline(
            model,
            seconds=seconds,
            media=media,
            video=not no_video,
            audio=not no_audio,
            frame_size=size,
            max_slice_nums=max_slice_nums,
            system_prompt=system,
            ref_audio_seconds=ref_seconds,
            window=window.value,
            high_tokens=high,
            low_tokens=low,
            max_units=max_units,
            speak=ranges,
            text=texts,
            kv_cache_dtype=kv_dtype,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None
    _emit_stream(timeline, output, output_format, rows)


@app.command("stream-trace")
def stream_trace(
    trace: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    cache_model: Annotated[
        str | None, typer.Option("--cache-model", help="Apply this model's KV layout.")
    ] = None,
    trust_remote_code: RemoteCodeOpt = False,
    output_format: Annotated[TurnsFormat | None, typer.Option("--format", "-f")] = None,
    output: OutputOpt = None,
    rows: Annotated[int, typer.Option("--rows", min=4)] = 24,
) -> None:
    """Replay JSON token counts with separate language and audio outputs."""
    from mllm_tokens.streaming import replay_stream

    try:
        data = json.loads(trace.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("the trace must be a JSON object")
        timeline = replay_stream(**data)
        if cache_model:
            from mllm_tokens.analyzer import Analyzer

            if (
                cache_model != timeline.model_id
                or timeline.kv_cache_bytes_per_token is not None
            ):
                raise ValueError(
                    "--cache-model must match model_id and excludes a fixed stride"
                )
            timeline = timeline.with_cache(
                Analyzer.from_pretrained(
                    cache_model, trust_remote_code=trust_remote_code
                )
            )
    except (OSError, ValueError, TypeError) as error:
        raise typer.BadParameter(str(error)) from None
    _emit_stream(timeline, output, output_format, rows)


def _emit_stream(timeline, output, output_format, rows):
    suffix = output.suffix.lower() if output else ""
    fmt = output_format or {
        ".json": TurnsFormat.json,
        ".csv": TurnsFormat.csv,
        ".html": TurnsFormat.html,
        ".htm": TurnsFormat.html,
    }.get(suffix, TurnsFormat.table)
    if fmt is TurnsFormat.table:
        console = _file_console(output) if output else Console()
        try:
            timeline.show(console=console, rows=rows)
        finally:
            if output:
                console.file.close()
                typer.echo(f"Wrote {output}", err=True)
    else:
        renderers = {
            TurnsFormat.json: timeline.to_json,
            TurnsFormat.csv: timeline.to_csv,
            TurnsFormat.html: timeline.to_html,
        }
        _emit(renderers[fmt](), output)


@app.command()
def live(
    model: Annotated[
        str,
        typer.Argument(help="JoyAI-VL-Interaction (or a Qwen3-VL-family) model."),
    ] = "jdopensource/JoyAI-VL-Interaction",
    media: Annotated[
        Path | None,
        typer.Option(
            "--media",
            help="Video to stream (its length and frame size).",
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    seconds: Annotated[
        float | None,
        typer.Option("--seconds", min=0, help="Stream length without --media."),
    ] = None,
    frame_size: Annotated[
        str, typer.Option("--frame-size", help="Without --media: WIDTHxHEIGHT.")
    ] = "1280x720",
    frame_pixels: Annotated[
        int,
        typer.Option(
            "--frame-pixels",
            min=1,
            help="Frames are resized to at most N pixels.",
        ),
    ] = 262144,
    chunk: Annotated[
        int, typer.Option("--chunk", min=1, help="Frames per chunk (CHUNK).")
    ] = 100,
    compress_every: Annotated[
        int,
        typer.Option(
            "--compress-every",
            min=1,
            help="Summaries per long-term memory block (COMPRESS_EVERY_N_CHUNKS).",
        ),
    ] = 5,
    async_lead: Annotated[
        int,
        typer.Option(
            "--async-lead",
            min=0,
            help="Background summary lead in frames "
            "(ASYNC_SUMMARY_LEAD_FRAMES; 0: off).",
        ),
    ] = 10,
    summary_tokens: Annotated[
        int, typer.Option("--summary-tokens", min=0, help="Tokens of a chunk summary.")
    ] = 3000,
    memory_tokens: Annotated[
        int,
        typer.Option(
            "--memory-tokens", min=0, help="Tokens of a long-term memory block."
        ),
    ] = 2000,
    memory_window: Annotated[
        int,
        typer.Option("--memory-window", min=0, help="Long-term memory blocks kept."),
    ] = 15,
    reply_tokens: Annotated[
        int, typer.Option("--reply-tokens", min=0, help="Tokens of a spoken reply.")
    ] = 256,
    speak: Annotated[
        list[str] | None,
        typer.Option("--speak", help="START-END seconds in which the model speaks."),
    ] = None,
    text: Annotated[
        list[str] | None,
        typer.Option("--text", help="SECOND:TEXT, a user query sent in that second."),
    ] = None,
    block_size: Annotated[
        int, typer.Option("--block-size", min=1, help="Prefix-cache block size.")
    ] = 16,
    output_format: Annotated[
        LiveFormat | None,
        typer.Option(
            "--format",
            "-f",
            help="Output format. Defaults to the --output suffix, else table.",
        ),
    ] = None,
    output: OutputOpt = None,
    kv_dtype: DtypeOpt = "bfloat16",
) -> None:
    """Simulate JoyAI-VL-Interaction's live loop: one fresh request per second.

    Each request holds the system prompt, the current chunk's frames and
    replies, and the summaries of earlier chunks; prefix caching reuses the
    previous request until the chunk or the memory changes. Summary and
    reply lengths are inputs; the rest is counted with the processor.
    """
    from mllm_tokens.live_loop import live_timeline
    from mllm_tokens.streaming import parse_ranges, parse_texts
    from mllm_tokens.sweep import parse_size

    try:
        size = parse_size(frame_size)
        ranges = parse_ranges(speak or [])
        texts = parse_texts(text or [])
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None
    if media is None and not seconds:
        raise typer.BadParameter("give --media or --seconds")
    try:
        timeline = live_timeline(
            model,
            seconds=seconds,
            media=media,
            frame_size=size,
            max_pixels=frame_pixels,
            chunk=chunk,
            compress_every=compress_every,
            async_lead=async_lead,
            summary_tokens=summary_tokens,
            memory_tokens=memory_tokens,
            memory_window=memory_window,
            reply_tokens=reply_tokens,
            speak=ranges,
            text=texts,
            block_size=block_size,
            kv_cache_dtype=kv_dtype,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None

    suffix = output.suffix.lower() if output else ""
    fmt = output_format or {".json": LiveFormat.json, ".csv": LiveFormat.csv}.get(
        suffix, LiveFormat.table
    )
    if fmt is LiveFormat.table:
        console = _file_console(output) if output else Console()
        try:
            timeline.show(console=console)
        finally:
            if output:
                console.file.close()
                typer.echo(f"Wrote {output}", err=True)
    else:
        render = timeline.to_json if fmt is LiveFormat.json else timeline.to_csv
        _emit(render(), output)


@app.command()
def sweep(
    modality: Annotated[
        SweepModalityArg, typer.Argument(help="What to grow: image, video, or audio.")
    ],
    models: Annotated[
        list[str],
        typer.Option("--model", "-m", help="Model to analyse; repeat for each model."),
    ],
    sizes: Annotated[
        str | None,
        typer.Option(
            "--sizes",
            help="Image sizes, comma-separated WIDTHxHEIGHT "
            "(default 256x256 to 2048x2048).",
        ),
    ] = None,
    seconds: Annotated[
        str | None,
        typer.Option(
            "--seconds",
            help="Video or audio seconds, comma-separated (default 5,10,20,30,60,120).",
        ),
    ] = None,
    video_size: Annotated[
        str, typer.Option("--video-size", help="Video frame size, WIDTHxHEIGHT.")
    ] = "1280x720",
    fps: Annotated[int, typer.Option("--fps", min=1, help="Video frame rate.")] = 24,
    prompt: Annotated[
        str, typer.Option("--prompt", help="Text sent after the media.")
    ] = "Describe this.",
    output_format: Annotated[
        SweepFormat | None,
        typer.Option(
            "--format",
            "-f",
            help="Output format. Defaults to the --output suffix, else table.",
        ),
    ] = None,
    output: OutputOpt = None,
    trust_remote_code: RemoteCodeOpt = False,
    max_slice_nums: MaxSlicesOpt = None,
    num_frames: NumFramesOpt = None,
    video_fps: VideoFpsOpt = None,
    soundtrack: SoundtrackOpt = False,
    frame_cap: FrameCapOpt = True,
    min_pixels: MinPixelsOpt = None,
    max_pixels: MaxPixelsOpt = None,
    kv_dtype: DtypeOpt = "bfloat16",
) -> None:
    """Show how tokens grow with image size or video/audio duration.

    Synthetic inputs are generated, so no media files are needed. Each input
    is analysed with every model; a model that fails is shown as errors.
    """
    from mllm_tokens.sweep import DEFAULT_IMAGE_SIZES, DEFAULT_SECONDS, parse_size
    from mllm_tokens.sweep import sweep as run_sweep

    kind = modality.value
    try:
        size_list = (
            [parse_size(v) for v in sizes.split(",")] if sizes else DEFAULT_IMAGE_SIZES
        )
        frame_size = parse_size(video_size)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None
    try:
        second_list = (
            [float(v) for v in seconds.split(",")] if seconds else DEFAULT_SECONDS
        )
    except ValueError:
        raise typer.BadParameter(f"invalid --seconds {seconds!r}") from None
    if any(not math.isfinite(value) or value <= 0 for value in second_list):
        raise typer.BadParameter("durations must be positive", param_hint="--seconds")

    def progress(point) -> None:
        status = "error" if point.error else f"{point.media_tokens:,} {kind} tokens"
        typer.echo(f"{point.model_id}, {point.label}: {status}", err=True)

    result = run_sweep(
        models,
        kind,
        sizes=size_list,
        seconds=second_list,
        video_size=frame_size,
        fps=fps,
        prompt=prompt,
        kv_cache_dtype=kv_dtype,
        options=_options(
            max_slice_nums,
            num_frames,
            video_fps,
            soundtrack,
            frame_cap,
            min_pixels,
            max_pixels,
        ),
        trust_remote_code=trust_remote_code,
        on_point=progress,
    )

    suffix = output.suffix.lower() if output else ""
    fmt = output_format or {
        ".json": SweepFormat.json,
        ".csv": SweepFormat.csv,
        ".html": SweepFormat.html,
        ".htm": SweepFormat.html,
    }.get(suffix, SweepFormat.table)
    if fmt is SweepFormat.table:
        console = _file_console(output) if output else Console()
        try:
            for table in _sweep_tables(result):
                console.print(table)
                console.print()
            for change in result.video_changes():
                console.print(change, markup=False)
            for point in result.points:
                if point.error:
                    console.print(
                        f"✗ Error: {point.model_id}, {point.label}: {point.error}"
                    )
        finally:
            if output:
                console.file.close()
                typer.echo(f"Wrote {output}", err=True)
    else:
        renderers = {
            SweepFormat.json: result.to_json,
            SweepFormat.csv: result.to_csv,
            SweepFormat.html: result.to_html,
        }
        _emit(renderers[fmt](), output)

    if all(point.error for point in result.points):
        raise typer.Exit(code=1)


@app.command("plan-video")
def plan_video_command(
    model: Annotated[str, typer.Argument(help="Model ID or local path.")],
    context: Annotated[int, typer.Option("--context", min=1)],
    seconds: Annotated[
        str, typer.Option("--seconds", help="Whole seconds, comma-separated.")
    ],
    sizes: Annotated[
        str, typer.Option("--sizes", help="Comma-separated WIDTHxHEIGHT.")
    ],
    rates: Annotated[
        str, typer.Option("--rates", help="Requested sampling rates in fps.")
    ],
    fps: Annotated[int, typer.Option("--fps", min=1, help="Source frame rate.")] = 4,
    reserve: Annotated[int, typer.Option("--reserve", min=0)] = 0,
    priority: Annotated[
        str, typer.Option("--priority", help="duration, spatial or temporal")
    ] = "duration",
    prompt: Annotated[str, typer.Option("--prompt")] = "Describe this.",
    output_format: Annotated[PlanFormat | None, typer.Option("--format", "-f")] = None,
    output: OutputOpt = None,
    trust_remote_code: RemoteCodeOpt = False,
) -> None:
    """Compare video sizes, durations and sampling rates under a token budget."""
    from mllm_tokens.planning import HEADERS, plan_video
    from mllm_tokens.sweep import parse_size

    try:
        plan = plan_video(
            model,
            context=context,
            seconds=[int(n) for n in seconds.split(",")],
            sizes=[parse_size(s) for s in sizes.split(",")],
            rates=[float(r) for r in rates.split(",")],
            source_fps=fps,
            reserve=reserve,
            priority=priority,
            prompt=prompt,
            trust_remote_code=trust_remote_code,
        )
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    suffix = output.suffix.lower() if output else ""
    fmt = output_format or {".json": PlanFormat.json, ".html": PlanFormat.html}.get(
        suffix, PlanFormat.table
    )
    if fmt is PlanFormat.table:
        table = Table(*HEADERS, title=f"Video plan · {context - reserve} prompt tokens")
        for row in plan.rows():
            table.add_row(*row)
        console = _file_console(output) if output else Console()
        try:
            console.print(table, markup=False)
        finally:
            if output:
                console.file.close()
    else:
        _emit(plan.to_html() if fmt is PlanFormat.html else plan.to_json(), output)
    if not any(choice.fits for choice in plan.choices):
        raise typer.Exit(code=1)


@app.command()
def fit(
    modality: Annotated[
        SweepModalityArg,
        typer.Argument(help="What to fit: image (count), video, or audio (seconds)."),
    ],
    models: Annotated[
        list[str],
        typer.Option("--model", "-m", help="Model to analyse; repeat for each model."),
    ],
    memory: Annotated[
        str | None,
        typer.Option("--memory", help="KV-cache budget, e.g. 8GiB or 500MB."),
    ] = None,
    gpu_memory: Annotated[
        str | None,
        typer.Option(
            "--gpu-memory",
            help="GPU memory for weights, KV cache, and activations (estimate), "
            "e.g. 12GiB.",
        ),
    ] = None,
    gpu_margin: GpuMarginOpt = None,
    weights_dtype: WeightsDtypeOpt = None,
    context: Annotated[
        int | None,
        typer.Option("--context", min=1, help="Context length instead of the model's."),
    ] = None,
    reserve: Annotated[
        int,
        typer.Option("--reserve", min=0, help="Tokens kept free for the answer."),
    ] = 0,
    size: Annotated[
        str, typer.Option("--size", help="Image size, WIDTHxHEIGHT.")
    ] = "1280x720",
    video_size: Annotated[
        str, typer.Option("--video-size", help="Video frame size, WIDTHxHEIGHT.")
    ] = "1280x720",
    fps: Annotated[
        int, typer.Option("--fps", min=1, help="Frame rate of the synthetic video.")
    ] = 4,
    max_amount: Annotated[
        int | None,
        typer.Option(
            "--max",
            min=1,
            help="Search limit: images, or seconds (default 1024 images, 3600 s).",
        ),
    ] = None,
    descending: Annotated[
        bool,
        typer.Option(
            "--descending",
            help="Search down from --max to the largest fit, allowing token drops.",
        ),
    ] = False,
    exhaustive: Annotated[
        bool,
        typer.Option(
            "--exhaustive",
            help="Check every amount through --max, including after a budget miss.",
        ),
    ] = False,
    prompt: Annotated[
        str, typer.Option("--prompt", help="Text sent after the media.")
    ] = "Describe this.",
    output_format: Annotated[
        FitFormat | None,
        typer.Option(
            "--format",
            "-f",
            help="Output format. Defaults to the --output suffix, else table.",
        ),
    ] = None,
    output: OutputOpt = None,
    trust_remote_code: RemoteCodeOpt = False,
    max_slice_nums: MaxSlicesOpt = None,
    num_frames: NumFramesOpt = None,
    video_fps: VideoFpsOpt = None,
    soundtrack: SoundtrackOpt = False,
    frame_cap: FrameCapOpt = True,
    min_pixels: MinPixelsOpt = None,
    max_pixels: MaxPixelsOpt = None,
    kv_dtype: DtypeOpt = "bfloat16",
) -> None:
    """Find the most images, or seconds of video or audio, that fit.

    The budget is the model's context length (or --context), the tokens
    whose KV cache fits in --memory, or the tokens whose weights, KV cache,
    and activations fit in --gpu-memory, whichever is smallest, minus
    --reserve.
    Every count is an exact analysis of a synthetic input; no media files
    are needed.
    """
    from mllm_tokens.fit import fit as run_fit
    from mllm_tokens.fit import parse_bytes
    from mllm_tokens.sweep import parse_size

    try:
        image_size = parse_size(size)
        frame_size = parse_size(video_size)
        memory_bytes = parse_bytes(memory) if memory else None
        gpu_bytes = parse_bytes(gpu_memory) if gpu_memory else None
        margin = parse_bytes(gpu_margin) if gpu_margin is not None else 0
        if margin and gpu_bytes is None:
            raise ValueError("--gpu-margin requires --gpu-memory")
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None

    if descending and (max_amount is None or exhaustive):
        raise typer.BadParameter("--descending needs --max and excludes --exhaustive")
    if exhaustive and max_amount is None:
        raise typer.BadParameter("--exhaustive requires an explicit --max")
    unit = "images" if modality.value == "image" else "s"

    def progress(model_id, probe) -> None:
        state = "fits" if probe.fits else "too long"
        frames = f" ({probe.frames:,} frames)" if probe.frames else ""
        typer.echo(
            f"{model_id}, {probe.amount:,} {unit}{frames}: "
            f"{probe.total_tokens:,} tokens, {state}",
            err=True,
        )

    report = run_fit(
        models,
        modality.value,
        context=context,
        memory_bytes=memory_bytes,
        gpu_memory_bytes=gpu_bytes,
        gpu_margin_bytes=margin,
        weights_dtype=weights_dtype,
        reserve=reserve,
        size=image_size,
        video_size=frame_size,
        fps=fps,
        max_amount=max_amount,
        exhaustive=exhaustive,
        descending=descending,
        prompt=prompt,
        kv_cache_dtype=kv_dtype,
        options=_options(
            max_slice_nums,
            num_frames,
            video_fps,
            soundtrack,
            frame_cap,
            min_pixels,
            max_pixels,
        ),
        trust_remote_code=trust_remote_code,
        on_probe=progress,
    )

    suffix = output.suffix.lower() if output else ""
    fmt = output_format or {".json": FitFormat.json}.get(suffix, FitFormat.table)
    if fmt is FitFormat.table:
        console = _file_console(output) if output else Console()
        try:
            report.show(console=console)
        finally:
            if output:
                console.file.close()
                typer.echo(f"Wrote {output}", err=True)
    else:
        _emit(report.to_json(), output)
    if all(result.error for result in report.results):
        raise typer.Exit(code=1)


@app.command()
def memory(
    model: Annotated[str, typer.Argument(help="Hugging Face model ID or path.")],
    content: ContentArg = None,
    system: SystemOpt = None,
    messages_file: MessagesOpt = None,
    new_tokens: Annotated[
        int,
        typer.Option("--new-tokens", min=0, help="Tokens to generate (KV cache)."),
    ] = 0,
    gpu: Annotated[
        str | None,
        typer.Option("--gpu", help="Compare with this GPU memory, e.g. 12GiB."),
    ] = None,
    gpu_margin: GpuMarginOpt = None,
    weights_dtype: WeightsDtypeOpt = None,
    output_format: Annotated[
        MemoryFormat | None,
        typer.Option(
            "--format",
            "-f",
            help="Output format. Defaults to the --output suffix, else table.",
        ),
    ] = None,
    output: OutputOpt = None,
    trust_remote_code: RemoteCodeOpt = False,
    max_slice_nums: MaxSlicesOpt = None,
    num_frames: NumFramesOpt = None,
    video_fps: VideoFpsOpt = None,
    soundtrack: SoundtrackOpt = False,
    frame_cap: FrameCapOpt = True,
    min_pixels: MinPixelsOpt = None,
    max_pixels: MaxPixelsOpt = None,
    kv_dtype: DtypeOpt = "bfloat16",
) -> None:
    """Estimate the GPU memory to run one prompt: weights, KV cache, and
    activations. Looks up the checkpoint's parameter counts (no weights are
    downloaded); the activations are an estimate measured on a few models."""
    from mllm_tokens.analyzer import Analyzer
    from mllm_tokens.display import render_gpu_memory
    from mllm_tokens.fit import parse_bytes

    try:
        gpu_bytes = parse_bytes(gpu) if gpu else None
        margin = parse_bytes(gpu_margin) if gpu_margin is not None else 0
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None
    messages = build_messages(content, system, messages_file)
    options = _options(
        max_slice_nums,
        num_frames,
        video_fps,
        soundtrack,
        frame_cap,
        min_pixels,
        max_pixels,
    )
    analyzer = Analyzer.from_pretrained(
        model,
        trust_remote_code=trust_remote_code,
        **({"options": options} if options else {}),
    )
    report = analyzer.analyze(messages, kv_cache_dtype=kv_dtype)
    try:
        estimate = analyzer.estimate_gpu_memory(
            report,
            new_tokens=new_tokens,
            gpu_margin_bytes=margin,
            weights_dtype=weights_dtype,
            kv_cache_dtype=kv_dtype,
        )
    except (OSError, ValueError) as error:
        raise typer.BadParameter(str(error)) from None
    fmt = output_format or (
        MemoryFormat.json
        if output and output.suffix.lower() == ".json"
        else MemoryFormat.table
    )
    if fmt is MemoryFormat.json:
        data = {
            **estimate.to_dict(),
            "gpu_bytes": gpu_bytes,
            "requested_options": options or {},
            "accepted_options": report.metadata.get("options", {}),
            "warnings": report.warnings,
        }
        _emit(json.dumps(data, indent=2), output)
    else:
        console = _file_console(output) if output else Console()
        try:
            console.print(render_gpu_memory(estimate, gpu_bytes))
            for warning in report.warnings:
                console.print(f"⚠ Warning: {warning}", markup=False)
        finally:
            if output:
                console.file.close()
                typer.echo(f"Wrote {output}", err=True)
    if gpu_bytes is not None and estimate.required_bytes > gpu_bytes:
        raise typer.Exit(code=1)


def _sweep_tables(result) -> list[Table]:
    models = result.models()
    kind = result.modality
    tables = []
    for title, cell in (
        (f"{kind.capitalize()} tokens", _sweep_token_cell),
        ("KV cache (est.), whole prompt", _sweep_kv_cell),
    ):
        table = Table(title=title, title_justify="left", box=None)
        table.add_column("Input")
        for model in models:
            table.add_column(model, justify="right")
        for label in result.labels():
            table.add_row(
                label, *(cell(result.point(model, label)) for model in models)
            )
        tables.append(table)
    if kind == "video":
        settings = result.settings
        table = Table(
            title=(
                f"Video detail · source {settings['width']}×{settings['height']} "
                f"at {settings['fps']} fps"
            ),
            title_justify="left",
            box=None,
        )
        table.add_column("Model", overflow="fold")
        for column in ("Input", "Processed", "Frames", "Eff. fps", "Tok/frame"):
            table.add_column(column, justify="right")
        for p in result.points:
            if p.error:
                continue
            table.add_row(
                p.model_id,
                p.label,
                f"{p.processed_width}×{p.processed_height}"
                if p.processed_pixels
                else "—",
                str(p.frames) if p.frames else "—",
                f"{p.effective_fps:.4g}" if p.effective_fps is not None else "—",
                f"{p.tokens_per_frame:.4g}" if p.tokens_per_frame is not None else "—",
            )
        tables.append(table)
    return tables


def _sweep_token_cell(point) -> str:
    if point is None or point.error:
        return "error"
    frames = f" ({point.frames} fr)" if point.frames is not None else ""
    return f"{point.media_tokens:,}{frames}"


def _sweep_kv_cell(point) -> str:
    if point is None or point.error:
        return "—"
    return format_bytes(point.kv_cache_bytes)


def parse_content(argument: str) -> Text | Image | Video | Audio:
    """Turn one positional argument into a content item."""
    prefix, separator, value = argument.partition(":")
    if separator and prefix in PREFIXES:
        if prefix != "text" and not Path(value).is_file():
            raise typer.BadParameter(f"{prefix} file not found: {value}")
        return PREFIXES[prefix](value)

    path = Path(argument)
    suffix = path.suffix.lower()
    if path.is_file():
        if suffix in IMAGE_SUFFIXES:
            return Image(argument)
        if suffix in VIDEO_SUFFIXES:
            return Video(argument)
        if suffix in AUDIO_SUFFIXES:
            return Audio(argument)
    elif suffix in MEDIA_SUFFIXES and " " not in argument:
        raise typer.BadParameter(
            f"file not found: {argument} (prefix with text: to pass it as text)"
        )

    return Text(argument)


def build_messages(
    content: list[str] | None,
    system: str | None,
    messages_file: Path | None = None,
) -> list[Message]:
    """Build the conversation from positional content or a JSON file."""
    if messages_file is not None:
        if content:
            raise typer.BadParameter("give content arguments or --messages, not both")
        messages = load_messages(messages_file)
    else:
        messages = _messages_from_arguments(content or [])

    if system:
        messages.insert(0, Message.system(Text(system)))
    return messages


def _messages_from_arguments(content: list[str]) -> list[Message]:
    groups: list[tuple[str, list[str]]] = []
    for argument in content:
        if argument in ROLE_MARKERS:
            groups.append((ROLE_MARKERS[argument], []))
        elif groups:
            groups[-1][1].append(argument)
        else:
            groups.append(("user", [argument]))

    messages = []
    for role, items in groups:
        if not items:
            raise typer.BadParameter(f"the {role}: message has no content")
        messages.append(Message(role, tuple(parse_content(item) for item in items)))

    if not messages:
        raise typer.BadParameter("give at least one content item")
    return messages


def load_messages(path: Path) -> list[Message]:
    """Read a conversation from a chat-format JSON file."""
    from mllm_tokens.conversations import parse_messages

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise typer.BadParameter(f"cannot read {path}: {error}") from None
    try:
        return parse_messages(data, path.parent, str(path))
    except ValueError as error:
        raise typer.BadParameter(str(error)) from None


def _item_columns(
    results: list[tuple[str, TokenReport | str]],
) -> list[tuple[int, int, str]]:
    # A soundtrack shares the video's input position. Keep both columns even
    # when the first model ignores the soundtrack.
    keys = {
        (s.message_index, s.content_index, s.modality)
        for _, report in results
        if isinstance(report, TokenReport)
        for s in report.segments
    }
    return sorted(keys, key=lambda k: (k[0], k[1], TOKEN_KINDS.index(k[2])))


def _item_counts(
    report: TokenReport, columns: list[tuple[int, int, str]]
) -> list[int | None]:
    tokens = {
        (s.message_index, s.content_index, s.modality): s.tokens
        for s in report.segments
    }
    return [tokens.get(key) for key in columns]


def comparison_rows(results: list[tuple[str, TokenReport | str]]) -> list[dict]:
    columns = _item_columns(results)
    rows = []
    for model, result in results:
        row: dict[str, Any] = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "report_type": "compare",
            "model": model,
        }
        if isinstance(result, str):
            row |= dict.fromkeys(("total_tokens", *TOKEN_KINDS, "kv_cache_bytes"))
            row |= {"items": None, "messages": None, "warnings": None}
            row["error"] = result
        else:
            row["total_tokens"] = result.total_tokens
            row |= result.tokens_by_kind()
            row["kv_cache_bytes"] = result.kv_cache_bytes
            row["items"] = _item_counts(result, columns)
            row["messages"] = [
                entry.tokens
                for entry in result.tokens_by_message()
                if entry.message_index is not None
            ]
            row["warnings"] = len(result.warnings)
            row["error"] = None
        rows.append(row)
    return rows


def _load_and_analyze(
    model: str,
    messages: list[Message],
    trust_remote_code: bool,
    kv_dtype: str,
    generation_prompt: bool,
    options: dict[str, Any] | None = None,
) -> TokenReport:
    from mllm_tokens.analyzer import Analyzer

    analyzer = Analyzer.from_pretrained(
        model,
        trust_remote_code=trust_remote_code,
        **({"options": options} if options else {}),
    )
    return analyzer.analyze(
        messages, add_generation_prompt=generation_prompt, kv_cache_dtype=kv_dtype
    )


def _format_from_suffix(output: Path | None) -> AnalyzeFormat | None:
    if output is None:
        return None
    return {
        ".json": AnalyzeFormat.json,
        ".html": AnalyzeFormat.html,
        ".htm": AnalyzeFormat.html,
        ".csv": AnalyzeFormat.spans_csv,
    }.get(output.suffix.lower())


def _emit(text: str, output: Path | None) -> None:
    if output is None:
        typer.echo(text, nl=not text.endswith("\n"))
        return

    output.write_text(text, encoding="utf-8")
    typer.echo(f"Wrote {output}", err=True)


def _file_console(output: Path) -> Console:
    return Console(
        file=output.open("w", encoding="utf-8"), width=120, color_system=None
    )


def _print_table_report(
    report: TokenReport, output: Path | None, *, show_template: bool
) -> None:
    console = _file_console(output) if output else Console()
    try:
        report.show(console=console, show_template=show_template)
    finally:
        if output:
            console.file.close()
            typer.echo(f"Wrote {output}", err=True)


def _print_comparison(
    results: list[tuple[str, TokenReport | str]],
    rows: list[dict],
    output: Path | None,
) -> None:
    console = _file_console(output) if output else Console()
    try:
        console.print(_comparison_table(rows))
        items = _items_table(results)
        if items is not None:
            console.print()
            console.print(items)
        messages = _messages_compare_table(results)
        if messages is not None:
            console.print()
            console.print(messages)
        for row in rows:
            if row["error"]:
                console.print(f"✗ Error: {row['model']}: {row['error']}")
    finally:
        if output:
            console.file.close()
            typer.echo(f"Wrote {output}", err=True)


def _comparison_table(rows: list[dict]) -> Table:
    present = [
        k for k in TOKEN_KINDS if any(row[k] for row in rows if not row["error"])
    ]
    table = Table(title="Tokens by kind", title_justify="left", box=None)
    table.add_column("Model")
    table.add_column("Total", justify="right")
    for kind in present:
        table.add_column(kind.capitalize(), justify="right")
    table.add_column("KV cache (est.)", justify="right")
    show_warnings = any(row["warnings"] for row in rows)
    if show_warnings:
        table.add_column("Warnings", justify="right")

    for row in rows:
        if row["error"]:
            cells = ["error"] + ["—"] * (len(present) + 1 + show_warnings)
        else:
            cells = [f"{row['total_tokens']:,}"]
            cells += [f"{row[kind]:,}" for kind in present]
            cells.append(format_bytes(row["kv_cache_bytes"]))
            if show_warnings:
                cells.append(f"⚠ {row['warnings']}" if row["warnings"] else "0")
        table.add_row(row["model"], *cells)

    return table


def _items_table(results: list[tuple[str, TokenReport | str]]) -> Table | None:
    reports = [(model, r) for model, r in results if isinstance(r, TokenReport)]
    if not reports:
        return None

    columns = _item_columns(results)

    table = Table(title="Tokens per input item", title_justify="left", box=None)
    table.add_column("Model")
    for message, item, modality in columns:
        table.add_column(f"{message}.{item} {modality}", justify="right")

    for model, report in reports:
        counts = _item_counts(report, columns)
        table.add_row(model, *(f"{n:,}" if n is not None else "—" for n in counts))

    return table


def _messages_compare_table(
    results: list[tuple[str, TokenReport | str]],
) -> Table | None:
    """Tokens per message for each model; ``None`` for a single message."""
    reports = [(model, r) for model, r in results if isinstance(r, TokenReport)]
    if not reports:
        return None

    first = [
        e for e in reports[0][1].tokens_by_message() if e.message_index is not None
    ]
    if len(first) < 2:
        return None

    table = Table(title="Tokens per message", title_justify="left", box=None)
    table.add_column("Model")
    for entry in first:
        table.add_column(f"{entry.message_index} {entry.role}", justify="right")
    table.add_column("After last", justify="right")

    for model, report in reports:
        entries = report.tokens_by_message()
        tokens = {e.message_index: e.tokens for e in entries}
        largest = max(
            (e for e in entries if e.message_index is not None),
            key=lambda e: e.tokens,
        )
        cells = []
        for entry in first:
            value = tokens.get(entry.message_index)
            if value is None:
                cells.append("—")
            else:
                mark = "*" if entry.message_index == largest.message_index else ""
                cells.append(f"{value:,}{mark}")
        cells.append(f"{tokens.get(None, 0):,}")
        table.add_row(model, *cells)

    table.caption = "* largest message for that model"
    table.caption_justify = "left"
    return table


def _rows_csv(rows: list[dict]) -> str:
    import csv
    import io

    columns = ("model", "total_tokens", *TOKEN_KINDS, "kv_cache_bytes", "error")
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _options(
    max_slice_nums: int | None = None,
    num_frames: int | None = None,
    video_fps: float | None = None,
    soundtrack: bool = False,
    frame_cap: bool = True,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> dict[str, Any] | None:
    """Adapter options from the CLI flags (see Analyzer.from_pretrained)."""
    if num_frames is not None and video_fps is not None:
        raise typer.BadParameter("give --num-frames or --video-fps, not both")
    if min_pixels is not None and max_pixels is not None and min_pixels > max_pixels:
        raise typer.BadParameter("--min-pixels must not be larger than --max-pixels")
    given = {
        "max_slice_nums": max_slice_nums,
        "num_frames": num_frames,
        "video_fps": video_fps,
        "min_pixels": min_pixels,
        "max_pixels": max_pixels,
    }
    options = {name: value for name, value in given.items() if value is not None}
    if soundtrack:
        options["soundtrack"] = True
    if not frame_cap:
        options["cap_pixels_per_frame"] = False
    return options or None


def _load_options(*flags: Any) -> dict[str, Any]:
    """Keyword arguments for Analyzer.from_pretrained, only when set."""
    options = _options(*flags)
    return {"options": options} if options else {}


def main() -> None:
    app()
