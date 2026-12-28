import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import mllm_tokens.live_loop as live_module
from mllm_tokens.cli import app
from mllm_tokens.live_loop import (
    LivePieces,
    LiveTimeline,
    count_pieces,
    live_timeline,
    resized_frame,
    simulate_live,
)

PIECES = LivePieces(
    system=300,
    first=600,
    turn=270,
    frame=252,
    silence=3,
    response=3,
    history_header=60,
    query_header=12,
    tokenize=lambda text: len(text) // 4,
)


def by_second(requests):
    return {r.index: r for r in requests}


def test_frames_are_resized_like_the_adapter() -> None:
    assert resized_frame((1280, 720), 262_144) == (682, 384)
    assert resized_frame((320, 240), 262_144) == (320, 240)


def test_one_chunk_grows_one_frame_per_request() -> None:
    requests = simulate_live(PIECES, 5, chunk=100, block_size=1)
    first, second = requests[0], requests[1]
    assert (first.prompt_tokens, first.cached_tokens, first.frames) == (600, 0, 1)
    # Same chunk, same memory: the previous prompt and its reply are reused.
    assert second.prompt_tokens == 600 + 270
    assert second.cached_tokens == 600 + PIECES.silence + 1
    assert all(r.event is None and r.memory_tokens == 0 for r in requests)


def test_prefix_cache_reuse_is_rounded_to_blocks() -> None:
    second = simulate_live(PIECES, 2, block_size=16)[1]
    assert second.cached_tokens == (600 + 4) // 16 * 16


def test_without_async_summary_chunks_restart_with_their_summary() -> None:
    requests = by_second(
        simulate_live(PIECES, 600, chunk=100, async_lead=0, compress_every=5)
    )
    start = requests[100]
    assert (start.chunk, start.frames, start.event) == (1, 1, "summary")
    assert start.memory_tokens == 3000
    # Only the system prompt is reused when the first message changes.
    assert start.cached_tokens == 288
    assert requests[400].memory_tokens == 4 * 3000
    # The fifth summary compresses the four before it with it: no query yet,
    # so the long-term block is not in the request.
    assert (requests[500].event, requests[500].memory_tokens) == ("compress", 0)


def test_async_summary_carries_frames_and_enters_late() -> None:
    requests = by_second(simulate_live(PIECES, 300, chunk=100, async_lead=10))
    # The first summary covers 91 frames; 9 carry over into chunk 1.
    assert (requests[100].frames, requests[100].event) == (10, "summary")
    # Chunk 2 starts empty at 191; its summary arrives 9 seconds later.
    assert (requests[191].chunk, requests[191].frames) == (2, 1)
    assert requests[191].event == "chunk"
    assert requests[191].memory_tokens == 3000
    assert (requests[200].event, requests[200].memory_tokens) == ("summary", 6000)


def test_spoken_replies_and_queries() -> None:
    requests = by_second(
        simulate_live(
            PIECES,
            700,
            chunk=100,
            async_lead=0,
            speak=[(3, 4)],
            text={250: "What happens?"},
            block_size=1,
        )
    )
    assert requests[3].speaking and requests[3].reply_tokens == 3 + 256 + 1
    # The spoken reply is part of every later request in the chunk.
    assert requests[4].prompt_tokens - requests[3].prompt_tokens == 270 + 256
    asked = requests[250]
    assert asked.prompt_tokens - requests[249].prompt_tokens == 270 + 12 + 3
    # After a query, long-term memory is included: at 500 one block.
    assert requests[500].memory_tokens == 2000


def test_query_in_carried_frames_is_counted_once() -> None:
    options = dict(chunk=4, async_lead=2)
    plain = simulate_live(PIECES, 8, **options)
    asked = simulate_live(PIECES, 8, text={3: "abcd"}, **options)
    assert asked[4].frames == 2  # turn 3 carried into the next chunk
    assert asked[4].prompt_tokens - plain[4].prompt_tokens == PIECES.query_header + 1
    # Once the original turn is gone the query goes into the prefix.
    assert asked[7].prompt_tokens - plain[7].prompt_tokens == PIECES.query_header + 2


def test_replaced_memory_of_equal_length_breaks_cache_reuse() -> None:
    requests = simulate_live(
        PIECES,
        13,
        chunk=4,
        async_lead=2,
        compress_every=1,
        memory_window=1,
        text={0: "abcd"},
        block_size=1,
    )
    assert requests[8].memory_tokens == requests[7].memory_tokens == 2000
    assert requests[8].chunk == requests[7].chunk
    assert requests[8].event == "compress"
    assert requests[8].cached_tokens == PIECES.system
    # Without a query the compressed blocks are absent from the prompt.
    hidden = simulate_live(PIECES, 9, chunk=4, async_lead=2, compress_every=1)
    assert hidden[8].cached_tokens > PIECES.system


def test_peak_cache_includes_replies_independently_of_longest_prompt() -> None:
    requests = simulate_live(
        PIECES,
        3,
        chunk=2,
        async_lead=0,
        compress_every=1,
        speak=[(2, 3)],
        reply_tokens=500,
        kv_cache_bytes=lambda n: 10 * n,
    )
    summary = LiveTimeline("m", 300, 252, tuple(requests)).to_dict()["summary"]
    assert summary["peak_at_second"] == 1
    assert summary["peak_kv_cache_bytes"] == 10 * (600 + 3 + 500 + 1)


def test_context_limit_is_flagged() -> None:
    requests = simulate_live(PIECES, 50, max_position_embeddings=5_000)
    over = next(r for r in requests if r.over_context)
    assert over.prompt_tokens + over.reply_tokens > 5_000


def test_invalid_settings() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        simulate_live(PIECES, 10, chunk=0)
    with pytest.raises(ValueError, match="non-negative"):
        simulate_live(PIECES, 1, reply_tokens=-1)
    with pytest.raises(ValueError, match="range"):
        simulate_live(PIECES, 1, speak=[(0, float("nan"))])
    with pytest.raises(ValueError, match="async_lead"):
        simulate_live(PIECES, 10, chunk=10, async_lead=11)


def test_live_text_must_target_an_existing_request() -> None:
    for index in (-1, 0.5, 3):
        with pytest.raises(ValueError, match="text at second"):
            simulate_live(PIECES, 3, text={index: "hello"})
    plain = simulate_live(PIECES, 3)
    asked = simulate_live(PIECES, 3, text={2: "hello"})
    assert asked[-1].prompt_tokens > plain[-1].prompt_tokens


class FakeAnalyzer:
    """Qwen3-VL-like counts: system 20 tokens, a frame 252 + marker 5."""

    def __init__(self):
        from mllm_tokens.adapters.qwen3vl import Qwen3VLAdapter

        tokenizer = SimpleNamespace(encode=lambda text, **_: text.split())
        processor = SimpleNamespace(tokenizer=tokenizer)
        text_config = SimpleNamespace(max_position_embeddings=1_000)
        config = SimpleNamespace(text_config=text_config)
        self._adapter = Qwen3VLAdapter("org/JoyAI", processor, config)
        self.sizes = []

    def analyze(self, messages):
        images = [c for m in messages for c in m.content if hasattr(c, "path")]
        frames = len(images)
        self.sizes += [image.path.name for image in images]
        assistants = sum(1 for m in messages if m.role == "assistant")
        total = 20 + frames * 257 + assistants * 6 + 3
        by_message = [SimpleNamespace(tokens=20)]
        return SimpleNamespace(
            total_tokens=total,
            image_tokens=frames * 252,
            tokens_by_message=lambda: by_message,
        )

    def kv_cache_bytes(self, tokens, dtype="bfloat16"):
        return tokens * 100


def test_count_pieces_with_the_processor(tmp_path) -> None:
    analyzer = FakeAnalyzer()
    pieces = count_pieces(analyzer, (1280, 720), workdir=tmp_path)
    assert (pieces.system, pieces.first, pieces.frame) == (20, 280, 252)
    assert pieces.turn == 257 + 6
    assert "frame_682x384.png" in analyzer.sizes


def test_live_timeline_and_its_outputs() -> None:
    analyzer = FakeAnalyzer()
    timeline = live_timeline(analyzer, seconds=4.5, chunk=2, async_lead=0)
    assert isinstance(timeline, LiveTimeline)
    assert len(timeline.requests) == 5
    assert timeline.max_position_embeddings == 1_000
    assert timeline.settings["sent_frame_size"] == [682, 384]
    data = json.loads(timeline.to_json())
    assert data["summary"]["requests"] == 5
    assert data["requests"][0]["new_tokens"] == data["requests"][0]["prompt_tokens"]
    assert timeline.to_csv().splitlines()[0].startswith("index,chunk,frames")
    assert 0 < timeline.cache_hit_rate < 1

    with pytest.raises(ValueError, match="Qwen3-VL-family"):
        live_timeline(SimpleNamespace(_adapter=object()), seconds=3)
    with pytest.raises(ValueError, match="give seconds"):
        live_timeline(analyzer)


def test_cli_live_command(monkeypatch) -> None:
    seen = {}

    def fake_timeline(model, **kwargs):
        seen.update(kwargs, model=model)
        requests = simulate_live(PIECES, 5, chunk=2, async_lead=0)
        settings = {
            "sent_frame_size": [682, 384],
            "summary_tokens": 3000,
            "memory_tokens": 2000,
        }
        return LiveTimeline("org/JoyAI", 300, 252, tuple(requests), settings)

    monkeypatch.setattr(live_module, "live_timeline", fake_timeline)
    runner = CliRunner()
    result = runner.invoke(
        app, ["live", "--seconds", "5", "--chunk", "2", "--text", "3:hello"]
    )
    assert result.exit_code == 0, result.output
    assert "Live request loop: org/JoyAI" in result.output
    assert seen["chunk"] == 2 and seen["text"] == {3: "hello"}
    assert seen["model"] == "jdopensource/JoyAI-VL-Interaction"

    result = runner.invoke(app, ["live", "--seconds", "5", "-f", "csv"])
    assert result.exit_code == 0 and result.output.startswith("index,")
    assert runner.invoke(app, ["live"]).exit_code != 0
    invalid = runner.invoke(app, ["live", "--seconds", "5", "--text", "inf:hello"])
    assert invalid.exit_code == 2 and "invalid text" in invalid.output


@pytest.mark.parametrize("ticks", [2499, 2500, 2501])
def test_video_and_explicit_duration_agree(tmp_path, ticks) -> None:
    from fractions import Fraction

    import av

    path = tmp_path / "boundary.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=Fraction(2500, ticks))
        stream.width = stream.height = 32
        frame = av.VideoFrame(32, 32, "yuv420p")
        for packet in stream.encode(frame) + stream.encode(None):
            container.mux(packet)

    video = live_timeline(FakeAnalyzer(), media=path)
    explicit = live_timeline(FakeAnalyzer(), seconds=ticks / 2500, frame_size=(32, 32))
    assert len(video.requests) == len(explicit.requests) == (2 if ticks > 2500 else 1)


@pytest.mark.parametrize("seconds", [0, 2])
def test_show_without_simulation_settings(seconds) -> None:
    from io import StringIO

    from rich.console import Console

    requests = tuple(simulate_live(PIECES, seconds)) if seconds else ()
    timeline = LiveTimeline("example", PIECES.system, PIECES.frame, requests)
    output = StringIO()
    timeline.show(console=Console(file=output, width=120))
    rendered = output.getvalue()
    assert f"{seconds} requests" in rendered
    assert "252 image tokens" in rendered
    assert "per summary" not in rendered
