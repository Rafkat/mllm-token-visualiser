import csv
import io
import json
import re
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from mllm_tokens.adapters.minicpmo45 import MiniCPMo45Adapter
from mllm_tokens.cli import app
from mllm_tokens.streaming import (
    UnitInput,
    duplex_timeline,
    parse_ranges,
    parse_texts,
    simulate_duplex,
)


def unit(total, speaking=False, text=0):
    return UnitInput({"image": total - 1, "generated": 1}, speaking, text)


def caches(timeline):
    return [u.cache_tokens for u in timeline]


def test_without_a_window_the_cache_grows_by_each_unit() -> None:
    timeline = simulate_duplex(8, [unit(79)] * 3, kv_cache_bytes_per_token=10)

    assert caches(timeline) == [87, 166, 245]
    assert [u.units_in_cache for u in timeline] == [1, 2, 3]
    assert timeline[-1].kv_cache_bytes == 2450
    assert not any(u.evicted_units for u in timeline)


def test_basic_window_drops_oldest_units_down_to_the_low_watermark() -> None:
    timeline = simulate_duplex(
        8, [unit(50)] * 7, window="basic", high_tokens=200, low_tokens=120
    )

    # 208 > 200 at the fourth unit: drop two units (208 -> 158 -> 108).
    assert caches(timeline) == [58, 108, 158, 108, 158, 108, 158]
    assert [u.peak_tokens for u in timeline][3] == 208
    assert (timeline[3].evicted_units, timeline[3].evicted_tokens) == (2, 100)
    assert timeline[3].units_in_cache == 2


def test_context_window_keeps_units_and_moves_spoken_text_to_previous() -> None:
    units = [unit(10), unit(20, True, 18), unit(10), unit(10), unit(10)]
    timeline = simulate_duplex(
        5,
        units,
        window="context",
        max_units=2,
        previous_max_tokens=10,
        previous_marker_tokens=4,
    )

    # Third unit: drop the first (listening, no text): no previous block.
    assert (timeline[2].cache_tokens, timeline[2].previous_tokens) == (5 + 30, 0)
    # Fourth: drop the speaking unit; its 18 text tokens are capped at 10,
    # after a 4-token marker.
    assert timeline[3].previous_tokens == 10
    assert timeline[3].cache_tokens == 5 + 4 + 10 + 20
    # Net change: the 20-token unit leaves, 14 tokens of previous arrive.
    assert timeline[3].evicted_tokens == 20 - 14
    assert [u.units_in_cache for u in timeline] == [1, 2, 2, 2, 2]


def test_context_limit_and_validation() -> None:
    timeline = simulate_duplex(8, [unit(50)] * 3, max_position_embeddings=100)

    assert [u.over_context for u in timeline] == [False, True, True]
    with pytest.raises(ValueError, match="window must be"):
        simulate_duplex(8, [], window="sliding")
    with pytest.raises(ValueError, match="low watermark"):
        simulate_duplex(8, [], window="basic", high_tokens=10, low_tokens=20)


def test_parse_texts() -> None:
    assert parse_texts(["3:hi", "3.7: there", "10:a:b"]) == {3: "hi there", 10: "a:b"}
    for bad in ("hi", "-1:x", "x:hi", "2:"):
        with pytest.raises(ValueError, match="SECOND:TEXT"):
            parse_texts([bad])


def test_parse_ranges() -> None:
    assert parse_ranges(["0-5", "10.5-12"]) == [(0.0, 5.0), (10.5, 12.0)]
    for bad in ("5", "5-3", "a-b", "-1-2"):
        with pytest.raises(ValueError, match="START-END"):
            parse_ranges([bad])


# duplex_timeline with a fake MiniCPM-o processor ---------------------------


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return re.findall(r"<\|?/?[a-z_]+\|?>|\w+|[^\w\s]|\n", text)


class FakeProcessor:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.image_processor = SimpleNamespace(
            get_sliced_grid=lambda size, max_slices, nerver_split: (2, 2)
        )
        self._streaming_mel_processor = SimpleNamespace(
            get_config=lambda: {"effective_first_chunk_ms": 1030}
        )
        self.chunks = 0
        self.mode = None

    def set_streaming_mode(self, **settings):
        self.mode = settings

    def reset_streaming(self):
        self.chunks = 0

    def get_streaming_chunk_size(self):
        return 16_480 if self.chunks == 0 else 16_000

    def process_audio_streaming(self, chunk, reset, return_batch_feature):
        self.chunks += 1
        return {"audio_feature_lens": [[104]]}

    def get_audio_placeholder(self, samples, chunk_input, chunk_length):
        return "<unk>" * (10 * -(-samples // 16_000))


def fake_adapter():
    text = SimpleNamespace(
        num_hidden_layers=2,
        num_key_value_heads=2,
        num_attention_heads=4,
        hidden_size=64,
        head_dim=16,
        max_position_embeddings=1_000,
    )
    config = SimpleNamespace(
        query_num=64,
        audio_pool_step=5,
        audio_chunk_length=1.0,
        get_text_config=lambda: text,
    )
    return MiniCPMo45Adapter("openbmb/MiniCPM-o-4_5", FakeProcessor(), config)


def test_duplex_units_from_the_processor() -> None:
    adapter = fake_adapter()
    timeline = duplex_timeline(
        adapter, seconds=2.5, speak=[(1, 2)], ref_audio_seconds=3
    )

    first, speaking, last = timeline.units
    assert first.tokens == {
        "image": 64,
        "audio": 10,
        "text": 0,
        "template": 4,
        "generated": 1,
    }
    assert first.unit_tokens == 79 and speaking.unit_tokens == 98
    assert speaking.speaking and not last.speaking
    assert timeline.settings["system_parts"]["ref_audio"] == 30
    assert timeline.system_tokens == timeline.settings["system_parts"]["text"] + 30
    assert timeline.kv_cache_bytes_per_token == 2 * 2 * 2 * 16 * 2
    assert timeline.max_position_embeddings == 1_000
    assert adapter.processor.mode["chunk_ms"] == 1000
    assert adapter.processor.mode["cnn_redundancy_ms"] == 20


def test_duplex_slicing_and_audio_only() -> None:
    sliced = duplex_timeline(fake_adapter(), seconds=1, max_slice_nums=2)
    audio_only = duplex_timeline(fake_adapter(), seconds=1, video=False)

    # One source image and 2 x 2 slices, each with two markers.
    assert sliced.units[0].tokens["image"] == 5 * 64
    assert sliced.units[0].tokens["template"] == 2 + 10
    assert audio_only.units[0].tokens == {
        "image": 0,
        "audio": 10,
        "text": 0,
        "template": 2,
        "generated": 1,
    }


def test_text_is_added_to_its_second() -> None:
    timeline = duplex_timeline(fake_adapter(), seconds=3, text={1: "What is this?"})

    first, asked, last = timeline.units
    assert asked.tokens["text"] == 4 and asked.unit_tokens == 79 + 4
    assert first.tokens["text"] == last.tokens["text"] == 0
    # The per-second rate is a unit without text.
    assert timeline.tokens_per_second() == 79
    assert timeline.settings["text"] == {"1": "What is this?"}


def test_text_only_stream_has_units_only_where_there_is_text() -> None:
    timeline = duplex_timeline(
        fake_adapter(), video=False, audio=False, text={2: "Hi", 5: "Hello there"}
    )

    assert [u.index for u in timeline.units] == [2, 5]
    assert timeline.units[0].tokens == {
        "image": 0,
        "audio": 0,
        "text": 1,
        "template": 2,
        "generated": 1,
    }
    assert timeline.units[1].cache_tokens == timeline.system_tokens + 4 + 5
    assert timeline.settings["seconds"] == 6


def test_text_validation_and_context_window() -> None:
    with pytest.raises(ValueError, match="after the stream ends"):
        duplex_timeline(fake_adapter(), seconds=2, text={2: "late"})
    with pytest.raises(ValueError, match="not be negative"):
        duplex_timeline(fake_adapter(), seconds=2, text={-1: "x"})
    # Text sent in does not move to the context window's previous block.
    timeline = duplex_timeline(
        fake_adapter(), seconds=4, window="context", max_units=2, text={0: "a b c"}
    )
    assert all(u.previous_tokens == 0 for u in timeline.units)


def test_duplex_rejects_other_models_and_empty_streams() -> None:
    other = SimpleNamespace(_adapter=SimpleNamespace(model_id="Qwen/Qwen3-VL"))

    with pytest.raises(ValueError, match=r"Interaction\) only, not Qwen/Qwen3-VL"):
        duplex_timeline(other, seconds=1)
    with pytest.raises(ValueError, match="positive duration"):
        duplex_timeline(fake_adapter())
    with pytest.raises(ValueError, match="video frames, audio or text"):
        duplex_timeline(fake_adapter(), seconds=1, video=False, audio=False)


def test_exports_and_views() -> None:
    from rich.console import Console

    from mllm_tokens.display import render_stream

    timeline = duplex_timeline(
        fake_adapter(), seconds=40, window="basic", speak=[(5, 8)]
    )
    rows = list(csv.DictReader(io.StringIO(timeline.to_csv())))
    payload = json.loads(timeline.to_json())
    page = timeline.to_html()
    console = Console(width=200, record=True, color_system=None)
    console.print(render_stream(timeline, rows=8))
    output = console.export_text()

    assert len(rows) == 40 and rows[5]["speaking"] == "True"
    assert payload["summary"]["listening_tokens_per_second"] == 79
    assert payload["summary"]["speaking_tokens_per_second"] == 98
    assert 'id="stream-payload"' in page
    assert "79 listening, 98 speaking" in output
    assert "generated 20" in output
    assert "Context limit" in output and "exceeded at second" in output


def test_cli_stream(monkeypatch) -> None:
    import mllm_tokens.streaming as streaming

    calls = {}

    def fake(model, **options):
        calls.update(options, model=model)
        return duplex_timeline(fake_adapter(), seconds=options["seconds"] or 3)

    monkeypatch.setattr(streaming, "duplex_timeline", fake)
    runner = CliRunner()

    result = runner.invoke(
        app, ["stream", "--seconds", "3", "--window", "basic", "--speak", "1-2"]
    )
    first = dict(calls)
    bad = runner.invoke(app, ["stream", "--seconds", "3", "--speak", "2"])
    missing = runner.invoke(app, ["stream"])
    text_only = runner.invoke(
        app, ["stream", "--no-video", "--no-audio", "--text", "4:Hi there"]
    )
    bad_text = runner.invoke(app, ["stream", "--seconds", "3", "--text", "x"])

    assert result.exit_code == 0, result.output
    assert first["model"] == "openbmb/MiniCPM-o-4_5"
    assert first["window"] == "basic" and first["speak"] == [(1.0, 2.0)]
    assert "duplex streaming" in result.output
    assert bad.exit_code == 2 and missing.exit_code == 2
    assert text_only.exit_code == 0, text_only.output
    assert calls["text"] == {4: "Hi there"} and calls["seconds"] is None
    assert bad_text.exit_code == 2
