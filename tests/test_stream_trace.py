import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from mllm_tokens.cli import app
from mllm_tokens.streaming import replay_stream

TRACE = Path(__file__).parents[1] / "examples/assets/stream-trace.json"


def test_replay_separates_audio_and_language_positions():
    data = json.loads(TRACE.read_text())
    stream = replay_stream(**data, kv_cache_bytes_per_token=8)
    assert stream.totals() == dict(
        input_tokens=420,
        generated_text_tokens=15,
        generated_control_tokens=5,
        generated_audio_tokens=75,
    )
    # First unit (152) is evicted. Only its 10 generated text tokens
    # and three previous-block markers return to the LLM.
    assert stream.peak_tokens == 440
    assert stream.final_tokens == 301
    assert stream.units[-1].previous_tokens == 10
    assert stream.peak_kv_cache_bytes == 3520
    assert stream.units[-1].kv_cache_bytes == 2408
    for row in data["units"]:
        row["generated_audio"] *= 100
    bigger = replay_stream(**data)
    assert bigger.peak_tokens == stream.peak_tokens
    assert bigger.totals()["generated_audio_tokens"] == 7500
    del data["units"][1]["generated_audio"]
    assert replay_stream(**data).totals()["generated_audio_tokens"] is None


def test_replay_nonlinear_cache_and_marker_peak():
    timeline = replay_stream(
        "toy",
        [{"generated_text": 2}, {"text": 3}],
        window="context",
        max_units=1,
        previous_marker_tokens=4,
        max_position_embeddings=7,
    )
    assert timeline.peak_tokens == timeline.final_tokens == 9
    assert timeline.first_over_context().index == 1
    model = SimpleNamespace(
        model_id="toy", kv_cache_bytes=lambda n, dtype: n * 4 + min(n, 4) * 2
    )
    result = timeline.with_cache(model)
    assert [u.kv_cache_bytes for u in result.units] == [12, 44]
    assert result.to_dict()["summary"]["peak_kv_cache_bytes"] == 44
    assert timeline.peak_kv_cache_bytes is None
    with pytest.raises(ValueError, match="match"):
        timeline.with_cache(SimpleNamespace(model_id="other"))


@pytest.mark.parametrize(
    "units",
    [
        [],
        [{}],
        [{"oops": 1}],
        [{"audio": True}],
        [{"generated_audio": -1}],
        [{"text": 1.5}],
    ],
)
def test_bad_stream_trace(units):
    with pytest.raises(ValueError):
        replay_stream("toy", units)


def test_trace_cli_formats_and_no_implicit_model_loading(tmp_path):
    runner = CliRunner()
    args = ["stream-trace", str(TRACE)]
    result = runner.invoke(app, [*args, "-f", "json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["summary"]["generated_audio_tokens"] == 75
    rows = list(
        csv.DictReader(io.StringIO(runner.invoke(app, [*args, "-f", "csv"]).stdout))
    )
    assert rows[-1]["generated_text_tokens"] == "5"
    page = tmp_path / "trace.html"
    assert runner.invoke(app, [*args, "-o", str(page)]).exit_code == 0
    assert "Codec out" in page.read_text()
    assert "Audio output" in runner.invoke(app, args, terminal_width=150).stdout
    assert runner.invoke(app, [*args, "--cache-model", "wrong"]).exit_code == 2
