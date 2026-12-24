"""Compatibility checks for the documented public imports and JSON output."""

import inspect
import json
from pathlib import Path

from typer.main import get_command

import mllm_tokens as api
from mllm_tokens.cli import app, comparison_rows
from mllm_tokens.fit import FitReport, fit
from mllm_tokens.live_loop import LiveTimeline
from mllm_tokens.sweep import SweepResult, sweep
from mllm_tokens.turns import TurnGrowth


def test_public_api_is_additive():
    previous = set(
        """
    Analyzer analyze analyze_conversations load_conversations Audio Conversation
    ConversationSetReport ConversationStats Distribution estimate_gpu_memory
    GpuMemoryEstimate Message PrefixSharing Text Video Image MediaDetail
    MessageTokens TokenReport TokenSegment TokenSpan
    """.split()
    )
    assert previous <= set(api.__all__)
    for name in previous:
        assert callable(getattr(api, name))
    assert api.REPORT_SCHEMA_VERSION == "1"
    additions = {
        "VideoChoice",
        "VideoPlan",
        "plan_video",
        "StreamTimeline",
        "replay_stream",
    }
    assert additions <= set(api.__all__)
    inspect.signature(api.plan_video).bind(
        "m", context=512, seconds=[1], sizes=[(224, 224)], rates=[1]
    )
    inspect.signature(api.replay_stream).bind("m", [{"text": 4}], system_tokens=2)
    inspect.signature(fit).bind(
        ["m"], "video", context=512, exhaustive=True, max_amount=3, reserve=4
    )
    inspect.signature(sweep).bind(["m"], "video", seconds=[2], fps=4)
    inspect.signature(api.Analyzer.analyze).bind(
        None, [], add_generation_prompt=False, kv_cache_dtype="bfloat16"
    )


def test_cli_and_fit_defaults():
    commands = get_command(app).commands
    assert {
        "analyze",
        "compare",
        "conversations",
        "turns",
        "stream",
        "live",
        "sweep",
        "fit",
        "memory",
        "plan-video",
        "stream-trace",
    } <= commands.keys()
    options = {opt: param for param in commands["fit"].params for opt in param.opts}
    for name in ("--exhaustive", "--descending"):
        assert options[name].default is False
        param = inspect.signature(fit).parameters[name[2:]]
        assert param.default is False
        assert param.kind == inspect.Parameter.KEYWORD_ONLY
    assert options["--reserve"].default == 0
    assert options["--max"].default is None
    assert options["--gpu-memory"].default is None
    assert options["-f"] is options["--format"]


def test_stream_csv_preserves_existing_column_positions():
    header = api.replay_stream("m", [{"text": 4}]).to_csv().splitlines()[0]
    assert header.startswith(
        "index,speaking,image,audio,text,template,generated,unit_tokens,"
        "peak_tokens,cache_tokens,units_in_cache,evicted_units,evicted_tokens,"
        "previous_tokens,kv_cache_bytes,over_context,"
    )


def examples():
    report = api.TokenReport("m", 12, 10, 0, 0, 0, 2, 96)
    assert {"report_type", "schema_version", "derived"}.isdisjoint(report.to_dict())
    yield "analyze", json.loads(report.to_json())
    yield "compare", comparison_rows([("m", report), ("missing", "failed")])
    yield "conversations", json.loads(api.ConversationSetReport("m", ()).to_json())
    yield "turns", json.loads(TurnGrowth("m", ()).to_json())
    yield "live", json.loads(LiveTimeline("m", 4, 8, ()).to_json())
    yield "sweep", json.loads(SweepResult("video", (), "Look", {}).to_json())
    yield "fit", json.loads(FitReport("video", ()).to_json())
    yield "stream", json.loads(api.replay_stream("m", [{"text": 4}]).to_json())
    yield (
        "plan-video",
        json.loads(api.VideoPlan("m", 10, 1, 4, "duration", (), "p").to_json()),
    )
    yield (
        "memory",
        json.loads(api.GpuMemoryEstimate("m", 8, 2, 10, 4, 12, 2.0, False).to_json()),
    )


def test_core_json_contracts():
    schema = json.loads(
        (Path(__file__).parents[1] / "docs/report-v1.schema.json").read_text()
    )
    types = {
        str: "string",
        int: "integer",
        list: "array",
        dict: "object",
        type(None): "null",
    }
    seen = set()
    for kind, payload in examples():
        if kind == "compare":
            assert isinstance(payload, list) and payload[1]["total_tokens"] is None
        for row in payload if kind == "compare" else [payload]:
            assert row["schema_version"] == "1"
            assert row["report_type"] == kind
            contract = schema["$defs"][kind]
            seen.add(kind)
            assert set(contract["required"]) <= row.keys()
            for field, spec in contract["properties"].items():
                if "const" in spec:
                    assert row[field] == spec["const"]
                else:
                    expected = spec["type"]
                    allowed = expected if isinstance(expected, list) else [expected]
                    assert types[type(row[field])] in allowed, (kind, field)
    assert seen == set(schema["$defs"])
