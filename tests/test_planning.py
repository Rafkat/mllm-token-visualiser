import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from mllm_tokens import Analyzer
from mllm_tokens.cli import app
from mllm_tokens.planning import plan_video


def load(model, *, options, **kwargs):
    rate = options["video_fps"]

    def analyze(messages, **kwargs):
        path = messages[0].content[0].path
        _, seconds, shape, _ = path.name.split("_")
        width, height = map(int, shape.split("x"))
        frames = int(seconds[:-1]) * rate
        if model == "broken":
            raise ValueError("<bad video>")
        props = {"frames_sampled": int(frames)}
        if model != "unknown":
            props.update(processed_width=width, processed_height=height)
        count = int(frames * width * height / 256)
        return SimpleNamespace(
            total_tokens=count + 10,
            warnings=[],
            kv_cache_bytes=None,
            tokens_by_kind=lambda: {"video": count},
            media=[SimpleNamespace(modality="video", properties=props)],
        )

    return SimpleNamespace(analyze=analyze)


def run(model="toy", **overrides):
    args = dict(
        seconds=[1, 2],
        sizes=[(32, 32), (64, 32)],
        rates=[1, 2],
        context=30,
        reserve=4,
        load_analyzer=load,
    )
    return plan_video(model, **(args | overrides))


def test_tradeoffs_and_budget():
    plan = run()
    assert len(plan.choices) == 8
    # Prompt budget 26. The largest clip at 2 fps costs 42.
    assert plan.choices[-1].fits is False
    assert {c.detail for c in plan.frontier()} == {
        (2, 2048, 1),
        (2, 1024, 2),
        (1, 2048, 2),
    }
    assert plan.recommendation.detail == (2, 2048, 1)
    assert run(priority="temporal").recommendation.detail == (2, 1024, 2)
    assert run(priority="spatial", seconds=[2, 3]).recommendation.detail == (2, 2048, 1)
    assert run(context=17).recommendation is None
    data = json.loads(plan.to_json())
    assert data["recommended_index"] == data["frontier"][0]
    assert data["choices"][data["recommended_index"]]["point"]["total_tokens"] == 26


@pytest.mark.parametrize(
    "bad",
    [
        {"seconds": [0]},
        {"seconds": [True]},
        {"sizes": [(31, 32)]},
        {"rates": [float("nan")]},
        {"rates": [5]},
        {"rates": []},
        {"reserve": 30},
        {"priority": "wrong"},
    ],
)
def test_bad_grid(bad):
    with pytest.raises(ValueError):
        run(**bad)


def test_missing_detail_and_failures():
    plan = run("unknown")
    assert plan.choices[0].fits
    assert not plan.frontier()
    assert "detail unknown" in plan.to_html()
    broken = run("broken")
    assert broken.choices[0].fits is None
    assert "&lt;bad video&gt;" in broken.to_html()


def test_plan_cli(monkeypatch, tmp_path):
    monkeypatch.setattr(Analyzer, "from_pretrained", staticmethod(load))
    args = [
        "plan-video",
        "toy",
        "--context",
        "30",
        "--reserve",
        "4",
        "--seconds",
        "1,2",
        "--sizes",
        "32x32,64x32",
        "--rates",
        "1,2",
    ]
    runner = CliRunner()
    result = runner.invoke(app, [*args, "-f", "json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == json.loads(run().to_json())
    path = tmp_path / "plan.html"
    assert runner.invoke(app, [*args, "-o", str(path)]).exit_code == 0
    assert "Recommended" in path.read_text()
    assert runner.invoke(app, args, terminal_width=160).exit_code == 0
    args[3] = "11"
    assert runner.invoke(app, args).exit_code == 1
