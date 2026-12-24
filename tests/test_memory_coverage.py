"""Frozen processor and memory checks across the documented model families."""

import csv
import os
from pathlib import Path

import pytest

from mllm_tokens import (
    Analyzer,
    Audio,
    Image,
    Message,
    Text,
    Video,
    estimate_gpu_memory,
)
from mllm_tokens.gpu_memory import weights_bytes
from mllm_tokens.registry import (
    ARCHITECTURE_ADAPTERS,
    MODEL_TYPE_ADAPTERS,
    VERSIONED_MODEL_TYPE_ADAPTERS,
    get_adapter_class,
)
from mllm_tokens.sweep import make_video

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "examples/assets"
with (ROOT / "tests/fixtures/memory-coverage.csv").open(newline="") as stream:
    CASES = list(csv.DictReader(stream))


def test_memory_matrix_covers_registered_adapters():
    adapters = {
        *MODEL_TYPE_ADAPTERS.values(),
        *ARCHITECTURE_ADAPTERS.values(),
        *VERSIONED_MODEL_TYPE_ADAPTERS.values(),
    }
    assert {row["adapter"] for row in CASES} == {cls.__name__ for cls in adapters}
    assert len({row["model_id"] for row in CASES}) == len(CASES)
    for row in CASES:
        assert get_adapter_class(row["model_id"]).__name__ == row["adapter"]
        assert len(row["revision"]) == 40
        assert int(row["kv_544"]) > 0
        assert all(int(row[k]) > 0 for k in ("text", "image", "video"))
        # Explicit byte widths provide a second check for mixed FP8 checkpoints.
        sizes = {"BF16": 2, "F32": 4, "I64": 8, "F8_E4M3": 1}
        counts = {k: int(row[k]) for k in sizes}
        assert weights_bytes(counts) == sum(counts[k] * sizes[k] for k in sizes)


@pytest.mark.integration
@pytest.mark.media
@pytest.mark.skipif(
    os.environ.get("MLLM_TOKENS_MEMORY_MATRIX") != "1",
    reason="set MLLM_TOKENS_MEMORY_MATRIX=1 for pinned processor checks",
)
@pytest.mark.parametrize("row", CASES, ids=[r["model_id"] for r in CASES])
def test_checkpoint_memory(row, tmp_path):
    """Use the pinned checkpoint processor and published parameter counts only."""
    from huggingface_hub import snapshot_download

    remote = row["adapter"] in {
        "Qwen4Adapter",
        "MiniCPMo45Adapter",
        "Lfm3OmniAdapter",
        "WeMMVideoAdapter",
        "NemotronAdapter",
    }
    if remote and os.environ.get("MLLM_TOKENS_TRUST_REMOTE_CODE") != "1":
        pytest.skip("set MLLM_TOKENS_TRUST_REMOTE_CODE=1 for remote-code processors")
    folder = snapshot_download(
        row["model_id"],
        revision=row["revision"],
        allow_patterns=[
            "*.json",
            "*.txt",
            "*.model",
            "*.jinja",
            "*.tiktoken",
            "*.py",
        ],
        max_workers=1,
    )
    analyzer = Analyzer.from_pretrained(folder, trust_remote_code=remote)
    assert type(analyzer._adapter).__name__ == row["adapter"]
    assert analyzer.kv_cache_bytes(544) == int(row["kv_544"])
    weights = weights_bytes({k: int(row[k]) for k in ("BF16", "F32", "I64", "F8_E4M3")})
    clip = tmp_path / "short.mp4"
    make_video(clip, 4, 320, 224, 8)
    items = {
        "text": [],
        "image": [Image(ASSETS / "image_sample.jpg")],
        "video": [Video(clip)],
    }
    if row["audio"]:
        items["audio"] = [Audio(ASSETS / "audio_sample.wav")]
    for kind, content in items.items():
        report = analyzer.analyze(
            [Message.user(*content, Text("Describe this briefly."))]
        )
        assert report.total_tokens == int(row[kind]), kind
        assert getattr(report, f"{kind}_tokens") > 0
        estimate = estimate_gpu_memory(analyzer, report, weights=weights, new_tokens=32)
        assert estimate.prompt_tokens == report.total_tokens
        assert estimate.kv_cache_bytes == analyzer.kv_cache_bytes(
            report.total_tokens + 32
        )
        assert estimate.kv_cache_bytes >= report.kv_cache_bytes
        assert estimate.weights_bytes == weights
        assert estimate.activation_bytes > 0
        assert (
            estimate.total_bytes
            >= weights + estimate.kv_cache_bytes + estimate.activation_bytes
        )
