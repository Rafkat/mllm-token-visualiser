import json
import struct
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import mllm_tokens.fit as fit_module
from mllm_tokens import analyzer as analyzer_module
from mllm_tokens.adapters.gemma4 import Gemma4Adapter, Gemma4UnifiedAdapter
from mllm_tokens.adapters.qwen3_5 import Qwen3_5Adapter, Qwen4Adapter
from mllm_tokens.adapters.qwen3omni import Qwen3OmniAdapter
from mllm_tokens.adapters.qwen3vl import Qwen3VLAdapter
from mllm_tokens.analyzer import Analyzer
from mllm_tokens.cli import app
from mllm_tokens.fit import fit
from mllm_tokens.gpu_memory import (
    DEFAULT_ACTIVATION_VECTORS,
    activation_vectors,
    estimate_gpu_memory,
    parameter_counts,
    weights_bytes,
)

GiB = 2**30


def test_weights_bytes_per_dtype_and_cast() -> None:
    counts = {"BF16": 1_000, "F32": 10, "I64": 2}
    assert weights_bytes(counts) == 2_000 + 40 + 16
    # Floating-point parameters take the given dtype, integers keep theirs.
    assert weights_bytes(counts, weights_dtype="float32") == 4_000 + 40 + 16
    assert weights_bytes({"F8_E4M3": 100}, weights_dtype="bfloat16") == 200
    with pytest.raises(ValueError, match="unknown dtype"):
        weights_bytes(counts, weights_dtype="int3")
    with pytest.raises(ValueError, match="safetensors dtype"):
        weights_bytes({"Q4": 1})


def write_safetensors(path, tensors) -> None:
    header = {
        name: {"dtype": dtype, "shape": shape, "data_offsets": [0, 0]}
        for name, (dtype, shape) in tensors.items()
    }
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def test_parameter_counts_from_local_headers(tmp_path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    tensors = {"w": ("BF16", [4, 8]), "b": ("F32", [8])}
    write_safetensors(model / "a.safetensors", tensors)
    write_safetensors(model / "b.safetensors", {"v": ("BF16", [2, 2, 2])})
    assert parameter_counts(str(model)) == {"BF16": 40, "F32": 8}
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no .safetensors"):
        parameter_counts(str(empty))


def test_invalid_local_headers(tmp_path) -> None:
    file = tmp_path / "model.safetensors"
    for data in (b"", struct.pack("<Q", 2**64 - 1), struct.pack("<Q", 10) + b"{}"):
        file.write_bytes(data)
        with pytest.raises(ValueError, match="header length"):
            parameter_counts(str(tmp_path))
    write_safetensors(file, {"w": ("BF16", [-2, -2])})
    with pytest.raises(ValueError, match="shape"):
        parameter_counts(str(tmp_path))


def test_invalid_memory_inputs() -> None:
    analyzer = Analyzer(Qwen3VLAdapter("m", None, QWEN3_VL_2B))
    for value in (True, -1, 0.5):
        with pytest.raises(ValueError, match="prompt_tokens"):
            estimate_gpu_memory(analyzer, value, weights=0)
        with pytest.raises(ValueError, match="new_tokens"):
            estimate_gpu_memory(analyzer, 1, new_tokens=value, weights=0)
        with pytest.raises(ValueError, match="weights"):
            estimate_gpu_memory(analyzer, 1, weights=value)
    assert weights_bytes({"F8_E8M0": 4}, weights_dtype="float16") == 8


def test_parameter_counts_from_hub_metadata(monkeypatch) -> None:
    import huggingface_hub

    class FakeApi:
        def model_info(self, model_id, revision=None, expand=None):
            assert expand == ["safetensors"]
            parameters = {"BF16": 7} if model_id == "has/meta" else None
            return SimpleNamespace(safetensors=SimpleNamespace(parameters=parameters))

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    assert parameter_counts("has/meta") == {"BF16": 7}
    with pytest.raises(ValueError, match="no safetensors metadata"):
        parameter_counts("no/meta")


def test_measured_families_and_the_default() -> None:
    measured = {Qwen3VLAdapter: 28.0, Qwen3_5Adapter: 40.8, Gemma4Adapter: 77.6}
    for cls, vectors in measured.items():
        assert activation_vectors(cls) == (vectors, True)
    # Different architectures from the measured ones fall back to the default.
    for cls in (Qwen4Adapter, Gemma4UnifiedAdapter, Qwen3OmniAdapter):
        assert activation_vectors(cls) == (DEFAULT_ACTIVATION_VECTORS, False)


# Peaks measured with scripts/frame_count_check.py (RTX 4070, bfloat16,
# Transformers 5.26): (prompt tokens, torch.cuda.max_memory_allocated GiB).
QWEN3_VL_2B = SimpleNamespace(
    num_hidden_layers=28,
    num_key_value_heads=8,
    head_dim=128,
    num_attention_heads=16,
    hidden_size=2048,
)
QWEN3_5_2B = SimpleNamespace(
    num_hidden_layers=24,
    layer_types=["linear_attention"] * 3 * 6 + ["full_attention"] * 6,
    num_key_value_heads=2,
    head_dim=256,
    num_attention_heads=8,
    hidden_size=2048,
)
CALIBRATION = [
    (
        Qwen3VLAdapter,
        QWEN3_VL_2B,
        2_127_532_032,
        [(865, 4.16), (6_587, 5.39), (11_399, 6.42)],
    ),
    (
        Qwen3_5Adapter,
        QWEN3_5_2B,
        2_274_069_824,
        [(869, 4.30), (6_591, 5.27), (11_403, 6.10)],
    ),
]


@pytest.mark.parametrize(("cls", "config", "parameters", "peaks"), CALIBRATION)
def test_estimate_matches_measured_peaks(cls, config, parameters, peaks) -> None:
    adapter = cls("m", None, SimpleNamespace(text_config=config))
    analyzer = Analyzer(adapter)
    for tokens, peak in peaks:
        estimate = estimate_gpu_memory(analyzer, tokens, weights=parameters * 2)
        # Qwen3.5's checkpoint has multi-token-prediction weights a run does
        # not load, so it is over by about 0.1 GiB.
        assert abs(estimate.total_bytes / GiB - peak) < 0.12, (tokens, estimate)


def test_estimate_parts(monkeypatch) -> None:
    adapter = Qwen3VLAdapter("org/m", None, SimpleNamespace(text_config=QWEN3_VL_2B))
    analyzer = Analyzer(adapter)
    monkeypatch.setattr(
        "mllm_tokens.gpu_memory.parameter_counts", lambda model_id: {"BF16": 100}
    )
    report = SimpleNamespace(total_tokens=1_000)
    estimate = analyzer.estimate_gpu_memory(report, new_tokens=24)
    assert estimate.weights_bytes == 200
    assert estimate.kv_cache_bytes == 1_024 * 114_688
    assert estimate.activation_bytes == 1_000 * 28 * 2048 * 2
    assert estimate.activation_calibrated is True
    assert estimate.activation_confidence == "extrapolated"
    video = SimpleNamespace(total_tokens=1_000, video_tokens=800)
    estimate = analyzer.estimate_gpu_memory(video, gpu_margin_bytes=512)
    assert estimate.activation_confidence == "family-calibrated"
    assert estimate.required_bytes == estimate.total_bytes + 512
    assert estimate.to_dict()["total_bytes"] == estimate.total_bytes
    with pytest.raises(ValueError, match="token count"):
        estimate_gpu_memory(analyzer, "many", weights=1)
    with pytest.raises(ValueError, match="negative"):
        estimate_gpu_memory(analyzer, 1, weights=1, new_tokens=-1)


class GpuAnalyzer:
    """1 token = 10 KV bytes; activations 2 x 4 x 2 = 16 bytes per token."""

    ACTIVATION_VECTORS_PER_TOKEN = 2.0

    def __init__(self, model_id):
        self.model_id = model_id

    def _kv_cache_config(self):
        return SimpleNamespace(hidden_size=4)

    def kv_cache_bytes(self, tokens, dtype="bfloat16"):
        return tokens * 10

    def analyze(self, messages, *, kv_cache_dtype="bfloat16"):
        images = len(messages[0].content) - 1
        total = 20 + 100 * images
        return SimpleNamespace(
            media=[],
            total_tokens=total,
            tokens_by_kind=lambda: {"image": 100 * images, "video": 0, "audio": 0},
            kv_cache_bytes=total * 10,
            kv_cache_bytes_per_token=10,
            metadata={"max_position_embeddings": 100_000},
        )


def test_fit_budget_from_gpu_memory(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        fit_module, "make_image", lambda path, *a, **k: path.write_bytes(b"")
    )
    monkeypatch.setattr(fit_module, "model_weights_bytes", lambda model, dtype: 4_000)
    report = fit(
        ["toy"],
        "image",
        gpu_memory_bytes=30_000,
        load_analyzer=lambda model_id, **_: GpuAnalyzer(model_id),
        workdir=tmp_path,
    )
    (result,) = report.results
    # (30,000 - 4,000) / (10 + 16) = 1,000 tokens: 9 images of 100 + 20.
    assert result.budget == {"context": 100_000, "gpu": 1_000}
    assert result.max_amount == 9
    assert result.weights_bytes == 4_000
    assert result.activation_bytes_per_token == 16
    assert result.activation_calibrated is True
    assert report.settings["gpu_memory_bytes"] == 30_000

    # Weights larger than the GPU: nothing fits.
    monkeypatch.setattr(fit_module, "model_weights_bytes", lambda model, dtype: 40_000)
    (result,) = fit(
        ["toy"],
        "image",
        gpu_memory_bytes=30_000,
        load_analyzer=lambda model_id, **_: GpuAnalyzer(model_id),
        workdir=tmp_path,
    ).results
    assert result.budget["gpu"] == 0 and result.max_amount == 0


@pytest.mark.parametrize(("delta", "images"), [(0, 2), (-1, 1)])
def test_gpu_reserve_uses_cache_only(monkeypatch, delta, images) -> None:
    monkeypatch.setattr(fit_module, "model_weights_bytes", lambda model, dtype: 4000)
    # Two images + text = 220 prefill tokens, then 100 answer positions.
    limit = 4000 + 220 * 16 + 320 * 10
    (result,) = fit(
        ["toy"],
        "image",
        size=(32, 32),
        gpu_memory_bytes=limit + delta,
        reserve=100,
        load_analyzer=lambda model_id, **_: GpuAnalyzer(model_id),
    ).results
    assert result.budget_tokens == 220 + delta
    assert result.max_amount == images


@pytest.mark.parametrize("margin", [-1, 0.1, True])
def test_invalid_gpu_margins(margin) -> None:
    with pytest.raises(ValueError, match="gpu_margin_bytes"):
        estimate_gpu_memory(GpuAnalyzer("toy"), 1, weights=0, gpu_margin_bytes=margin)
    with pytest.raises(ValueError, match="gpu_margin_bytes"):
        fit(["toy"], "image", gpu_memory_bytes=1000, gpu_margin_bytes=margin)


def test_margin_keeps_peak_and_cache_separate() -> None:
    analyzer = GpuAnalyzer("toy")
    analyzer.ACTIVATION_VECTORS_PER_TOKEN = None
    result = estimate_gpu_memory(
        analyzer, 10, new_tokens=2, weights=100, gpu_margin_bytes=500
    )
    assert result.activation_confidence == "fallback"
    assert result.to_dict()["activation_confidence"] == "fallback"
    assert result.total_bytes == 100 + 12 * 10 + 10 * 80 * 4 * 2
    assert result.required_bytes == result.total_bytes + 500
    assert result.to_dict()["required_bytes"] == result.required_bytes
    with pytest.raises(ValueError, match="requires gpu_memory_bytes"):
        fit(["toy"], "video", gpu_margin_bytes=10)


@pytest.mark.parametrize(("margin", "images"), [(100, 2), (101, 1), (20000, 0)])
def test_gpu_margin_with_reserved_answer(monkeypatch, margin, images) -> None:
    monkeypatch.setattr(fit_module, "model_weights_bytes", lambda model, dtype: 4000)
    limit = 4000 + 220 * 16 + 320 * 10 + 100
    report = fit(
        ["toy"],
        "image",
        size=(32, 32),
        gpu_memory_bytes=limit,
        gpu_margin_bytes=margin,
        reserve=100,
        load_analyzer=lambda model_id, **_: GpuAnalyzer(model_id),
    )
    assert report.results[0].max_amount == images
    assert report.settings["gpu_memory_bytes"] == limit
    assert report.settings["gpu_margin_bytes"] == margin
    assert report.to_dict()["results"][0]["activation_confidence"] == "extrapolated"


def test_fit_margin_cli_requires_gpu_budget() -> None:
    result = CliRunner().invoke(
        app, ["fit", "video", "-m", "toy", "--gpu-margin", "1GiB"]
    )
    assert result.exit_code == 2 and "--gpu-memory" in result.output


def test_fit_margin_cli_deducts_headroom(monkeypatch) -> None:
    monkeypatch.setattr(
        analyzer_module,
        "Analyzer",
        SimpleNamespace(from_pretrained=lambda name, **_: GpuAnalyzer(name)),
    )
    monkeypatch.setattr(fit_module, "model_weights_bytes", lambda model, dtype: 4000)
    runner = CliRunner()
    args = [
        "fit",
        "image",
        "-m",
        "toy",
        "--size",
        "32",
        "--gpu-memory",
        "30000",
        "--gpu-margin",
        "2600",
    ]
    result = runner.invoke(app, [*args, "-f", "json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["settings"]["gpu_margin_bytes"] == 2600
    assert data["results"][0]["budget"]["gpu"] == 900
    assert data["results"][0]["max_amount"] == 8
    table = runner.invoke(app, args)
    assert "GPU margin" in table.output and "extrapolated" in table.output


def test_memory_command(monkeypatch) -> None:
    adapter = Qwen3VLAdapter("org/m", None, SimpleNamespace(text_config=QWEN3_VL_2B))

    class FakeAnalyzer(Analyzer):
        def analyze(self, messages, **kwargs):
            return SimpleNamespace(
                total_tokens=1_000,
                warnings=("soundtrack ignored",),
                metadata={"options": {"num_frames": 4}},
            )

    monkeypatch.setattr(
        analyzer_module,
        "Analyzer",
        SimpleNamespace(from_pretrained=lambda *a, **k: FakeAnalyzer(adapter)),
    )
    monkeypatch.setattr(
        "mllm_tokens.gpu_memory.parameter_counts", lambda model_id: {"BF16": GiB}
    )
    runner = CliRunner()
    args = ["memory", "org/m", "hi", "--num-frames", "4", "--soundtrack"]
    result = runner.invoke(app, [*args, "--gpu", "12GiB"])
    assert result.exit_code == 0, result.output
    assert "Weights" in result.output and "2.00 GiB" in result.output
    assert "Fits in 12.00 GiB" in result.output
    assert "soundtrack ignored" in result.output

    result = runner.invoke(app, [*args, "--gpu", "1GiB", "-f", "json"])
    assert result.exit_code == 1
    data = json.loads(result.output)
    assert data["weights_bytes"] == 2 * GiB and data["gpu_bytes"] == GiB
    assert data["warnings"] == ["soundtrack ignored"]
    assert data["requested_options"] == {"num_frames": 4, "soundtrack": True}
    assert data["accepted_options"] == {"num_frames": 4}
    assert data["required_bytes"] == data["total_bytes"]
    assert data["activation_confidence"] == "extrapolated"

    required = data["total_bytes"] + 512 * 2**20
    for delta, code in ((0, 0), (-1, 1)):
        with_margin = runner.invoke(
            app,
            [
                *args,
                "--gpu-margin",
                "512MiB",
                "--gpu",
                str(required + delta),
                "-f",
                "json",
            ],
        )
        assert with_margin.exit_code == code, with_margin.output
        comparison = json.loads(with_margin.output)
        assert comparison["required_bytes"] == required
        assert comparison["total_bytes"] == data["total_bytes"]
    table = runner.invoke(app, [*args, "--gpu-margin", "512MiB"])
    assert "GPU margin" in table.output and "Required" in table.output

    def missing_metadata(model_id):
        raise ValueError(f"{model_id} has no safetensors metadata")

    monkeypatch.setattr("mllm_tokens.gpu_memory.parameter_counts", missing_metadata)
    result = runner.invoke(app, ["memory", "org/m", "hi"])
    assert result.exit_code == 2 and "no safetensors metadata" in result.output
