"""Total GPU memory to run a prompt: weights, KV cache, and activations.

Reported components:

- **Fixed state**: convolution and recurrent tensors for supported
  hybrid decoders, separate from the position-dependent KV cache.

- **Weights**: the checkpoint's parameter counts per dtype, from the Hub's
  safetensors metadata (or the headers of local ``.safetensors`` files), no
  weights downloaded. ``weights_dtype`` counts floating-point parameters at
  another dtype, as when a checkpoint is loaded with ``dtype=...``. The whole
  checkpoint is counted, including parts a run may not load (an omni model's
  speech decoder, multi-token-prediction layers).
- **KV cache**: ``Analyzer.kv_cache_bytes`` for the prompt plus the new
  tokens, with the model's layer layout.
- **Activations**: the transient peak of the prefill (vision encoder and
  decoder), ``prompt tokens x vectors per token x text hidden_size x 2``
  bytes. The vectors per token come from the adapter's
  ``ACTIVATION_VECTORS_PER_TOKEN``, measured with
  ``torch.cuda.max_memory_allocated`` while generating from video prompts
  (``scripts/frame_count_check.py``: bfloat16, batch 1, SDPA attention,
  Transformers 5.26 except WeMM on 5.2, 0.6k to 13k prompt tokens).
  Unmeasured families use 80, rounded up from the largest measured value.

The total estimates peak PyTorch allocation. The CUDA context and
memory the allocator keeps cached but unused add to what ``nvidia-smi``
shows, typically a few hundred MiB.
"""

import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mllm_tokens.report import REPORT_SCHEMA_VERSION

# Bytes per value of each safetensors dtype.
SAFETENSORS_DTYPE_BYTES = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}
FLOAT_DTYPES = {"F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2", "F8_E8M0"}

# Rounded up from the largest measured value (77.6).
DEFAULT_ACTIVATION_VECTORS = 80.0
ACTIVATION_BYTES = 2  # bfloat16 activations


def activation_confidence(calibrated: bool, video_prompt: bool) -> str:
    """Evidence for the activation factor, without assuming an error bound."""
    if not calibrated:
        return "fallback"
    return "family-calibrated" if video_prompt else "extrapolated"


def validate_gpu_margin(gpu_margin_bytes: int) -> None:
    if type(gpu_margin_bytes) is not int or gpu_margin_bytes < 0:
        raise ValueError("gpu_margin_bytes must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class GpuMemoryEstimate:
    model_id: str
    prompt_tokens: int
    new_tokens: int
    weights_bytes: int
    kv_cache_bytes: int
    activation_bytes: int
    activation_vectors_per_token: float
    activation_calibrated: bool
    weights_dtype: str | None = None
    gpu_margin_bytes: int = 0
    video_prompt: bool = False
    fixed_state_bytes: int | None = None
    activation_overhead_bytes: int = 0
    text_calibrated: bool = False

    @property
    def total_bytes(self) -> int:
        return (
            self.weights_bytes
            + self.kv_cache_bytes
            + self.activation_bytes
            + (self.fixed_state_bytes or 0)
        )

    @property
    def required_bytes(self) -> int:
        """Planning budget including user-selected headroom."""
        return self.total_bytes + self.gpu_margin_bytes

    @property
    def activation_confidence(self) -> str:
        if self.text_calibrated:
            return "text-calibrated"
        return activation_confidence(self.activation_calibrated, self.video_prompt)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "report_type": "memory",
            **asdict(self),
            "total_bytes": self.total_bytes,
            "required_bytes": self.required_bytes,
            "activation_confidence": self.activation_confidence,
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


def parameter_counts(model_id: str, *, revision: str | None = None) -> dict[str, int]:
    """Parameters per safetensors dtype (``{"BF16": 2127532032}``), from a
    local folder's ``.safetensors`` headers or the Hub's metadata."""
    path = Path(model_id)
    if path.is_dir():
        files = sorted(path.glob("*.safetensors"))
        if not files:
            raise ValueError(f"no .safetensors files in {model_id}")
        counts: dict[str, int] = {}
        for file in files:
            for dtype, count in _header_counts(file).items():
                counts[dtype] = counts.get(dtype, 0) + count
        if not counts:
            raise ValueError(f"no tensors in {model_id}")
        return counts

    from huggingface_hub import HfApi

    info = HfApi().model_info(model_id, revision=revision, expand=["safetensors"])
    safetensors = getattr(info, "safetensors", None)
    parameters = getattr(safetensors, "parameters", None)
    if not parameters:
        raise ValueError(
            f"{model_id} has no safetensors metadata on the Hub; give "
            "an explicit byte count via estimate_gpu_memory(..., weights=N)"
        )
    return dict(parameters)


def weights_bytes(counts: dict[str, int], *, weights_dtype: str | None = None) -> int:
    """Bytes of the parameters in ``counts``; with ``weights_dtype``
    (``"bfloat16"``, ``"float32"``, ...) floating-point ones at that dtype."""
    cast = None
    if weights_dtype is not None:
        from mllm_tokens.adapters.dtype_bytes import DTYPE_BYTES

        if weights_dtype not in DTYPE_BYTES:
            raise ValueError(f"unknown dtype {weights_dtype!r}")
        cast = DTYPE_BYTES[weights_dtype]
    total = 0
    for dtype, count in counts.items():
        if type(count) is not int or count < 0:
            raise ValueError(f"invalid parameter count for {dtype}: {count!r}")
        if dtype not in SAFETENSORS_DTYPE_BYTES:
            raise ValueError(f"unknown safetensors dtype {dtype!r}")
        size = SAFETENSORS_DTYPE_BYTES[dtype]
        if cast is not None and dtype in FLOAT_DTYPES:
            size = cast
        total += count * size
    return total


def activation_vectors(analyzer: Any) -> tuple[float, bool]:
    """(vectors of hidden_size per prompt token, measured for this family)."""
    adapter = getattr(analyzer, "_adapter", analyzer)
    measured = getattr(adapter, "ACTIVATION_VECTORS_PER_TOKEN", None)
    if measured:
        return float(measured), True
    return DEFAULT_ACTIVATION_VECTORS, False


def activation_bytes_per_token(analyzer: Any) -> tuple[int, bool]:
    """Activation bytes per prompt token, and whether it was measured."""
    adapter = getattr(analyzer, "_adapter", analyzer)
    config = adapter._kv_cache_config()
    hidden = getattr(config, "hidden_size", None)
    if not isinstance(hidden, int) or hidden < 1:
        raise ValueError("the text config has no hidden_size")
    vectors, calibrated = activation_vectors(adapter)
    return round(vectors * hidden * ACTIVATION_BYTES), calibrated


def fixed_state_bytes(analyzer: Any) -> int | None:
    """Batch one, bfloat16 convolution and float32 recurrence. Unknown is None."""
    adapter = getattr(analyzer, "_adapter", analyzer)
    config = adapter._kv_cache_config()
    layers = getattr(config, "layer_types", None)
    if not isinstance(layers, (list, tuple)) or "linear_attention" not in layers:
        return None
    if getattr(config, "model_type", None) not in {"qwen3_5_text", "qwen3_5_moe_text"}:
        return None
    dimensions = [
        getattr(config, key, None)
        for key in (
            "linear_num_key_heads",
            "linear_key_head_dim",
            "linear_num_value_heads",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
        )
    ]
    if any(type(n) is not int or n < 1 for n in dimensions):
        return None
    keys, k, values, v, kernel = dimensions
    conv = (2 * keys * k + values * v) * kernel * 2
    recurrent = values * k * v * 4
    return layers.count("linear_attention") * (conv + recurrent)


# BF16 text prefill, batch one on RTX 3060. Key by decoder layout, then
# limit each fit to the longest input tested for that checkpoint.
# Values are hidden-size vectors per token, overhead MiB and prompt limit.
_TEXT_PROFILES = {
    ("qwen3_vl_text", 2048, 6144, 28, 16, 8, 128, 151936): (14.0, 16, 15_016),
    ("qwen3_5_text", 2048, 6144, 24, 8, 2, 256, 248320): (30.0, 24, 15_016),
    ("lfm3", 2048, 7680, 24, 16, 4, 128, 128000): (20.0, 16, 6155),
}


def _gemma_e2b(cfg):
    """Gemma has different head dimensions for sliding and full attention."""
    from mllm_tokens.adapters.gemma4 import gemma4_kv_layers

    if (
        getattr(cfg, "hidden_size", None) != 1536
        or getattr(cfg, "num_hidden_layers", None) != 35
        or getattr(cfg, "intermediate_size", None) != 6144
        or getattr(cfg, "vocab_size", None) != 262144
        or getattr(cfg, "num_attention_heads", None) != 8
        or len(getattr(cfg, "layer_types", ()) or ()) != 35
    ):
        return False
    return all(
        layer.num_key_value_heads == 1
        and layer.shared == (i >= 15)
        and (layer.window, layer.head_dim)
        == ((None, 512) if i % 5 == 4 else (512, 256))
        for i, layer in enumerate(gemma4_kv_layers(cfg, 2))
    )


def _text_profile(adapter, report, weights_dtype, kv_cache_dtype):
    if weights_dtype not in (None, "bfloat16") or kv_cache_dtype != "bfloat16":
        return None
    if any(
        getattr(report, f"{kind}_tokens", None) != 0
        for kind in ("image", "video", "audio")
    ):
        return None
    cfg = adapter._kv_cache_config()
    model_type = getattr(cfg, "model_type", None)
    if model_type == "gemma4_text":
        if 0 < getattr(report, "total_tokens", 0) <= 5049 and _gemma_e2b(cfg):
            return 35.0, 0
        return None
    if model_type not in {"qwen3_vl_text", "qwen3_5_text", "lfm3"}:
        return None
    layout = tuple(
        getattr(cfg, field, None)
        for field in (
            "model_type",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
        )
    )
    profile = _TEXT_PROFILES.get(layout)
    if profile is None:
        return None
    if layout[0] == "qwen3_5_text":
        if fixed_state_bytes(adapter) != 19_759_104:
            return None
        # Same text layout, different checkpoint and generation implementation.
        from mllm_tokens.adapters.wemm import WeMMVideoAdapter

        if isinstance(adapter, WeMMVideoAdapter):
            profile = (26.0, 34, 6156)
    vectors, overhead, limit = profile
    if 0 < getattr(report, "total_tokens", 0) <= limit:
        return vectors, overhead
    return None


def estimate_gpu_memory(
    analyzer: Any,
    prompt_tokens: Any,
    *,
    new_tokens: int = 0,
    weights: int | None = None,
    weights_dtype: str | None = None,
    kv_cache_dtype: str = "bfloat16",
    gpu_margin_bytes: int = 0,
) -> GpuMemoryEstimate:
    """Estimate the GPU memory to run a prompt of ``prompt_tokens`` (a count
    or a ``TokenReport``) and generate ``new_tokens``. ``weights`` (bytes)
    skips the checkpoint lookup."""
    validate_gpu_margin(gpu_margin_bytes)
    prompt = getattr(prompt_tokens, "total_tokens", prompt_tokens)
    if type(prompt) is not int or prompt < 0:
        raise ValueError("prompt_tokens must be a token count or a TokenReport")
    if type(new_tokens) is not int or new_tokens < 0:
        raise ValueError("new_tokens must be a non-negative integer")
    if weights is not None and (type(weights) is not int or weights < 0):
        raise ValueError("weights must be a non-negative integer number of bytes")
    adapter = getattr(analyzer, "_adapter", analyzer)
    model_id = adapter.model_id
    if weights is None:
        weights = weights_bytes(parameter_counts(model_id), weights_dtype=weights_dtype)
    kv = analyzer.kv_cache_bytes(prompt + new_tokens, kv_cache_dtype)
    if kv is None:
        raise ValueError(f"no KV-cache layout for {model_id}")
    per_token, calibrated = activation_bytes_per_token(adapter)
    vectors = activation_vectors(adapter)[0]
    overhead = 0
    profile = _text_profile(adapter, prompt_tokens, weights_dtype, kv_cache_dtype)
    if profile:
        vectors, mib = profile
        per_token = round(
            vectors * adapter._kv_cache_config().hidden_size * ACTIVATION_BYTES
        )
        overhead = mib * 2**20
        calibrated = True
    return GpuMemoryEstimate(
        model_id=model_id,
        prompt_tokens=prompt,
        new_tokens=new_tokens,
        weights_bytes=int(weights),
        kv_cache_bytes=int(kv),
        activation_bytes=per_token * prompt + overhead,
        activation_overhead_bytes=overhead,
        text_calibrated=profile is not None,
        fixed_state_bytes=fixed_state_bytes(adapter) if prompt or new_tokens else None,
        activation_vectors_per_token=vectors,
        activation_calibrated=calibrated,
        weights_dtype=weights_dtype,
        gpu_margin_bytes=gpu_margin_bytes,
        video_prompt=bool(getattr(prompt_tokens, "video_tokens", 0)),
    )


def _header_counts(file: Path) -> dict[str, int]:
    """Parameters per dtype from a safetensors file's JSON header."""
    with file.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{file}: missing safetensors header length")
        (length,) = struct.unpack("<Q", prefix)
        # Bound the read before allocation, even for a corrupt shard.
        if not 0 < length <= min(100_000_000, file.stat().st_size - 8):
            raise ValueError(f"{file}: invalid safetensors header length {length}")
        header = json.loads(handle.read(length))
    if not isinstance(header, dict):
        raise ValueError(f"{file}: expected a safetensors header object")
    counts: dict[str, int] = {}
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(tensor, dict) or not isinstance(tensor.get("dtype"), str):
            raise ValueError(f"{file}: invalid dtype for tensor {name}")
        shape = tensor.get("shape")
        if not isinstance(shape, list) or any(
            type(d) is not int or d < 0 for d in shape
        ):
            raise ValueError(f"{file}: invalid shape for tensor {name}")
        values = 1
        for dim in shape:
            values *= dim
        counts[tensor["dtype"]] = counts.get(tensor["dtype"], 0) + values
    return counts
