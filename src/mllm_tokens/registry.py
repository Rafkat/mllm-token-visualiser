from collections.abc import Callable
from typing import Any

from mllm_tokens.adapters.base import ModelAdapter
from mllm_tokens.adapters.gemma4 import Gemma4Adapter, Gemma4UnifiedAdapter
from mllm_tokens.adapters.lfm3_omni import Lfm3OmniAdapter
from mllm_tokens.adapters.minicpmo45 import MiniCPMo45Adapter
from mllm_tokens.adapters.nemotron import NemotronAdapter
from mllm_tokens.adapters.qwen3_5 import Qwen3_5Adapter, Qwen4Adapter
from mllm_tokens.adapters.qwen3omni import Qwen3OmniAdapter
from mllm_tokens.adapters.qwen3vl import Qwen3VLAdapter
from mllm_tokens.adapters.wemm import WeMMVideoAdapter

AdapterFactory = Callable[..., ModelAdapter]

# Exact ``config.model_type`` values, taken from the ``config.json`` of the
# checkpoints each adapter was written for.
MODEL_TYPE_ADAPTERS: dict[str, type[ModelAdapter]] = {
    "qwen3_vl": Qwen3VLAdapter,
    "qwen3_vl_moe": Qwen3VLAdapter,
    "qwen3_5": Qwen3_5Adapter,  # Qwen3.5, 3.6, 3.8
    "qwen3_5_moe": Qwen3_5Adapter,
    "qwen4": Qwen4Adapter,
    "qwen4_moe": Qwen4Adapter,
    "qwen4_exp": Qwen4Adapter,  # Qwen3.8-Flash-Next
    "qwen3_omni_moe": Qwen3OmniAdapter,
    "gemma4": Gemma4Adapter,
    "gemma4_unified": Gemma4UnifiedAdapter,
    "NemotronH_Nano_Omni_Reasoning_V3": NemotronAdapter,
    "lfm3_omni": Lfm3OmniAdapter,
}

# Checkpoints that reuse another family's ``model_type`` but add their own
# encoders and processor; ``config.architectures`` tells them apart.
ARCHITECTURE_ADAPTERS: dict[str, type[ModelAdapter]] = {
    "WeMMVideoForConditionalGeneration": WeMMVideoAdapter,  # model_type qwen3_5
}

# ``minicpmo`` is shared by several MiniCPM-o generations. Only the version
# the adapter handles is matched; ``config.version`` tells them apart.
VERSIONED_MODEL_TYPE_ADAPTERS: dict[tuple[str, str], type[ModelAdapter]] = {
    ("minicpmo", "4.5"): MiniCPMo45Adapter,
}


def get_adapter_class(model_id: str) -> type[ModelAdapter]:
    """Resolve an adapter from a Hugging Face model ID by name matching."""
    normalized = model_id.lower()

    if "qwen3-vl" in normalized or normalized == "jdopensource/joyai-vl-interaction":
        return Qwen3VLAdapter
    elif "wemm-video" in normalized:
        return WeMMVideoAdapter
    elif "qwen4-" in normalized or "qwen3.8-flash-next" in normalized:
        return Qwen4Adapter
    elif any(f"qwen3.{minor}-" in normalized for minor in (5, 6, 8)):
        return Qwen3_5Adapter
    elif "qwen3-omni" in normalized or normalized == "muyehuang/duplexomni":
        return Qwen3OmniAdapter
    elif "minicpm-o-4_5" in normalized or normalized == "internlm/sage-interaction":
        return MiniCPMo45Adapter
    elif "gemma-4-12b" in normalized:
        return Gemma4UnifiedAdapter
    elif "gemma-4" in normalized:
        return Gemma4Adapter
    elif "nemotron-3-nano-omni" in normalized:
        return NemotronAdapter
    elif "lfm3-omni" in normalized:
        return Lfm3OmniAdapter

    raise ValueError(f"Unsupported model: {model_id!r}. No matching adapter was found.")


def get_adapter_class_from_config(config: Any) -> type[ModelAdapter] | None:
    """Resolve an adapter from ``config.model_type``, or return ``None``."""
    model_type = getattr(config, "model_type", None)

    if not isinstance(model_type, str):
        return None

    for architecture in getattr(config, "architectures", None) or ():
        if architecture in ARCHITECTURE_ADAPTERS:
            return ARCHITECTURE_ADAPTERS[architecture]

    if model_type in MODEL_TYPE_ADAPTERS:
        return MODEL_TYPE_ADAPTERS[model_type]

    version = getattr(config, "version", None)
    if version is None:
        return None

    return VERSIONED_MODEL_TYPE_ADAPTERS.get((model_type, str(version)))


def resolve_adapter_class(model_id: str, config: Any = None) -> type[ModelAdapter]:
    """Resolve an adapter, preferring ``config.model_type`` over the model ID.

    Matching on the configuration works for local paths and renamed fine-tunes.
    The model ID is used as a fallback for configurations without a known
    ``model_type``.
    """
    adapter_class = get_adapter_class_from_config(config)
    if adapter_class is not None:
        return adapter_class

    try:
        return get_adapter_class(model_id)
    except ValueError:
        model_type = getattr(config, "model_type", None)
        detail = (
            f" (config.model_type={model_type!r})"
            if isinstance(model_type, str)
            else ""
        )
        raise ValueError(
            f"Unsupported model: {model_id!r}{detail}. No matching adapter was found."
        ) from None
