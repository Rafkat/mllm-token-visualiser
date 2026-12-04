from typing import Any

from mllm_tokens.adapters.qwen3vl import Qwen3VLAdapter


class Qwen3_5Adapter(Qwen3VLAdapter):
    """Qwen3.5, 3.6 and 3.8 (``qwen3_5``, ``qwen3_5_moe``).

    They use Qwen3-VL's processor (``Qwen3VLProcessor``), so images and video
    are counted the same way. The decoder is hybrid: ``layer_types`` mixes
    ``full_attention`` layers, which keep keys and values for every
    position, with ``linear_attention`` (Gated DeltaNet) layers, which keep a
    fixed-size state instead.
    """

    ASSUMPTIONS = Qwen3VLAdapter.ASSUMPTIONS + (
        "KV cache: only full_attention layers (text_config.layer_types) keep "
        "keys and values per position; the fixed-size state of the "
        "linear_attention layers does not grow with the prompt and is not "
        "included.",
    )

    @staticmethod
    def _num_kv_cache_layers(config: Any) -> int:
        layer_types = getattr(config, "layer_types", None)
        if layer_types:
            return sum(1 for kind in layer_types if kind == "full_attention")
        interval = getattr(config, "full_attention_interval", None)
        if isinstance(interval, int) and interval > 0:
            return config.num_hidden_layers // interval
        return config.num_hidden_layers
