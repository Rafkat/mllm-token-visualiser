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

    KV_ASSUMPTIONS = (
        "KV cache: only full_attention layers (text_config.layer_types) keep "
        "keys and values per position; the fixed-size state of the "
        "linear_attention layers does not grow with the prompt and is not "
        "included in KV bytes. GPU budgets estimate it separately when "
        "the required dimensions are available.",
    )

    ASSUMPTIONS = Qwen3VLAdapter.ASSUMPTIONS + KV_ASSUMPTIONS

    # Measured on Qwen3.5-2B (scripts/frame_count_check.py).
    ACTIVATION_VECTORS_PER_TOKEN = 40.8

    # Layer types that keep keys and values for every position.
    KV_LAYER_TYPES = ("full_attention", "indexed_attention")

    @classmethod
    def _num_kv_cache_layers(cls, config: Any) -> int:
        layer_types = getattr(config, "layer_types", None)
        if layer_types:
            return sum(1 for kind in layer_types if kind in cls.KV_LAYER_TYPES)
        interval = getattr(config, "full_attention_interval", None)
        if isinstance(interval, int) and interval > 0:
            return config.num_hidden_layers // interval
        return config.num_hidden_layers


class Qwen4Adapter(Qwen3_5Adapter):
    """Qwen4 (``qwen4``, ``qwen4_moe``) and Qwen3.8-Flash-Next (``qwen4_exp``).

    Qwen4's processor (``Qwen4VLProcessor``, in the checkpoint and in
    Transformers 5.26+) renders the chat in Python instead of Jinja, but
    ``apply_chat_template(tokenize=True, return_dict=True)`` returns the
    expanded IDs and the image and video grids like Qwen3-VL's. Its decoder
    is hybrid like Qwen3.5's, with ``indexed_attention`` layers: sparse
    attention that keeps full keys and values per position, and an indexer
    that also caches one compressed key (``indexer_kv_heads`` x
    ``indexer_head_dim``) per ``indexer_compress_ratio`` positions.
    """

    ACTIVATION_VECTORS_PER_TOKEN = None  # not measured

    ASSUMPTIONS = Qwen3_5Adapter.ASSUMPTIONS + (
        "Qwen4 indexed_attention layers also cache the indexer's compressed "
        "keys: indexer_kv_heads x indexer_head_dim values per "
        "indexer_compress_ratio positions; the uncompressed tail of fewer than "
        "indexer_compress_ratio positions is not included.",
    )

    def _indexer(self) -> tuple[int, int, int]:
        """(indexed layers, compressed-key bytes per group, ratio), or zeros."""
        config = self._kv_cache_config()
        layer_types = getattr(config, "layer_types", None) or []
        layers = sum(1 for kind in layer_types if kind == "indexed_attention")
        ratio = getattr(config, "indexer_compress_ratio", None)
        heads = getattr(config, "indexer_kv_heads", None)
        head_dim = getattr(config, "indexer_head_dim", None)
        if not layers or not all(
            isinstance(v, int) and v > 0 for v in (ratio, heads, head_dim)
        ):
            return 0, 0, 1
        return layers, heads * head_dim, ratio

    def _kv_cache_bytes(self, total_tokens: int, dtype: str) -> int:
        layers, values, ratio = self._indexer()
        indexer = layers * values * self._dtype_bytes(dtype) * (total_tokens // ratio)
        return total_tokens * super()._kv_cache_bytes_per_token(dtype) + indexer

    def _kv_cache_bytes_per_token(self, dtype: str) -> int:
        """Keys and values per position plus the indexer's share, rounded up."""
        layers, values, ratio = self._indexer()
        indexer = layers * values * self._dtype_bytes(dtype)
        return super()._kv_cache_bytes_per_token(dtype) + -(-indexer // ratio)
