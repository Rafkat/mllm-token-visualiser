# KV-cache estimation

[Documentation index](README.md) · [Project README](../README.md)

How the decoder KV-cache size is estimated for each model family. Per-model layouts (hybrid, sliding-window, shared layers) are described with each model in [Supported models](models.md).

See [GPU memory coverage](gpu-memory-coverage.md) for per-checkpoint measurements and processor tests.

Every report includes the estimate, for the analysed prompt and per token; `--kv-dtype` (`bfloat16` by default, `float16`, `float32`, or `float8`) sets the cache's element size:

```bash
mllm-tokens analyze google/gemma-4-e4b-it examples/assets/image_sample.jpg "Describe." --kv-dtype float8
mllm-tokens compare examples/assets/image_sample.jpg "Describe." -m google/gemma-4-e4b-it -m Qwen/Qwen3-VL-8B-Instruct
```

In Python:

```python
from mllm_tokens import Analyzer, Image, Message, Text

analyzer = Analyzer.from_pretrained("google/gemma-4-e4b-it")
report = analyzer.analyze(
    [Message.user(Image("examples/assets/image_sample.jpg"), Text("Describe."))]
)
print(report.kv_cache_bytes, report.kv_cache_bytes_per_token)
print(report.kv_cache_bytes_by_kind())  # split in proportion to token counts
print(report.metadata["kv_cache"])  # layers, heads, head size, dtype
print(analyzer.kv_cache_bytes(100_000))  # any context length, same layer layout
```

For a conventional decoder transformer, the approximate cache cost per active context position is:

```text
2 × num_hidden_layers × num_key_value_heads × head_dim × dtype_bytes
```

The factor `2` represents keys and values. Query heads are not used because queries are not retained in the KV cache.

Gemma 4 layers differ, so its estimate is summed layer by layer, following `Gemma4TextAttention` and transformers' `DynamicCache`:

- Full-attention layers use `global_head_dim` (512) and, when `attention_k_eq_v` is set, `num_global_key_value_heads`.
- The last `num_kv_shared_layers` layers reuse earlier layers' keys and values and add nothing (E2B: 20 of 35, E4B: 18 of 42).
- Sliding-window layers keep at most `sliding_window - 1` positions.

This matches the bytes held by a real `DynamicCache` exactly: we checked E2B, E4B, 26B-A4B, 31B, and 12B layouts with transformers 5.14.1 and 5.26.0 (and E2B to 31B also with 5.24.1). Because the total no longer grows linearly, `kv_cache_bytes_per_token` is the average over the analysed context, and `kv_cache_bytes_by_kind()` splits the total in proportion to token counts.

## What each family's estimate counts

| Family | Layers counted | Not included |
|---|---|---|
| Qwen3-VL, MiniCPM-o 4.5 | every decoder layer (the formula above) | |
| Qwen3-Omni | the Thinker text decoder | the Talker's generation cache |
| Qwen3.5 / 3.6 / 3.8, WeMM-Video | `full_attention` layers (one in four) | the fixed-size state of the linear-attention layers |
| Qwen4, Qwen3.8-Flash-Next | `indexed_attention` layers, plus the indexer's compressed keys (one per four positions) | the uncompressed indexer tail (fewer than four positions) |
| Gemma 4 | per layer, as above: sliding-window, shared-KV, and full-attention layers | |
| LFM3-Omni | `full_attention` layers, and `sliding_attention` layers up to their 255-position window | the fixed-size state of the `conv` layers |
| Nemotron 3 Nano Omni | attention layers in `hybrid_override_pattern` (6 of 52) | the recurrent Mamba-2 state |

Gemma 4's layouts were checked against a real `DynamicCache`, and the hybrid Qwen3.5, Qwen4, and LFM3-Omni layouts against the cache Transformers builds for a small model with the same layer pattern; details are with each model in [Supported models](models.md). Where layers have windows, the cache stops growing linearly: `fit --memory` therefore asks the adapter for the cache size at each length (`Analyzer.kv_cache_bytes`) rather than dividing by an average per token.

All values are architectural estimates. They exclude model weights, encoder activations, temporary attention buffers, framework overhead, and allocator fragmentation; for weights and activations, see [Total GPU memory](#total-gpu-memory-memory-fit---gpu-memory).

## Total GPU memory (`memory`, `fit --gpu-memory`)

`memory` prints analysis warnings alongside the estimate. Its JSON includes `requested_options`, `accepted_options` and `warnings` so you can check whether the adapter ignored any settings.

The KV cache is one part of what a GPU needs. `mllm-tokens memory` estimates the following components for one prompt, and `fit --gpu-memory` finds the largest input whose total fits a card:

- **Weights**: the checkpoint's parameter counts per dtype, from the Hub's safetensors metadata (or the headers of every top-level `.safetensors` file in a local folder, which should contain just one checkpoint). No weights are downloaded. `--weights-dtype bfloat16` counts floating-point weights at that dtype, as when a checkpoint is loaded with `dtype=...`. The whole checkpoint is counted, including parts a run may not load, such as an omni model's speech decoder or multi-token-prediction layers.
- **KV cache** for the prompt plus `--new-tokens`.
- **Fixed state** for Qwen3.5 text decoders with known linear-attention dimensions. Each layer holds its convolution history in bfloat16 and a recurrent matrix per value head in float32. At batch one the measured 2B state is 19,759,104 bytes across 18 layers. Both GPU budgets count it once. `--memory` remains KV-only. `fixed_state_bytes` is null for unsupported layouts or missing dimensions.
- **Activations**: the transient peak of the prefill (vision encoder and decoder), estimated as prompt tokens × vectors per token × the text `hidden_size` × 2 bytes. The vectors per token were measured per family; families without a measurement use 80, rounded up from the largest measured factor (77.6).

```bash
mllm-tokens memory Qwen/Qwen3-VL-8B-Instruct examples/assets/video_sample.mp4 "Describe." --new-tokens 512 --gpu 24GiB
mllm-tokens fit video -m Qwen/Qwen3.5-9B -m google/gemma-4-e4b-it --gpu-memory 24GiB
```

In Python:

```python
from mllm_tokens import Analyzer, Message, Text, Video

analyzer = Analyzer.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
report = analyzer.analyze(
    [Message.user(Video("examples/assets/video_sample.mp4"), Text("Describe."))]
)
estimate = analyzer.estimate_gpu_memory(report, new_tokens=512)
print(estimate.weights_bytes, estimate.kv_cache_bytes, estimate.activation_bytes)
print(estimate.total_bytes / 2**30, "GiB")
```

### GPU headroom

Use `--gpu-margin` to leave space for the CUDA runtime, allocator caching or other work. Choose a margin for your workload. The default is zero.

```bash
mllm-tokens memory Qwen/Qwen3-VL-2B-Instruct examples/assets/video_sample.mp4 "Describe." --new-tokens 512 --gpu 12GiB --gpu-margin 512MiB
mllm-tokens fit video -m Qwen/Qwen3-VL-2B-Instruct --gpu-memory 12GiB --gpu-margin 512MiB --reserve 512 --max 20
```

In Python pass `gpu_margin_bytes=512 * 2**20` to `Analyzer.estimate_gpu_memory` or `fit`. For `memory`, `total_bytes` remains the estimated allocation. The comparison and exit status use `required_bytes = total_bytes + gpu_margin_bytes`. With a GPU limit, equality fits and one byte over returns exit status 1. `fit` deducts the margin once from `gpu_memory_bytes` before computing the token budget. The separate `--reserve` option accounts for answer positions in the context and KV cache.

The `activation_confidence` field identifies the evidence behind the estimate. These labels give no statistical error bounds. A fit without a GPU budget leaves the field empty.

| Label | Basis |
|---|---|
| `text-calibrated` | Text-only reports matching a measured bfloat16 decoder layout within its tested length range |
| `family-calibrated` | Video input with a factor measured on video prompts from this model family |
| `extrapolated` | A family's video factor applied to another modality or a bare token count |
| `fallback` | A common factor for a family without measurements |

For example, on an RTX 3060 with Qwen3-VL-2B-Instruct, batch 1, bfloat16, SDPA and 512 generated tokens, a 12,054-token video prompt peaked at 6,750 MiB versus an estimate of 6,751 MiB. The original video factor predicted 7,398 MiB for a 15,012-token text prompt that peaked at 6,483 MiB. Text prompts skip the vision encoder.

Text-only profiles were measured on an RTX 3060 with batch one and
bfloat16 SDPA. `activation_bytes` includes the listed overhead. The
decoder layout must match, with image, video and audio counts explicitly
zero. WeMM uses its own profile even though its text decoder matches
Qwen3.5. Gemma's full and sliding layers have different head sizes.

| Model | Vectors per token | Overhead (MiB) | Maximum prompt tokens |
|---|---:|---:|---:|
| Qwen3-VL-2B-Instruct | 14 | 16 | 15,016 |
| Qwen3.5-2B | 30 | 24 | 15,016 |
| LFM3-Omni-2B | 20 | 16 | 6,155 |
| WeMM-Video-2B | 26 | 34 | 6,156 |
| Gemma 4 E2B | 35 | 0 | 5,049 |

The tests used Transformers 5.26.0 except WeMM generation on 5.2.0.
Bare counts, other layouts, different requested dtypes and longer prompts
retain the family estimate. Crossing the profile boundary can change the
estimate abruptly. The checkpoint total still includes unused tensors.
In a follow-up with a different repeated phrase and five prompt lengths
(222–13,946 positions, 4–160 generated tokens), mean absolute peak error
fell from 400 to 35 MiB for Qwen3-VL-2B and from 384 to 133 MiB for
Qwen3.5-2B. Both estimates got worse on the shortest prompt. These runs
used the same two checkpoints and GPU.

For the other three models, five repeated-text inputs per checkpoint
informed each fit. On four more lengths using a different repeated phrase
and eight generated tokens, mean absolute peak error fell from 75 to 7 MiB
for LFM3, 33 to 5 MiB for WeMM and 304 to 14 MiB for Gemma. The comparison
uses the previous video factors for LFM3 and Gemma and the Qwen3.5 text
factor for WeMM. Image, audio and video estimates are unchanged. These
are small samples on one GPU. Leave headroom for other workloads.

### Measurements

The activation factors come from `scripts/frame_count_check.py`, which records `torch.cuda.max_memory_allocated` while each model answers video prompts. Of 70 historical attempts, 66 recorded a peak on an RTX 4070 (bfloat16 weights, batch 1, 631–13,161 prompt tokens, Transformers 5.26.0 except WeMM-Video on 5.2.0). Three Gemma 4 generations ran out of memory and one input failed preprocessing. The table shows historical calibration results on completed runs before the separate fixed-state term. It does not measure accuracy on independent data.

| Model | Weights | Vectors per token | Estimate − measured peak |
|---|---:|---:|---:|
| Qwen3-VL-2B (Qwen3-VL) | 3.96 GiB | 28.0 | −0.03 to +0.01 GiB |
| Qwen3.5-2B (Qwen3.5) | 4.24 GiB | 40.8 | +0.04 to +0.16 GiB |
| WeMM-Video-2B | 6.12 GiB | 41.9 | −0.02 to −0.01 GiB |
| LFM3-Omni-2B | 4.04 GiB | 28.8 | −0.02 to −0.01 GiB |
| Gemma 4 E2B (Gemma 4) | 9.54 GiB | 77.6 | +0.02 to +0.03 GiB |

Qwen3.5's estimate is high because its checkpoint has multi-token-prediction weights that the run does not load. Gemma 4 E2B ran out of memory at 128 frames (9,391 prompt tokens), where the estimate is 11.7 GiB on the 12 GiB card.

Read the estimate with its limits:

- The factors were measured on 2B-class models. A larger model in the same family has the same vision encoder and a wider decoder, so its factor per hidden-size vector is probably smaller, and the estimate errs high.
- Text-only prompts outside the measured profiles use the video estimate, which can run high.
- Qwen4, Gemma 4 12B, Qwen3-Omni, MiniCPM-o, and Nemotron have no measurement; their activations use the fallback factor of 80.
- The total estimates peak PyTorch allocation. The CUDA context and memory the allocator keeps cached add to what `nvidia-smi` shows, typically a few hundred MiB.
- Other attention kernels, batch sizes, quantisation, and serving engines such as vLLM, which reserves a fixed share of the card, are not modelled.
