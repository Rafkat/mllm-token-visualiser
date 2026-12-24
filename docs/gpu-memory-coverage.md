# GPU memory coverage

[Documentation index](README.md) · [Memory estimates](kv-cache.md)

All 26 checkpoints below passed CPU checks for text, image and video
prompts. The audio column identifies 13 additional checks. This covers
every [documented family](models.md) and 91 prompts in total. The final
column identifies the seven checkpoints with measured GPU peaks.
Sharing an adapter with a measured checkpoint does not establish accuracy
on a different model size.

## Checkpoints

The weights column counts the stored parameters of the complete checkpoint
at their published dtypes, including FP8 where applicable. Loading a subset
or casting weights can change residency. **19 of these 26 checkpoints
exceed 12 GiB in weights alone.** A smaller checkpoint can still run out
of memory with activations, cache, CUDA overhead and other processes.

| Checkpoint and pinned revision | Weights (GiB) | Audio checked | GPU peak measured |
|---|---:|:---:|:---:|
| [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) | 3.96 | — | Yes |
| [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17) | 8.27 | — | Yes |
| [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) | 16.33 | — | — |
| [Qwen/Qwen3-VL-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct/tree/9c4b90e1e4ba969fd3b5378b57d966d725f1b86c) | 57.87 | — | — |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) | 4.24 | — | Yes |
| [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) | 17.98 | — | — |
| [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/345d467b117d1fd5eda9b879a5988de9ae5f47a7) | 66.97 | — | — |
| [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) | 51.75 | — | — |
| [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) | 335.28 | — | — |
| [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) | 105.84 | — | — |
| [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/tree/26291f793822fb6be9555850f06dfe95f2d7e695) | 65.68 | Yes | — |
| [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) | 9.54 | Yes | Yes |
| [google/gemma-4-e4b-it](https://huggingface.co/google/gemma-4-e4b-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c) | 14.89 | Yes | — |
| [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d) | 22.28 | Yes | — |
| [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) | 48.07 | — | — |
| [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475) | 58.25 | — | — |
| [LiquidAI/LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B/tree/8a1db8d1217a2d50931d2b2e65038c9b362e2a83) | 4.04 | Yes | Yes |
| [tencent/WeMM-Video-2B](https://huggingface.co/tencent/WeMM-Video-2B/tree/f569414674a7452f60352c2981ee68f7c548e7f8) | 6.12 | Yes | Yes |
| [tencent/WeMM-Video-4B](https://huggingface.co/tencent/WeMM-Video-4B/tree/1395220576a271d7440d0167036cb969eb776b36) | 10.45 | Yes | Yes |
| [tencent/WeMM-Video-9B](https://huggingface.co/tencent/WeMM-Video-9B/tree/27b8237c2fee14cd89545891bf712b6729a258a7) | 19.54 | Yes | — |
| [tencent/WeMM-Video-35BA3B](https://huggingface.co/tencent/WeMM-Video-35BA3B/tree/39451f402ac8f81db404bcc951ac2b2d25ae8d6a) | 67.39 | Yes | — |
| [openbmb/MiniCPM-o-4_5](https://huggingface.co/openbmb/MiniCPM-o-4_5/tree/fb09628e98b1f55d8d5b863e0eccfcdd11bff499) | 17.46 | Yes | — |
| [nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8/tree/0acd4b1c237eab45d3977b1b46631919e9a75774) | 32.77 | Yes | — |
| [internlm/Sage-Interaction](https://huggingface.co/internlm/Sage-Interaction/tree/f9c82a44ed3ed773daf2bfe042eac320029649ed) | 17.46 | Yes | — |
| [jdopensource/JoyAI-VL-Interaction](https://huggingface.co/jdopensource/JoyAI-VL-Interaction/tree/86124c620faddd7be7b7f2722f29cd5192f21c38) | 16.33 | — | — |
| [MuyeHuang/DuplexOmni](https://huggingface.co/MuyeHuang/DuplexOmni/tree/b8a5ff6395ae51460d0402424fbd3359614a901a) | 65.68 | Yes | — |

## What the regression tests check

The [fixture](../tests/fixtures/memory-coverage.csv) records published
parameter counts by dtype, expected adapter, BF16 KV bytes at 544
positions and the number of prompt positions for each tested modality.
An empty audio field means that case was omitted. The ordinary unit test
checks registry coverage, names and parameter byte widths offline.

The optional [processor test](../tests/test_memory_coverage.py) downloads
processor files at those revisions and runs on CPU. It checks prompt
counts against the snapshot and verifies the cache budget for a reply
of 32 additional positions. Each prompt uses “Describe this briefly.”
alone or after one media item. Image and audio come from the example
assets. Video uses a four-second 320×224 clip at 8 fps.

Run from the repository root with the locked development dependencies.
The second flag allows execution of code from the pinned model repositories.
Omit it to skip those checkpoints.

```console
MLLM_TOKENS_MEMORY_MATRIX=1 MLLM_TOKENS_TRUST_REMOTE_CODE=1 uv run pytest -q tests/test_memory_coverage.py
```

These are regression checks. A passing test confirms processor and
estimator behaviour for the specified inputs. It cannot certify GPU fit.

## Additional RTX 3060 measurements

LFM3-Omni-2B, WeMM-Video-2B and Gemma 4 E2B each generated text in 18
batch-one BF16 runs. Each run compared the processor's active input IDs
with the report and measured peak PyTorch allocation through generation
of up to eight tokens. Per checkpoint, nine prompts were text only,
three used square images (224, 512 and 1024 pixels per side), three used
audio excerpts (2, 9 and 24 seconds) and three used 512×320 videos
(4, 8 and 12 seconds). A four-second Gemma clip needed 8 fps to supply
32 frames. The other clips used 4 fps.

| Model | Image error (MiB) | Audio error (MiB) | Video error (MiB) |
|---|---:|---:|---:|
| LFM3-Omni-2B | −21 to −17 | −57 to −21 | −18 to −17 |
| WeMM-Video-2B | −30 to −12 | −27 to −5 | −12 to −4 |
| Gemma 4 E2B | +4 | +20 to +87 | −16 to −15 |

Errors are the estimate minus the measured peak, rounded to MiB, from
[the benchmarked revision](https://github.com/Rafkat/mllm-token-visualiser/tree/399c35def5b154cd1ef3fc198735ceb4067cef8e).
The GPU runs used PyTorch 2.13.0 and Transformers 5.26.0 except WeMM
generation on 5.2.0 with optional kernel decoration disabled. LFM3 used
its PyTorch convolution path and model revision
[481be81f](https://huggingface.co/LiquidAI/LFM3-Omni-2B/tree/481be81f08f3a8f6bec402b3f413a8f07fa9f660),
which differs from the CPU fixture. Gemma used eager audio attention.
The [memory guide](kv-cache.md#measurements) describes earlier video
measurements. These small samples are not error bounds. Reserve headroom
and validate deployment workloads on the target hardware.

### 4B checkpoints

[These runs](https://github.com/Rafkat/mllm-token-visualiser/tree/750707e7280066de11f5eada56beb2dcdf09617d)
used the pinned 4B revisions, BF16, batch one, SDPA and eight greedy
output tokens. Peak allocation includes resident weights and excludes
unused allocator reserves. Signed error is the estimate minus that peak.

| Model | Cases | Largest prompt | Peak | Mean absolute error | Signed error |
|---|---:|---:|---:|---:|---:|
| Qwen3-VL-4B-Instruct | 15 | 6,152 | 9.629 GiB | 95.31 MiB | −91.12 to +312.01 MiB |
| WeMM-Video-4B | 18 | 1,036 | 10.781 GiB | 21.18 MiB | −45.09 to −7.38 MiB |

Each model ran nine text, three image and three video cases. WeMM also
ran three audio cases. Both used PyTorch 2.13.0 with Transformers 5.26.0
for Qwen and 5.2.0 for WeMM with optional kernel decoration disabled.
All 33 measured KV sizes matched the prompt plus seven positions because
the last generated token had yet to enter the cache. WeMM separately
retained 49.5 MiB of recurrent and convolution state.

WeMM failed to load with the process limited to 91.5% of VRAM. A fresh
process with expandable segments and a 95% limit succeeded. Both settings
changed together. Only about 606 MiB remained free at the tightest
observed point after generation. Allow for other GPU users and test
larger inputs before relying on a 12 GiB card.
