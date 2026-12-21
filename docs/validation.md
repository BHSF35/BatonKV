# Validation and release scope

## Reproduce the checks

Install the SDK in a fresh environment with a matching PyTorch and
torchvision pair. From a source checkout run the following commands.

```bash
python -m pip install '.[dev,hf]'
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m pytest -q
batonkv check
python examples/calibrate.py
python examples/paged.py
```

The CPU suite exercises the 13 preset fingerprints, rank fusion and
calibration gradients, independent dense attention references, batched GQA,
INT8 storage, streamed chunks, error recovery, page tables, and generation
with a tiny randomly initialized Qwen3-VL architecture. Transformers tests
are skipped without that optional dependency. The two local test environments
used Python 3.11 and PyTorch 2.8.0 with Transformers 4.57.6 and 5.27.0.
Each environment passed all 96 tests using the installed wheel.

## GPU smoke test

```bash
batonkv check --device cuda
python examples/paged.py --device cuda
python examples/verify_checkpoint.py /path/to/Qwen3-VL-4B-Instruct
```

The GPU results below were obtained with 0.2.0rc1. The 0.2.0rc2 release
retains the same SDK code and masks. The checkpoint script uses local
files only. It creates a 512 × 512 fixture
with red and blue halves and asks for the color of each half on successive
turns. It checks first-turn full-policy token parity with ordinary generation,
the expected responses and the physical KV bytes. A separate handoff check
uses rotated keys and values from this model in engine-shaped test buffers.

Observed two-turn results on one 48 GB NVIDIA vGPU with PyTorch 2.8.0+cu128,
Transformers 5.27.0, BF16 Qwen3-VL-4B-Instruct, and the Interp 25 preset
(`175052d44d1f378a`). No reserve was allocated. At the snapshot there were
306 cached logical positions, including 256 image positions.

| Storage | Answers | Retained visual slots | Allocated KV bytes |
| --- | --- | ---: | ---: |
| Dense BF16 | red, blue | 73,728 | 45,121,536 |
| BatonKV BF16 | red, blue | 19,296 | 17,252,352 |
| BatonKV INT8 | red, blue | 19,296 | 8,760,960 |

For the vLLM FlashAttention layout with native storage and the SGLang
token-major layout with INT8 storage, the three greedy continuation IDs
matched the corresponding uninterrupted runs. Both used post-RoPE tensors
from the 4B checkpoint repacked into fixture pages. On the independent
FP16 GQA check, maximum absolute differences from the dense reference were
0.000441 for native storage and 0.000519 for INT8 or less.

These values describe one check of implementation behavior. They do not
measure dataset accuracy, service throughput, peak GPU memory or long-video
capacity. The 32B policies were checked against frozen masks and model
geometry. The 32B checkpoint was not exercised in this SDK validation.
The page layout tests use tensors in the documented formats. No production
vLLM or SGLang scheduler was run.
