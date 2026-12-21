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
Each environment passed all 102 tests using the installed 0.2.0rc3 wheel.
For interleaved text and image turns, the full-head policy matched a fresh
dense replay on generated IDs and multimodal RoPE deltas. Logits were
compared at absolute tolerance 2e-6 and relative tolerance 2e-5.
The tests also cover two new images in one processor batch, incorrect
grid ordering, new images after importing a prefix and cleanup if the
vision encoder raises an exception.

## GPU smoke test

```bash
batonkv check --device cuda
python examples/paged.py --device cuda
python examples/verify_checkpoint.py /path/to/Qwen3-VL-4B-Instruct
```

The GPU checks used the installed 0.2.0rc3 wheel. The checkpoint script
reads local files only. It creates a 512 × 512 fixture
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

### Adding pictures during a conversation

The same run tested three pictures over five turns. The first two questions
asked about the left halves of two different pictures. Turn three asked
about the right half of the first. Turn four introduced a third, solid
white picture. Turn five asked about the right half of the second. Neither
right-hand color appeared in an earlier answer.

The script checks the complete token sequence after each dense turn against
ordinary Transformers generation from a fresh rendering of the full chat.
It checks per-turn tower calls and retained slot counts in all three modes.
It reports the color score separately. All three runs answered **Red,
Yellow, Blue, White, Green**. Each encoded 256, 240 and 168 new visual tokens
on turns one, two and four, respectively. Neither text-only turn invoked
the vision encoder. All five dense sequences matched full replay.

| Cache | Colors correct | Final visual slots retained | Final KV bytes | Reduction vs. dense BF16 |
| --- | ---: | ---: | ---: | ---: |
| Dense BF16 | 5/5 | 191,232 | 118,554,624 | 0% |
| BatonKV BF16 | 5/5 | 50,400 | 46,448,640 | 60.8% |
| BatonKV INT8 | 5/5 | 50,400 | 23,587,200 | 80.1% |

The last column compares the final allocated KV buffers, including text
and quantization scales. It excludes model weights, activations and temporary
buffers. Exact token parity with dense replay is only checked for the
full-head mode.

### Scope

These values describe one check of implementation behavior. They do not
measure dataset accuracy, service throughput, peak GPU memory or long-video
capacity. The 32B policies were checked against frozen masks and model
geometry. The 32B checkpoint was not exercised in this SDK validation.
The page layout tests use tensors in the documented formats. No production
vLLM or SGLang scheduler was run.
