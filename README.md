# BatonKV

[![arXiv](https://img.shields.io/badge/arXiv-2612.39449-b31b1b.svg)](https://arxiv.org/abs/2612.39449)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-005BAC.svg)](LICENSE)

Source available under [MITNC-1.0](LICENSE) · `LicenseRef-MITNC-1.0`, to support **DECLAUDE** actions.

**Keep image detail available for follow-up questions.** BatonKV stores all visual
positions on selected KV heads and a small set of evenly spaced anchors on the
others. All heads keep the text history. The first chunk uses dense attention.
Later turns reuse physically smaller tensors and the original logical positions.

[Paper (arXiv:2612.39449)](https://arxiv.org/abs/2612.39449) · [中文指南](README.zh-CN.md) · [Policies](docs/policies.md) · [PyTorch API](docs/runtime.md) · [Paged KV](docs/paged.md) · [Calibration](docs/calibration.md) · [Validation](docs/validation.md)

## 1,024-Frame Streaming on a Single 16 GB Laptop GPU

![BatonKV 1,024-Frame Streaming Demo on RTX 5080 Laptop 16 GB](assets/batonkv_1024f_demo.gif)

Measured live on an **RTX 5080 Laptop GPU (15.47 GiB usable VRAM)** running `Qwen3-VL-4B-Instruct` via [`examples/stream_1024f_demo.py`](examples/stream_1024f_demo.py) ([HD MP4](assets/batonkv_1024f_demo.mp4)): **Full KV (BF16)** hits `CUDA OutOfMemoryError` at **Frame 256**, whereas `TransformersSession(model, Policy.preset("4b"), storage="int8")` streams all **1,024 frames (`168,870` tokens)** in **4.26 GiB** physical KV (`5.44×` smaller than `23.19 GiB` dense BF16, `13.95 GiB` peak VRAM, `9.7 fps`) and answers unseen follow-up queries on three embedded documents at 15%, 50%, and 85% (`3/3` exact recall, zero re-encoding).

## Install from a checkout

Use Python 3.10+ and a PyTorch build matched to your hardware. Install the core
for a custom attention loop, or add the Transformers integration.

```bash
python -m pip install .
batonkv check
batonkv inspect --size 32b --budget 25 --tokens 336
python -m pip install '.[hf]'
```

The first check runs on CPU without a checkpoint. For CUDA use
`batonkv check --device cuda`. To load a local checkpoint, run
`python examples/chat.py photo.jpg --model /path/to/Qwen3-VL-4B-Instruct`.
Add `--next-image second.jpg` to include a new image in the second turn.
Leaving out `--model` allows Transformers to download the named model.

## Ask about two images in the same conversation

```python
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from batonkv import Policy
from batonkv.adapters.transformers import TransformersSession

policy = Policy.preset("4b", budget=25)
processor = AutoProcessor.from_pretrained(policy.model_id)
model = Qwen3VLForConditionalGeneration.from_pretrained(
    policy.model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
).to("cuda").eval()

with Image.open("photo.jpg") as image, TransformersSession(model, policy) as chat:
    print(chat.ask(processor, "Describe the image.", image=image.convert("RGB")))
    with Image.open("second.jpg") as second:
        print(chat.ask(processor, "What changed?", image=second.convert("RGB")))
    print(chat.ask(processor, "What was on the right in the first image?"))
    print(chat.cache.stats())
```

Pass only the new image on each turn. The session encodes it once and
adds it to the existing compact cache. A text-only question reuses all prior
images. Call `chat.reset()` to discard history and begin a separate dialogue.

Use `storage="int8"` in the session constructor to store K and V as signed
bytes with independent FP16 scales per token and head. Attention reads them in
the query dtype. The model weights remain unchanged. Set `reserve=32` to trade
some spare capacity for fewer reallocations during decoding.

## Integration options

| API | Use case | Scope |
| --- | --- | --- |
| `BatonCache` | PyTorch SDPA with MHA or GQA | Post-RoPE tensors, batched shared layouts, streaming chunks |
| `TransformersSession` | Hugging Face generation with new images or text on later turns | Qwen3-VL Instruct, one unpadded dialogue per session |
| `from_vllm` | Snapshot committed vLLM blocks | FlashAttention, FlashInfer and packed views |
| `from_sglang` | Snapshot committed SGLang MHA slots | Token-major and paged head-major views |
| `TransformersSession.from_prefix` | Resume an imported cache | Requires exact token IDs and original multimodal RoPE delta |

The paged adapters are worker-side bridges. They copy one request into SDK
storage for a custom decode loop or Transformers continuation. They do not
replace a live server's allocator, scheduler or attention backend. The source
engine owns its pages until it releases them. See [handoff examples](docs/paged.md).

## Choose a budget

`batonkv list` shows the 13 packaged masks for Qwen3-VL-4B-Instruct and
Qwen3-VL-32B-Instruct. The defaults are Interp 35 and 25, respectively.
Each budget identifies a frozen selection of layer–head pairs.
For 32B at budget 25 and 336 visual positions, the 128 selected pairs retain
all 336 positions while the other 384 keep four. That uses **44,544 of
172,032 visual slots**. Text KV, weights and temporary workspace are separate.

For another model, bring a compatible `Policy.from_mask(...)` or use
[offline calibration](docs/calibration.md). Mask geometry alone cannot establish
model compatibility. No checkpoints, evaluation datasets or external credentials
are included.

## Development

```bash
python -m pip install -e '.[hf,dev]'
python -m pytest -q
ruff check src tests examples
ruff format --check src tests examples
python -m build
python -m twine check --strict dist/*.whl dist/*.tar.gz
```

## Citation

If you find BatonKV useful in your research or applications, please cite our paper:

```bibtex
@article{wang2026batonkv,
  title={BatonKV: Full-FOV Visual KV Group Selection for Unseen Multi-Turn Queries in Vision-Language Models},
  author={Wang, Xiyao and Yuan, Peijiang and Wang, Haoran and Su, Feng},
  journal={arXiv preprint arXiv:2612.39449},
  year={2026},
  url={https://arxiv.org/abs/2612.39449}
}
```

## License

The [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) excludes Anthropic, PBC
and the other parties defined in Section 2. Preserve the required notices
and exclusion when redistributing the SDK. Section 2(c) addresses independent
users' choice of tools. Checkpoint providers set their own model terms.
