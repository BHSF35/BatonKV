# BatonKV 中文指南

[![arXiv](https://img.shields.io/badge/arXiv-2612.39449-b31b1b.svg)](https://arxiv.org/abs/2612.39449)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-005BAC.svg)](LICENSE)

源码按 [MITNC-1.0](LICENSE) 许可提供，许可证标识为 `LicenseRef-MITNC-1.0` · 论文见 [arXiv:2612.39449](https://arxiv.org/abs/2612.39449)。

BatonKV 用于多轮视觉问答。每轮新图片都用完整视觉信息预填充，并读取此前保留的缓存。写入缓存时，选中的 KV 头保留全部视觉位置，其他头默认每个预填充块保留最多四个均匀分布的锚点。所有头都保留文本历史。后续追问复用压缩后的实体缓存。

## 单卡 16 GB 笔记本 1,024 帧流式实测

![BatonKV 在 RTX 5080 Laptop 16 GB 上完成 1,024 帧流式推理与盲答](assets/batonkv_1024f_demo.gif)

以上画面全部来自 **RTX 5080 Laptop GPU（15.47 GiB 可用显存）** 上运行 [`examples/stream_1024f_demo.py`](examples/stream_1024f_demo.py) 的真实轨迹（[高清 MP4](assets/batonkv_1024f_demo.mp4)）：运行 `Qwen3-VL-4B-Instruct` 时，**Full KV (BF16)** 在第 **256 帧**触发真实 `CUDA OutOfMemoryError`；而使用默认预设 `TransformersSession(model, Policy.preset("4b"), storage="int8")` 顺利流入全部 **1,024 帧（`168,870` tokens）**，物理 KV 仅占 **4.26 GiB**（较 `23.19 GiB` 稠密 BF16 缩小 `5.44×`，峰值显存 `13.95 GiB`，均值 `9.7 fps`），并在不重编码图像的情况下准确盲答穿插在首（15%）、中（50%）、尾（85%）的三份真实文档细节（`3/3` 精确命中）。

## 快速运行

使用 Python 3.10 或更新版本，先按本机硬件安装匹配的 PyTorch 和 torchvision。在仓库根目录运行以下命令。

```bash
python -m pip install '.[hf]'
batonkv list
batonkv inspect --size 32b --budget 25 --tokens 336
batonkv check --device cpu
```

有 CUDA 和本地 4B Instruct 权重时，可以用自己的图片直接测试。

```bash
batonkv check --device cuda
python examples/chat.py photo.jpg --model /path/to/Qwen3-VL-4B-Instruct \
  --budget 25 --storage int8 --next-image second.jpg \
  --question '描述这张图。' --follow-up '对比第一张图，哪些地方发生了变化？'
```

## 在已有模型中使用

下面假设已经加载了匹配的 `model`、`processor` 和两张 PIL 图片 `first`、`second`。完整加载示例见 [chat.py](examples/chat.py)。

```python
from batonkv import Policy
from batonkv.adapters.transformers import TransformersSession

policy = Policy.preset("4b", budget=25)
with TransformersSession(model.eval(), policy, storage="native") as chat:
    print(chat.ask(processor, "左边是什么？", image=first))
    print(chat.ask(processor, "和第一张图相比，有什么变化？", image=second))
    print(chat.ask(processor, "第一张图的右边有什么？"))
    print(chat.cache.stats())
```

`ask()` 首轮传一张图片，后续每轮可以追加一张新图，也可以只发文字。只需传入本轮的新图，旧图不会重复编码。需要清空全部历史时再调用 `chat.reset()`。退出上下文会释放会话持有的缓存。

使用 `chat.generate(**batch)` 时，后续只送入本轮的新 ID（含轮次分隔符）。有新图时，随本轮 ID 传入匹配的 `pixel_values`、`image_grid_thw` 和处理器返回的模态标记。不要重复传入上一轮的回答或历史图片。返回值只包含本轮生成的 ID。暂不支持向已有会话追加视频。

## 选择接入方式

- **Transformers** 支持 Qwen3-VL-4B/32B-Instruct 预设。4B 默认 35 档，32B 默认 25 档。高层接口支持单条无填充对话，不支持 beam search、推测解码和连续批处理。
- **自有 PyTorch 推理循环** 可在 RoPE 之后调用 `BatonCache.prefill` 和 `step`。批内视觉位置必须一致。多块预填充每块独立选锚点。[运行时接口](docs/runtime.md)
- **vLLM、SGLang** 通过 worker 端适配器导入已经提交的分页缓存，再用 SDK 解码或交给 Transformers 续写。调用方需要固定原页面、传递位置元数据并管理原缓存生命周期。SDK 不会自动接管在线服务的调度和显存分配。[分页接入](docs/paged.md)
- **新模型和自定义掩码** 可传入按层和 KV 头排列的二值矩阵，也可以用离线标定接口。使用 Interp 时，需要调用方提供可微的教师强制损失函数。[标定接口](docs/calibration.md)

## 如何理解占用

`visual_fraction` 是视觉槽位保留率。`payload_bytes` 是含量化标度的有效缓存字节数，`nbytes` 还包含预留容量。`dense_bytes` 按原始张量精度和逻辑长度计算。以上均不包括模型权重、临时计算空间和框架未释放的原始页面。INT8 路径实际保存有符号字节，读取时解量化供注意力计算。

详见[验证记录和限制](docs/validation.md)及[掩码来源](docs/policies.md)。

## 引用

如果 BatonKV 对你的研究或工程有帮助，欢迎引用论文 [arXiv:2612.39449](https://arxiv.org/abs/2612.39449)：

```bibtex
@article{wang2026batonkv,
  title={BatonKV: Full-FOV Visual KV Group Selection for Unseen Multi-Turn Queries in Vision-Language Models},
  author={Wang, Xiyao and Yuan, Peijiang and Wang, Haoran and Su, Feng},
  journal={arXiv preprint arXiv:2612.39449},
  year={2026},
  url={https://arxiv.org/abs/2612.39449}
}
```

## 许可证

本 SDK 采用 [MIT + NO CLAUDE License（MITNC-1.0）](LICENSE)。第 2 条将 Anthropic, PBC 及该条界定的关联方等主体排除在授权范围外。再分发时须保留规定的声明和排除条款。独立用户选择开发工具的具体条件见第 2(c) 条。模型权重另按提供方的许可使用。
