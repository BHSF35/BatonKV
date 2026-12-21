# BatonKV 中文指南

源码按 [MITNC-1.0](LICENSE) 许可提供，许可证标识为 `LicenseRef-MITNC-1.0`。

BatonKV 用于多轮视觉问答。首轮预填充使用完整视觉信息。之后，选中的 KV 头保留全部视觉位置，其他头默认保留四个均匀分布的锚点。所有头都保留文本历史。后续追问复用压缩后的实体缓存。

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
  --budget 25 --storage int8 --question '描述这张图。' --follow-up '右边有什么？'
```

## 在已有模型中使用

下面假设已经加载了匹配的 `model`、`processor` 和 PIL 图片 `image`。完整加载示例见 [chat.py](examples/chat.py)。

```python
from batonkv import Policy
from batonkv.adapters.transformers import TransformersSession

policy = Policy.preset("4b", budget=25)
with TransformersSession(model.eval(), policy, storage="native") as chat:
    print(chat.ask(processor, "左边是什么？", image=image))
    print(chat.ask(processor, "右边呢？"))
    print(chat.cache.stats())
```

同一会话只在首轮传图片，后续只传新问题。更换图片请先调用 `chat.reset()`。退出上下文后会释放 SDK 持有的缓存。若已有处理器输出，可以调用 `chat.generate(**batch)`，后续只送入包含轮次分隔符的新文本 ID。返回值只包含本轮生成的 ID。

## 选择接入方式

- **Transformers** 支持 Qwen3-VL-4B/32B-Instruct 预设。4B 默认 35 档，32B 默认 25 档。高层接口支持单条无填充对话，不支持 beam search、推测解码和连续批处理。
- **自有 PyTorch 推理循环** 可在 RoPE 之后调用 `BatonCache.prefill` 和 `step`。批内视觉位置必须一致。多块预填充每块独立选锚点。[运行时接口](docs/runtime.md)
- **vLLM、SGLang** 通过 worker 端适配器导入已经提交的分页缓存，再用 SDK 解码或交给 Transformers 续写。调用方需要固定原页面、传递位置元数据并管理原缓存生命周期。SDK 不会自动接管在线服务的调度和显存分配。[分页接入](docs/paged.md)
- **新模型和自定义掩码** 可传入按层和 KV 头排列的二值矩阵，也可以用离线标定接口。使用 Interp 时，需要调用方提供可微的教师强制损失函数。[标定接口](docs/calibration.md)

## 如何理解占用

`visual_fraction` 是视觉槽位保留率。`payload_bytes` 是含量化标度的有效缓存字节数，`nbytes` 还包含预留容量。`dense_bytes` 按原始张量精度和逻辑长度计算。以上均不包括模型权重、临时计算空间和框架未释放的原始页面。INT8 路径实际保存有符号字节，读取时解量化供注意力计算。

详见[验证记录和限制](docs/validation.md)及[掩码来源](docs/policies.md)。

## 许可证

本 SDK 采用 [MIT + NO CLAUDE License（MITNC-1.0）](LICENSE)。第 2 条将 Anthropic, PBC 及该条界定的关联方等主体排除在授权范围外。再分发时须保留规定的声明和排除条款。独立用户选择开发工具的具体条件见第 2(c) 条。模型权重另按提供方的许可使用。
