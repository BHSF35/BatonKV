# Runtime guide

## Use PyTorch directly

Call the SDK inside a decoder layer, after positional encoding and before
the attention output projection. Query heads sharing one KV head must be
contiguous. Inputs and outputs use `[batch, heads, time, head_dim]`.
Every row of a batch must share the same token layout. Use separate caches
for unrelated requests.

```python
import torch
from batonkv import BatonCache, Policy, VisualPlan

# One decoder layer, two KV heads and four query heads.
policy = Policy.from_mask([[1, 0]], anchors=2)
cache = BatonCache(policy, storage="native", reserve=16)
visual = torch.tensor([False] + [True] * 12 + [False, False])
plan = VisualPlan.compile(visual, anchors=policy.anchors)
q = torch.randn(1, 4, 15, 64)
k, v = torch.randn(2, 1, 2, 15, 64)
first = cache.prefill(0, q, k, v, plan)
next_q = torch.randn(1, 4, 2, 64)
next_k, next_v = torch.randn(2, 1, 2, 2, 64)
follow_up = cache.step(0, next_q, next_k, next_v)
assert cache.seq_len == 17
assert cache.stats()["retained_visual_slots"] == 14
```

In a multi-layer decoder call each operation once per layer. Read the logical
position **before** starting a new chunk. Compute the positional embeddings
for that chunk with the model's own position logic. Layer zero advances
`seq_len` as soon as its write succeeds. Use `get_seq_length(i)` for the
logical length at another layer. A cache belongs to one model revision and
one sequence of calls. Do not share it between concurrent requests.

| Operation | Semantics |
| --- | --- |
| `prefill(i, q, k, v, visual_mask)` | Attend to retained history and the complete causal current chunk, then physically select its slots. |
| `step(i, q, k, v)` | Append all new text slots and attend to them causally. Supports multiple tokens per call. |
| `append(i, k, v, visual_mask=None)` | Import a chunk without attention. Omitting the mask means all text. |
| `attend(i, q, causal=False)` | Read retained KV without writing. In causal mode the queries must correspond to a contiguous, fully retained suffix. |
| `stats()` | Return logical length, active and allocated KV bytes and visual slot counts. |
| `reset()` | Release the request buffers while keeping the policy. |

An optional `scale` overrides the standard attention scale. Use an unpadded
boolean mask of shape `[time]` where true means an image or video position.
Compute a `VisualPlan` once per chunk and reuse it across layers. Treat its
indices as immutable. Separate prefill calls allocate anchors separately.
Multiple images in one call share one anchor set. Chunking can therefore
change both retained positions and activations relative to a single prefill.
For a new visual chunk, use `prefill`. For text only, use `step` after the
initial prefill. Causality is aligned to the end of each retained sequence.

## Physical storage

Within each layer, full and compact heads have separate tensors. Every
group owns its KV memory. Native storage uses the input dtype. INT8 stores
each key and value vector as signed bytes with a separate FP16 scale.
For a vector of width D, a KV pair takes 2 × (D + 2) bytes in INT8.
Quantization is symmetric, using the maximum absolute component divided by
127 with a scale floor of 1e-8 before conversion to FP16. The current
prefill chunk participates at its original precision before storage.
Text updates use the stored precision immediately.

The `reserve` option controls extra token capacity on expansion after the
initial allocation. Zero minimizes spare space. A positive value reduces
reallocation frequency at the cost of storage. `payload_bytes` counts used
KV data and scales. `nbytes` includes spare capacity. `dense_bytes` is a
comparison at the input dtype and logical length. The counts exclude model
weights, head indices, image features, source pages, allocator overhead and
temporary attention or dequantization buffers. A device may fall back to a
materialized causal mask for multi-token updates. The SDK makes no fixed
latency, peak memory or maximum context guarantee.

## Hugging Face generation

`TransformersSession` uses the model's own generation loop. It registers one
stateless function through the Transformers
[attention interface](https://huggingface.co/docs/transformers/en/attention_interface).
During generation, it temporarily selects the function on the text attention
layers, attaches an argument hook and supplies a cache reporting the original
logical lengths. The vision tower runs through the model. The adapter saves
and restores each layer's configuration and the model's RoPE delta even if
generation fails. A failed model call clears the affected session.

Start with `session.ask(processor, question, image=first)`. Use
`session.ask(processor, follow_up, image=second)` to add one more image,
or omit `image` for a text-only question. Each new image goes through the
vision encoder once. A fresh visual chunk attends to the retained history
and its complete causal input. Each such chunk receives its own anchors.
Cache usage grows with the retained slots for each image and all text.
Call `reset()` to discard the dialogue and start again.

For manual formatting, pass the first processor batch to
`session.generate(**batch)`. Later batches must contain only the new turn,
including role delimiters. For new images include their matching placeholder
spans, `pixel_values`, `image_grid_thw` and any `mm_token_type_ids` returned
by the processor. Do not resend earlier turns, answers or pixels. The method
returns only new IDs. The session automatically submits the last sampled ID
if it has not yet reached the cache. For a fully committed imported prefix
it starts at the first fresh ID. Spatial positions use the model's own
multimodal position calculation plus the previous logical length and RoPE
delta. Appending video to an existing session is unsupported.

The high-level adapter supports single-device Qwen3-VL Instruct in eval mode,
one unpadded dialogue per session and ordinary greedy decoding or sampling.
SDK calls on the same model are serialized. Use the
model exclusively during each call and one caller per session. External
concurrent model calls, static caches, custom masks, beam search, speculative
decoding, compilation and continuous batching are outside this interface.
Check [paged handoff](paged.md) for separate worker integration.
