# Moving a paged prefix into BatonKV

Use this bridge in a worker that owns the request's KV pages. It snapshots one
committed prefix into a standalone `BatonCache`. A custom decode loop can then
use the SDK for attention. The stock vLLM and SGLang schedulers continue to own
their original allocations. There is no change to the running server's attention
backend, allocator or throughput by importing this module.

## Choose a layout

Pass each layer's **logical tensor view**. The stride order of the underlying
allocation can differ. The adapter indexes requested slots and never flattens
the whole pool. Here `P` is the number of physical pages, `N` the page size,
`H` the KV head count and `D` the head dimension.

| Source | Adapter argument | Logical shape per layer |
|---|---|---|
| [vLLM 0.16.0 FlashAttention](https://docs.vllm.ai/en/v0.16.0/api/vllm/v1/attention/backends/flash_attn/) | `layout="flash_attn"` | `[2, P, N, H, D]` |
| [vLLM 0.16.0 FlashInfer](https://docs.vllm.ai/en/v0.16.0/api/vllm/v1/attention/backends/flashinfer/) | `layout="flashinfer"` | `[P, 2, N, H, D]` |
| [vLLM FlashAttention with K/V concatenated in the last axis](https://docs.vllm.ai/en/latest/api/vllm/v1/attention/backends/flash_attn/) | `layout="packed"` | `[P, H, N, 2*D]`, K then V |
| [SGLang 0.5.8 MHA pool](https://github.com/sgl-project/sglang/blob/v0.5.8/python/sglang/srt/mem_cache/memory_pool.py) | `pool.get_kv_buffer(layer_id)` | Separate K and V, each `[slots, H, D]` |
| [SGLang paged HND MHA buffers](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/memory_pool.py) | `pool.get_kv_buffer(layer_id)` | Separate K and V, each `[P, H, N, D]` |

Check the actual view when upgrading. The backend name alone cannot determine
its shape. Inputs must be unquantized FP16, BF16 or FP32 with uniform geometry
on one device, in attention layer order. Use dense full-attention models without
pipeline, context or tensor parallel sharding. The bridge does not reconstruct
missing sliding-window pages, latent caches or FP8 scales.

## Transfer a prefix

The caller must have exclusive authorization to read the selected request's
pages. Address checks cannot establish ownership. Pin the pages and the mapping
until the read finishes. Run on the producer stream after committed KV writes,
or synchronize with the producer's event before the snapshot. On CUDA, record
an event after the snapshot and wait for it before reusing the source slots on
another stream. Snapshot construction performs bounds checks that may synchronize
the host and device. Keep it outside CUDA graph capture.

Build a 1-D Boolean mask from the **expanded, unpadded token stream**. Its length
is the number of committed logical tokens. Image and video embedding positions
are true. Text and the visual boundary markers are false. Do not include the
next sampled token until it has passed through all attention layers.

```python
from batonkv.adapters.paged import from_vllm, from_sglang, attend_decode
from batonkv.policy import Policy

policy = Policy.preset("4b")
policy.validate_config(hf_config)
ids = expanded_input_ids[:committed_length]
visual = (ids == hf_config.image_token_id) | (ids == hf_config.video_token_id)
```

For vLLM, use the layer views and block table of the same full-attention group.
The table must address the page size in those views. Each active entry is a
physical page ID in logical order. This assumes the [vLLM null block](https://github.com/vllm-project/vllm/blob/v0.16.0/vllm/v1/core/block_pool.py)
is block zero.

```python
cache = from_vllm(
    policy, layer_kv_views, attn_metadata.block_table[row], visual,
    layout="flash_attn", storage="native",
)
```

For SGLang, use the token row of the same request. The values are physical
slot IDs, even for paged allocation. The [first page is reserved for padding](https://github.com/sgl-project/sglang/blob/v0.5.8/python/sglang/srt/mem_cache/allocator.py).

```python
slots = req_to_token_pool.req_to_token[request_slot, :committed_length]
cache = from_sglang(policy, token_to_kv_pool, slots, visual, storage="native")
```

Both functions ignore unused address entries after the prefix. They reject
repeated active addresses. Choose `storage="int8"` to quantize the destination.
Use `reserve=64` to leave room for 64 more tokens on each cache expansion
during text decoding. The default `reserve=0` minimizes unused capacity.
`cache.nbytes` counts SDK KV storage. Budget separately for the source pages,
the per-layer gather and attention workspace. Only the engine can retire its
original pages through its normal ownership and reference-counting protocol.

## Continue one request

For each new text chunk, project Q/K/V and apply the model's positional encoding
to Q and K using the original logical positions. Preserve any model-specific
rotary offsets and scheduler state separately. At each layer call the following
once, supplying one request's tensors in `[tokens, heads, dim]` format.

```python
context = attend_decode(cache, layer_idx, q, k, v, scale=attention_scale)
hidden = output_projection(context.flatten(1))
```

`attend_decode` appends K and V, applies causal attention and returns a contiguous
`[tokens, query_heads, dim]` tensor. Complete every layer before starting the
next chunk. Unequal head lengths cannot be written back as an ordinary dense
page table without changing attention semantics. The output boundary is the
attention result for the model's own projection. Keep the compressed cache with
the custom decode loop.

## Verify the bridge

Run `python examples/paged.py` on CPU to check a scattered, partially filled
prefix and its next token. The example creates new private buffers. To exercise
an installed framework in an isolated CUDA environment, choose one of these
commands with the corresponding dependency already installed.

```sh
# vLLM 0.16.0 FlashAttention shape provider
python examples/paged.py --backend vllm --device cuda
# SGLang 0.5.8 MHATokenToKVPool allocation and retrieval
python examples/paged.py --backend sglang --device cuda
```

The unit tests verify tensor contracts and compare decoded outputs with explicit
per-head attention. These checks do not start a scheduler or measure serving
speed.

## Resume with Qwen3-VL in Transformers

Use this route to continue on a compatible Hugging Face model without
implementing a decode loop. The snapshot must contain **all** layers for
one unpadded prefix. Obtain the original token IDs and the multimodal RoPE
delta from the producer before handing off the request.

```python
from batonkv.adapters.transformers import TransformersSession

with TransformersSession.from_prefix(
    model, cache, ids.reshape(1, -1), rope_deltas=delta.reshape(1, 1)
) as session:
    generated = session.generate(uncached_ids, max_new_tokens=32)
```

The session takes ownership of the compact cache. The model weights, KV
dtype, RoPE convention, positions and query-head order must match the
producer. Supply token IDs on the model device. A sampled token absent from
the snapshot must be included in `uncached_ids` exactly once. If the
producer cannot export the original position metadata, re-prefill from the
image. The number of retained KV slots cannot recover that metadata.

After handoff, a fresh image turn uses the same [per-turn inputs](runtime.md)
as an ordinary session. Send only the new pixels and grids. Use `generate`
to include any uncommitted token from the producer before the new turn.
Once the session itself has generated an answer, it tracks pending tokens
automatically.

The round-trip tests prefill a small real Qwen3-VL architecture, lay out its
rotated KV in paged tensors, import them, and compare continuation against
a session using the same policy. They cover native and INT8 storage. They
do not exercise an engine's scheduler.
