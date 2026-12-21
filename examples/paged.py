"""Snapshot a non-contiguous prefix, then continue through the SDK's attention path.

Default mode uses synthetic vLLM-shaped tensors and runs on CPU. Optional
modes exercise an installed backend on its own device with small test buffers.
"""

from __future__ import annotations

import argparse

import torch

from batonkv.adapters.paged import attend_decode, from_sglang, from_vllm
from batonkv.cache import BatonCache
from batonkv.policy import Policy


def snapshot(policy, backend, key, value, visual):
    # Two non-contiguous pages, with three valid tokens on the second.
    device = key.device
    blocks = torch.tensor([3, 1], device=device, dtype=torch.int32)
    offsets = torch.arange(len(visual), device=device)
    slots = blocks[offsets // 16] * 16 + offsets % 16
    if backend == "sglang":
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        pool = MHATokenToKVPool(
            size=48,
            page_size=16,
            dtype=key.dtype,
            head_num=2,
            head_dim=64,
            layer_num=1,
            device=str(device),
            enable_memory_saver=False,
        )
        # Populate only this private fixture. The adapter never writes to the pool.
        k, v = pool.get_kv_buffer(0)
        k[slots], v[slots] = key, value
        return from_sglang(policy, pool, slots, visual)

    shape = (2, 4, 16, 2, 64)
    if backend == "vllm":
        from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

        # vLLM 0.16.x FlashAttention exposes this contract.
        shape = FlashAttentionBackend.get_kv_cache_shape(
            num_blocks=4, block_size=16, num_kv_heads=2, head_size=64
        )
        if shape != (2, 4, 16, 2, 64):
            raise ValueError(f"Unexpected FlashAttention layout {shape}. See docs/paged.md.")
    layer = torch.zeros(shape, dtype=key.dtype, device=device)
    layer[0, slots // 16, slots % 16] = key
    layer[1, slots // 16, slots % 16] = value
    return from_vllm(policy, [layer], blocks, visual, layout="flash_attn")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["tensor", "vllm", "sglang"], default="tensor")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.manual_seed(12)
    dtype = torch.float16 if torch.device(args.device).type == "cuda" else torch.float32
    policy = Policy.from_mask([[True, False]], anchors=2)
    visual = torch.tensor([False] + [True] * 16 + [False, False], device=args.device)
    key, value = torch.randn(2, 19, 2, 64, device=args.device, dtype=dtype)
    cache = snapshot(policy, args.backend, key, value, visual)

    reference = BatonCache(policy)
    reference.append(0, key.transpose(0, 1)[None], value.transpose(0, 1)[None], visual)
    print(
        f"Prefix: {cache.seq_len} tokens, {cache.nbytes} bytes, dense KV {key.nbytes + value.nbytes} bytes"
    )
    query = torch.randn(1, 4, 64, device=args.device, dtype=dtype)
    k_new, v_new = torch.randn(2, 1, 2, 64, device=args.device, dtype=dtype)
    output = attend_decode(cache, 0, query, k_new, v_new)
    expected = attend_decode(reference, 0, query, k_new, v_new)
    torch.testing.assert_close(output, expected)
    print(f"Verified decode output {tuple(output.shape)} for {args.backend}")


if __name__ == "__main__":
    main()
