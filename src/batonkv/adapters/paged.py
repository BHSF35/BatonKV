"""Read a pinned request from paged KV storage and continue it outside the scheduler."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Literal, Protocol

import torch
from torch import Tensor

from ..cache import BatonCache, VisualPlan
from ..policy import Policy

VLLMLayout = Literal["flash_attn", "flashinfer", "packed"]
Storage = Literal["native", "int8"]


class MHAPool(Protocol):
    """Structural interface of SGLang's MHATokenToKVPool."""

    def get_kv_buffer(self, layer_id: int) -> tuple[Tensor, Tensor]: ...


def _vllm_views(layer: Tensor, layout: VLLMLayout) -> tuple[Tensor, Tensor]:
    # Return views with logical axes [pages, tokens, heads, dim]. Never
    # flatten or materialize a strided, server-sized pool to read one request.
    if layout == "packed":
        if layer.ndim != 4 or layer.shape[-1] % 2 or not layer.shape[-1]:
            raise ValueError("packed layout requires [pages, heads, tokens, 2 * head_dim]")
        return layer.transpose(1, 2).chunk(2, dim=-1)
    if layout not in ("flash_attn", "flashinfer"):
        raise ValueError("layout must be flash_attn, flashinfer or packed")
    axis = 0 if layout == "flash_attn" else 1
    if layer.ndim != 5 or layer.shape[axis] != 2:
        raise ValueError(f"{layout} requires a 5-D cache with the K/V pair at axis {axis}")
    return layer.unbind(axis)


def _sglang_views(pool: MHAPool, index: int) -> tuple[Tensor, Tensor]:
    k, v = pool.get_kv_buffer(index)
    if k.ndim != v.ndim or k.ndim not in (3, 4):
        raise ValueError("Expected SGLang [slots, heads, dim] or [pages, heads, tokens, dim]")
    if k.ndim == 3:
        return k.unsqueeze(1), v.unsqueeze(1)
    if k.shape[2] != getattr(pool, "page_size", k.shape[2]):
        raise ValueError("SGLang page size disagrees with the HND buffer")
    return k.transpose(1, 2), v.transpose(1, 2)


def _addresses(
    ids: Tensor,
    length: int,
    pages: int,
    width: int,
    *,
    block_table: bool,
    reserved: int,
) -> tuple[Tensor, Tensor]:
    if ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Supply a single 1-D int32 or int64 address row")
    count = (length + width - 1) // width if block_table else length
    if ids.numel() < count:
        raise ValueError("The address row is shorter than the prefix")
    # The unfilled tail of an allocator row may contain stale addresses.
    ids = ids[:count].to(torch.long)
    limit = pages if block_table else pages * width
    if ((ids < reserved) | (ids >= limit)).any():
        raise ValueError("Reserved or out-of-range address in the active prefix")
    if ids.unique().numel() != count:
        raise ValueError("Repeated active address in a single full-attention request")
    if block_table:
        offsets = torch.arange(length, device=ids.device)
        return ids[offsets // width], offsets % width
    return ids // width, ids % width


@torch.no_grad()
def _snapshot(
    policy: Policy,
    layers: Iterable[tuple[Tensor, Tensor]],
    ids: Tensor,
    visual_mask: Tensor,
    storage: Storage,
    *,
    reserve: int,
    block_table: bool,
    reserved: int,
) -> BatonCache:
    mask = torch.as_tensor(visual_mask)
    if mask.ndim != 1 or mask.dtype != torch.bool or not mask.numel():
        raise ValueError("visual_mask must be a nonempty 1-D bool tensor")
    cache = BatonCache(policy, storage=storage, reserve=reserve)
    for index, (k, v) in enumerate(layers):
        if k.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("Expected a floating-point source cache in FP16, BF16 or FP32")
        if k.shape != v.shape or k.device != v.device or k.dtype != v.dtype:
            raise ValueError("Keys and values must match in shape, device and dtype")
        pages, width, heads, dim = k.shape
        if heads != policy.shape[1] or min(pages, width, dim) < 1:
            raise ValueError("Invalid buffer dimensions or KV head count for the policy")
        signature = k.shape, k.device, k.dtype
        if index == 0:
            expected = signature
            plan = VisualPlan.compile(mask.to(k.device), policy.anchors)
            page, offset = _addresses(
                torch.as_tensor(ids, device=k.device),
                mask.numel(),
                pages,
                width,
                block_table=block_table,
                reserved=reserved,
            )
        elif signature != expected:
            raise ValueError("All layers must share a layout, device and dtype")
        # Advanced indexing produces independent storage even for a full policy.
        cache.append(
            index,
            k[page, offset].transpose(0, 1).unsqueeze(0),
            v[page, offset].transpose(0, 1).unsqueeze(0),
            plan,
        )
    return cache


def from_vllm(
    policy: Policy,
    layers: Sequence[Tensor],
    block_table: Tensor,
    visual_mask: Tensor,
    *,
    layout: VLLMLayout,
    storage: Storage = "native",
    reserve: int = 0,
) -> BatonCache:
    """Snapshot one committed vLLM request in attention-layer order.

    Pass a single block-table row. The length of the unpadded visual mask
    determines the active prefix. Block zero is reserved for the null block.
    See docs/paged.md for logical axis conventions and ownership requirements.
    """
    if len(layers) != policy.shape[0]:
        raise ValueError("Supply one buffer for each policy layer in model order")
    return _snapshot(
        policy,
        (_vllm_views(layer, layout) for layer in layers),
        block_table,
        visual_mask,
        storage,
        reserve=reserve,
        block_table=True,
        reserved=1,
    )


def from_sglang(
    policy: Policy,
    pool: MHAPool,
    token_indices: Tensor,
    visual_mask: Tensor,
    *,
    storage: Storage = "native",
    reserve: int = 0,
) -> BatonCache:
    """Snapshot one SGLang MHA request from its logical-to-physical token row.

    Token indices are slot IDs, including for paged allocation. SGLang reserves
    the first page for padding. The caller must keep source slots pinned.
    """
    count = policy.shape[0]
    if getattr(pool, "start_layer", 0) != 0 or getattr(pool, "layer_num", count) != count:
        raise ValueError("Expected a complete SGLang pool starting at layer zero")
    if getattr(pool, "is_quantized_kv_cache", False):
        raise ValueError("Quantized SGLang sources are unsupported")
    page_size = getattr(pool, "page_size", 1)
    if page_size < 1:
        raise ValueError("Invalid SGLang page size")
    return _snapshot(
        policy,
        (_sglang_views(pool, i) for i in range(count)),
        token_indices,
        visual_mask,
        storage,
        reserve=reserve,
        block_table=False,
        reserved=page_size,
    )


@torch.no_grad()
def attend_decode(
    cache: BatonCache,
    layer_idx: int,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    scale: float | None = None,
) -> Tensor:
    """Append text and return causal attention in [tokens, query_heads, dim].

    Pass one unpadded request at a time, after Q/K positional encoding. Invoke
    once per layer in a decode step. The caller owns the output projection.
    """
    if query.ndim != 3 or key.ndim != 3 or value.shape != key.shape:
        raise ValueError("Expected [tokens, heads, dim] tensors and matching K/V shapes")
    if query.shape[0] != key.shape[0] or query.shape[-1] != key.shape[-1]:
        raise ValueError("Query and key token counts and head dimensions must match")
    q, k, v = (x.transpose(0, 1).unsqueeze(0) for x in (query, key, value))
    result = cache.step(layer_idx, q, k, v, scale=scale)
    return result.squeeze(0).transpose(0, 1).contiguous()
