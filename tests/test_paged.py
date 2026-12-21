"""Read real tensor layouts in logical request order and compare with explicit attention."""

import math

import pytest
import torch

from batonkv.adapters.paged import attend_decode, from_sglang, from_vllm
from batonkv.cache import BatonCache
from batonkv.policy import Policy

POLICY = Policy.from_mask([[1, 0], [0, 1]], anchors=2)
VISUAL = torch.tensor([False, True, True, False, True, True, True])
BLOCKS = torch.tensor([3, 1, -1], dtype=torch.int32)
SLOTS = torch.tensor([12, 13, 14, 15, 4, 5, 6, -1])


def _layers():
    generator = torch.Generator().manual_seed(71)
    return [torch.randn(2, 4, 4, 2, 8, generator=generator) for _ in range(2)]


class Pool:
    """Only the public buffer retrieval contract of an MHA pool."""

    page_size = 4
    layer_num = 2
    start_layer = 0

    def __init__(self, layers, hnd=False):
        self.layers = layers
        self.hnd = hnd
        self.reads = []

    def get_kv_buffer(self, layer_id):
        self.reads.append(layer_id)
        k, v = self.layers[layer_id]
        if self.hnd:
            return k.transpose(1, 2), v.transpose(1, 2)
        return k.flatten(0, 1), v.flatten(0, 1)


def _reference(layer, query, k, v, k_new, v_new, scale):
    # The two anchors are visual positions 1 and 6 in this interleaved prompt.
    outputs = []
    for i, q in enumerate(query):
        row = []
        for h in range(4):
            kvh = h // 2
            kept = list(range(7)) if layer == kvh else [0, 1, 3, 6]
            keys = torch.cat([k[kept, kvh], k_new[: i + 1, kvh]])
            values = torch.cat([v[kept, kvh], v_new[: i + 1, kvh]])
            row.append(((keys @ q[h]) * scale).softmax(dim=0) @ values)
        outputs.append(torch.stack(row))
    return torch.stack(outputs)


@pytest.mark.parametrize("layout", ["flash_attn", "flashinfer", "packed", "sglang", "sglang_hnd"])
def test_paged_decode_matches_independent_causal_attention(layout):
    layers = _layers()
    before = [x.clone() for x in layers]
    if layout.startswith("sglang"):
        buffers = layers
        pool = Pool(layers, hnd=layout == "sglang_hnd")
        originals = before
        cache = from_sglang(POLICY, pool, SLOTS, VISUAL)
        assert pool.reads == [0, 1]
    else:
        if layout == "flash_attn":
            buffers = layers
        elif layout == "flashinfer":
            buffers = [x.transpose(0, 1) for x in layers]  # intentionally strided
        else:
            buffers = [torch.cat([x[0], x[1]], dim=-1).transpose(1, 2) for x in layers]
        originals = [x.clone() for x in buffers]
        cache = from_vllm(POLICY, buffers, BLOCKS, VISUAL, layout=layout)
    for buffer, original in zip(buffers, originals):
        torch.testing.assert_close(buffer, original)
        buffer.fill_(float("nan"))  # simulate immediate block reuse
    assert cache.seq_len == 7
    assert cache.nbytes == 2 * (7 + 4) * 2 * 8 * 4  # layers, slots, K+V, D, float32
    g = torch.Generator().manual_seed(22)
    for i, layer in enumerate(before):
        query = torch.randn(3, 4, 8, generator=g)
        key, value = torch.randn(2, 3, 2, 8, generator=g)
        actual = attend_decode(cache, i, query, key, value, scale=0.21)
        k, v = layer.flatten(1, 2)[:, SLOTS[:7]]
        expected = _reference(i, query, k, v, key, value, scale=0.21)
        torch.testing.assert_close(actual, expected)
        assert actual.is_contiguous()
    assert cache.seq_len == 10


@pytest.mark.parametrize("storage", ["native", "int8"])
def test_indirect_slot_order_matches_direct_append(storage):
    layers = _layers()
    slots = torch.tensor([13, 6, 9, 14, 4, 11, 8], dtype=torch.int32)
    cache = from_sglang(POLICY, Pool(layers), slots, VISUAL, storage=storage)
    direct = BatonCache(POLICY, storage=storage)
    for i, layer in enumerate(layers):
        k, v = layer.flatten(1, 2)[:, slots].transpose(1, 2)
        direct.append(i, k[None], v[None], VISUAL)
    assert cache.nbytes == direct.nbytes
    for i in range(len(layers)):
        q = torch.ones(1, 4, 1, 8) / math.sqrt(8)
        torch.testing.assert_close(cache.attend(i, q), direct.attend(i, q))


@pytest.mark.parametrize("blocks", [[1], [1, -1], [1, 4], [0, 2], [2, 2], [[3, 1]], [3.0, 1.0]])
def test_vllm_rejects_invalid_active_pages(blocks):
    with pytest.raises(ValueError):
        from_vllm(POLICY, _layers(), torch.tensor(blocks), VISUAL, layout="flash_attn")


@pytest.mark.parametrize("bad_slot", [0, 3, -1, 16, 13])
def test_sglang_rejects_invalid_or_padded_slots(bad_slot):
    slots = SLOTS.clone()
    slots[2] = bad_slot
    with pytest.raises(ValueError):
        from_sglang(POLICY, Pool(_layers()), slots, VISUAL)


def test_reject_unsupported_views_and_policies():
    layers = _layers()
    with pytest.raises(ValueError, match="layer"):
        from_vllm(POLICY, layers[:1], BLOCKS, VISUAL, layout="flash_attn")
    with pytest.raises(ValueError, match="layout"):
        from_vllm(POLICY, layers, BLOCKS, VISUAL, layout="auto")
    with pytest.raises(ValueError, match="axis"):
        from_vllm(POLICY, layers, BLOCKS, VISUAL, layout="flashinfer")
    with pytest.raises(ValueError, match="packed"):
        from_vllm(POLICY, [x[0, :, :, :, :7] for x in layers], BLOCKS, VISUAL, layout="packed")
    with pytest.raises(ValueError, match="floating-point"):
        from_vllm(POLICY, [x.byte() for x in layers], BLOCKS, VISUAL, layout="flash_attn")
    with pytest.raises(ValueError, match="head count"):
        from_sglang(Policy.from_mask([[1], [0]]), Pool(layers), SLOTS, VISUAL)
    with pytest.raises(ValueError, match="visual_mask"):
        from_sglang(POLICY, Pool(layers), SLOTS, VISUAL.int())
    pool = Pool(layers)
    pool.start_layer = 2
    with pytest.raises(ValueError, match="layer zero"):
        from_sglang(POLICY, pool, SLOTS, VISUAL)
    assert pool.reads == []


def test_reject_invalid_decode_before_appending():
    cache = from_sglang(POLICY, Pool(_layers()), SLOTS, VISUAL)
    with pytest.raises(ValueError, match="counts"):
        attend_decode(cache, 0, torch.ones(2, 4, 8), torch.ones(1, 2, 8), torch.ones(1, 2, 8))
    assert cache.seq_len == len(VISUAL)
