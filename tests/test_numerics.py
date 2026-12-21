"""Compare streaming KV attention to a dense, unpruned timeline with explicit masks."""

import math

import pytest
import torch

from batonkv.cache import BatonCache
from batonkv.policy import Policy


def _stored(x, storage):
    """Reference round trip, with an independent scale per K or V vector."""
    if storage == "native":
        return x.clone()
    scale = (x.float().abs().amax(-1, keepdim=True) / 127).clamp_min(1e-8)
    codes = (x.float() / scale).round().clamp(-127, 127)
    return codes.to(x.dtype) * scale.half().to(x.dtype)


def _dense(q, k, v, visible):
    # GQA maps consecutive query heads to the same KV head. Keep the full
    # timeline, including evicted tokens, and mask them before normalizing.
    groups = q.size(1) // k.size(1)
    positions = torch.arange(k.size(2), device=k.device)
    frontier = positions[-q.size(2) :]
    causal = positions[None, :] <= frontier[:, None]
    allowed = visible.repeat_interleave(groups, dim=0)[:, None, :] & causal
    keys = k.double().repeat_interleave(groups, dim=1)
    values = v.double().repeat_interleave(groups, dim=1)
    scores = (q.double() @ keys.transpose(-1, -2)) / math.sqrt(q.size(-1))
    probs = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
    return (probs @ values).to(q.dtype)


# Visual positions are counted across the entire chunk, ignoring intervening
# text. List the retained positions independently of the SDK's sampling code.
CHUNKS = [
    ("tvvvvtvvvvvt", [0, 1, 4, 5, 7, 10, 11]),  # Two visual regions, nine patches
    ("vvvvvv", [0, 2, 3, 5]),  # Six patches, with nonintegral anchor spacing
    ("tvvt", [0, 1, 2, 3]),  # Shorter than the anchor count
    ("t", [0]),
    ("tttt", [0, 1, 2, 3]),  # A follow-up prompt with causal attention
]


@pytest.mark.parametrize("storage", ["native", "int8"])
@pytest.mark.parametrize(
    ("heads", "groups"),
    [([0, 1, 0], 3), ([1, 0, 1], 1), ([0, 0, 0], 2), ([1, 1, 1], 2)],
    ids=["gqa", "mha", "anchors-only", "full"],
)
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_stream_matches_dense_attention(device, storage, heads, groups):
    batch, n_kv, dim = 2, len(heads), 16
    dtype = torch.float16 if device == "cuda" else torch.float32
    generator = torch.Generator().manual_seed(719)
    cache = BatonCache(Policy.from_mask([heads]), storage=storage, reserve=6 if groups == 3 else 0)
    keys = torch.empty(batch, n_kv, 0, dim, device=device, dtype=dtype)
    values = torch.empty_like(keys)
    kept = torch.empty(n_kv, 0, dtype=torch.bool, device=device)

    n_visual = 0
    for block, (tokens, sparse_positions) in enumerate(CHUNKS):
        visual = torch.tensor([t == "v" for t in tokens], device=device)
        # Non-contiguous inputs, as produced by an attention projection.
        projection = torch.randn(batch, len(tokens), n_kv * (groups + 2), dim, generator=generator)
        q, k, v = (
            projection.to(device, dtype).transpose(1, 2).split([groups * n_kv, n_kv, n_kv], dim=1)
        )
        v[0, 0, 0].zero_()  # A zero vector must quantize without NaNs.
        saved_k, saved_v = _stored(k, storage), _stored(v, storage)
        current = torch.ones(n_kv, len(tokens), device=device, dtype=torch.bool)
        visible = torch.cat([kept, current], dim=1)
        if "v" in tokens:
            # A prefill sees every current token, before pruning or quantization.
            expected = _dense(q, torch.cat([keys, k], 2), torch.cat([values, v], 2), visible)
            actual = cache.prefill(0, q, k, v, visual)
        else:
            # Decode attends to the newly appended text in its stored precision.
            expected = _dense(
                q,
                torch.cat([keys, saved_k], 2),
                torch.cat([values, saved_v], 2),
                visible,
            )
            actual = cache.step(0, q, k, v)
        tol = 2e-3 if device == "cuda" else 2e-6
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)

        current[:] = torch.tensor(heads, device=device)[:, None]
        current[:, sparse_positions] = True
        kept = torch.cat([kept, current], dim=1)
        keys = torch.cat([keys, saved_k], dim=2)
        values = torch.cat([values, saved_v], dim=2)
        assert cache.seq_len == kept.size(1)
        per_vector = dim + 2 if storage == "int8" else dim * q.element_size()
        payload = batch * int(kept.sum()) * 2 * per_vector
        n_visual += tokens.count("v")
        n_text = kept.size(1) - n_visual
        stats = cache.stats()
        assert stats["payload_bytes"] == payload
        assert stats["dense_bytes"] == 2 * keys.numel() * keys.element_size()
        assert stats["visual_slots"] == batch * n_kv * n_visual
        assert stats["retained_visual_slots"] == batch * (int(kept.sum()) - n_kv * n_text)
        assert cache.nbytes >= payload
        if block == 0 or not cache.reserve:
            assert cache.nbytes == payload
        # Simulate a fused projection buffer being reused by the caller.
        k.fill_(float("nan"))
        v.fill_(float("nan"))


@pytest.mark.parametrize(("anchors", "kept"), [(1, [0]), (3, [0, 2, 5]), (8, list(range(6)))])
def test_custom_anchor_positions(anchors, kept):
    # Uniform attention to basis vectors exposes the exact retained positions.
    # For 3 anchors the midpoint is 2.5, which rounds to the even index 2.
    cache = BatonCache(Policy.from_mask([[0]], anchors=anchors))
    values = torch.eye(6)[None, None]
    cache.append(0, values, values, torch.ones(6, dtype=torch.bool))
    output = cache.attend(0, torch.zeros(1, 1, 1, 6))
    torch.testing.assert_close(output.flatten(), values[0, 0, kept].mean(0))


def test_invalid_gqa_does_not_modify_cache():
    cache = BatonCache(Policy.from_mask([[1, 0, 0]]))
    keys = torch.ones(1, 3, 7, 8)
    cache.append(0, keys, keys, torch.ones(7, dtype=torch.bool))
    before = (cache.seq_len, cache.nbytes)
    q = torch.ones(1, 5, 1, 8)
    with pytest.raises(ValueError):
        cache.step(0, q, keys[:, :, :1], keys[:, :, :1])
    assert (cache.seq_len, cache.nbytes) == before


def test_default_dtype_does_not_change_indices():
    from batonkv import VisualPlan

    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        plan = VisualPlan.compile(torch.ones(1024, dtype=torch.bool))
        assert plan.indices.tolist() == [0, 341, 682, 1023]
    finally:
        torch.set_default_dtype(default)


def test_spare_capacity_survives_context_switch_and_failed_decode():
    k = torch.zeros(1, 2, 1, 4)
    cache = BatonCache(Policy([[1, 0]]), reserve=4)
    with torch.inference_mode():
        cache.append(0, k, k)
        cache.step(0, k, k, k)
    cache.step(0, k, k, k)
    before = cache.stats()
    with pytest.raises(ValueError, match="scale"):
        cache.step(0, k, k, k, scale=float("nan"))
    assert cache.stats() == before
    cache.step(0, k, k, k)
    assert cache.seq_len == 4
