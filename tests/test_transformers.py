"""Exercise an actual tiny Qwen3-VL vision tower, decoder and GenerationMixin offline."""

import inspect

import pytest
import torch

from batonkv import Policy

transformers = pytest.importorskip("transformers")
from batonkv.adapters.transformers import TransformersSession  # noqa: E402


@pytest.fixture
def tiny():
    torch.manual_seed(101)
    config = transformers.Qwen3VLConfig(
        image_token_id=55,
        video_token_id=56,
        vision_start_token_id=54,
        vision_end_token_id=57,
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=256,
            eos_token_id=63,
            pad_token_id=0,
            rope_scaling={
                "rope_type": "default",
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=48,
            num_heads=4,
            in_channels=3,
            patch_size=2,
            spatial_merge_size=2,
            temporal_patch_size=2,
            out_hidden_size=32,
            num_position_embeddings=64,
            deepstack_visual_indexes=[0],
        ),
    )
    model = transformers.Qwen3VLForConditionalGeneration(config).eval()
    model.generation_config.suppress_tokens = [54, 55, 56, 57]
    batch = dict(
        input_ids=torch.tensor([[8, 54] + [55] * 9 + [57, 9, 2]]),
        pixel_values=torch.randn(36, 24),
        image_grid_thw=torch.tensor([[1, 6, 6]]),
    )
    if "cache" in inspect.signature(model.forward).parameters:
        batch["mm_token_type_ids"] = (batch["input_ids"] == 55).int()
    return model, batch


def test_generate_two_turns_and_restore(tiny):
    model, batch = tiny
    attn = model.model.language_model.layers[0].self_attn
    saved = attn.config
    opts = dict(max_new_tokens=4, min_new_tokens=4, do_sample=False)
    ref = model.generate(**batch, **opts)
    suffix = torch.tensor([[13, 8, 3]])
    second = {**batch, "input_ids": torch.cat((ref, suffix), dim=1)}
    if "mm_token_type_ids" in second:
        second["mm_token_type_ids"] = (second["input_ids"] == 55).int()
    expected = model.generate(**second, **opts)
    with TransformersSession(model, Policy([[1, 1], [1, 1]])) as session:
        assert torch.equal(session.generate(**batch, **opts), ref[:, -4:])
        assert attn.config is saved
        assert torch.equal(session.generate(suffix, **opts), expected[:, -4:])
        assert session.cache.seq_len == expected.size(1) - 1
        assert session.cache.nbytes == session.cache.stats()["dense_bytes"]
    assert session.cache.nbytes == 0
    assert attn.config is saved
    assert not attn._forward_pre_hooks


@pytest.mark.parametrize("storage", ["native", "int8"])
def test_physical_compression(tiny, storage):
    model, batch = tiny
    session = TransformersSession(model, Policy([[1, 0], [0, 1]]), storage)
    session.generate(**batch, max_new_tokens=2, min_new_tokens=2)
    s = session.cache.stats()
    assert s["visual_slots"] == 36 and s["retained_visual_slots"] == 26
    assert s["nbytes"] < s["dense_bytes"]
    session.generate(torch.tensor([[6, 7]]), max_new_tokens=2)
    with pytest.raises(ValueError, match="Follow-ups"):
        session.generate(**batch)


def test_unsupported_and_exception_safety(tiny, monkeypatch):
    model, batch = tiny
    attn = model.model.language_model.layers[0].self_attn
    saved = attn.config
    session = TransformersSession(model, Policy([[0, 0], [0, 0]]))
    with pytest.raises(ValueError, match="Unsupported"):
        session.generate(**batch, num_beams=2)
    with pytest.raises(ValueError, match="Padding"):
        session.generate(**batch, attention_mask=torch.zeros_like(batch["input_ids"]))

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(model.model.language_model.layers[1].self_attn, "forward", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        session.generate(**batch)
    assert attn.config is saved and not attn._forward_pre_hooks
    assert not session.cache.nbytes


@pytest.mark.parametrize("adapter", ["vllm", "sglang"])
@pytest.mark.parametrize("storage", ["native", "int8"])
def test_paged_handoff(tiny, adapter, storage):
    """Use real post-RoPE tensors and resume a prefix at the very next token."""
    from batonkv.adapters.paged import from_sglang, from_vllm

    model, batch = tiny
    prefix = batch["input_ids"]
    suffix = torch.tensor([[9, 14, 11]])
    policy = Policy([[1, 0], [0, 1]])
    with torch.inference_mode():
        result = model(**batch, use_cache=True)
    dense = result.cache if hasattr(result, "cache") else result.past_key_values
    deltas = model.model.rope_deltas.clone()
    mask = prefix[0] == 55
    # Pack the committed prefix at nonzero slots in vLLM and SGLang order.
    buffers = []
    for layer in dense.layers:
        pair = torch.stack([layer.keys, layer.values]).transpose(2, 3)
        pad = torch.zeros(2, 2, 16, 2, 8)
        pad[:, 1:, : mask.numel()] = pair
        buffers.append(pad)
    if adapter == "vllm":
        cache = from_vllm(
            policy, buffers, torch.tensor([1]), mask, layout="flash_attn", storage=storage
        )
    else:

        class Pool:
            def get_kv_buffer(self, layer_id):
                return buffers[layer_id].flatten(1, 2).unbind(0)

        cache = from_sglang(
            policy, Pool(), torch.arange(16, 16 + mask.numel()), mask, storage=storage
        )
    # Generation leaves its final sampled ID outside the cache. Feed that ID
    # to the migrated prefix explicitly, then generate the same follow-up.
    with TransformersSession(model, policy, storage) as baseline:
        token = baseline.generate(**batch, max_new_tokens=1)
        ref = baseline.generate(suffix, max_new_tokens=4, min_new_tokens=4)
    with TransformersSession.from_prefix(model, cache, prefix, rope_deltas=deltas) as resumed:
        out = resumed.generate(torch.cat((token, suffix), 1), max_new_tokens=4, min_new_tokens=4)
        assert cache.seq_len == prefix.size(1) + suffix.size(1) + 4
        assert torch.equal(ref, out)
