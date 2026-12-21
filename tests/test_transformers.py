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
    session.generate(**batch, max_new_tokens=1)
    assert session.cache.stats()["visual_slots"] == 72
    assert session.cache.stats()["retained_visual_slots"] == 52
    assert not model.model._forward_pre_hooks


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


def _image_batch(h, w):
    # One frame, spatial merge size 2. Include real multimodal delimiters.
    ids = torch.tensor([[12, 54] + [55] * (h * w // 4) + [57, 7, 2]])
    return dict(
        input_ids=ids, image_grid_thw=torch.tensor([[1, h, w]]), pixel_values=torch.randn(h * w, 24)
    )


def _replay_batch(history, batches):
    batch = {
        "input_ids": history,
        "image_grid_thw": torch.cat([b["image_grid_thw"] for b in batches]),
        "pixel_values": torch.cat([b["pixel_values"] for b in batches]),
    }
    if "mm_token_type_ids" in batches[0]:
        batch["mm_token_type_ids"] = (history == 55).int()
    return batch


def test_three_images_interleaved_with_text_match_dense_replay(tiny):
    model, first = tiny
    policy = Policy([[1, 1], [1, 1]])
    turns = [
        first,
        {"input_ids": torch.tensor([[7, 8]])},
        _image_batch(4, 8),
        _image_batch(8, 6),
        {"input_ids": torch.tensor([[10, 3]])},
    ]
    transcript = torch.zeros((1, 0), dtype=torch.long)
    images = []
    outputs = []
    reference = []

    def record(module, args, result):
        outputs.append(result[:, -1].detach().clone())

    handle = model.lm_head.register_forward_hook(record)
    try:
        for step, turn in enumerate(turns):
            if "pixel_values" in turn:
                images.append(turn)
            transcript = torch.cat((transcript, turn["input_ids"]), dim=1)
            n = [1, 3, 2, 4, 2][step]
            outputs.clear()
            transcript = model.generate(
                **_replay_batch(transcript, images),
                do_sample=False,
                min_new_tokens=n,
                max_new_tokens=n,
            )
            reference.append(
                (transcript[:, -n:], torch.stack(outputs), model.model.rope_deltas.clone())
            )
        calls = []

        def count(module, args, result):
            calls.append(args[0].shape[0])

        tower = model.model.visual.register_forward_hook(count)
        try:
            with TransformersSession(model, policy, reserve=3) as session:
                for turn, (expected, logits, delta) in zip(turns, reference):
                    outputs.clear()
                    n = expected.shape[1]
                    out = session.generate(**turn, min_new_tokens=n, max_new_tokens=n)
                    torch.testing.assert_close(torch.stack(outputs), logits, atol=2e-6, rtol=2e-5)
                    assert torch.equal(out, expected)
                    assert torch.equal(session._deltas, delta)
                assert session.cache.seq_len == transcript.size(1) - 1
                assert session.cache.stats()["visual_slots"] == 4 * (9 + 8 + 12)
            assert calls == [36, 32, 48]
        finally:
            tower.remove()
    finally:
        handle.remove()


@pytest.mark.parametrize("storage", ["int8", "native"])
def test_resumed_prefix_accepts_image(tiny, storage):
    model, batch = tiny
    policy = Policy([[0, 1], [1, 0]])
    with TransformersSession(model, policy, storage) as producer:
        producer.generate(**batch, max_new_tokens=1)
        assert batch["input_ids"].size(1) == producer.cache.seq_len
        session = TransformersSession.from_prefix(
            model, producer.cache, batch["input_ids"], rope_deltas=producer._deltas
        )
        session.generate(**_image_batch(4, 6), max_new_tokens=1)
        assert session.cache.stats()["visual_slots"] == 4 * (9 + 6)
        assert session.cache.stats()["retained_visual_slots"] == 2 * (9 + 6 + 4 + 4)
        assert torch.equal(session._deltas, torch.tensor([[-9]]))


def test_bad_image_inputs_leave_dialogue_usable(tiny):
    model, batch = tiny
    with TransformersSession(model, Policy([[0, 1], [0, 1]])) as session:
        session.generate(**batch, max_new_tokens=1)
        before = session.cache.stats()
        turn = _image_batch(4, 8)
        invalid = [
            {"input_ids": turn["input_ids"]},
            {**turn, "pixel_values": None},
            {**turn, "image_grid_thw": torch.tensor([[1, 8, 8]])},
            {**turn, "input_ids": torch.tensor([[12, 54, 55, 57, 3]])},
            {**turn, "mm_token_type_ids": torch.zeros_like(turn["input_ids"])},
            {"input_ids": torch.tensor([[56, 56]])},
        ]
        for args in invalid:
            with pytest.raises(ValueError):
                session.generate(**args, max_new_tokens=1)
            assert session.cache.stats() == before
        session.generate(**turn, max_new_tokens=2)
        assert session.cache.stats()["visual_slots"] == 4 * (9 + 8)


def test_image_failure_cleans_up_hooks(tiny, monkeypatch):
    model, batch = tiny
    session = TransformersSession(model, Policy([[0, 1], [0, 1]]))
    session.generate(**batch, max_new_tokens=1)
    before = model.model.rope_deltas

    def fail(*args, **kwargs):
        raise RuntimeError("vision failed")

    monkeypatch.setattr(model.model.visual, "forward", fail)
    with pytest.raises(RuntimeError, match="vision failed"):
        session.generate(**_image_batch(4, 8), max_new_tokens=1)
    assert session.cache.nbytes == 0
    assert model.model.rope_deltas is before
    assert not model.model._forward_pre_hooks
    assert not model.model.language_model.layers[0].self_attn._forward_pre_hooks


def test_new_batch_with_two_images_validates_each_grid(tiny):
    model, first = tiny
    new = [_image_batch(4, 6), _image_batch(8, 6)]
    inputs = torch.cat([b["input_ids"] for b in new], dim=1)
    turn = _replay_batch(inputs, new)
    if "mm_token_type_ids" in first:
        turn["mm_token_type_ids"] = (inputs == 55).int()
    opts = dict(min_new_tokens=2, max_new_tokens=2, do_sample=False)
    initial = model.generate(**first, **opts)
    history = torch.cat([initial, inputs], dim=1)
    reference = model.generate(**_replay_batch(history, [first, *new]), **opts)
    with TransformersSession(model, Policy([[1, 1], [1, 1]])) as session:
        session.generate(**first, **opts)
        # A reversed grid still has the right *total* patch and token counts.
        swapped = {**turn, "image_grid_thw": turn["image_grid_thw"].flip(0)}
        with pytest.raises(ValueError, match="image span"):
            session.generate(**swapped, **opts)
        assert torch.equal(session.generate(**turn, **opts), reference[:, -2:])
        assert session.cache.stats()["visual_slots"] == 4 * (9 + 6 + 12)
    with TransformersSession(model, Policy([[1, 0], [0, 1]])) as session:
        session.generate(**first, **opts)
        session.generate(**turn, **opts)
        # Each prefill, including the two-image prefill, gets one anchor set.
        assert session.cache.stats()["retained_visual_slots"] == 2 * (9 + 6 + 12 + 4 + 4)
