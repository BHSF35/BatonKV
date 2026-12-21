"""Verify a local Qwen3-VL-Instruct checkpoint without downloading any data."""

import argparse
import json
from importlib.metadata import version

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from batonkv import Policy
from batonkv.adapters.paged import from_sglang, from_vllm
from batonkv.adapters.transformers import TransformersSession


def check_handoff(model, batch, policy):
    """Pack real rotated KV into noncontiguous engine-shaped test pages."""
    result = model(**batch, use_cache=True, logits_to_keep=1)
    dense = result.cache if hasattr(result, "cache") else result.past_key_values
    delta = model.model.rope_deltas.clone()
    ids = batch.input_ids
    mask = ids[0] == model.config.image_token_id
    n = ids.size(1)
    pages = (n + 15) // 16
    table = torch.arange(pages, 0, -1, device=ids.device)
    logical = torch.arange(n, device=ids.device)
    slots = table[logical // 16] * 16 + logical % 16
    layers = []
    for layer in dense.layers:
        pair = torch.stack((layer.keys[0], layer.values[0])).transpose(1, 2)
        buf = pair.new_zeros((2, pages + 1, 16, pair.size(2), pair.size(3)))
        buf.flatten(1, 2)[:, slots] = pair
        layers.append(buf)

    class Pool:
        page_size = 16

        def get_kv_buffer(self, i):
            return layers[i].flatten(1, 2).unbind(0)

    del result, dense
    for via, storage in (("vllm", "native"), ("sglang", "int8")):
        with TransformersSession(model, policy, storage) as baseline:
            tokens = baseline.generate(**batch, do_sample=False, min_new_tokens=4, max_new_tokens=4)
        if via == "vllm":
            compact = from_vllm(policy, layers, table, mask, layout="flash_attn", storage=storage)
        else:
            compact = from_sglang(policy, Pool(), slots, mask, storage=storage)
        with TransformersSession.from_prefix(model, compact, ids, rope_deltas=delta) as session:
            tail = session.generate(
                tokens[:, :1], do_sample=False, min_new_tokens=3, max_new_tokens=3
            )
            if not torch.equal(tail, tokens[:, 1:]):
                raise RuntimeError(f"Continuation mismatch for {via} layout")
            print(
                json.dumps({"layout": via, "storage": storage, "matched_ids": tail.size(1)}),
                flush=True,
            )


def check_image_turns(model, processor, policy, full):
    """Alternate new images and text. The first answers omit the details queried later."""
    first = Image.new("RGB", (512, 512), "red")
    first.paste("blue", (256, 0, 512, 512))
    second = Image.new("RGB", (640, 384), "yellow")
    second.paste("#00ff00", (320, 0, 640, 384))
    third = Image.new("RGB", (384, 448), "white")
    turns = [
        (first, "What color is the left half of this image?", "red"),
        (second, "What color is the left half of this new image?", "yellow"),
        (None, "What color was the right half of the first image?", "blue"),
        (third, "What single color fills this new image?", "white"),
        (None, "What color was the right half of the second image?", "green"),
    ]
    instruction = " Answer with one English word."
    # Rebuild the complete uncompressed chat independently for every turn.
    history, images, reference = [], [], []
    for image, question, _ in turns:
        content = []
        if image is not None:
            content.append({"type": "image"})
            images.append(image)
        content.append({"type": "text", "text": question + instruction})
        history.append({"role": "user", "content": content})
        prompt = processor.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
        batch = processor(text=[prompt], images=images, return_tensors="pt").to(model.device)
        ids = model.generate(**batch, do_sample=False, max_new_tokens=8)
        answer = processor.tokenizer.decode(
            ids[0, batch.input_ids.size(1) :], skip_special_tokens=True
        )
        history.append({"role": "assistant", "content": answer})
        reference.append(ids)
    merge = model.config.vision_config.spatial_merge_size
    for label, p, storage in [
        ("dense", full, "native"),
        ("compact", policy, "native"),
        ("compact_int8", policy, "int8"),
    ]:
        calls, answers, slot_counts = [], [], []

        def record(module, args, result):
            calls.append(args[0].size(0) // (merge * merge))

        hook = model.model.visual.register_forward_hook(record)
        try:
            with TransformersSession(model, p, storage) as chat:
                for i, (img, question, _) in enumerate(turns):
                    before = len(calls)
                    answer = chat.ask(
                        processor, question + instruction, image=img, max_new_tokens=8
                    )
                    answers.append(answer)
                    if len(calls) != before + int(img is not None):
                        raise RuntimeError("Vision encoder call count mismatch")
                    if label == "dense" and not torch.equal(reference[i], chat._ids):
                        raise RuntimeError(
                            f"Full replay mismatch at turn {i + 1}, answer {answer!r}"
                        )
                    stats = chat.cache.stats()
                    slot_counts.append(stats["retained_visual_slots"])
                    expected = sum(
                        n * p.num_kept + min(n, p.anchors) * (p.mask.size - p.num_kept)
                        for n in calls
                    )
                    if (
                        stats["visual_slots"] != sum(calls) * p.mask.size
                        or slot_counts[-1] != expected
                    ):
                        raise RuntimeError("Unexpected visual history size")
                hits = sum(a.lower().strip(" .") == t[2] for a, t in zip(answers, turns))
                print(
                    json.dumps(
                        dict(
                            stream=label,
                            answers=answers,
                            correct=hits,
                            vision_tokens=calls,
                            retained_per_turn=slot_counts,
                            kv_bytes=stats["nbytes"],
                            full_replay_match=True if label == "dense" else None,
                        )
                    ),
                    flush=True,
                )
        finally:
            hook.remove()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", choices=["4b", "32b"], default="4b")
    parser.add_argument("--budget", type=int, default=25)
    args = parser.parse_args()
    device = torch.device(args.device)
    p = Policy.preset(args.size, budget=args.budget)
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            args.checkpoint, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    p.validate_config(model.config)
    print(
        json.dumps(
            {
                "batonkv": version("batonkv"),
                "transformers": version("transformers"),
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else str(device),
                "model": p.model_id,
                "policy": p.fingerprint,
            }
        ),
        flush=True,
    )
    image = Image.new("RGB", (512, 512), "red")
    image.paste("blue", (256, 0, 512, 512))
    question = "What color is the left half? Answer with a single English word."
    follow = "What color is the right half? Answer with a single English word."
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[prompt], images=[image], return_tensors="pt").to(device)
    opts = dict(max_new_tokens=8, do_sample=False)
    baseline = model.generate(**batch, **opts)[:, batch.input_ids.size(1) :]
    full = Policy.from_mask([[1] * p.shape[1] for _ in range(p.shape[0])])
    for name, policy, storage in [
        ("dense", full, "native"),
        ("compact", p, "native"),
        ("compact_int8", p, "int8"),
    ]:
        with TransformersSession(model, policy, storage) as session:
            tokens = session.generate(**batch, **opts)
            if name == "dense" and not torch.equal(tokens, baseline):
                raise RuntimeError("Full-policy generation differs from native generation")
            first = processor.tokenizer.decode(tokens[0], skip_special_tokens=True).strip()
            second = session.ask(processor, follow, **opts)
            stats = session.cache.stats()
            text_slots = stats["seq_len"] * p.mask.size - stats["visual_slots"]
            total = stats["retained_visual_slots"] + text_slots
            width = model.config.text_config.head_dim
            expected = 2 * total * (width + 2 if storage == "int8" else width * 2)
            if stats["nbytes"] != expected or stats["visual_slots"] <= p.mask.size * 4:
                raise RuntimeError("KV size disagrees with physical cache layout")
            print(json.dumps({"mode": name, "answers": [first, second], **stats}), flush=True)
            if not first.lower().strip(".").startswith("red") or not second.lower().strip(
                "."
            ).startswith("blue"):
                raise RuntimeError("Unexpected response on the two-color smoke fixture")
    check_handoff(model, batch, p)
    check_image_turns(model, processor, p, full)
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
