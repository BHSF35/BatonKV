"""Ask two questions, optionally adding a second image to the cached conversation."""

import argparse

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from batonkv import Policy
from batonkv.adapters.transformers import TransformersSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--next-image", help="Append this image with the second question")
    parser.add_argument("--size", choices=["4b", "32b"], default="4b")
    parser.add_argument("--model", help="Override the matching Hub ID with a local checkpoint path")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--storage", choices=["native", "int8"], default="native")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--question", default="Describe this image in one sentence.")
    parser.add_argument("--follow-up", default="What is visible on the right side?")
    args = parser.parse_args()
    policy = Policy.preset(args.size, budget=args.budget)
    checkpoint = args.model or policy.model_id
    processor = AutoProcessor.from_pretrained(checkpoint)
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to(args.device)
        .eval()
    )
    with (
        Image.open(args.image) as image,
        TransformersSession(model, policy, args.storage) as session,
    ):
        print(session.ask(processor, args.question, image=image.convert("RGB")))
        if args.next_image:
            with Image.open(args.next_image) as next_image:
                print(session.ask(processor, args.follow_up, image=next_image.convert("RGB")))
        else:
            print(session.ask(processor, args.follow_up))
        print(session.cache.stats())


if __name__ == "__main__":
    main()
