"""Offline inspection and a small numerical runtime check."""

from __future__ import annotations

import argparse
import json

import torch

from .cache import BatonCache
from .policy import Policy


def _check(device):
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    rng = torch.Generator().manual_seed(41)

    def sample(h, t):
        return torch.randn((1, h, t, 64), generator=rng).to(device, dtype=dtype)

    q, k, v = sample(8, 32), sample(2, 32), sample(2, 32)
    mask = torch.zeros(32, dtype=torch.bool, device=device)
    mask[2:30] = True
    tail = sample(8, 3), sample(2, 3), sample(2, 3)
    report = {"torch": str(torch.__version__), "device": str(device)}
    for storage in ("native", "int8"):
        cache = BatonCache(Policy([[1, 0]]), storage)
        cache.prefill(0, q, k, v, mask)
        output = cache.step(0, *tail)

        # Independent dense reference, with explicit attention masks.
        def stored(x):
            if storage == "native":
                return x
            s = (x.float().abs().amax(-1, keepdim=True) / 127).clamp_min(1e-8)
            return (x.float() / s).round().clamp(-127, 127).to(dtype) * s.half().to(dtype)

        key, value = [
            stored(torch.cat((old, new), 2)).float().repeat_interleave(4, 1)
            for old, new in ((k, tail[1]), (v, tail[2]))
        ]
        logits = tail[0].float() @ key.transpose(-1, -2) / 8
        visible = torch.ones_like(logits, dtype=torch.bool).tril(32)
        visible[:, 4:, :, 2:30] = False
        visible[:, 4:, :, [2, 11, 20, 29]] = True
        expected = logits.masked_fill(~visible, -torch.inf).softmax(-1) @ value
        torch.testing.assert_close(output.float(), expected, rtol=0.003, atol=0.002)
        stats = cache.stats()
        if stats["retained_visual_slots"] != 32 or stats["nbytes"] >= stats["dense_bytes"]:
            raise RuntimeError("Unexpected cache footprint")
        report[storage] = {**stats, "max_abs_error": (expected - output.float()).abs().max().item()}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="batonkv", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List verified mask presets")
    info = sub.add_parser("inspect", help="Compute an exact visual slot budget")
    info.add_argument("--size", choices=["4b", "32b"], default="4b")
    info.add_argument("--method", choices=["interp", "mass"], default="interp")
    info.add_argument("--budget", type=int)
    info.add_argument("--tokens", type=int, default=336)
    check = sub.add_parser("check", help="Compare compact GQA to a dense masked reference")
    check.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.command == "check":
        report = _check(torch.device(args.device))
    elif args.command == "list":
        report = [
            dict(size=size, method=method, budget=budget)
            for size, method, budget in Policy.available()
        ]
    else:
        if args.tokens < 1:
            parser.error("Expected at least one visual token")
        try:
            p = Policy.preset(args.size, args.method, args.budget)
        except ValueError as exc:
            parser.error(str(exc))
        slots = args.tokens * p.num_kept + min(p.anchors, args.tokens) * (p.mask.size - p.num_kept)
        report = dict(
            model=p.model_id,
            method=p.method,
            budget=p.budget,
            heads=p.num_kept,
            total_heads=p.mask.size,
            visual_tokens=args.tokens,
            visual_slots=slots,
            visual_fraction=slots / (args.tokens * p.mask.size),
            sha256=p.fingerprint,
        )
    print(json.dumps(report, indent=2))
