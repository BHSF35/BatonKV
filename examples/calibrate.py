"""Run a tiny CPU calibration with teacher forcing and grouped query attention."""

import torch
import torch.nn.functional as F

from batonkv import VisualPlan
from batonkv.calibration import calibrate, interpolate


def main() -> None:
    torch.manual_seed(7)
    # A frozen toy decoder with 8 query heads, 4 KV heads and head width 2.
    embedding = torch.randn(32, 16)
    projections = [torch.randn(16, width) / 4 for width in (16, 8, 8)]
    output = torch.randn(16, 32) / 4
    # Each sequence contains four image tokens, then two question/answer pairs.
    # Answers occupy [5:7] and [8:10]. The prompt ends just before position 5.
    examples = {
        "screen": [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [2, 1, 4, 3, 5, 7, 6, 8, 10, 9]],
        "document": [[1, 2, 4, 3, 11, 12, 13, 14, 15, 16]],
    }
    positions = torch.arange(10)
    causal = positions[:, None] >= positions[None, :]
    plan = VisualPlan(positions < 4, anchors=2)
    evict = torch.ones(10, dtype=torch.bool)
    evict[plan.indices] = False  # Only non-anchor image keys can be dropped.
    restricted = causal & ~((positions[:, None] >= 5) & evict[None, :])

    def loss_fn(tokens: list[int], gates: torch.Tensor) -> torch.Tensor:
        ids = torch.tensor(tokens)
        x = embedding[ids]
        q, k, v = [(x @ w).view(1, 10, -1, 2).transpose(1, 2) for w in projections]
        full = F.scaled_dot_product_attention(q, k, v, attn_mask=causal, enable_gqa=True)
        short = F.scaled_dot_product_attention(q, k, v, attn_mask=restricted, enable_gqa=True)
        mixed = interpolate(full, short, gates[0])
        logits = mixed.transpose(1, 2).reshape(10, 16) @ output
        first = F.cross_entropy(logits[4:6], ids[5:7])
        second = F.cross_entropy(logits[7:9], ids[8:10])
        return (first + second) / 2

    policy = calibrate(examples, loss_fn, shape=(1, 4), keep=2, anchors=plan.anchors)
    print(policy.to_dict())


if __name__ == "__main__":
    main()
