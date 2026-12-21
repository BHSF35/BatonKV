# Calibrating a custom policy

Use the [bundled presets](policies.md) for their matching checkpoints. For a
different model, the SDK provides a two-round gate calibration routine and
a selector for precomputed scores. You provide the model forward pass,
the modality masks, and examples with reference answers. These functions
do not install attention hooks or modify model weights.

Run the [small CPU example](../examples/calibrate.py) from the repository
root after installation. It needs no network access or downloaded weights.

```sh
python examples/calibrate.py
```

The example uses a frozen single-layer decoder with random weights, four
KV heads and eight query heads. It demonstrates the interface only.

## Two-round Interp

Call `calibrate(domains, loss_fn, *, shape, keep, anchors=4, device="cpu")`
from `batonkv.calibration`. It returns a custom `Policy`. Supply a mapping
from domain names to nonempty sequences. Each sample should be one dialogue.
The same dialogues are replayed in the same order in round two. Keep
calibration and evaluation examples disjoint.

1. Put the model in evaluation mode and freeze its parameters. Keep autograd
   available. Exit `torch.inference_mode()` for the duration of calibration.
2. In `loss_fn(sample, gates)`, teacher-force the dialogue. For each layer,
   compute two post-softmax attention outputs before the output projection.
   The full branch uses the ordinary causal attention mask. The restricted
   branch also removes non-anchor visual keys for queries starting at the
   first assistant response. Keep the first prompt, all text keys, and the
   anchor positions available subject to causality. Use the same anchor
   count and visual span boundaries as inference.
3. Call `interpolate(full, restricted, gates[layer_index])` for each layer.
   Both outputs have shape `[batch, query_heads, query_positions, head_dim]`.
   Each layer's gate vector has one entry per KV head. Query heads sharing
   a KV head must be contiguous. The returned tensor has the input dtype.
   Use float32 attention outputs for the mix to match the reference
   computation before casting back to the model dtype.
4. Continue the forward pass with the mixed outputs. Return one finite,
   differentiable scalar. The reference loss averages the two per-answer
   mean cross-entropies using shifted next-token targets. It excludes user
   text from the loss. Do not call `backward()` in the callback.

For each KV head the mixed output is
`restricted + gate * (full - restricted)`. The first round starts with all
gates equal to one. Each domain score is the mean of the **absolute**
per-example derivatives with respect to the gates. The selector keeps
`round(0.70 * layers * kv_heads)` heads. In round two the selected gates
start at one and the other gates at zero. Only the selected heads are
eligible for the final `keep`, an exact count across all layers.

## Reusing offline score grids

`policy_from_scores` accepts one nonnegative grid per domain with shape
`[layers, kv_heads]`. For a single-pass attention-mass policy, sum the
full attention probabilities on removable visual keys, average over
post-prompt query positions and grouped query heads, then average across
dialogues within each domain.

```python
from batonkv.calibration import policy_from_scores

mass = {
    "screen": [[0.25, 0.05], [0.03, 0.01]],
    "document": [[0.18, 0.10], [0.08, 0.20]],
}
policy = policy_from_scores(mass, keep=2)
assert policy.mask.tolist() == [[True, False], [False, True]]
```

For archived Interp scores use
`policy_from_scores(first, round2=second, keep=K, anchors=A)`. Both mappings
must contain the same domains. The second grid must already reflect a
forward pass with the first round's discarded gates set to zero. The
selector cannot verify how these scores were obtained.

Within each domain, ranks start at one and tied scores share their mean
rank. Dividing by the total number of layer-head pairs produces a
percentile. A head's final score is its maximum percentile across domains.
Ties at the selection boundary favor smaller flattened layer-major indices.
Save the result with `policy.to_dict()` and include your model revision,
sample identities and loss definition with the calibration record.
