# Choosing a head policy

A policy selects full-resolution KV heads once per model. It does not require
the next user question. In each layer the selected heads retain the entire
visual sequence. Other heads keep up to four evenly spaced visual positions
by default. All heads retain text. The two preset families target
[Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
and [Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct).

```python
from batonkv.policy import Policy

p = Policy.preset("4b")         # interp, 35
print(p.model_id, p.shape)       # Qwen/Qwen3-VL-4B-Instruct (36, 8)
print(p.num_kept, p.anchors)    # 100 4
print(p.fingerprint)
print(Policy.available())        # (size, method, budget) triples
```

## Bundled masks

| Size | Method | Budget label | Full KV heads across layers | Source |
| --- | --- | ---: | ---: | --- |
| 4b | interp | 25 | 72 / 288 | iso-kv |
| 4b | interp, mass | **35** | 100 / 288 | reference |
| 4b | interp, mass | 45 | 128 / 288 | reference |
| 32b | interp, mass | 15 | 77 / 512 | low-budget |
| 32b | interp, mass | 20 | 102 / 512 | low-budget |
| 32b | interp, mass | **25** | 128 / 512 | reference |
| 32b | interp, mass | 35 | 179 / 512 | reference |

Bold labels are the defaults. The default method is `interp`. Use integer
labels, for example `Policy.preset("32b", "mass", 20)`. Each label maps to
an exact observed head count. Unknown combinations raise `ValueError`.

The offline calibration used 24 ScreenSpot and 24 DocVQA dialogues.
`interp` ranks heads by the sensitivity of the teacher-forced response loss
to interpolating full and anchor-only attention outputs. It retains the top
70% after the first round and rescores them with the other gates disabled.
`mass` uses a single pass of attention mass scoring. The two domains
contribute their maximum within-domain percentile per head. Ties at selection
time use the flattened layer-major index.

* **reference** contains the original 4B and 32B masks, plus the 4B
  attention-mass ablation with 128 heads. Its selected heads match the
  top 128 from the reference mass calibration.
* **iso-kv** contains the 4B mask used for the spatial resolution and
  streaming experiments. It came from a separate calibration run. Do not
  assume that the 25 and 35 masks form a nested pair.
* **low-budget** uses the 32B calibration scores for the low-budget sweep.
  Reapplying the selector at labels 25 and 35 reproduces both reference
  methods bit for bit.

These sources describe provenance. They do not imply that every preset has
been benchmarked on every inference backend. Model weights, calibration
examples and benchmark answers are excluded from the SDK.

## Counts, storage and compatibility

For a single visual span of length `V > 0`, `H` layer-head pairs and `K`
full heads, the retained fraction of visual KV slots is

```text
(K * V + (H - K) * min(anchors, V)) / (H * V)
```

For the 32B default and 1,024 visual tokens this gives 25.29%. Actual
bytes also depend on text length, data type, scales, and the backend's
allocation strategy. For independently compressed visual spans, sum the
retained and original slot counts over spans before dividing.

Call `p.validate_config(model.config)` before using a mask with a model.
The check accepts a Transformers configuration or its dictionary form.
Presets check the model type, layer count, KV and query head counts, and
head width. A checkpoint name containing `Thinking` is rejected. Config
metadata alone cannot establish the identity of a local checkpoint.
Use the matching Instruct weights. Calibrate custom masks separately for
fine-tunes or other model families.

## Custom policies and persistence

```python
import json
from batonkv.policy import Policy

custom = Policy.from_mask([[1, 0], [0, 1]], anchors=2)
restored = Policy.from_dict(json.loads(json.dumps(custom.to_dict())))
assert restored == custom
```

This small example illustrates the representation only. Supply one binary
value per **KV** head per layer, in layer-major order. A custom mask checks
layer and KV head counts. The inference adapter may impose further
requirements. The mask is copied into immutable storage and `p.mask`
returns a read-only NumPy boolean view.

The version 1 JSON representation includes the mask, anchors, preset
identity and a SHA-256 fingerprint of the contiguous row-major uint8 mask.
A named preset is checked against the packaged copy on import. The
fingerprint covers only the mask. If you cache results, include the model
revision, layer and head counts, anchor count, storage format and input
identity in the cache key as well.
