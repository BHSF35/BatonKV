import json
from types import SimpleNamespace

import numpy as np
import pytest

from batonkv.policy import Policy

# Prefixes recorded independently from the frozen calibration artifacts.
REFERENCE = {
    ("4b", "interp", 25): (72, "175052d44d1f378a"),
    ("4b", "interp", 35): (100, "ba9ce24a71fdd94c"),
    ("4b", "interp", 45): (128, "0d5d40ab6c6001d1"),
    ("4b", "mass", 35): (100, "e001b89426caf850"),
    ("4b", "mass", 45): (128, "6174db11a73b3c77"),
    ("32b", "interp", 15): (77, "5247b659ef86488f"),
    ("32b", "interp", 20): (102, "1f0dbf865f6e6a45"),
    ("32b", "interp", 25): (128, "a1f2a3b6462d308f"),
    ("32b", "interp", 35): (179, "1e14ec420fb92bcc"),
    ("32b", "mass", 15): (77, "40e6d022912d72ce"),
    ("32b", "mass", 20): (102, "1fca942ddb1c3d5a"),
    ("32b", "mass", 25): (128, "fe0d2ebcc1624527"),
    ("32b", "mass", 35): (179, "889cb99482c0ed9e"),
}


def test_catalog_and_defaults():
    assert set(Policy.available()) == set(REFERENCE)
    assert Policy.preset() == Policy.preset("4B", "interp", 35)
    assert Policy.preset("32b") == Policy.preset("32B", "interp", 25)


@pytest.mark.parametrize("key", REFERENCE)
def test_frozen_policies(key):
    policy = Policy.preset(*key)
    count, digest = REFERENCE[key]
    assert policy.shape == ((36, 8) if key[0] == "4b" else (64, 8))
    assert policy.mask.dtype == np.bool_
    assert policy.num_kept == policy.mask.sum() == count
    assert policy.anchors == 4
    assert policy.fingerprint.startswith(digest)
    assert policy.model_id == f"Qwen/Qwen3-VL-{key[0].upper()}-Instruct"
    assert Policy.from_dict(json.loads(json.dumps(policy.to_dict()))) == policy


@pytest.mark.parametrize(
    "key",
    [
        ("4b", "mass", 25),
        ("8b", "interp", 35),
        ("4b", "full", 35),
        ("4b", "interp", 35.0),
    ],
)
def test_no_silent_fallback(key):
    with pytest.raises(ValueError):
        Policy.preset(*key)


def test_mask_immutable_and_custom_round_trip():
    array = np.array([[0, 1], [1, 1]], dtype=np.int8)
    policy = Policy.from_mask(array, anchors=2)
    array[:] = 0
    assert policy.num_kept == 3
    assert policy.anchors == 2
    assert policy.model_id is None
    with pytest.raises(ValueError):
        policy.mask[0, 1] = 0
    with pytest.raises(ValueError):
        policy.mask.setflags(write=True)
    restored = Policy.from_dict(json.loads(json.dumps(policy.to_dict())))
    assert restored == policy
    restored.validate_config({"num_hidden_layers": 2, "num_key_value_heads": 2})


@pytest.mark.parametrize("mask", [[], [[]], [1, 0], [[2]], [[-1]], [[np.nan]], [["1"]], [[[0]]]])
def test_reject_bad_masks(mask):
    with pytest.raises(ValueError):
        Policy.from_mask(mask)


@pytest.mark.parametrize("anchors", [0, -1, 2.5, True])
def test_reject_bad_anchor_counts(anchors):
    with pytest.raises(ValueError):
        Policy.from_mask([[1]], anchors=anchors)


def test_reject_corrupt_or_mislabeled_preset():
    data = Policy.preset().to_dict()
    for key, value in (
        ("version", 2),
        ("method", "mass"),
        ("anchors", 5),
        ("budget", None),
    ):
        with pytest.raises(ValueError):
            Policy.from_dict({**data, key: value})
    data["mask"][0][0] ^= 1
    with pytest.raises(ValueError, match="fingerprint"):
        Policy.from_dict(data)
    data["sha256"] = Policy.from_mask(data["mask"]).fingerprint
    with pytest.raises(ValueError, match="preset"):
        Policy.from_dict(data)


@pytest.mark.parametrize("size,layers,q_heads", [("4b", 36, 32), ("32b", 64, 64)])
def test_config_checks(size, layers, q_heads):
    policy = Policy.preset(size)
    text = {
        "model_type": "qwen3_vl_text",
        "num_hidden_layers": layers,
        "num_attention_heads": q_heads,
        "num_key_value_heads": 8,
        "head_dim": 128,
    }
    policy.validate_config(text)
    policy.validate_config(
        SimpleNamespace(model_type="qwen3_vl", text_config=SimpleNamespace(**text))
    )
    config = {"model_type": "qwen3_vl", "text_config": text}
    policy.validate_config(config)
    for field in (
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
    ):
        with pytest.raises(ValueError, match=field):
            policy.validate_config({**config, "text_config": {**text, field: 1}})
    with pytest.raises(ValueError, match="Qwen3-VL"):
        policy.validate_config({**config, "model_type": "llama"})
    with pytest.raises(ValueError, match="Thinking"):
        policy.validate_config(
            {**config, "_name_or_path": f"Qwen/Qwen3-VL-{size.upper()}-Thinking"}
        )
