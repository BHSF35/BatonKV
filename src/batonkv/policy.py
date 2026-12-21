"""Frozen head selection for visual KV caching. Only NumPy is required."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files
from numbers import Integral
from typing import Any

import numpy as np

# Budget labels name specific experimental masks. Rounding the labels again
# would select a different number of heads, e.g. 101 instead of 100 for 4B.
_COUNTS = {"4b": {25: 72, 35: 100, 45: 128}, "32b": {15: 77, 20: 102, 25: 128, 35: 179}}
_DEFAULTS = {"4b": 35, "32b": 25}
_SHAPES = {"4b": (36, 8), "32b": (64, 8)}
_QUERY_HEADS = {"4b": 32, "32b": 64}
_VERSION = 1


def _get(config: Any, key: str) -> Any:
    return config.get(key) if isinstance(config, Mapping) else getattr(config, key, None)


@lru_cache(maxsize=2)
def _assets(size: str) -> dict:
    data = json.loads((files(__package__) / "assets" / f"{size}.json").read_text(encoding="utf-8"))
    if data["version"] != _VERSION or data["model_id"] != f"Qwen/Qwen3-VL-{size.upper()}-Instruct":
        raise ValueError(f"Unexpected policy asset for {size}")
    return data


@dataclass(frozen=True, init=False)
class Policy:
    """A fixed selection of [layer, KV head] pairs plus an anchor count.

    True heads retain all visual tokens. False heads retain at most
    `anchors` visual positions. Both groups retain all text positions.
    """

    shape: tuple[int, int]
    anchors: int
    _data: bytes = field(repr=False)
    size: str | None = None
    method: str | None = None
    budget: int | None = None
    model_id: str | None = None
    source: str = "custom"

    def __init__(self, mask: Any, anchors: int = 4):
        if isinstance(anchors, bool) or not isinstance(anchors, Integral) or anchors < 1:
            raise ValueError("anchors must be a positive integer")
        array = np.asarray(mask)
        if array.ndim != 2 or array.size == 0:
            raise ValueError("mask must be a non-empty [layers, kv_heads] array")
        if array.dtype.kind not in "biuf" or not np.isin(array, [0, 1]).all():
            raise ValueError("mask values must be binary")
        object.__setattr__(self, "shape", array.shape)
        object.__setattr__(self, "anchors", int(anchors))
        object.__setattr__(self, "_data", array.astype(np.uint8, copy=False).tobytes())

    @property
    def mask(self) -> np.ndarray:
        """Return a read-only boolean view over immutable row-major bytes."""
        return np.frombuffer(self._data, dtype=np.bool_).reshape(self.shape)

    @property
    def fingerprint(self) -> str:
        """SHA-256 of the raw uint8 mask, independent of storage dtype or anchors."""
        return hashlib.sha256(self._data).hexdigest()

    @property
    def num_kept(self) -> int:
        """Number of layer-head pairs that retain every visual position."""
        return self._data.count(b"\x01")

    @classmethod
    def from_mask(cls, mask: Any, anchors: int = 4) -> Policy:
        """Copy a caller-provided binary head mask. No preset identity is implied."""
        return cls(mask, anchors)

    @staticmethod
    def available() -> tuple[tuple[str, str, int], ...]:
        """Return supported (size, method, nominal budget) triples."""
        return tuple(
            (size, method, budget)
            for size in _COUNTS
            for method in ("interp", "mass")
            for budget in _COUNTS[size]
            if f"{method}{budget}" in _assets(size)["presets"]
        )

    @classmethod
    def preset(cls, size: str = "4b", method: str = "interp", budget: int | None = None) -> Policy:
        """Load and verify a Qwen3-VL-Instruct preset. Budgets use integer labels."""
        if not isinstance(size, str) or size.lower() not in _COUNTS:
            raise ValueError("size must be '4b' or '32b'")
        size = size.lower()
        if budget is None:
            budget = _DEFAULTS[size]
        if (
            not isinstance(method, str)
            or not isinstance(budget, Integral)
            or (size, method, budget) not in cls.available()
        ):
            raise ValueError(f"Unknown preset {(size, method, budget)!r}. See Policy.available().")
        asset = _assets(size)
        record = asset["presets"][f"{method}{budget}"]
        indices = record["heads"]
        mask = np.zeros(_SHAPES[size], dtype=np.bool_)
        if len(indices) != _COUNTS[size][budget] or any(
            type(i) is not int or not 0 <= i < mask.size for i in indices
        ):
            raise ValueError("Invalid preset head indices")
        mask.flat[indices] = True
        policy = cls(mask)
        if policy.num_kept != len(indices) or policy.fingerprint != record["sha256"]:
            raise ValueError("Preset mask integrity check failed")
        object.__setattr__(policy, "size", size)
        object.__setattr__(policy, "method", method)
        object.__setattr__(policy, "budget", int(budget))
        object.__setattr__(policy, "model_id", asset["model_id"])
        object.__setattr__(policy, "source", record["source"])
        return policy

    def validate_config(self, config: Any) -> None:
        """Check the model family and head geometry before touching KV memory.

        Accepts a Transformers config or a dictionary, with or without a
        nested text_config. A config cannot authenticate checkpoint weights.
        """
        text = _get(config, "text_config")
        if text is None:
            text = config
        expected = {
            "num_hidden_layers": self.shape[0],
            "num_key_value_heads": self.shape[1],
        }
        if self.size is not None:
            if _get(config, "model_type") not in ("qwen3_vl", "qwen3_vl_text"):
                raise ValueError(f"Preset requires a Qwen3-VL config for {self.model_id}")
            expected.update(num_attention_heads=_QUERY_HEADS[self.size], head_dim=128)
            name = str(_get(config, "_name_or_path") or "").rstrip("/").split("/")[-1].lower()
            if "thinking" in name:
                raise ValueError(
                    f"Thinking checkpoint detected. Preset was calibrated on {self.model_id}"
                )
        for key, value in expected.items():
            observed = _get(text, key)
            if observed != value:
                raise ValueError(f"Expected {key}={value} for mask {self.shape}, got {observed!r}")

    def to_dict(self) -> dict:
        """Export a JSON-compatible policy with the mask and its fingerprint."""
        return {
            "version": _VERSION,
            "size": self.size,
            "method": self.method,
            "budget": self.budget,
            "anchors": self.anchors,
            "mask": self.mask.astype(np.uint8).tolist(),
            "sha256": self.fingerprint,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Policy:
        """Load a serialized policy. Presets must match a bundled mask exactly."""
        keys = {"version", "size", "method", "budget", "anchors", "mask", "sha256"}
        if (
            not isinstance(data, Mapping)
            or set(data) != keys
            or type(data["version"]) is not int
            or data["version"] != _VERSION
        ):
            raise ValueError("Unknown policy schema or version")
        policy = cls.from_mask(data["mask"], anchors=data["anchors"])
        if data["sha256"] != policy.fingerprint:
            raise ValueError("Mask fingerprint mismatch")
        if all(data[key] is None for key in ("size", "method", "budget")):
            return policy
        if data["budget"] is None:
            raise ValueError("Serialized presets must specify a budget")
        preset = cls.preset(data["size"], data["method"], data["budget"])
        if (
            preset.shape != policy.shape
            or preset.anchors != policy.anchors
            or preset.fingerprint != policy.fingerprint
        ):
            raise ValueError("Policy does not match the named preset")
        return preset
