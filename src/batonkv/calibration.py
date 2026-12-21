"""Offline calibration with model-specific teacher forcing supplied by the caller."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from numbers import Integral
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .policy import Policy


def interpolate(full: Tensor, restricted: Tensor, gates: Tensor) -> Tensor:
    """Mix two post-softmax outputs [B,Hq,T,D] using one layer's gates [Hkv].

    Query heads in a group must be contiguous. Set the two branches equal
    for prompt queries. The caller constructs both attention branches.
    """
    if (
        full.ndim != 4
        or full.shape != restricted.shape
        or full.dtype != restricted.dtype
        or not full.is_floating_point()
        or full.device != restricted.device
    ):
        raise ValueError("Expected matching floating attention outputs [B,Hq,T,D]")
    if (
        gates.ndim != 1
        or not gates.is_floating_point()
        or gates.device != full.device
        or not gates.numel()
        or not full.size(1)
        or full.size(1) % gates.numel()
    ):
        raise ValueError("Expected one floating gate per KV head with Hq divisible by Hkv")
    weights = gates.repeat_interleave(full.size(1) // gates.numel()).view(1, -1, 1, 1)
    return (restricted + weights * (full - restricted)).to(full.dtype)


def _check_budget(keep: int, anchors: int, maximum: int) -> None:
    for key, value in (("keep", keep), ("anchors", anchors)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if keep > maximum:
        raise ValueError(f"keep exceeds the number of eligible heads ({maximum})")


def _top(scores: np.ndarray, keep: int) -> np.ndarray:
    order = np.argsort(-scores.ravel(), kind="stable")
    mask = np.zeros(scores.shape, dtype=bool)
    mask.flat[order[:keep]] = True
    return mask


def _fuse(scores: Mapping[str, Any], active: np.ndarray | None = None) -> np.ndarray:
    """Maximum across domains of one-based midrank percentiles within each domain."""
    if not isinstance(scores, Mapping) or not scores:
        raise ValueError("Provide a nonempty domain-to-score mapping")
    shape = active.shape if active is not None else None
    result = None
    for name, grid in scores.items():
        if isinstance(grid, Tensor):
            if grid.is_complex():
                raise ValueError("Expected real calibration scores")
            grid = grid.detach().cpu().double().numpy()
        x = np.asarray(grid)
        shape = shape or x.shape
        if (
            x.ndim != 2
            or not x.size
            or x.shape != shape
            or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()
            or (x < 0).any()
        ):
            raise ValueError(
                f"{name}: expected matching finite nonnegative [layers, kv_heads] scores"
            )
        x = x.astype(np.float64)
        if active is not None:
            x = np.where(active, x, -1.0)
        _, group, counts = np.unique(x.ravel(), return_inverse=True, return_counts=True)
        midranks = np.cumsum(counts) - 0.5 * (counts - 1)
        percentile = midranks[group].reshape(shape) / x.size
        result = percentile if result is None else np.maximum(result, percentile)
    return result


def _second_round(first: np.ndarray, keep: int, anchors: int) -> np.ndarray:
    initial = round(0.70 * first.size)
    _check_budget(keep, anchors, initial)
    return _top(first, initial)


def _finish(active: np.ndarray, scores: Mapping[str, Any], keep: int, anchors: int) -> Policy:
    # The research implementation rescales retained scores above discarded
    # ones. For keep <= the first-round count, excluding inactive heads is exact.
    final = np.where(active, _fuse(scores, active), -np.inf)
    return Policy.from_mask(_top(final, keep), anchors)


def policy_from_scores(
    scores: Mapping[str, Any],
    *,
    keep: int,
    round2: Mapping[str, Any] | None = None,
    anchors: int = 4,
) -> Policy:
    """Select heads from per-domain means, each shaped [layers, kv_heads].

    Supply one domain mapping for attention mass. For Interp, supply both
    rounds of absolute gradients measured with the same examples and anchors.
    The caller must have disabled discarded heads during round two.
    """
    first = _fuse(scores)
    if round2 is None:
        _check_budget(keep, anchors, first.size)
        return Policy.from_mask(_top(first, keep), anchors)
    if not isinstance(round2, Mapping) or round2.keys() != scores.keys():
        raise ValueError("Both rounds must contain the same domains")
    return _finish(_second_round(first, keep, anchors), round2, keep, anchors)


def calibrate(
    domains: Mapping[str, Sequence[Any]],
    loss_fn: Callable[[Any, Tensor], Tensor],
    *,
    shape: tuple[int, int],
    keep: int,
    anchors: int = 4,
    device: str | torch.device = "cpu",
) -> Policy:
    """Run two rounds of Interp and return a custom policy.

    loss_fn(sample, gates) must return a scalar teacher-forced loss connected
    to gates [layers, kv_heads]. Each domain is iterated twice in order.
    Freeze the model and use eval mode. No optimizer or parameter updates
    are involved. Use the same anchor count inside loss_fn and at inference.
    """
    if torch.is_inference_mode_enabled():
        raise ValueError("Calibration requires gradients. Exit torch.inference_mode() first.")
    if (
        not isinstance(domains, Mapping)
        or not domains
        or any(not isinstance(items, Sequence) or not len(items) for items in domains.values())
    ):
        raise ValueError("Provide a nonempty sequence of examples for each domain")
    if len(shape) != 2 or any(
        not isinstance(n, Integral) or isinstance(n, bool) or n < 1 for n in shape
    ):
        raise ValueError("shape must be (layers, kv_heads) with positive dimensions")
    _check_budget(keep, anchors, round(0.70 * shape[0] * shape[1]))

    @torch.enable_grad()
    def measure(active: np.ndarray) -> dict[str, np.ndarray]:
        result = {}
        initial = torch.tensor(active, device=device, dtype=torch.float32)
        for name, samples in domains.items():
            total = np.zeros(shape, dtype=np.float64)
            for sample in samples:
                gates = initial.clone().requires_grad_()
                loss = loss_fn(sample, gates)
                if (
                    not isinstance(loss, Tensor)
                    or loss.ndim != 0
                    or not loss.is_floating_point()
                    or not loss.requires_grad
                    or not torch.isfinite(loss)
                ):
                    raise ValueError(f"{name}: expected a finite scalar loss with gradients")
                (grad,) = torch.autograd.grad(loss, gates, allow_unused=True)
                if grad is None or not torch.isfinite(grad).all():
                    raise ValueError(f"{name}: expected finite gradients connected to the gates")
                total += grad.detach().abs().cpu().numpy()
            result[name] = total / len(samples)
        return result

    first = _fuse(measure(np.ones(shape, dtype=bool)))
    active = _second_round(first, keep, anchors)
    return _finish(active, measure(active), keep, anchors)
