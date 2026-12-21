"""Head-grouped inference cache. Positions and RoPE belong to the caller."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

import torch
import torch.nn.functional as F
from torch import Tensor

from .policy import Policy


@dataclass(frozen=True, init=False, eq=False)
class VisualPlan:
    """Text and anchor indices for one prefill chunk, shared by all its layers."""

    length: int
    visual_tokens: int
    anchors: int
    indices: Tensor | None

    @classmethod
    def compile(cls, visual_mask: Tensor, anchors: int = 4) -> VisualPlan:
        return cls(visual_mask, anchors)

    def __init__(self, visual_mask: Tensor, anchors: int = 4):
        if (
            not isinstance(visual_mask, Tensor)
            or visual_mask.dtype != torch.bool
            or visual_mask.ndim != 1
        ):
            raise ValueError("visual_mask must be a 1-D bool tensor")
        if visual_mask.numel() == 0 or not isinstance(anchors, Integral) or anchors < 1:
            raise ValueError("Empty chunks and non-positive anchor counts are unsupported")
        pos = visual_mask.nonzero(as_tuple=True)[0]
        idx = None
        if pos.numel() > anchors:
            offsets = (
                torch.linspace(
                    0, pos.numel() - 1, steps=anchors, dtype=torch.float32, device=pos.device
                )
                .round()
                .long()
            )
            keep = ~visual_mask
            keep[pos.index_select(0, offsets)] = True
            idx = keep.nonzero(as_tuple=True)[0]
        object.__setattr__(self, "length", visual_mask.numel())
        object.__setattr__(self, "visual_tokens", pos.numel())
        object.__setattr__(self, "anchors", anchors)
        object.__setattr__(self, "indices", idx)


def _quantize(x: Tensor) -> tuple[Tensor, Tensor]:
    # One signed vector and an independent scale for each (batch, head, position).
    xf = x.float()
    scale = (xf.abs().amax(-1, keepdim=True) / 127).clamp_min_(1e-8)
    return (xf / scale).round_().clamp_(-127, 127).to(torch.int8), scale.half()


def _sdpa(q: Tensor, k: Tensor, v: Tensor, causal: bool, scale: float | None) -> Tensor:
    """Causality is aligned to the right edge, including during chunked prefill."""
    if scale is not None and (not isinstance(scale, Real) or not isfinite(scale)):
        raise ValueError("scale must be finite")
    nq, nk = q.size(2), k.size(2)
    if causal and nq > nk:
        raise ValueError("Causal queries must be a suffix of the retained keys")
    causal = causal and nq > 1
    mask = None
    if causal and nq != nk:
        # The bias dispatches to fused kernels where supported. It does not require
        # padding short heads to the size of the dense context.
        from torch.nn.attention.bias import causal_lower_right

        mask = causal_lower_right(nq, nk)
        causal = False
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, is_causal=causal, scale=scale, enable_gqa=q.size(1) != k.size(1)
    )


class _Group:
    """Physical tensors owned by one group. No views into the original full cache."""

    def __init__(self, heads: list[int], retain: bool, device: torch.device):
        self.heads = torch.tensor(heads, dtype=torch.long, device=device)
        self.retain = retain
        self._q_heads: dict[int, Tensor] = {}
        self.buffers: tuple[Tensor, ...] = ()
        self.used = 0

    def query_heads(self, repeat: int) -> Tensor:
        if repeat not in self._q_heads:
            offsets = torch.arange(repeat, device=self.heads.device)
            self._q_heads[repeat] = (self.heads[:, None] * repeat + offsets).flatten()
        return self._q_heads[repeat]

    def write(self, k: Tensor, v: Tensor, storage: str, reserve: int) -> None:
        parts = (*_quantize(k), *_quantize(v)) if storage == "int8" else (k, v)
        end = self.used + k.size(2)
        if not self.buffers:
            # k,v came from index_select and already own their storage.
            self.buffers = parts
        else:
            if self.buffers[0].size(2) < end:
                capacity = end + reserve
                expanded = tuple(x.new_empty(x.shape[:2] + (capacity, x.size(-1))) for x in parts)
                for dst, src in zip(expanded, self.buffers):
                    dst[:, :, : self.used].copy_(src[:, :, : self.used])
                self.buffers = expanded
            for dst, src in zip(self.buffers, parts):
                dst[:, :, self.used : end].copy_(src)
        self.used = end

    def read(self, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        parts = [t[:, :, : self.used] for t in self.buffers]
        if len(parts) == 2:
            return parts[0], parts[1]
        k, sk, v, sv = parts
        return k.to(dtype) * sk.to(dtype), v.to(dtype) * sv.to(dtype)


@dataclass
class _Layer:
    spec: tuple
    groups: list[_Group]
    length: int = 0
    visual: int = 0
    retained: int = 0


class BatonCache:
    """Per-request cache of post-RoPE KV tensors with logical position tracking.

    All tensors use [batch, heads, tokens, dim]. Every batch row must share the
    same visual positions. Calls mutate a single request and are inference-only.
    """

    def __init__(self, policy: Policy, storage: str = "native", *, reserve: int = 0):
        if not isinstance(policy, Policy):
            raise TypeError("Expected a Policy")
        if storage not in ("native", "int8"):
            raise ValueError("storage must be 'native' or 'int8'")
        if not isinstance(reserve, int) or reserve < 0:
            raise ValueError("reserve must be a non-negative token count")
        self.policy = policy
        self.storage = storage
        self.reserve = reserve
        self._layers: dict[int, _Layer] = {}

    @property
    def seq_len(self) -> int:
        """Logical length at layer zero, including all evicted visual positions."""
        return self.get_seq_length()

    def get_seq_length(self, layer_idx: int = 0) -> int:
        layer = self._layers.get(layer_idx)
        return layer.length if layer else 0

    @property
    def nbytes(self) -> int:
        """Allocated KV tensor bytes, including scales and unused capacity."""
        return sum(
            x.numel() * x.element_size()
            for layer in self._layers.values()
            for group in layer.groups
            for x in group.buffers
        )

    def stats(self) -> dict[str, int | float | str]:
        """Report KV storage separately from total GPU or process memory."""
        dense = active = visual = retained = 0
        for layer in self._layers.values():
            batch, dim, dtype, _ = layer.spec
            dense += 2 * batch * self.policy.shape[1] * layer.length * dim * dtype.itemsize
            visual += batch * self.policy.shape[1] * layer.visual
            retained += batch * layer.retained
            for group in layer.groups:
                active += sum(
                    x[:, :, : group.used].numel() * x.element_size() for x in group.buffers
                )
        return dict(
            storage=self.storage,
            seq_len=self.seq_len,
            nbytes=self.nbytes,
            payload_bytes=active,
            dense_bytes=dense,
            visual_slots=visual,
            retained_visual_slots=retained,
            visual_fraction=retained / visual if visual else 1.0,
        )

    def reset(self) -> None:
        """Release all buffers. The policy remains unchanged."""
        self._layers.clear()

    def _validate(self, i: int, k: Tensor, v: Tensor, q: Tensor | None = None) -> None:
        if not isinstance(i, int) or not 0 <= i < self.policy.shape[0]:
            raise IndexError("Layer outside policy")
        if (
            k.ndim != 4
            or k.shape != v.shape
            or k.size(1) != self.policy.shape[1]
            or min(k.shape) == 0
            or k.dtype != v.dtype
            or k.device != v.device
            or k.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        ):
            raise ValueError("Expected matching floating K,V [batch, kv_heads, tokens, dim]")
        spec = (k.size(0), k.size(3), k.dtype, k.device)
        if i in self._layers and spec != self._layers[i].spec:
            raise ValueError("Batch, dimension, device or dtype changed within a layer")
        if q is not None:
            self._check_query(q, spec)
            if q.size(2) != k.size(2):
                raise ValueError("Query and current key lengths differ")

    def _check_query(self, q: Tensor, spec: tuple) -> None:
        if (
            q.ndim != 4
            or min(q.shape) == 0
            or q.size(1) % self.policy.shape[1]
            or (q.size(0), q.size(3), q.dtype, q.device) != spec
        ):
            raise ValueError("Incompatible query shape, device, dtype or GQA ratio")

    def _layer(self, i: int, k: Tensor) -> _Layer:
        if i not in self._layers:
            row = self.policy.mask[i]
            groups = [
                _Group(heads.tolist(), full, k.device)
                for full in (True, False)
                if len(heads := (row == full).nonzero()[0])
            ]
            self._layers[i] = _Layer((k.size(0), k.size(3), k.dtype, k.device), groups)
        return self._layers[i]

    def _plan(self, visual: Tensor | VisualPlan, k: Tensor) -> VisualPlan:
        plan = (
            visual
            if isinstance(visual, VisualPlan)
            else VisualPlan.compile(visual, self.policy.anchors)
        )
        if plan.length != k.size(2) or plan.anchors != self.policy.anchors:
            raise ValueError("Visual plan length or anchors do not match")
        return plan

    @contextmanager
    def _transaction(self, layer: _Layer):
        # Writes only touch spare capacity or new allocations. Roll back the
        # buffer references and counters if another group or kernel fails.
        old = [(g.buffers, g.used) for g in layer.groups]
        counts = layer.length, layer.visual, layer.retained
        try:
            yield
        except BaseException:
            layer.length, layer.visual, layer.retained = counts
            for group, (buffers, used) in zip(layer.groups, old):
                group.buffers, group.used = buffers, used
            raise

    def _write(self, layer: _Layer, k: Tensor, v: Tensor, plan: VisualPlan | None) -> None:
        for group in layer.groups:
            key, value = k, v
            if plan is not None and not group.retain and plan.indices is not None:
                idx = plan.indices.to(k.device)
                key, value = k.index_select(2, idx), v.index_select(2, idx)
            group.write(
                key.index_select(1, group.heads),
                value.index_select(1, group.heads),
                self.storage,
                self.reserve,
            )
            if plan is not None:
                kept = plan.visual_tokens if group.retain else min(plan.anchors, plan.visual_tokens)
                layer.retained += kept * group.heads.numel()
        layer.length += k.size(2)
        if plan is not None:
            layer.visual += plan.visual_tokens

    @torch.inference_mode()
    def append(
        self,
        layer_idx: int,
        key: Tensor,
        value: Tensor,
        visual_mask: Tensor | VisualPlan | None = None,
    ) -> None:
        """Import a chunk without computing attention. None denotes text only."""
        self._validate(layer_idx, key, value)
        plan = self._plan(visual_mask, key) if visual_mask is not None else None
        layer = self._layer(layer_idx, key)
        with self._transaction(layer):
            self._write(layer, key, value, plan)

    def _attention(
        self,
        layer: _Layer,
        q: Tensor,
        causal: bool,
        scale: float | None,
        current: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        output = torch.empty_like(q, memory_format=torch.contiguous_format)
        repeat = q.size(1) // self.policy.shape[1]
        for group in layer.groups:
            k, v = group.read(q.dtype)
            if current is not None:
                k = torch.cat((k, current[0].index_select(1, group.heads)), dim=2)
                v = torch.cat((v, current[1].index_select(1, group.heads)), dim=2)
            qids = group.query_heads(repeat)
            part = _sdpa(q.index_select(1, qids), k, v, causal, scale)
            output.index_copy_(1, qids, part)
        return output

    @torch.inference_mode()
    def attend(
        self, layer_idx: int, query: Tensor, *, causal: bool = False, scale: float | None = None
    ) -> Tensor:
        """Read only. Causal mode treats queries as a retained contiguous suffix."""
        if layer_idx not in self._layers:
            raise ValueError("No keys cached for this layer")
        layer = self._layers[layer_idx]
        self._check_query(query, layer.spec)
        return self._attention(layer, query, causal, scale)

    @torch.inference_mode()
    def prefill(
        self,
        layer_idx: int,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        visual_mask: Tensor | VisualPlan,
        *,
        scale: float | None = None,
    ) -> Tensor:
        """Attend to compressed history and the dense causal chunk, then compress it."""
        self._validate(layer_idx, key, value, query)
        plan = self._plan(visual_mask, key)
        layer = self._layer(layer_idx, key)
        if layer.length:
            out = self._attention(layer, query, True, scale, (key, value))
        else:
            out = _sdpa(query, key, value, True, scale)
        with self._transaction(layer):
            self._write(layer, key, value, plan)
        return out

    @torch.inference_mode()
    def step(
        self,
        layer_idx: int,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        scale: float | None = None,
    ) -> Tensor:
        """Append text and attend causally, including within multi-token follow-ups."""
        self._validate(layer_idx, key, value, query)
        layer = self._layer(layer_idx, key)
        with self._transaction(layer):
            self._write(layer, key, value, None)
            return self._attention(layer, query, True, scale)
