"""Request-local, reversible integration with Hugging Face Qwen3-VL generation."""

from __future__ import annotations

import copy
import inspect
from contextlib import ExitStack, contextmanager
from threading import Lock
from weakref import WeakKeyDictionary

import torch
from torch import Tensor
from transformers import AttentionInterface, DynamicCache

from ..cache import BatonCache, VisualPlan
from ..policy import Policy

_BACKEND = "batonkv_visual_sdpa_v1"
_LOCKS = WeakKeyDictionary()
_GUARD = Lock()


class _LogicalCache(DynamicCache):
    """Expose logical positions to generation. The attention callback owns physical writes."""

    def __init__(self, compact: BatonCache, plan: VisualPlan | None):
        super().__init__()
        self.compact = compact
        self.plan = plan
        self.start = compact.seq_len

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        # Both tested Qwen3-VL versions call update after RoPE, before dispatching
        # the attention function. Pass through the current chunk without copying.
        return key_states, value_states

    def get_seq_length(self, layer_idx=0):
        return self.compact.get_seq_length(layer_idx)

    def get_mask_sizes(self, cache_position=None, layer_idx=0, *, query_length=None):
        size = query_length if query_length is not None else cache_position
        size = size.numel() if isinstance(size, Tensor) else size
        return self.get_seq_length(layer_idx) + size, 0

    def reorder_cache(self, *args, **kwargs):
        raise NotImplementedError("Beam search cannot reorder a BatonKV session")

    def crop(self, *args, **kwargs):
        raise NotImplementedError("Speculative rollback is unsupported")


def _attention(module, query, key, value, attention_mask, *, baton_state, scaling=None, **kwargs):
    i = module.layer_idx
    cache = baton_state.compact
    if baton_state.plan is not None and cache.get_seq_length(i) == baton_state.start:
        y = cache.prefill(i, query, key, value, baton_state.plan, scale=scaling)
    else:
        y = cache.step(i, query, key, value, scale=scaling)
    return y.transpose(1, 2).contiguous(), None


# The registry holds a stateless function. It never contains weights or request data.
AttentionInterface.register(_BACKEND, _attention)


def _image_turn(model, suffix, start, deltas, pixels, grid):
    """Build the new turn's spatial positions without reconstructing old vision grids."""
    config = model.config
    if not isinstance(grid, Tensor) or grid.ndim != 2 or grid.shape[1] != 3 or not len(grid):
        raise ValueError("Expected image_grid_thw with one [t, h, w] row per new image")
    if grid.dtype not in (torch.int32, torch.int64) or grid.device != suffix.device:
        raise ValueError("Expected integer image_grid_thw on the input device")
    merge = config.vision_config.spatial_merge_size
    slots = []
    patches = 0
    for t, h, w in grid.tolist():
        if t != 1 or min(h, w) < 1 or h % merge or w % merge:
            raise ValueError("Invalid image grid for spatial merge size")
        patches += h * w
        slots.append(h * w // (merge * merge))
    if (
        not isinstance(pixels, Tensor)
        or pixels.ndim != 2
        or pixels.size(0) != patches
        or pixels.device != suffix.device
    ):
        raise ValueError("New pixel_values must match image_grid_thw and the input device")
    # Validate each image separately. Checking only the total misses swapped grids.
    mask = suffix == config.image_token_id
    ids = suffix[0]
    starts = (ids == config.vision_start_token_id).nonzero(as_tuple=True)[0].tolist()
    if len(starts) != len(slots) or mask.sum().item() != sum(slots):
        raise ValueError("Image token count does not match the new grid")
    for index, count in zip(starts, slots):
        end = index + 1 + count
        if (
            end >= ids.numel()
            or not mask[0, index + 1 : end].all()
            or ids[end] != config.vision_end_token_id
        ):
            raise ValueError("Expected an image span matching each new grid")
    rope = model.model.get_rope_index
    extra = {}
    if "mm_token_type_ids" in inspect.signature(rope).parameters:
        extra["mm_token_type_ids"] = mask.int()
    positions, shift = rope(input_ids=suffix, image_grid_thw=grid, **extra)
    offset = deltas if deltas is not None else 0
    inputs = dict(
        pixel_values=pixels, image_grid_thw=grid, position_ids=positions + start + offset, **extra
    )
    return inputs, shift + offset


@contextmanager
def _bind(model, state, deltas, turn=None):
    """Swap only the text attention configuration, restoring it even on failure."""

    def check_cache(module, args, kwargs):
        if kwargs.get("cache", kwargs.get("past_key_values")) is not state:
            raise RuntimeError("Unexpected generation cache. Use an exclusive model instance.")
        kwargs["baton_state"] = state
        return args, kwargs

    body = model.model
    with ExitStack() as stack:
        stack.callback(setattr, body, "rope_deltas", body.rope_deltas)
        body.rope_deltas = deltas
        if turn is not None:
            # Generation normally drops pixel inputs on a warm cache. Supply
            # them only to the first forward over the *uncached* suffix.
            def add_image(module, args, kwargs):
                if state.compact.seq_len == state.start:
                    if kwargs["input_ids"].size(1) != state.plan.length:
                        raise RuntimeError("Unexpected cached image turn length")
                    # Transformers 5 may pass an empty encoder-output mapping
                    # even for a text-only generation request.
                    if kwargs.pop("mm_encoder_outputs", None):
                        raise RuntimeError("Unexpected precomputed visual features")
                    kwargs.update(turn)
                return args, kwargs

            handle = body.register_forward_pre_hook(add_image, with_kwargs=True)
            stack.callback(handle.remove)
        for layer in body.language_model.layers:
            attn = layer.self_attn
            stack.callback(setattr, attn, "config", attn.config)
            attn.config = copy.copy(attn.config)
            attn.config._attn_implementation = _BACKEND
            handle = attn.register_forward_pre_hook(check_cache, with_kwargs=True)
            stack.callback(handle.remove)
        yield


class TransformersSession:
    """Single unpadded Qwen3-VL dialogue using the model's own generate method.

    Pass only the new turn, including its image inputs when present.
    Each call returns generated IDs without the prompt. Use reset() to release KV.
    """

    def __init__(self, model, policy: Policy, storage: str = "native", *, reserve: int = 0):
        if model.config.model_type != "qwen3_vl":
            raise ValueError("This adapter requires Qwen3VLForConditionalGeneration")
        policy.validate_config(model.config)
        body = model.model
        if len(body.language_model.layers) != policy.shape[0]:
            raise ValueError("Policy and model depths differ")
        self.model = model
        self.cache = BatonCache(policy, storage, reserve=reserve)
        self._cache_key = (
            "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
        )
        with _GUARD:
            self._lock = _LOCKS.setdefault(model, Lock())
        self._clear()

    @classmethod
    def from_prefix(
        cls, model, cache: BatonCache, prefix_ids: Tensor, *, rope_deltas: Tensor
    ) -> TransformersSession:
        """Take exclusive ownership of a complete post-RoPE snapshot.

        The producer must use the same weights, RoPE, tokenization and head
        order. Its exact Qwen multimodal rope_deltas travel with the prefix.
        """
        session = cls(model, cache.policy, cache.storage, reserve=cache.reserve)
        if prefix_ids.ndim != 2 or prefix_ids.shape != (1, cache.seq_len) or not cache.seq_len:
            raise ValueError("Supply exactly the cached token IDs, shape [1, seq_len]")
        if prefix_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer prefix IDs")
        if rope_deltas.shape != (1, 1) or rope_deltas.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer rope_deltas of shape [1, 1]")
        config = model.config
        count = (
            ((prefix_ids == config.image_token_id) | (prefix_ids == config.video_token_id))
            .sum()
            .item()
        )
        for i in range(cache.policy.shape[0]):
            if cache.get_seq_length(i) != cache.seq_len:
                raise ValueError("Every layer must contain the same complete prefix")
            layer = cache._layers[i]
            if layer.visual != count or layer.spec[:2] != (1, config.text_config.head_dim):
                raise ValueError(
                    "Expected a single prefix with matching head width and visual count"
                )
        session.cache = cache
        session._ids = prefix_ids.clone()
        session._deltas = rope_deltas.to(prefix_ids.device).clone()
        return session

    def ask(self, processor, question: str, *, image=None, **generation) -> str:
        """Start with a PIL image. Later turns may add a new image or just text."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Expected a nonempty question")
        if self._ids is None:
            if image is None:
                raise ValueError("The first question needs an image")
            messages = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}
            ]
            prompt = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
            inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(
                self.model.device
            )
        else:
            tok = processor.tokenizer
            end = "<|im_end|>"
            close = "" if self._ids[0, -1].item() == tok.convert_tokens_to_ids(end) else end
            placeholder = ""
            if image is not None:
                placeholder = (
                    processor.vision_start_token
                    + processor.image_token
                    + processor.vision_end_token
                )
            prompt = (
                f"{close}\n<|im_start|>user\n{placeholder}{question}{end}\n<|im_start|>assistant\n"
            )
            if image is not None:
                inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(
                    self.model.device
                )
            else:
                ids = tok.encode(prompt, add_special_tokens=False, return_tensors="pt")
                inputs = {"input_ids": ids.to(self.model.device)}
        tokens = self.generate(**inputs, **generation)
        return processor.tokenizer.decode(tokens[0], skip_special_tokens=True).strip()

    def _clear(self):
        self._ids = None
        self._deltas = None
        self.cache.reset()

    def reset(self):
        with self._lock:
            self._clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.reset()

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Tensor,
        *,
        attention_mask=None,
        max_new_tokens=64,
        do_sample=False,
        **kwargs,
    ) -> Tensor:
        """Generate one turn. Discard state after a failed model call."""
        with self._lock:
            if self.model.training:
                raise ValueError("Call model.eval() before starting inference")
            if input_ids.ndim != 2 or input_ids.size(0) != 1 or not input_ids.size(1):
                raise ValueError("Expected input_ids of shape [1, tokens]")
            if attention_mask is not None and (
                attention_mask.shape != input_ids.shape or not torch.all(attention_mask == 1)
            ):
                raise ValueError("Padding and custom attention masks are unsupported")
            allowed = {
                "pixel_values",
                "pixel_values_videos",
                "image_grid_thw",
                "video_grid_thw",
                "mm_token_type_ids",
                "eos_token_id",
                "pad_token_id",
                "temperature",
                "top_p",
                "top_k",
                "min_new_tokens",
                "repetition_penalty",
            }
            if unsupported := kwargs.keys() - allowed:
                raise ValueError(f"Unsupported generation arguments: {sorted(unsupported)}")
            config = self.model.config
            image = input_ids == config.image_token_id
            video = input_ids == config.video_token_id
            turn = plan = None
            deltas = self._deltas
            if self._ids is None:
                plan = VisualPlan.compile((image | video)[0], self.cache.policy.anchors)
            else:
                if video.any() or any(
                    kwargs.get(k) is not None for k in ("pixel_values_videos", "video_grid_thw")
                ):
                    raise ValueError("Appending video is unsupported. Supply a new image or text.")
                types = kwargs.pop("mm_token_type_ids", None)
                if types is not None and (
                    types.shape != input_ids.shape or not torch.equal(types, image.int())
                ):
                    raise ValueError("mm_token_type_ids must describe just the current image turn")
                input_ids = torch.cat((self._ids, input_ids), dim=-1)
                if image.any() or "pixel_values" in kwargs or "image_grid_thw" in kwargs:
                    # generate() usually leaves the last sampled token outside
                    # the KV. An imported prefix can instead be fully committed.
                    start = self.cache.seq_len
                    suffix = input_ids[:, start:]
                    turn, deltas = _image_turn(
                        self.model,
                        suffix,
                        start,
                        deltas,
                        kwargs.pop("pixel_values", None),
                        kwargs.pop("image_grid_thw", None),
                    )
                    plan = VisualPlan.compile(
                        suffix[0] == config.image_token_id, self.cache.policy.anchors
                    )
            state = _LogicalCache(self.cache, plan)
            try:
                with _bind(self.model, state, deltas, turn):
                    ids = self.model.generate(
                        input_ids=input_ids,
                        attention_mask=torch.ones_like(input_ids),
                        max_new_tokens=max_new_tokens,
                        do_sample=do_sample,
                        use_cache=True,
                        num_beams=1,
                        num_return_sequences=1,
                        return_dict_in_generate=False,
                        **{self._cache_key: state},
                        **kwargs,
                    )
                    self._deltas = self.model.model.rope_deltas
                expected = ids.size(1) - 1
                if any(
                    self.cache.get_seq_length(i) != expected
                    for i in range(self.cache.policy.shape[0])
                ):
                    raise RuntimeError(
                        "Generation did not update all layers to the expected logical length"
                    )
                self._ids = ids
                return ids[:, input_ids.size(1) :].clone()
            except BaseException:
                self._clear()
                raise
