# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compile or replay the recurrent decoder calls of an Ora action chunk."""

from collections import Counter, OrderedDict
from collections.abc import Callable
from contextvars import ContextVar
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor
from torch._dynamo.exc import FailOnRecompileLimitHit
from transformers.cache_utils import DynamicCache, DynamicLayer

if TYPE_CHECKING:
    from .modeling_ora import OraPolicy


class ArenaLayer(DynamicLayer):
    """Full-attention cache with a logical prefix and stable addresses between resizes."""

    def __init__(self) -> None:
        super().__init__()
        self.length = self.capacity = 0

    def reserve(self, end: int, key: Tensor | None = None, value: Tensor | None = None) -> bool:
        if end <= self.capacity:
            return False
        if key is None:
            key, value = self.keys, self.values
        if key is None or value is None:
            return False  # An empty layer allocates the first time Qwen passes it real keys and values.
        capacity = max(2048, 1 << (end - 1).bit_length())
        keys = key.new_empty((*key.shape[:-2], capacity, key.shape[-1]))
        values = value.new_empty((*value.shape[:-2], capacity, value.shape[-1]))
        if self.length:
            keys[..., : self.length, :].copy_(self.keys[..., : self.length, :])
            values[..., : self.length, :].copy_(self.values[..., : self.length, :])
        self.keys, self.values = keys, values
        self.dtype, self.device = keys.dtype, keys.device
        self.is_initialized, self.capacity = True, capacity
        return True

    def update(self, key_states: Tensor, value_states: Tensor, *args, **kwargs) -> tuple[Tensor, Tensor]:
        end = self.length + key_states.shape[-2]
        self.reserve(end, key_states, value_states)
        self.keys[..., self.length : end, :].copy_(key_states)
        self.values[..., self.length : end, :].copy_(value_states)
        self.length = end
        return self.keys[..., :end, :], self.values[..., :end, :]

    def get_seq_length(self) -> int:
        return self.length

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise ValueError("Ora eviction must remove a suffix")
        self.length = max(0, self.length + tokens_to_remove)

    def reset(self) -> None:
        self.length = 0


class ReplayCache:
    """Own the CUDA graphs and their buffers for exactly one episode's cache."""

    def __init__(self, cache: DynamicCache, full_layers: list[int]) -> None:
        self.kv = []
        for index in full_layers:
            if type(cache.layers[index]) is not DynamicLayer:
                raise ValueError("Ora replay expects dynamic full-attention cache layers")
            layer = ArenaLayer()
            cache.layers[index] = layer
            self.kv.append(layer)
        if not self.kv:
            raise ValueError("Ora replay needs at least one full-attention layer")
        self.seen: OrderedDict[tuple, None] = OrderedDict()
        self.graphs: OrderedDict[tuple, tuple[torch.cuda.CUDAGraph, Tensor, Tensor, Tensor, Tensor]] = (
            OrderedDict()
        )

    def run(
        self,
        decoder: Callable,
        x: Tensor,
        mask: Tensor,
        pos: Tensor,
        cache: DynamicCache,
        eligible: bool,
        stats: Counter,
    ) -> Tensor:
        seen, q = self.kv[0].length, x.shape[1]
        end = seen + q
        if mask.shape[-2:] != (q, end) or any(layer.length != seen for layer in self.kv):
            raise RuntimeError("Ora full-attention cache lengths disagree with the next step's mask")
        # Visit every layer even if the first had to grow. All graphs reference the old allocation.
        resized = [layer.reserve(end) for layer in self.kv]
        if any(resized):
            self.graphs.clear()
            self.seen.clear()
        if not eligible or not self.kv[0].is_initialized:
            return decoder(x, mask, None, pos, cache=cache)
        key = (
            seen,
            q,
            x.dtype,
            pos.shape,
            torch.is_inference_mode_enabled(),
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
        )
        if key not in self.seen:
            self.seen[key] = None
            if len(self.seen) > 24:
                self.seen.popitem(last=False)
            stats["shape_warmups"] += 1
            return decoder(x, mask, None, pos, cache=cache)
        self.seen.move_to_end(key)
        if key not in self.graphs:
            # Most episodes reuse six shapes: prefill, four action tokens and the closing suffix.
            if len(self.graphs) >= 6:
                self.graphs.popitem(last=False)
            static_x, static_mask, static_pos = x.clone(), mask.clone(), pos.clone()
            states = [
                state
                for layer in cache.layers
                if not isinstance(layer, ArenaLayer)
                for state in (*layer.conv_states.values(), *layer.recurrent_states.values())
                if state is not None
            ]
            saved = [s.clone() for s in states]
            with torch.cuda.device(x.device):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = decoder(static_x, static_mask, None, static_pos, cache=cache)
            # Restore the input state before the first replay. The KV writes overwrite only the new suffix.
            for state, original in zip(states, saved, strict=True):
                state.copy_(original)
            self.graphs[key] = graph, static_x, static_mask, static_pos, output
            stats["captures"] += 1
        else:
            _, static_x, static_mask, static_pos, _ = self.graphs[key]
            static_x.copy_(x)
            static_mask.copy_(mask)
            static_pos.copy_(pos)
        graph, _, _, _, output = self.graphs[key]
        self.graphs.move_to_end(key)
        graph.replay()
        for layer in self.kv:
            layer.length = end  # Replay executes kernels but does not advance Python cursors.
        stats["replays"] += 1
        return output.clone()


class ActionRuntime:
    """Dispatch eligible inference calls. Compilation is shared across sessions; graphs are not."""

    def __init__(self, policy: "OraPolicy") -> None:
        self.stats: Counter[str] = Counter()
        self.compiled_step = None
        self.mlp_scope: ContextVar[bool] | None = None
        options = {"triton.cudagraphs": False, "emulate_precision_casts": True}
        if policy.config.action_compile == "decoder":
            compiled_step = torch.compile(
                policy._language_model, backend="inductor", fullgraph=True, dynamic=False, options=options
            )

            def decoder_forward(*args, **kwargs) -> Tensor:
                try:
                    return compiled_step(*args, **kwargs)
                except FailOnRecompileLimitHit:
                    # Reasoning can change the kept context length indefinitely. After Dynamo's
                    # specialization budget is exhausted, new lengths must still produce actions.
                    self.stats["compile_limit_fallbacks"] += 1
                    return policy._language_model(*args, **kwargs)

            self.compiled_step = decoder_forward
        elif policy.config.action_compile == "mlp":
            scope = self.mlp_scope = ContextVar("ora_action_mlp", default=False)
            layers = policy.vlm.model.language_model.layers
            original = type(layers[0].mlp).forward
            compiled = torch.compile(
                original, backend="inductor", fullgraph=True, dynamic=False, options=options
            )

            def mlp_forward(module: torch.nn.Module, x: Tensor) -> Tensor:
                if scope.get():
                    self.stats["compiled_mlp_calls"] += 1
                    try:
                        return compiled(module, x)
                    except FailOnRecompileLimitHit:
                        self.stats["compile_limit_fallbacks"] += 1
                return original(module, x)

            for layer in layers:
                layer.mlp.forward = partial(mlp_forward, layer.mlp)

    def forward(
        self,
        eager: Callable,
        x: Tensor,
        mask: Tensor,
        pos: Tensor,
        cache: Any,
        replay: ReplayCache | None,
        eligible: bool,
    ) -> Tensor:
        decoder = eager
        if eligible and self.compiled_step is not None and x.shape[1] == 1:
            decoder = self.compiled_step
            self.stats["compiled_step_requests"] += 1
        token = self.mlp_scope.set(eligible) if self.mlp_scope is not None else None
        try:
            if replay is not None:
                return replay.run(decoder, x, mask, pos, cache, eligible, self.stats)
            return decoder(x, mask, None, pos, cache=cache)
        finally:
            if token is not None:
                self.mlp_scope.reset(token)
