#!/usr/bin/env python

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

"""The unified KV cache for pi0.5, expressed in terms of the policy's own call graph.

Every stage delegates to the policy's own methods (``_preprocess_images``, ``embed_prefix``, the
prefix forward of ``sample_actions``, ``denoise_step``, ``euler_integrate``, ``embed_language_tokens``
and the checkpoint's ``lm_head``) rather than reimplementing them. The shared path has to be
bit-identical to the unmodified one, and sharing the primitives is the only reliable way to
guarantee that; the differences that then remain are real findings rather than transcription bugs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


@dataclass
class PI05Prefix:
    """The pi0.5 prefix, as the store publishes it.

    Args:
        past_key_values (`Any`):
            The prefix key/value cache.
        pad_masks (`Tensor`):
            Which prefix positions are real, ``(B, prefix_len)``. The action head and the text
            decode both need these alongside the KV, which is why the three travel together.
        prefix_len (`int`):
            Number of prefix positions, padding included.
    """

    past_key_values: Any
    pad_masks: Tensor
    prefix_len: int


class PI05UnifiedCacheAdapter:
    """Implement [`~lerobot.inference.unified_cache.adapter.UnifiedCacheAdapter`] for ``PI05Policy``."""

    def __init__(self, policy: Any) -> None:
        """Bind the adapter to a loaded pi0.5 policy.

        Args:
            policy (`Any`):
                A ``PI05Policy`` instance.

        Raises:
            NotImplementedError: If the checkpoint keeps an observation history, or if real-time
                chunking is enabled. In both cases a single frame is no longer the unit of
                inference, so one prefix per decision does not describe the computation.
            ValueError: If the policy was built with ``compile_model``, which folds the per-stage
                work this shares into one graph.
        """
        config = policy.config
        if config.use_visual_memory or config.use_proprioceptive_memory:
            raise NotImplementedError(
                "pi0.5 memory checkpoints keep an observation history, so a frame does not have one "
                "prefix to share. Set use_visual_memory and use_proprioceptive_memory to False."
            )
        if policy._rtc_enabled():  # noqa: SLF001
            raise NotImplementedError(
                "real-time chunking conditions a chunk on the previous one, so a decision is not a "
                "function of one frame's prefix. Disable RTC to share the prefix."
            )
        if config.compile_model:
            raise ValueError(
                "sharing the prefix needs the per-stage entry points, which compile_model fuses "
                "away. Load the policy with compile_model=False."
            )

        from lerobot.utils.constants import ACTION

        self.policy = policy
        self.model = policy.model
        self.paligemma_with_expert = policy.model.paligemma_with_expert
        self._action_dim = config.output_features[ACTION].shape[0]

    @property
    def device(self) -> torch.device:
        """The device the policy lives on right now.

        Resolved per call rather than captured at construction, because
        [`~lerobot.inference.unified_cache.modeling_unified_cache.UnifiedCachePolicy.to`] moves the
        policy after the adapter exists.
        """
        return next(self.policy.parameters()).device

    @torch.no_grad()
    def prefill(self, batch: dict) -> PI05Prefix:
        """Build the prefix KV: ``predict_action_chunk`` up to the prefix forward of ``sample_actions``.

        The policy's own image preprocessing, ``embed_prefix``, an all-zero ``att_masks`` for the
        fully bidirectional prefix, ``position_ids`` from the cumulative pad mask, eager attention.

        Args:
            batch (`dict`):
                A batch as ``PI05Policy.predict_action_chunk`` would receive it.

        Returns:
            `PI05Prefix`: The prefix.
        """
        from lerobot.policies.common.vla_utils import make_att_2d_masks
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        # The memory checkpoints this refuses are the only ones whose ``predict_action_chunk`` does
        # more than this before ``sample_actions`` (it stacks the observation history first).
        images, img_masks = self.policy._preprocess_images(batch)  # noqa: SLF001
        states, state_masks = self.policy._prepare_memory_states(batch)  # noqa: SLF001
        tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        embeddings, pad_masks, att_masks = self.model.embed_prefix(
            images, img_masks, tokens, masks, states, state_masks
        )

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        mask_dtype = embeddings.dtype if self.model.use_typed_attention_masks else None
        att_2d_masks_4d = self.model._prepare_attention_masks_4d(att_2d_masks, dtype=mask_dtype)  # noqa: SLF001
        self.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[embeddings, None],
            use_cache=True,
        )
        return PI05Prefix(
            past_key_values=past_key_values, pad_masks=pad_masks, prefix_len=embeddings.shape[1]
        )

    @torch.no_grad()
    def run_action(self, prefix: PI05Prefix, batch: dict, noise: Tensor | None) -> Tensor:
        """Run the denoising loop over a prefix, exactly as ``sample_actions`` runs it.

        Args:
            prefix (`PI05Prefix`):
                The prefix, from [`prefill`].
            batch (`dict`):
                The batch. Unused: pi0.5's action expert reads state and text through the prefix only.
            noise (`Tensor | None`):
                Starting sample of the denoising loop, or ``None`` to draw fresh noise.

        Returns:
            `Tensor`: The action chunk, ``(B, chunk_size, action_dim)``.

        Note:
            ``denoise_step`` clones the key/value cache on every step, so running the action head
            over a published prefix leaves it intact for the text requests reading it.
        """
        from lerobot.policies.common.flow_matching import euler_integrate

        del batch
        config = self.policy.config
        batch_size = prefix.pad_masks.shape[0]
        device = prefix.pad_masks.device

        if noise is None:
            shape = (batch_size, config.chunk_size, config.max_action_dim)
            noise = self.model.sample_noise(shape, device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        actions = euler_integrate(
            lambda x_t, timestep: self.model.denoise_step(
                prefix_pad_masks=prefix.pad_masks,
                past_key_values=prefix.past_key_values,
                x_t=x_t,
                timestep=timestep,
            ),
            noise,
            config.num_inference_steps,
            rtc_processor=self.model.rtc_processor,
            rtc_enabled=False,
            precompute_times=self.model.precompute_denoise_times,
        )
        return actions[:, :, : self._action_dim]

    @torch.no_grad()
    def text_step(self, prefix: PI05Prefix, text_kv: Any | None, token_ids: Tensor) -> tuple[Tensor, Any]:
        """Run one decode step over a prefix, leaving the prefix unchanged.

        Built from the same pieces ``denoise_step`` uses — ``embed_language_tokens`` for the input
        embeddings, ``_prepare_attention_masks_4d`` for the mask, the PaliGemma branch of
        ``paligemma_with_expert.forward`` — and the checkpoint's own ``lm_head`` for the logits.

        Three details that would be silent bugs if got wrong:

        **The shared prefix KV is never passed in.** A ``DynamicCache`` is appended to *in place*
        by the attention layers, which is why ``denoise_step`` clones it, so handing over
        ``prefix.past_key_values`` would leave the prefix carrying this request's text tokens and
        the next action call on the same frame would attend over them. A fresh cache is assembled
        per step from the prefix plus this request's own block, and only the block is returned.

        **Positions continue past the prefix's *real* tokens, not its padded length.** The prefix's
        own ``position_ids`` are ``cumsum(pad_masks) - 1``, so the next position is
        ``pad_masks.sum(1)``. Using ``prefix_len`` would place the first text token several
        positions into the future whenever a camera is padded — the normal case on a checkpoint
        with a configured-but-absent camera.

        **The mask is built, not inferred.** Text attends over every real prefix token (the prefix
        is fully bidirectional, so there is nothing to order), over its own earlier tokens, and
        causally within the block being fed.

        Args:
            prefix (`PI05Prefix`):
                The prefix, from [`prefill`]. Not modified.
            text_kv (`Any | None`):
                This request's KV block from the previous step, or ``None`` on the first.
            token_ids (`Tensor`):
                Tokens to feed, ``(B, n)`` or ``(n,)``.

        Returns:
            `tuple[Tensor, Any]`: ``(logits, text_kv)`` — next-token logits for the last position,
            ``(B, vocab_size)``, and this request's extended KV block.
        """
        from transformers import DynamicCache

        ids = token_ids.to(self.device)
        if ids.ndim == 1:
            ids = ids[None]
        batch_size, prefix_len = prefix.pad_masks.shape
        if ids.shape[0] == 1 and batch_size > 1:
            # A batched prefix still decodes one stream: feed it to every element so the shapes
            # line up, and read the token from element 0.
            ids = ids.expand(batch_size, -1)

        embeddings = self.paligemma_with_expert.embed_language_tokens(ids)
        new_len = ids.shape[1]
        past_text = 0 if text_kv is None else int(text_kv[0][0].shape[2])

        real = prefix.pad_masks.sum(dim=1)[:, None]  # real, not padded, prefix tokens
        offsets = torch.arange(new_len, device=prefix.pad_masks.device)
        position_ids = real + past_text + offsets[None, :]

        att_2d_masks = self._text_att_2d(prefix.pad_masks, new_len, past_text)
        mask_dtype = embeddings.dtype if self.model.use_typed_attention_masks else None
        att_2d_masks_4d = self.model._prepare_attention_masks_4d(att_2d_masks, dtype=mask_dtype)  # noqa: SLF001
        self.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        cache = DynamicCache(
            tuple(
                self._joined_layer(layer, text_kv, index)
                for index, layer in enumerate(prefix.past_key_values)
            )
        )
        (hidden, _), out_cache = self.paligemma_with_expert.forward(
            attention_mask=att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=cache,
            inputs_embeds=[embeddings, None],
            use_cache=True,
        )

        logits = self.paligemma_with_expert.paligemma.lm_head(hidden[:, -1])
        # ``.clone()`` rather than the raw slice: a view would keep the whole prefix-plus-text
        # concatenation alive for the life of the request, which is the copy this design avoids.
        new_text_kv = [
            (keys[:, :, prefix_len:].clone(), values[:, :, prefix_len:].clone())
            for keys, values, _sliding in out_cache
        ]
        return logits.float(), new_text_kv

    @staticmethod
    def _joined_layer(layer: tuple, text_kv: Any | None, index: int) -> tuple:
        """Return one layer's cache as the prefix followed by this request's own block.

        Args:
            layer (`tuple`):
                ``(keys, values, sliding_window)`` for one prefix layer.
            text_kv (`Any | None`):
                This request's KV block, or ``None`` on the first step.
            index (`int`):
                The layer index.

        Returns:
            `tuple`: The joined ``(keys, values, sliding_window)``.
        """
        keys, values, sliding = layer
        if text_kv is None:
            return (keys, values, sliding)
        text_keys, text_values = text_kv[index]
        return (torch.cat([keys, text_keys], dim=2), torch.cat([values, text_values], dim=2), sliding)

    @staticmethod
    def _text_att_2d(pad_masks: Tensor, new_len: int, past_text: int) -> Tensor:
        """Build the decode step's attention mask.

        Args:
            pad_masks (`Tensor`):
                Which prefix positions are real, ``(B, prefix_len)``.
            new_len (`int`):
                How many tokens are being fed.
            past_text (`int`):
                How many of this request's tokens are already cached.

        Returns:
            `Tensor`: A boolean mask, ``(B, new_len, prefix_len + past_text + new_len)``.
        """
        batch_size, prefix_len = pad_masks.shape
        device = pad_masks.device
        columns = [pad_masks[:, None, :].expand(batch_size, new_len, prefix_len)]
        if past_text:
            columns.append(torch.ones(batch_size, new_len, past_text, dtype=torch.bool, device=device))
        causal = torch.tril(torch.ones(new_len, new_len, dtype=torch.bool, device=device))
        columns.append(causal[None].expand(batch_size, new_len, new_len))
        return torch.cat(columns, dim=2)


__all__ = ["PI05Prefix", "PI05UnifiedCacheAdapter"]
