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

"""Inter-frame KV reuse for pi0.5, expressed in terms of the policy's own call graph.

Every step is delegated to the policy's own methods (``_preprocess_images``, ``_embed_images``,
``embed_language_tokens``, ``denoise_step``, ``euler_integrate``) rather than reimplemented, for
two reasons that both come down to not lying with the numbers. The reference path has to be the
model LeRobot actually ships, because a hand-rolled baseline that is slower would inflate every
speedup. And ``exact`` mode has to be bit-identical to no reuse at all, which sharing the
primitives is the only reliable way to guarantee; the differences that then remain are real
findings rather than transcription bugs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from lerobot.policies.kv_reuse.adapter import Observation

_STATE_SUFFIX = re.compile(r", State: [-\d ]+;\s*Action:\s*$")
"""The discretised state block ``Pi05PrepareStateTokenizerProcessorStep`` appends to the task.

Anchored to the end of the string and restricted to digits, so a task that happens to contain the
words ``", State: "`` is not truncated at its own text, which would collapse two different tasks
to one identity and let a task switch reuse the old prefix. ``[-\\d ]`` rather than ``\\d``
because ``np.digitize(...) - 1`` can emit ``-1`` for a value below the first bin.
"""


def _task_identity(prompt: object) -> str:
    """Return the task-identifying part of a pi0.5 prompt, with any trailing state block removed.

    Args:
        prompt: The prompt, as the processor pipeline left it in ``batch["task"]``.

    Returns:
        The prompt without its state block.
    """
    return _STATE_SUFFIX.sub("", str(prompt))


@dataclass
class PI05Prefix:
    """The pi0.5 prefix, as the reuse cache stores it.

    Attributes:
        past_key_values: The prefix key/value cache.
        pad_masks: Which prefix positions are real, ``(B, prefix_len)``. The action head needs
            these alongside the KV, which is why the two travel together.
        prefix_len: Number of prefix positions, padding included.
    """

    past_key_values: Any
    pad_masks: Tensor
    prefix_len: int


class PI05KVReuseAdapter:
    """Implement :class:`~lerobot.policies.kv_reuse.adapter.KVReuseAdapter` for ``PI05Policy``."""

    state_in_prefix = True
    """The discretised state is formatted into the prompt string, so it sits inside the fully
    bidirectional prefix and a state change invalidates every prefix layer. This is what makes
    ``L1`` — reuse the vision tokens, rebuild the prefix — the common case for pi0.5 rather
    than ``L0``."""

    image_level_scale = 127.5
    """``_preprocess_images`` ends with ``img * 2.0 - 1.0``, so :attr:`Observation.images` are in
    ``[-1, 1]`` and one uint8 level of change arrives as ``2 / 255``. Using ``255`` instead would
    double every measured delta and so halve the effective ``tau``."""

    def __init__(self, policy: Any) -> None:
        """Bind the adapter to a loaded pi0.5 policy.

        Args:
            policy: A ``PI05Policy`` instance.

        Raises:
            NotImplementedError: If the checkpoint keeps an observation history, or if real-time
                chunking is enabled. In both cases a single frame is no longer the unit of
                inference, so a per-frame cache does not describe the computation.
            ValueError: If the policy was built with ``compile_model``, which folds the per-stage
                work this reuses into one graph.
        """
        config = policy.config
        if config.use_visual_memory or config.use_proprioceptive_memory:
            raise NotImplementedError(
                "pi0.5 memory checkpoints keep an observation history, so a frame is not the unit "
                "of reuse. Set use_visual_memory and use_proprioceptive_memory to False."
            )
        if policy._rtc_enabled():  # noqa: SLF001
            raise NotImplementedError(
                "real-time chunking conditions a chunk on the previous one, which changes what a "
                "repeated frame means. Disable RTC to use inter-frame KV reuse."
            )
        if config.compile_model:
            raise ValueError(
                "inter-frame KV reuse needs the per-stage entry points, which compile_model "
                "fuses away. Load the policy with compile_model=False."
            )

        from lerobot.utils.constants import ACTION

        self.policy = policy
        self.model = policy.model
        self.paligemma_with_expert = policy.model.paligemma_with_expert
        self.device = next(policy.parameters()).device
        self._action_dim = config.output_features[ACTION].shape[0]

        # Camera order has to match ``_preprocess_images``: the cameras present in the batch, in
        # config order, then one constant image per configured-but-absent camera.
        self._declared = list(config.image_features)
        self._order: list[str] | None = None
        self.padded_cameras: set[str] = set()

        vision_config = self.paligemma_with_expert.paligemma.config.vision_config
        self._expected_tokens = (vision_config.image_size // vision_config.patch_size) ** 2

    def cameras(self) -> list[str]:
        """Return the camera names in prefix order.

        Returns:
            The order resolved against the first real batch. Before that, the static guess from
            the config, with the placeholder cameras last.
        """
        if self._order is not None:
            return list(self._order)
        empty = [key for key in self._declared if "empty_camera_" in key]
        return [key for key in self._declared if key not in empty] + empty

    @torch.no_grad()
    def to_obs(self, batch: dict) -> Observation:
        """Split a pi0.5 batch, running the policy's own image preprocessing.

        Args:
            batch: A batch as ``PI05Policy.predict_action_chunk`` would receive it.

        Returns:
            The split observation.
        """
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        order = self._resolve_order(batch)
        images, img_masks = self.policy._preprocess_images(batch)  # noqa: SLF001

        tokens = batch[OBS_LANGUAGE_TOKENS]
        language_mask = batch[OBS_LANGUAGE_ATTENTION_MASK]
        return Observation(
            images=dict(zip(order, images, strict=True)),
            prefix_ids=self._prefix_ids(tokens, language_mask),
            task_ids=self._task_ids(batch, tokens.shape[0]),
            raw=batch,
            meta={
                "img_masks": dict(zip(order, img_masks, strict=True)),
                "tokens": tokens,
                "language_mask": language_mask,
            },
        )

    @torch.no_grad()
    def embed_views(self, obs: Observation) -> dict[str, Tensor]:
        """Run every camera through the model's own batched vision path.

        Args:
            obs: The observation.

        Returns:
            Vision tokens per camera.
        """
        order = self.cameras()
        images = [obs.images[camera] for camera in order]
        img_masks = [obs.meta["img_masks"][camera] for camera in order]
        views = dict(zip(order, self.model._embed_images(images, img_masks), strict=True))  # noqa: SLF001
        self._check_token_counts(views)
        return views

    @torch.no_grad()
    def build_prefix(self, views: dict[str, Tensor], obs: Observation) -> PI05Prefix:
        """Build the prefix KV from precomputed vision tokens.

        This is ``PI05Pytorch.embed_prefix`` with the vision tokens handed in, followed by the
        prefix forward pass of ``PI05Pytorch.sample_actions``: an all-zero ``att_masks`` for the
        fully bidirectional prefix, ``position_ids`` from the cumulative pad mask, eager attention.

        Args:
            views: Vision tokens per camera.
            obs: The observation.

        Returns:
            The prefix.
        """
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        self._check_token_counts(views)
        embeddings, pad_masks = self._assemble(views, obs)

        att_masks = torch.zeros(embeddings.shape[1], dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :].expand(pad_masks.shape[0], embeddings.shape[1])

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
            past_key_values=past_key_values,
            pad_masks=pad_masks,
            prefix_len=embeddings.shape[1],
        )

    @torch.no_grad()
    def run_action(self, prefix: PI05Prefix, obs: Observation, noise: Tensor | None) -> Tensor:
        """Run the denoising loop over a prefix, exactly as ``sample_actions`` runs it.

        Args:
            prefix: The prefix, possibly built on an earlier call.
            obs: The observation. Unused: pi0.5's action expert reads state and text through the
                prefix only.
            noise: Starting sample of the denoising loop, or ``None`` to draw fresh noise.

        Returns:
            The action chunk, ``(B, chunk_size, action_dim)``.

        Note:
            ``denoise_step`` clones the key/value cache on every step, so replaying a cached
            prefix is safe. The reuse layer depends on that, and ``test_run_action_does_not_consume_the_prefix``
            pins it.
        """
        from lerobot.policies.common.flow_matching import euler_integrate

        del obs
        config = self.policy.config
        batch_size = prefix.pad_masks.shape[0]

        if noise is None:
            shape = (batch_size, config.chunk_size, config.max_action_dim)
            noise = self.model.sample_noise(shape, self.device)
        else:
            noise = noise.to(device=self.device, dtype=torch.float32)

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
    def full(self, obs: Observation, noise: Tensor | None) -> Tensor:
        """Run the unmodified policy call on the untouched batch.

        Args:
            obs: The observation.
            noise: Starting sample of the denoising loop, or ``None`` to draw fresh noise.

        Returns:
            The action chunk, ``(B, chunk_size, action_dim)``.
        """
        return self.policy.predict_action_chunk(obs.raw, noise=noise)

    @torch.no_grad()
    def text_step(self, prefix: PI05Prefix, text_kv: Any | None, token_ids: Tensor) -> tuple[Tensor, Any]:
        """Run one decode step over a prefix, for
        :class:`~lerobot.policies.unified_cache.modeling_unified_cache.UnifiedCachePolicy`.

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
            prefix: The prefix, from :meth:`build_prefix`. Not modified.
            text_kv: This request's KV block from the previous step, or ``None`` on the first.
            token_ids: Tokens to feed, ``(B, n)`` or ``(n,)``.

        Returns:
            ``(logits, text_kv)`` — next-token logits for the last position, ``(B, vocab_size)``,
            and this request's extended KV block.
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
            layer: ``(keys, values, sliding_window)`` for one prefix layer.
            text_kv: This request's KV block, or ``None`` on the first step.
            index: The layer index.

        Returns:
            The joined ``(keys, values, sliding_window)``.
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
            pad_masks: Which prefix positions are real, ``(B, prefix_len)``.
            new_len: How many tokens are being fed.
            past_text: How many of this request's tokens are already cached.

        Returns:
            A boolean mask, ``(B, new_len, prefix_len + past_text + new_len)``.
        """
        batch_size, prefix_len = pad_masks.shape
        device = pad_masks.device
        columns = [pad_masks[:, None, :].expand(batch_size, new_len, prefix_len)]
        if past_text:
            columns.append(torch.ones(batch_size, new_len, past_text, dtype=torch.bool, device=device))
        causal = torch.tril(torch.ones(new_len, new_len, dtype=torch.bool, device=device))
        columns.append(causal[None].expand(batch_size, new_len, new_len))
        return torch.cat(columns, dim=2)

    def _resolve_order(self, batch: dict) -> list[str]:
        """Return the camera order for this batch, pinned on first use.

        Pinned because the cache keys are positional against the prefix: if the set of present
        cameras changed mid-episode, cached tokens would be concatenated at the wrong offset. A
        loud failure beats silent corruption.

        Args:
            batch: The batch.

        Returns:
            The camera order.

        Raises:
            ValueError: If the batch carries no image features, or if the set of present cameras
                changed since the first call.
        """
        present = [key for key in self._declared if key in batch]
        missing = [key for key in self._declared if key not in batch]
        if not present:
            raise ValueError(f"no image features in the batch; expected one of {self._declared}")
        order = present + missing

        # Refreshed every call rather than pinned with the order: a camera that drops out
        # mid-episode becomes a constant image, which matches forever, and counting that as a
        # vision skip would overstate the reuse rate for the rest of the run.
        self.padded_cameras = set(missing)

        if self._order is None:
            self._order = order
        elif order != self._order:
            raise ValueError(
                f"camera set changed mid-run: {self._order} -> {order}. Prefix token positions are "
                f"positional, so this would silently corrupt the reuse cache."
            )
        return list(self._order)

    @staticmethod
    def _prefix_ids(tokens: Tensor, language_mask: Tensor) -> Tensor:
        """Return the exactly comparable non-image prefix inputs.

        For pi0.5 that is the language tokens *and* their mask, because the discretised state is
        inside the prompt string. It is therefore a superset signal — a task-text change lands
        here too — which is what lets :meth:`_task_ids` stay a cheap string compare.

        Args:
            tokens: Language token ids, ``(B, num_tokens)``.
            language_mask: Their attention mask, ``(B, num_tokens)``.

        Returns:
            One integer tensor, ``(B, 2 * num_tokens)``.
        """
        return torch.cat([tokens.to(torch.int64), language_mask.to(torch.int64)], dim=1)

    @staticmethod
    def _task_ids(batch: dict, batch_size: int) -> tuple[str, ...]:
        """Return the task identity per batch element: the *task*, not the prompt holding it.

        The batch does carry a ``task`` entry, but by this point it is not the task string:
        ``Pi05PrepareStateTokenizerProcessorStep`` overwrites it with
        ``"Task: {task}, State: {discretised};\\nAction: "``, so on a moving robot it changes on
        every call. Comparing it whole makes the task look different every time, and since a task
        change is an episode-level event, every call would recompute in full: correct actions, no
        reuse, and a slower policy than the one being wrapped.

        Args:
            batch: The batch.
            batch_size: Number of elements, for the case where no task is present.

        Returns:
            One identity string per element.

        Note:
            Correctness does not rest on this parse. If the prompt format drifts and the strip
            stops matching, every call looks like a task change and recomputes in full — slow,
            never wrong. Conversely a task change that slipped through here is still caught by
            :meth:`_prefix_ids`, which carries the tokenised prompt, so reuse of a whole prefix
            under a stale task is not reachable.
        """
        task = batch.get("task")
        if task is None:
            return ("",) * batch_size
        if isinstance(task, str):
            task = [task] * batch_size
        return tuple(_task_identity(element) for element in task)

    def _assemble(self, views: dict[str, Tensor], obs: Observation) -> tuple[Tensor, Tensor]:
        """Concatenate vision tokens and language embeddings into prefix inputs.

        Args:
            views: Vision tokens per camera.
            obs: The observation.

        Returns:
            ``(embeddings, pad_masks)``, shaped ``(B, prefix_len, width)`` and
            ``(B, prefix_len)``.
        """
        embeddings: list[Tensor] = []
        pad_masks: list[Tensor] = []

        for camera in self.cameras():
            image_embeddings = views[camera]
            batch_size, num_image_tokens = image_embeddings.shape[:2]
            img_mask = obs.meta["img_masks"][camera]
            current = img_mask[:, -1] if img_mask.ndim == 2 else img_mask

            embeddings.append(image_embeddings)
            pad_masks.append(current[:, None].expand(batch_size, num_image_tokens))

        embeddings.append(self.paligemma_with_expert.embed_language_tokens(obs.meta["tokens"]))
        pad_masks.append(obs.meta["language_mask"])

        return torch.cat(embeddings, dim=1), torch.cat(pad_masks, dim=1)

    def _check_token_counts(self, views: dict[str, Tensor]) -> None:
        """Check that every camera contributes the number of prefix tokens the config implies.

        Args:
            views: Vision tokens per camera.

        Raises:
            ValueError: If a camera's token count differs from the config's. Reusing tokens of one
                length alongside freshly computed tokens of another would build a prefix whose
                positions no longer line up with the cached ones.
        """
        for camera, tokens in views.items():
            count = tokens.shape[1]
            if count != self._expected_tokens:
                raise ValueError(
                    f"{camera}: vision tower returned {count} tokens, the config implies "
                    f"{self._expected_tokens}. Prefix token positions would be wrong."
                )


__all__ = ["PI05KVReuseAdapter", "PI05Prefix"]
