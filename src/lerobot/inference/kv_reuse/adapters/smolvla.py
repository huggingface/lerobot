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

"""Inter-frame KV reuse for SmolVLA, expressed in terms of the policy's own call graph.

Every stage is delegated to the policy's own methods (``prepare_images``, ``prepare_state``,
``embed_image``, ``embed_language_tokens``, ``state_proj``, ``denoise_step``, ``euler_integrate``)
rather than reimplemented, for the same two reasons as the pi0.5 adapter: the reference path has
to be the model LeRobot actually ships, and ``exact`` mode has to be bit-identical to no reuse at
all, which sharing the primitives is the only reliable way to guarantee.

Where SmolVLA differs from pi0.5, and what that means for reuse:

* The proprioceptive state is not written into the prompt but projected to **its own prefix
  token** (``state_proj``). It therefore belongs to the prefix identity as a float, and a state
  change rebuilds the prefix KV while the vision tokens stay cached (``L1``).
* ``embed_prefix`` runs the vision tower **once per camera** rather than once over all of them, so
  [`SmolVLAKVReuseAdapter.embed_views`] does the same; there is no batched path to preserve.
* The expert's self-attention layers append the suffix K/V to the cache **in place** during
  denoising, and ``denoise_step`` crops it back to the prefix length after every step. Replaying a
  cached prefix rests on that crop, which ``test_run_action_does_not_consume_the_prefix`` pins.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from ..adapter import Observation


@dataclass
class SmolVLAPrefix:
    """The SmolVLA prefix, as the reuse cache stores it.

    Args:
        past_key_values (`Any`):
            The prefix key/value cache, one entry per VLM layer.
        pad_masks (`Tensor`):
            Which prefix positions are real, ``(B, prefix_len)``. ``denoise_step`` needs these alongside the
            KV, which is why the two travel together.
        prefix_len (`int`):
            Number of prefix positions, padding included.
    """

    past_key_values: Any
    pad_masks: Tensor
    prefix_len: int


class SmolVLAKVReuseAdapter:
    """Implement [`~lerobot.inference.kv_reuse.adapter.KVReuseAdapter`] for ``SmolVLAPolicy``."""

    state_in_prefix = True
    """``state_proj`` turns the state into the last prefix token, inside the KV every denoising
    step attends over, so a state change invalidates every prefix layer. ``L1`` — reuse the
    vision tokens, rebuild the prefix — is therefore the common case on a moving robot."""

    image_level_scale = 127.5
    """``prepare_images`` ends with ``img * 2.0 - 1.0``, so [`Observation.images`] are in
    ``[-1, 1]`` and one uint8 level of change arrives as ``2 / 255``."""

    def __init__(self, policy: Any) -> None:
        """Bind the adapter to a loaded SmolVLA policy.

        Args:
            policy (`Any`):
                A ``SmolVLAPolicy`` instance.

        Raises:
            NotImplementedError: If real-time chunking is enabled, since a chunk then depends on
                the previous one and a repeated frame no longer means a repeated computation; if
                ``adapt_to_pi_aloha`` is set, whose in-place state and action remapping the staged
                path does not replicate; or if ``add_image_special_tokens`` is set, a branch of
                ``embed_prefix`` no released checkpoint uses and no bit-identity test covers.
            ValueError: If the policy was built with ``compile_model``, which folds the per-stage
                work this reuses into one graph, or with ``use_cache=False``, which never
                materialises the prefix as K/V and so leaves nothing to keep.
        """
        config = policy.config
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
        if not config.use_cache:
            raise ValueError(
                "inter-frame KV reuse keeps the prefix key/value cache between calls, and "
                "use_cache=False never builds one. Load the policy with use_cache=True."
            )
        if config.adapt_to_pi_aloha:
            raise NotImplementedError(
                "adapt_to_pi_aloha rewrites the state before the model and the actions after it, "
                "in place, inside the policy's own call; the staged path does not replicate that."
            )
        if config.add_image_special_tokens:
            raise NotImplementedError(
                "add_image_special_tokens wraps every camera in extra prompt tokens, a branch of "
                "embed_prefix this adapter does not replicate."
            )

        from lerobot.utils.constants import ACTION

        self.policy = policy
        self.model = policy.model
        self.vlm_with_expert = policy.model.vlm_with_expert
        self._action_dim = config.output_features[ACTION].shape[0]

        # Camera order has to match ``prepare_images``: the cameras present in the batch, in config
        # order, then one constant image per configured-but-absent camera, up to ``empty_cameras``.
        self._declared = list(config.image_features)
        self._order: list[str] | None = None
        self.padded_cameras: set[str] = set()

        # SigLIP patchifies the resized image, then the connector's pixel shuffle folds
        # ``scale_factor`` x ``scale_factor`` patches into one token. Known up front only when the
        # config fixes the input size; otherwise pinned on the first call.
        vlm_config = self.vlm_with_expert.config
        patch = vlm_config.vision_config.patch_size
        shuffle = vlm_config.scale_factor
        resize = config.resize_imgs_with_padding
        self._expected_tokens: int | None = None
        if resize is not None:
            width, height = resize  # SmolVLA stores the target as (width, height)
            self._expected_tokens = (height // patch // shuffle) * (width // patch // shuffle)

    @property
    def device(self) -> torch.device:
        """The device the policy lives on right now.

        Resolved per call rather than captured at construction, because
        [`~lerobot.inference.kv_reuse.modeling_kv_reuse.KVReusePolicy.to`] moves the policy
        after the adapter exists.
        """
        return next(self.policy.parameters()).device

    def cameras(self) -> list[str]:
        """Return the camera names in prefix order.

        Returns:
            `list[str]`: The order resolved against the first real batch. Before that, the static guess from
            the config, with the placeholder cameras last.
        """
        if self._order is not None:
            return list(self._order)
        empty = [key for key in self._declared if "empty_camera_" in key]
        return [key for key in self._declared if key not in empty] + empty

    @torch.no_grad()
    def to_obs(self, batch: dict) -> Observation:
        """Split a SmolVLA batch, running the policy's own image and state preprocessing.

        Args:
            batch (`dict`):
                A batch as ``SmolVLAPolicy.predict_action_chunk`` would receive it.

        Returns:
            `Observation`: The split observation.
        """
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        order = self._resolve_order(batch)
        images, img_masks = self.policy.prepare_images(batch)
        state = self.policy.prepare_state(batch)

        tokens = batch[OBS_LANGUAGE_TOKENS]
        language_mask = batch[OBS_LANGUAGE_ATTENTION_MASK]
        presence = torch.cat([mask.reshape(mask.shape[0], -1) for mask in img_masks], dim=1)
        return Observation(
            images=dict(zip(order, images, strict=True)),
            prefix_ids=self._prefix_ids(tokens, language_mask, state, presence),
            task_ids=self._task_ids(batch, tokens.shape[0]),
            raw=batch,
            meta={
                "img_masks": dict(zip(order, img_masks, strict=True)),
                "tokens": tokens,
                "language_mask": language_mask,
                "state": state,
            },
        )

    @torch.no_grad()
    def embed_views(self, obs: Observation) -> dict[str, Tensor]:
        """Run every camera through the vision tower, one call per camera as ``embed_prefix`` does.

        Args:
            obs (`Observation`):
                The observation.

        Returns:
            `dict[str, Tensor]`: Vision tokens per camera, unscaled: the ``sqrt(width)`` factor
            ``embed_prefix`` applies is applied when the prefix is assembled.
        """
        views = {camera: self.vlm_with_expert.embed_image(obs.images[camera]) for camera in self.cameras()}
        self._check_token_counts(views)
        return views

    @torch.no_grad()
    def build_prefix(self, views: dict[str, Tensor], obs: Observation) -> SmolVLAPrefix:
        """Build the prefix KV from precomputed vision tokens.

        This is ``VLAFlowMatching.embed_prefix`` with the vision tokens handed in, followed by the
        prefix forward pass of ``VLAFlowMatching.sample_actions``: the block-causal ``att_masks``
        that let images and text attend to each other but not to the state token, ``position_ids``
        from the cumulative pad mask, and a cache fill through every VLM layer.

        Args:
            views (`dict[str, Tensor]`):
                Vision tokens per camera.
            obs (`Observation`):
                The observation.

        Returns:
            `SmolVLAPrefix`: The prefix.
        """
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        self._check_token_counts(views)
        embeddings, pad_masks, att_masks = self._assemble(views, obs)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        _, past_key_values = self.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[embeddings, None],
            use_cache=self.policy.config.use_cache,
        )
        return SmolVLAPrefix(
            past_key_values=past_key_values,
            pad_masks=pad_masks,
            prefix_len=embeddings.shape[1],
        )

    @torch.no_grad()
    def sample_noise(self, obs: Observation) -> Tensor:
        """Draw the denoising loop's starting sample the way ``sample_actions`` does.

        Args:
            obs (`Observation`):
                The observation.

        Returns:
            `Tensor`: Noise shaped ``(B, chunk_size, max_action_dim)`` on the policy's device.
        """
        config = self.policy.config
        batch_size = obs.meta["tokens"].shape[0]
        shape = (batch_size, config.chunk_size, config.max_action_dim)
        return self.model.sample_noise(shape, self.device)

    @torch.no_grad()
    def run_action(self, prefix: SmolVLAPrefix, obs: Observation, noise: Tensor | None) -> Tensor:
        """Run the denoising loop over a prefix, exactly as ``sample_actions`` runs it.

        Args:
            prefix (`SmolVLAPrefix`):
                The prefix, possibly built on an earlier call.
            obs (`Observation`):
                The observation. Unused: SmolVLA's action expert reads state and text through the prefix only.
            noise (`Tensor | None`):
                Starting sample of the denoising loop, or ``None`` to draw fresh noise.

        Returns:
            `Tensor`: The action chunk, ``(B, chunk_size, action_dim)``.
        """
        from lerobot.policies.common.flow_matching import euler_integrate

        del obs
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
            config.num_steps,
            rtc_processor=self.model.rtc_processor,
            rtc_enabled=False,
        )
        return actions[:, :, : self._action_dim]

    @torch.no_grad()
    def full(self, obs: Observation, noise: Tensor | None) -> Tensor:
        """Run the unmodified policy call on the untouched batch.

        Args:
            obs (`Observation`):
                The observation.
            noise (`Tensor | None`):
                Starting sample of the denoising loop, or ``None`` to draw fresh noise.

        Returns:
            `Tensor`: The action chunk, ``(B, chunk_size, action_dim)``.
        """
        return self.policy.predict_action_chunk(obs.raw, noise=noise)

    def _resolve_order(self, batch: dict) -> list[str]:
        """Return the camera order for this batch, pinned on first use.

        Pinned because the cache keys are positional against the prefix: if the set of present
        cameras changed mid-episode, cached tokens would be concatenated at the wrong offset. A
        loud failure beats silent corruption.

        Args:
            batch (`dict`):
                The batch.

        Returns:
            `list[str]`: The camera order.

        Raises:
            ValueError: If the batch carries no image features, or if the set of present cameras
                changed since the first call.
        """
        present = [key for key in self._declared if key in batch]
        missing = [key for key in self._declared if key not in batch]
        if not present:
            raise ValueError(f"no image features in the batch; expected one of {self._declared}")

        # ``prepare_images`` pads at most ``empty_cameras`` absent cameras and drops the rest.
        padded = missing[: self.policy.config.empty_cameras]
        order = present + padded

        # Refreshed every call rather than pinned with the order: a camera that drops out
        # mid-episode becomes a constant image, which matches forever, and counting that as a
        # vision skip would overstate the reuse rate for the rest of the run.
        self.padded_cameras = set(padded)

        if self._order is None:
            self._order = order
        elif order != self._order:
            raise ValueError(
                f"camera set changed mid-run: {self._order} -> {order}. Prefix token positions are "
                f"positional, so this would silently corrupt the reuse cache."
            )
        return list(self._order)

    @staticmethod
    def _prefix_ids(tokens: Tensor, language_mask: Tensor, state: Tensor, img_masks: Tensor) -> Tensor:
        """Return the exactly comparable non-image prefix inputs.

        For SmolVLA that is the language tokens, their mask, the state, because the state is
        projected to a prefix token of its own, and the camera presence masks, which shape the
        prefix attention and positions and can flip (``<camera>_padding_mask``) while the pixels
        stay byte-identical. Carried as float64 so that integer ids and a float32 state share one
        tensor without either being rounded: the comparison is exact equality, and a state rounded
        on the way in could reuse a prefix built for another one.

        Args:
            tokens (`Tensor`):
                Language token ids, ``(B, num_tokens)``.
            language_mask (`Tensor`):
                Their attention mask, ``(B, num_tokens)``.
            state (`Tensor`):
                The padded state, ``(B, max_state_dim)``.
            img_masks (`Tensor`):
                Camera presence masks, ``(B, num_cameras)``, in prefix order.

        Returns:
            `Tensor`: One float64 tensor, ``(B, 2 * num_tokens + max_state_dim + num_cameras)``.
        """
        return torch.cat(
            [
                tokens.to(torch.float64),
                language_mask.to(torch.float64),
                state.to(torch.float64),
                img_masks.to(torch.float64),
            ],
            dim=1,
        )

    @staticmethod
    def _task_ids(batch: dict, batch_size: int) -> tuple[str, ...]:
        """Return the task identity per batch element.

        SmolVLA's processor pipeline leaves ``batch["task"]`` as the instruction itself, so the
        string is the identity. A task change is also visible in [`_prefix_ids`] through the
        tokens, so reuse of a whole prefix under a stale task is not reachable either way.

        Args:
            batch (`dict`):
                The batch.
            batch_size (`int`):
                Number of elements, for the case where no task is present.

        Returns:
            `tuple[str, ...]`: One identity string per element.
        """
        task = batch.get("task")
        if task is None:
            return ("",) * batch_size
        if isinstance(task, str):
            task = [task] * batch_size
        return tuple(str(element) for element in task)

    def _assemble(self, views: dict[str, Tensor], obs: Observation) -> tuple[Tensor, Tensor, Tensor]:
        """Concatenate vision tokens, language embeddings and the state token into prefix inputs.

        Mirrors ``VLAFlowMatching.embed_prefix`` step for step, including its right-padding to
        ``prefix_length`` when one is configured.

        Args:
            views (`dict[str, Tensor]`):
                Vision tokens per camera.
            obs (`Observation`):
                The observation.

        Returns:
            `tuple[Tensor, Tensor, Tensor]`: ``(embeddings, pad_masks, att_masks)``, shaped
            ``(B, prefix_len, width)``, ``(B, prefix_len)`` and ``(B, prefix_len)``.
        """
        from lerobot.policies.smolvla.modeling_smolvla import pad_tensor

        embeddings: list[Tensor] = []
        pad_masks: list[Tensor] = []
        att_masks: list[int] = []

        for camera in self.cameras():
            image_embeddings = views[camera]
            width = image_embeddings.shape[-1]
            image_embeddings = image_embeddings * torch.tensor(
                width**0.5, dtype=image_embeddings.dtype, device=image_embeddings.device
            )
            batch_size, num_image_tokens = image_embeddings.shape[:2]
            img_mask = obs.meta["img_masks"][camera]

            embeddings.append(image_embeddings)
            pad_masks.append(img_mask[:, None].expand(batch_size, num_image_tokens))
            att_masks += [0] * num_image_tokens

        language_embeddings = self.vlm_with_expert.embed_language_tokens(obs.meta["tokens"])
        language_embeddings = language_embeddings * math.sqrt(language_embeddings.shape[-1])
        embeddings.append(language_embeddings)
        pad_masks.append(obs.meta["language_mask"])
        att_masks += [0] * language_embeddings.shape[1]

        state_embeddings = self.model.state_proj(obs.meta["state"])
        state_embeddings = state_embeddings[:, None, :] if state_embeddings.ndim == 2 else state_embeddings
        batch_size, num_state_tokens = state_embeddings.shape[:2]
        embeddings.append(state_embeddings)
        pad_masks.append(
            torch.ones(batch_size, num_state_tokens, dtype=torch.bool, device=state_embeddings.device)
        )
        # Images and language do not attend to the state token; the state token attends to all.
        att_masks += [1] * num_state_tokens

        embeddings_cat = torch.cat(embeddings, dim=1)
        pad_masks_cat = torch.cat(pad_masks, dim=1)
        att_masks_row = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks_cat.device)[None, :]

        if pad_masks_cat.shape[1] < self.model.prefix_length:
            embeddings_cat = pad_tensor(embeddings_cat, self.model.prefix_length, pad_value=0)
            pad_masks_cat = pad_tensor(pad_masks_cat, self.model.prefix_length, pad_value=0)
            att_masks_row = pad_tensor(att_masks_row, self.model.prefix_length, pad_value=0)

        return embeddings_cat, pad_masks_cat, att_masks_row.expand(batch_size, -1)

    def _check_token_counts(self, views: dict[str, Tensor]) -> None:
        """Check that every camera contributes the number of prefix tokens the cache was laid out for.

        Args:
            views (`dict[str, Tensor]`):
                Vision tokens per camera.

        Raises:
            ValueError: If a camera's token count differs from the expected one. Reusing tokens of
                one length alongside freshly computed tokens of another would build a prefix whose
                positions no longer line up with the cached ones.
        """
        for camera, tokens in views.items():
            count = tokens.shape[1]
            if self._expected_tokens is None:
                self._expected_tokens = count
            if count != self._expected_tokens:
                raise ValueError(
                    f"{camera}: vision tower returned {count} tokens, the cache geometry implies "
                    f"{self._expected_tokens}. Prefix token positions would be wrong."
                )


__all__ = ["SmolVLAKVReuseAdapter", "SmolVLAPrefix"]
