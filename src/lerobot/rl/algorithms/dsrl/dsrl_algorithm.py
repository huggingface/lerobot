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

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch import Tensor
from torch.optim import Optimizer

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.lerobot_types import BatchType
from lerobot.policies import GaussianActorConfig, GaussianActorPolicy
from lerobot.utils.constants import ACTION
from lerobot.utils.transition import move_state_dict_to_device

from ..base import RLAlgorithm
from ..configs import TrainingStats
from ..sac.sac_algorithm import CriticEnsemble, CriticHead, _split_prefix, _strip_encoder_keys
from .configuration_dsrl import DSRLAlgorithmConfig

if TYPE_CHECKING:
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

logger = logging.getLogger(__name__)


class DSRLAlgorithm(RLAlgorithm):
    """Diffusion Steering via Reinforcement Learning (DSRL).

    Freezes a pretrained diffusion policy and trains a Soft Actor-Critic agent in its
    *initial-noise space* (paper: https://huggingface.co/papers/2506.15799). With a
    deterministic DDIM denoiser the frozen policy is a map ``a = f_theta(s, w)`` from an
    initial noise sample ``w`` (dimension ``horizon * action_dim``) to an action chunk.
    The SAC agent learns to pick ``w`` so the decoded action maximizes return, keeping
    exploration on the manifold of actions the pretrained policy can produce.

    The learner update operates purely in noise space: the replay buffer stores the
    sampled noise as the transition action, and the critic / actor / temperature losses
    never run diffusion denoising. Denoising happens only at rollout in
    :meth:`select_action`, which samples noise from the noise actor and decodes it through
    the frozen policy.

    Scope of this variant (``dsrl_sac``):

    * ``n_action_steps`` must be ``1`` (re-plan every env step). The step-level noise-space
      MDP stores one noise per executed action; chunk-level transitions (``n_action_steps>1``)
      would require sampling only when the action queue drains and aggregating rewards across
      the chunk, which is not implemented.
    * Autonomous rollouts only. Teleop intervention (HIL) is not supported: during an
      intervention the executed action comes from the teleop device, not from the sampled
      noise, so the stored ``(s, w, r, s')`` transition would not have ``w`` as the cause of
      the executed action.
    * Online data only. Offline demonstrations live in environment-action space and cannot be
      mixed into the noise-space critic; this variant does not implement the noise-aliasing
      distillation of the official ``dsrl_na``.
    """

    config_class = DSRLAlgorithmConfig
    name = "dsrl"

    def __init__(
        self,
        policy: DiffusionPolicy,
        config: DSRLAlgorithmConfig,
    ):
        self.config = config
        self.policy_config = config.policy_config
        self.policy = policy
        self.optimizers: dict[str, Optimizer] = {}
        self._optimization_step: int = 0
        self._last_noise: Tensor | None = None

        if config.n_action_steps != 1:
            raise ValueError(
                "DSRL requires n_action_steps == 1 (re-plan every env step). With n_action_steps > 1 "
                "the action queue executes actions decoded from a previous noise sample while a new "
                "noise is sampled each step, so the stored noise would not decode to the executed "
                "action and the noise-space transitions would be inconsistent. Chunk-level "
                "transitions are not implemented in this variant."
            )

        if getattr(self.policy.config, "pretrained_path", None) is None:
            logger.warning(
                "DSRL is steering a diffusion policy with no pretrained_path: the frozen base policy "
                "is randomly initialized and never receives weight updates, so steering it has no "
                "meaningful pretrained behavior to exploit. Set policy.pretrained_path to a trained "
                "diffusion checkpoint."
            )

        # Adapt the frozen base policy for deterministic noise injection. DDIM makes
        # denoising a deterministic function of the injected initial noise; DDPM would
        # add fresh noise at every step and break the steering signal.
        self.policy.freeze()
        self.policy.diffusion.set_noise_scheduler(config.noise_scheduler_type)
        self.policy.diffusion.num_inference_steps = config.num_inference_steps
        # Keep the saved policy config consistent with the runtime steering settings, so a
        # checkpoint saved from this policy decodes with the same scheduler / step count.
        self.policy.config.noise_scheduler_type = config.noise_scheduler_type
        self.policy.config.num_inference_steps = config.num_inference_steps
        self.policy.config.n_action_steps = config.n_action_steps
        self.policy.reset()

        self.action_dim = self.policy.config.output_features[ACTION].shape[0]
        self.horizon = self.policy.config.horizon
        self.noise_dim = self.horizon * self.action_dim

        # Trainable SAC policy in noise space. Its observation encoder is shared with the
        # critics; the frozen diffusion policy is never optimized. Start in eval mode so
        # actor-side rollouts are deterministic (no encoder dropout); the learner switches
        # to train mode explicitly in update().
        self.noise_actor = GaussianActorPolicy(config=self._build_noise_actor_config())
        self.noise_actor.eval()

        self._init_critics(self.noise_dim)
        self._init_temperature(self.noise_dim)

        self._device = torch.device(self.policy.config.device)
        self._move_to_device()

    def _build_noise_actor_config(self) -> GaussianActorConfig:
        """Build the noise-actor config from the frozen diffusion policy's features.

        The noise actor consumes the same (already normalized) observations as the
        diffusion policy and outputs a noise vector of dimension ``horizon * action_dim``.
        Normalization is left to the diffusion policy's processor, so the noise actor uses
        identity normalization and no dataset statistics of its own.
        """
        return GaussianActorConfig(
            input_features=dict(self.policy.config.input_features),
            output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(self.noise_dim,))},
            normalization_mapping={
                "VISUAL": NormalizationMode.IDENTITY,
                "STATE": NormalizationMode.IDENTITY,
                "ENV": NormalizationMode.IDENTITY,
                "ACTION": NormalizationMode.IDENTITY,
            },
            dataset_stats=None,
            device=self.policy.config.device,
            vision_encoder_name=None,
            freeze_vision_encoder=False,
            shared_encoder=self.config.shared_encoder,
            num_discrete_actions=None,
            latent_dim=self.config.noise_latent_dim,
            actor_network_kwargs=self.config.noise_actor_network_kwargs,
            policy_kwargs=self.config.noise_policy_kwargs,
        )

    def _init_critics(self, noise_dim: int) -> None:
        """Build the critic ensemble and target networks over (observation features, noise)."""
        encoder = self.noise_actor.encoder_critic

        heads = [
            CriticHead(
                input_dim=encoder.output_dim + noise_dim,
                **asdict(self.config.critic_network_kwargs),
            )
            for _ in range(self.config.num_critics)
        ]
        self.critic_ensemble = CriticEnsemble(encoder=encoder, ensemble=heads)
        target_heads = [
            CriticHead(
                input_dim=encoder.output_dim + noise_dim,
                **asdict(self.config.critic_network_kwargs),
            )
            for _ in range(self.config.num_critics)
        ]
        self.critic_target = CriticEnsemble(encoder=encoder, ensemble=target_heads)
        self.critic_target.load_state_dict(self.critic_ensemble.state_dict())

    def _init_temperature(self, noise_dim: int) -> None:
        """Set up the temperature parameter (log_alpha) and target entropy."""
        temp_init = self.config.temperature_init
        self.log_alpha = nn.Parameter(torch.tensor([math.log(temp_init)]))

        self.target_entropy = self.config.target_entropy
        if self.target_entropy is None:
            self.target_entropy = -noise_dim / 2

    def _move_to_device(self) -> None:
        self.policy.to(self._device)
        self.noise_actor.to(self._device)
        self.critic_ensemble.to(self._device)
        self.critic_target.to(self._device)
        self.log_alpha = nn.Parameter(self.log_alpha.data.to(self._device))

    @property
    def temperature(self) -> float:
        """Current temperature value, always in sync with log_alpha."""
        return self.log_alpha.exp().item()

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        """Sample initial noise from the noise actor and decode it through the frozen policy.

        ``batch`` is the normalized observation dict (batch dimension first). The sampled
        noise is cached so :meth:`get_transition_action` can store it as the replay-buffer
        action for the transition that this rollout step produces.
        """
        # Rollout must be deterministic: disable noise-actor encoder dropout even if this
        # instance was previously used for a learner update (which sets train mode).
        self.noise_actor.eval()
        obs = {k: v for k, v in batch.items() if k in self.noise_actor.config.input_features}
        noise, _, _ = self.noise_actor.actor(obs, None)
        if self.config.exploration_noise > 0:
            noise = noise + self.config.exploration_noise * torch.randn_like(noise)

        # Cache the noise as the transition action (batch dim first, flat noise vector).
        self._last_noise = noise.reshape(noise.shape[0], self.noise_dim).clone()

        w = noise.reshape(noise.shape[0], self.horizon, self.action_dim)
        action = self.policy.select_action(batch, noise=w)
        return action

    def get_transition_action(self, executed_action: Tensor) -> Tensor:
        """Return the noise that produced the executed action, for storage in the buffer.

        The noise-space MDP uses the initial noise ``w`` as its action, not the decoded
        environment action. ``executed_action`` is accepted for interface compatibility
        with the default (SAC) behavior but is unused here.
        """
        if self._last_noise is None:
            raise RuntimeError("select_action() must be called before get_transition_action().")
        return self._last_noise

    def reset(self) -> None:
        """Reset rollout state at an episode boundary.

        Clears the frozen diffusion policy's observation/action queues so the first step of
        a new episode is not conditioned on the previous episode's observations, and drops
        the cached noise from the last step of the finished episode.
        """
        self.policy.reset()
        self._last_noise = None

    def _critic_forward(
        self,
        observations: dict[str, Tensor],
        actions: Tensor,
        use_target: bool = False,
        observation_features: Tensor | None = None,
    ) -> Tensor:
        """Forward pass through the critic ensemble (or target critics)."""
        critics = self.critic_target if use_target else self.critic_ensemble
        return critics(observations, actions, observation_features)

    def update(self, batch_iterator: Iterator[BatchType]) -> TrainingStats:
        """Run one DSRL training step (critic / actor / temperature) in noise space.

        Pulls ``utd_ratio`` batches from ``batch_iterator``. The ``action`` field of each
        batch is the initial noise ``w``; no diffusion denoising is performed here.
        """
        # The learner trains the noise actor (encoder dropout active); rollout uses eval mode.
        self.noise_actor.train()
        clip = self.config.grad_clip_norm

        for _ in range(self.config.utd_ratio - 1):
            batch = next(batch_iterator)
            fb = self._prepare_forward_batch(batch)

            loss_critic = self._compute_loss_critic(fb)
            self.optimizers["critic"].zero_grad()
            loss_critic.backward()
            torch.nn.utils.clip_grad_norm_(self.critic_ensemble.parameters(), max_norm=clip)
            self.optimizers["critic"].step()

            self._update_target_networks()

        batch = next(batch_iterator)
        fb = self._prepare_forward_batch(batch)

        loss_critic = self._compute_loss_critic(fb)
        self.optimizers["critic"].zero_grad()
        loss_critic.backward()
        critic_grad = torch.nn.utils.clip_grad_norm_(self.critic_ensemble.parameters(), max_norm=clip).item()
        self.optimizers["critic"].step()

        stats = TrainingStats(
            losses={"loss_critic": loss_critic.item()},
            grad_norms={"critic": critic_grad},
        )

        if self._optimization_step % self.config.policy_update_freq == 0:
            for _ in range(self.config.policy_update_freq):
                loss_actor = self._compute_loss_actor(fb)
                self.optimizers["actor"].zero_grad()
                loss_actor.backward()
                actor_grad = torch.nn.utils.clip_grad_norm_(
                    self.noise_actor.actor.parameters(), max_norm=clip
                ).item()
                self.optimizers["actor"].step()

                loss_temp = self._compute_loss_temperature(fb)
                self.optimizers["temperature"].zero_grad()
                loss_temp.backward()
                temp_grad = torch.nn.utils.clip_grad_norm_([self.log_alpha], max_norm=clip).item()
                self.optimizers["temperature"].step()

            stats.losses["loss_actor"] = loss_actor.item()
            stats.losses["loss_temperature"] = loss_temp.item()
            stats.grad_norms["actor"] = actor_grad
            stats.grad_norms["temperature"] = temp_grad
            stats.extra["temperature"] = self.temperature

        self._update_target_networks()
        self._optimization_step += 1
        return stats

    def _compute_loss_critic(self, batch: dict[str, Any]) -> Tensor:
        observations = batch["state"]
        noise = batch[ACTION]
        observation_features = batch.get("observation_feature")
        rewards = batch["reward"]
        next_observations = batch["next_state"]
        done = batch["done"]
        next_observation_features = batch.get("next_observation_feature")

        with torch.no_grad():
            next_noise, next_log_probs, _ = self.noise_actor.actor(
                next_observations, next_observation_features
            )
            q_targets = self._critic_forward(
                observations=next_observations,
                actions=next_noise,
                use_target=True,
                observation_features=next_observation_features,
            )
            if self.config.num_subsample_critics is not None:
                indices = torch.randperm(self.config.num_critics)
                indices = indices[: self.config.num_subsample_critics]
                q_targets = q_targets[indices]

            min_q, _ = q_targets.min(dim=0)
            if self.config.use_backup_entropy:
                min_q = min_q - (self.temperature * next_log_probs)

            td_target = rewards + (1 - done) * self.config.discount * min_q

        q_preds = self._critic_forward(
            observations=observations,
            actions=noise,
            use_target=False,
            observation_features=observation_features,
        )
        td_target_duplicate = einops.repeat(td_target, "b -> e b", e=q_preds.shape[0])
        critics_loss = (
            F.mse_loss(input=q_preds, target=td_target_duplicate, reduction="none").mean(dim=1)
        ).sum()
        return critics_loss

    def _compute_loss_actor(self, batch: dict[str, Any]) -> Tensor:
        observations = batch["state"]
        observation_features = batch.get("observation_feature")

        noise, log_probs, _ = self.noise_actor.actor(observations, observation_features)
        q_preds = self._critic_forward(
            observations=observations,
            actions=noise,
            use_target=False,
            observation_features=observation_features,
        )
        min_q_preds = q_preds.min(dim=0)[0]
        return ((self.temperature * log_probs) - min_q_preds).mean()

    def _compute_loss_temperature(self, batch: dict[str, Any]) -> Tensor:
        observations = batch["state"]
        observation_features = batch.get("observation_feature")
        with torch.no_grad():
            _, log_probs, _ = self.noise_actor.actor(observations, observation_features)
        return (-self.log_alpha.exp() * (log_probs + self.target_entropy)).mean()

    def _update_target_networks(self) -> None:
        """Update target critics with an exponential moving average."""
        for target_p, p in zip(
            self.critic_target.parameters(), self.critic_ensemble.parameters(), strict=True
        ):
            target_p.data.copy_(
                p.data * self.config.critic_target_update_weight
                + target_p.data * (1.0 - self.config.critic_target_update_weight)
            )

    def _prepare_forward_batch(self, batch: BatchType) -> dict[str, Any]:
        observations = batch["state"]
        next_observations = batch["next_state"]
        observation_features, next_observation_features = self.get_observation_features(
            observations, next_observations
        )
        return {
            ACTION: batch[ACTION],
            "reward": batch["reward"],
            "state": observations,
            "next_state": next_observations,
            "done": batch["done"],
            "observation_feature": observation_features,
            "next_observation_feature": next_observation_features,
        }

    def make_optimizers_and_scheduler(self) -> dict[str, Optimizer]:
        """Build Adam optimizers for the noise actor, critic ensemble, and temperature.

        When the observation encoder is shared, its parameters are excluded from the actor
        optimizer (they are trained by the critic optimizer), mirroring SAC.
        """
        actor_params = self.noise_actor.get_optim_params()["actor"]
        self.optimizers = {
            "actor": torch.optim.Adam(actor_params, lr=self.config.actor_lr),
            "critic": torch.optim.Adam(self.critic_ensemble.parameters(), lr=self.config.critic_lr),
            "temperature": torch.optim.Adam([self.log_alpha], lr=self.config.temperature_lr),
        }
        return self.optimizers

    def get_optimizers(self) -> dict[str, Optimizer]:
        return self.optimizers

    def get_weights(self) -> dict[str, Any]:
        """Noise-actor state dict to push to actors (the frozen diffusion policy is static)."""
        return {
            "policy": move_state_dict_to_device(self.noise_actor.actor.state_dict(), device="cpu"),
        }

    def load_weights(self, weights: dict[str, Any], device: str | torch.device = "cpu") -> None:
        """Load noise-actor weights received from the learner."""
        actor_sd = move_state_dict_to_device(weights["policy"], device=device)
        self.noise_actor.actor.load_state_dict(actor_sd)

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Algorithm-owned trainable tensors (noise actor, critics, targets, temperature).

        The frozen diffusion policy is excluded: it is owned by ``self.policy`` and saved
        via ``policy.save_pretrained``. The noise actor's encoder is saved once (via the
        actor); critic encoder keys are stripped to avoid duplicating shared tensors, which
        safetensors rejects. A separate critic encoder is saved only when it is not shared.
        """
        bundle: dict[str, torch.Tensor] = {}
        for k, v in self.noise_actor.actor.state_dict().items():
            bundle[f"noise_actor.actor.{k}"] = v
        if self.noise_actor.encoder_critic is not self.noise_actor.encoder_actor:
            for k, v in self.noise_actor.encoder_critic.state_dict().items():
                bundle[f"noise_actor.encoder_critic.{k}"] = v
        for k, v in _strip_encoder_keys(self.critic_ensemble.state_dict()).items():
            bundle[f"critic_ensemble.{k}"] = v
        for k, v in _strip_encoder_keys(self.critic_target.state_dict()).items():
            bundle[f"critic_target.{k}"] = v
        bundle["log_alpha"] = self.log_alpha.detach()
        return bundle

    def load_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        device: str | torch.device = "cpu",
    ) -> None:
        """In-place load of algorithm-owned tensors.

        ``log_alpha`` is restored via ``Parameter.data.copy_`` so the temperature
        optimizer's reference to the parameter object stays valid after resume.
        """
        actor_state = _split_prefix(state_dict, "noise_actor.actor.")
        self.noise_actor.actor.load_state_dict(actor_state, strict=False)
        encoder_critic_state = _split_prefix(state_dict, "noise_actor.encoder_critic.")
        if encoder_critic_state:
            self.noise_actor.encoder_critic.load_state_dict(encoder_critic_state, strict=False)
        critic_ensemble_state = _split_prefix(state_dict, "critic_ensemble.")
        critic_target_state = _split_prefix(state_dict, "critic_target.")
        self.critic_ensemble.load_state_dict(critic_ensemble_state, strict=False)
        self.critic_target.load_state_dict(critic_target_state, strict=False)
        if "log_alpha" in state_dict:
            self.log_alpha.data.copy_(state_dict["log_alpha"].to(self.log_alpha.device))

    def get_observation_features(
        self, observations: dict[str, Tensor], next_observations: dict[str, Tensor]
    ) -> tuple[Tensor | None, Tensor | None]:
        """Cache frozen vision-encoder features when applicable (none by default)."""
        cfg = self.noise_actor.config
        if cfg.vision_encoder_name is None or not cfg.freeze_vision_encoder:
            return None, None
        with torch.no_grad():
            observation_features = self.noise_actor.actor.encoder.get_cached_image_features(observations)
            next_observation_features = self.noise_actor.actor.encoder.get_cached_image_features(
                next_observations
            )
        return observation_features, next_observation_features
