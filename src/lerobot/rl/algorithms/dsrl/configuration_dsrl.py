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

from dataclasses import dataclass, field

from lerobot.configs import PreTrainedConfig
from lerobot.policies import (
    ActorNetworkConfig,
    CriticNetworkConfig,
    PolicyConfig,
)

from ..configs import RLAlgorithmConfig


@RLAlgorithmConfig.register_subclass("dsrl")
@dataclass
class DSRLAlgorithmConfig(RLAlgorithmConfig):
    """Diffusion Steering via Reinforcement Learning (DSRL) configuration.

    DSRL (paper: https://huggingface.co/papers/2506.15799, project:
    https://diffusion-steering.github.io/) freezes a pretrained diffusion policy and
    learns a Soft Actor-Critic agent in its *initial-noise space*. With a deterministic
    (DDIM) denoiser, the frozen policy is a map ``a = f_theta(s, w)`` from an initial
    noise sample ``w`` to an action chunk. Steering ``w`` therefore steers the generated
    action while keeping exploration confined to the manifold of actions the pretrained
    policy can produce.

    This turns rollout into a *noise-space MDP*: the state is the observation ``s``, the
    action is the initial noise ``w`` (of dimension ``horizon * action_dim``), and the
    reward / next state come from executing the decoded action in the environment. The
    algorithm-side hyperparameters below configure the SAC agent (noise actor, critic
    ensemble, temperature) that is trained on this MDP, plus the steering settings that
    adapt the frozen diffusion policy for deterministic noise injection.

    The frozen base policy lives in :attr:`policy_config` (a
    :class:`~lerobot.policies.diffusion.DiffusionConfig`). The trainable noise actor is
    built by the algorithm from that base config and the architecture fields below.

    Scope of this variant (``dsrl_sac``): online autonomous rollouts only. ``n_action_steps``
    must be ``1`` (chunk-level transitions are not implemented); teleop intervention (HIL) is
    not supported because the executed action would not be caused by the stored noise; and an
    offline ``dataset`` is rejected because demonstrations live in environment-action space,
    not the noise space the critic is trained on (the noise-aliasing distillation of the
    official ``dsrl_na`` is not implemented here).
    """

    # Optimizer learning rates
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    temperature_lr: float = 3e-4

    # Bellman update
    discount: float = 0.99
    use_backup_entropy: bool = True
    critic_target_update_weight: float = 0.005

    # Critic ensemble (operates on observation features + noise)
    num_critics: int = 2
    num_subsample_critics: int | None = None
    critic_network_kwargs: CriticNetworkConfig = field(default_factory=CriticNetworkConfig)

    # Temperature / entropy
    temperature_init: float = 1.0
    # Target entropy for automatic temperature tuning. If ``None``, defaults to
    # ``-noise_dim / 2`` where ``noise_dim = horizon * action_dim``.
    target_entropy: float | None = None

    # Update loop
    utd_ratio: int = 1
    policy_update_freq: int = 1
    grad_clip_norm: float = 40.0

    # Noise-actor architecture (the trainable SAC policy in noise space).
    # Latent dimension of the noise actor's observation encoder.
    noise_latent_dim: int = 256
    # Whether the noise actor and critic share a single observation encoder.
    shared_encoder: bool = True
    # Hidden layers of the noise actor MLP trunk.
    noise_actor_network_kwargs: ActorNetworkConfig = field(default_factory=ActorNetworkConfig)
    # Gaussian head settings (tanh squashing, std bounds, final-layer init).
    noise_policy_kwargs: PolicyConfig = field(default_factory=PolicyConfig)

    # Steering settings applied to the frozen diffusion policy at rollout.
    # DDIM makes denoising deterministic given the initial noise, which is required for
    # the noise-space MDP to be well defined. DDPM injects fresh noise at every step and
    # would break the steering signal.
    noise_scheduler_type: str = "DDIM"
    # Number of DDIM denoising steps used at rollout (fewer = faster, coarser).
    num_inference_steps: int = 10
    # Number of decoded actions executed per noise sample. Must be ``1``: re-planning every
    # env step gives a step-level noise-space MDP that matches the actor-learner transition
    # stream. Values > 1 are rejected by the algorithm (chunk-level transitions are not
    # implemented; the stored noise would not decode to the executed queue actions).
    n_action_steps: int = 1
    # Standard deviation of extra Gaussian exploration noise added to the sampled initial
    # noise at rollout (``0`` disables it; SAC entropy tuning already drives exploration).
    exploration_noise: float = 0.0

    # Frozen base diffusion policy config.
    policy_config: PreTrainedConfig | None = None

    @classmethod
    def from_policy_config(cls, policy_cfg: PreTrainedConfig) -> DSRLAlgorithmConfig:
        """Build an algorithm config with default hyperparameters for a frozen diffusion policy."""
        return cls(policy_config=policy_cfg)
