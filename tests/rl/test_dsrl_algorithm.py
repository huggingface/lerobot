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
"""Tests for the DSRL algorithm (SAC in the initial-noise space of a frozen diffusion policy)."""

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")
pytest.importorskip("diffusers", reason="diffusers is required (install lerobot[diffusion])")

import einops  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402, N812

from lerobot.configs import DatasetConfig  # noqa: E402
from lerobot.configs.train import TrainPipelineConfig  # noqa: E402
from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig  # noqa: E402
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy  # noqa: E402
from lerobot.rl.algorithms.configs import RLAlgorithmConfig, TrainingStats  # noqa: E402
from lerobot.rl.algorithms.dsrl import DSRLAlgorithm, DSRLAlgorithmConfig  # noqa: E402
from lerobot.rl.algorithms.factory import get_algorithm_class, make_algorithm  # noqa: E402
from lerobot.rl.buffer import ReplayBuffer  # noqa: E402
from lerobot.rl.train_rl import TrainRLServerPipelineConfig  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGE, OBS_STATE  # noqa: E402
from lerobot.utils.random_utils import set_seed  # noqa: E402

pytestmark = pytest.mark.dataset

STATE_DIM = 2
ENV_DIM = 2
ACTION_DIM = 2
HORIZON = 8
NOISE_DIM = HORIZON * ACTION_DIM


@pytest.fixture(autouse=True)
def set_random_seed():
    set_seed(42)


def _make_diffusion_config() -> DiffusionConfig:
    """Small state + environment-state diffusion policy (CPU, no pretrained backbone)."""
    return DiffusionConfig(
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
            OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(ENV_DIM,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
        horizon=HORIZON,
        n_obs_steps=1,
        n_action_steps=1,
        device="cpu",
        num_train_timesteps=10,
        down_dims=(64, 128, 256),
    )


def _make_algorithm(
    utd_ratio: int = 1,
    policy_update_freq: int = 1,
) -> tuple[DSRLAlgorithm, DiffusionPolicy]:
    cfg = _make_diffusion_config()
    policy = DiffusionPolicy(cfg)
    algo_config = DSRLAlgorithmConfig.from_policy_config(cfg)
    algo_config.utd_ratio = utd_ratio
    algo_config.policy_update_freq = policy_update_freq
    algorithm = DSRLAlgorithm(policy=policy, config=algo_config)
    algorithm.make_optimizers_and_scheduler()
    return algorithm, policy


def _make_obs(batch_size: int = 1) -> dict:
    return {
        OBS_STATE: torch.randn(batch_size, STATE_DIM),
        OBS_ENV_STATE: torch.randn(batch_size, ENV_DIM),
    }


def _make_batch(batch_size: int = 4) -> dict:
    return {
        ACTION: torch.randn(batch_size, NOISE_DIM),
        "reward": torch.randn(batch_size),
        "state": _make_obs(batch_size),
        "next_state": _make_obs(batch_size),
        "done": torch.zeros(batch_size),
    }


def _batch_iterator():
    while True:
        yield _make_batch()


# ===========================================================================
# Registry / config
# ===========================================================================


def test_dsrl_algorithm_config_registered():
    assert "dsrl" in RLAlgorithmConfig.get_known_choices()
    assert RLAlgorithmConfig.get_choice_class("dsrl") is DSRLAlgorithmConfig


def test_get_algorithm_class_returns_dsrl():
    assert get_algorithm_class("dsrl") is DSRLAlgorithm


def test_dsrl_config_from_policy_config():
    cfg = _make_diffusion_config()
    algo_cfg = DSRLAlgorithmConfig.from_policy_config(cfg)
    assert algo_cfg.policy_config is cfg
    assert algo_cfg.utd_ratio == 1
    assert algo_cfg.policy_update_freq == 1
    assert algo_cfg.grad_clip_norm == 40.0
    assert algo_cfg.actor_lr == 3e-4
    assert algo_cfg.noise_scheduler_type == "DDIM"


def test_make_algorithm_builds_dsrl():
    cfg = _make_diffusion_config()
    policy = DiffusionPolicy(cfg)
    algorithm = make_algorithm(cfg=DSRLAlgorithmConfig.from_policy_config(cfg), policy=policy)
    assert isinstance(algorithm, DSRLAlgorithm)
    assert algorithm.optimizers == {}


# ===========================================================================
# Noise-space MDP construction
# ===========================================================================


def test_noise_dim_is_horizon_times_action_dim():
    algorithm, _ = _make_algorithm()
    assert algorithm.action_dim == ACTION_DIM
    assert algorithm.horizon == HORIZON
    assert algorithm.noise_dim == NOISE_DIM
    assert algorithm.noise_actor.config.output_features[ACTION].shape == (NOISE_DIM,)


def test_policy_is_frozen_and_in_eval_mode():
    algorithm, policy = _make_algorithm()
    assert all(not p.requires_grad for p in policy.parameters())
    assert not policy.training
    # The noise actor is the trainable part.
    assert any(p.requires_grad for p in algorithm.noise_actor.parameters())


def test_scheduler_switched_to_ddim():
    from diffusers import DDIMScheduler

    algorithm, policy = _make_algorithm()
    assert isinstance(policy.diffusion.noise_scheduler, DDIMScheduler)
    assert policy.diffusion.num_inference_steps == algorithm.config.num_inference_steps


def test_target_entropy_defaults_to_negative_half_noise_dim():
    algorithm, _ = _make_algorithm()
    assert algorithm.target_entropy == -NOISE_DIM / 2


# ===========================================================================
# select_action / get_transition_action (rollout in noise space)
# ===========================================================================


def test_select_action_returns_env_action_shape():
    algorithm, policy = _make_algorithm()
    policy.reset()
    action = algorithm.select_action(_make_obs(1))
    assert action.shape == (1, ACTION_DIM)


def test_get_transition_action_returns_noise():
    algorithm, policy = _make_algorithm()
    policy.reset()
    action = algorithm.select_action(_make_obs(1))
    noise = algorithm.get_transition_action(action)
    assert noise.shape == (1, NOISE_DIM)


def test_get_transition_action_requires_select_action_first():
    algorithm, _ = _make_algorithm()
    with pytest.raises(RuntimeError):
        algorithm.get_transition_action(torch.randn(1, ACTION_DIM))


def test_ddim_decode_is_deterministic_given_noise():
    """With DDIM, the frozen policy is a deterministic map from initial noise to action."""
    algorithm, policy = _make_algorithm()
    obs = _make_obs(1)
    w = torch.randn(1, HORIZON, ACTION_DIM)

    policy.reset()
    a1 = policy.select_action(obs, noise=w)
    policy.reset()
    a2 = policy.select_action(obs, noise=w)
    assert torch.allclose(a1, a2, atol=1e-5)


def test_different_noise_produces_different_action():
    algorithm, policy = _make_algorithm()
    obs = _make_obs(1)
    policy.reset()
    a1 = policy.select_action(obs, noise=torch.zeros(1, HORIZON, ACTION_DIM))
    policy.reset()
    a2 = policy.select_action(obs, noise=torch.ones(1, HORIZON, ACTION_DIM))
    assert not torch.allclose(a1, a2)


# ===========================================================================
# Replay buffer stores noise as the transition action
# ===========================================================================


def test_buffer_stores_noise_action():
    algorithm, policy = _make_algorithm()
    buffer = ReplayBuffer(
        capacity=16,
        device="cpu",
        state_keys=[OBS_STATE, OBS_ENV_STATE],
        use_drq=False,
    )
    policy.reset()
    for _ in range(4):
        action = algorithm.select_action(_make_obs(1))
        noise = algorithm.get_transition_action(action)
        buffer.add(
            state=_make_obs(1),
            action=noise,
            reward=0.5,
            next_state=_make_obs(1),
            done=False,
            truncated=False,
        )
    batch = buffer.sample(4)
    assert batch[ACTION].shape == (4, NOISE_DIM)
    # The stored action is the noise, not the decoded environment action.
    assert batch[ACTION].shape[-1] != ACTION_DIM


def test_update_consumes_buffer_batches():
    algorithm, policy = _make_algorithm()
    buffer = ReplayBuffer(
        capacity=32,
        device="cpu",
        state_keys=[OBS_STATE, OBS_ENV_STATE],
        use_drq=False,
    )
    for _ in range(8):
        policy.reset()
        action = algorithm.select_action(_make_obs(1))
        buffer.add(
            state=_make_obs(1),
            action=algorithm.get_transition_action(action),
            reward=0.1,
            next_state=_make_obs(1),
            done=False,
            truncated=False,
        )
    stats = algorithm.update(buffer.get_iterator(batch_size=4, async_prefetch=False))
    assert isinstance(stats, TrainingStats)
    assert "loss_critic" in stats.losses


# ===========================================================================
# update (learner operates purely in noise space)
# ===========================================================================


def test_update_returns_training_stats():
    algorithm, _ = _make_algorithm()
    stats = algorithm.update(_batch_iterator())
    assert isinstance(stats, TrainingStats)
    assert isinstance(stats.losses["loss_critic"], float)
    assert "loss_actor" in stats.losses
    assert "loss_temperature" in stats.losses
    assert "temperature" in stats.extra


def test_update_increments_optimization_step():
    algorithm, _ = _make_algorithm()
    it = _batch_iterator()
    assert algorithm.optimization_step == 0
    algorithm.update(it)
    algorithm.update(it)
    assert algorithm.optimization_step == 2


@pytest.mark.parametrize("policy_update_freq", [2, 3])
def test_update_skips_actor_at_non_update_steps(policy_update_freq):
    algorithm, _ = _make_algorithm(policy_update_freq=policy_update_freq)
    it = _batch_iterator()
    assert "loss_actor" in algorithm.update(it).losses
    assert "loss_actor" not in algorithm.update(it).losses


@pytest.mark.parametrize("utd_ratio", [2, 4])
def test_update_with_utd_ratio(utd_ratio):
    algorithm, _ = _make_algorithm(utd_ratio=utd_ratio)
    stats = algorithm.update(_batch_iterator())
    assert "loss_critic" in stats.losses
    assert algorithm.optimization_step == 1


def test_update_utd_ratio_pulls_utd_batches():
    utd_ratio = 3
    algorithm, _ = _make_algorithm(utd_ratio=utd_ratio)
    call_count = 0

    def counting_iterator():
        nonlocal call_count
        while True:
            call_count += 1
            yield _make_batch()

    algorithm.update(counting_iterator())
    assert call_count == utd_ratio


def test_update_does_not_change_frozen_policy():
    """The frozen diffusion policy must never be updated by the learner."""
    algorithm, policy = _make_algorithm()
    before = {n: p.clone() for n, p in policy.named_parameters()}
    algorithm.update(_batch_iterator())
    algorithm.update(_batch_iterator())
    for n, p in policy.named_parameters():
        assert torch.equal(p, before[n]), f"Frozen diffusion param '{n}' changed during update"
        assert not p.requires_grad


def test_update_changes_noise_actor_and_critics():
    algorithm, _ = _make_algorithm()
    actor_before = {n: p.clone() for n, p in algorithm.noise_actor.actor.named_parameters()}
    critic_before = {n: p.clone() for n, p in algorithm.critic_ensemble.named_parameters()}
    algorithm.update(_batch_iterator())
    assert any(not torch.equal(p, actor_before[n]) for n, p in algorithm.noise_actor.actor.named_parameters())
    assert any(not torch.equal(p, critic_before[n]) for n, p in algorithm.critic_ensemble.named_parameters())


def test_update_utd_critic_warmup_changes_weights():
    algorithm, _ = _make_algorithm(utd_ratio=3)
    before = {n: p.clone() for n, p in algorithm.critic_ensemble.named_parameters()}
    algorithm.update(_batch_iterator())
    assert any(not torch.equal(p, before[n]) for n, p in algorithm.critic_ensemble.named_parameters())


# ===========================================================================
# Optimizers
# ===========================================================================


def test_make_optimizers_creates_expected_keys():
    cfg = _make_diffusion_config()
    policy = DiffusionPolicy(cfg)
    algorithm = make_algorithm(cfg=DSRLAlgorithmConfig.from_policy_config(cfg), policy=policy)
    optimizers = algorithm.make_optimizers_and_scheduler()
    assert set(optimizers) == {"actor", "critic", "temperature"}
    assert all(isinstance(v, torch.optim.Adam) for v in optimizers.values())
    assert algorithm.get_optimizers() is optimizers


def test_frozen_policy_params_not_in_any_optimizer():
    algorithm, policy = _make_algorithm()
    frozen_ids = {id(p) for p in policy.parameters()}
    for optimizer in algorithm.optimizers.values():
        for group in optimizer.param_groups:
            for p in group["params"]:
                assert id(p) not in frozen_ids


# ===========================================================================
# get_weights / load_weights (actor-learner sync of the noise actor)
# ===========================================================================


def test_get_weights_returns_noise_actor_on_cpu():
    algorithm, _ = _make_algorithm()
    weights = algorithm.get_weights()
    assert "policy" in weights
    actor_sd = algorithm.noise_actor.actor.state_dict()
    for key in actor_sd:
        assert key in weights["policy"]
        assert weights["policy"][key].device == torch.device("cpu")
        assert torch.equal(weights["policy"][key].cpu(), actor_sd[key].cpu())


def test_load_weights_round_trip():
    algo_src, _ = _make_algorithm()
    algo_src.update(_batch_iterator())

    cfg = _make_diffusion_config()
    policy_dst = DiffusionPolicy(cfg)
    algo_dst = DSRLAlgorithm(policy=policy_dst, config=algo_src.config)

    weights = algo_src.get_weights()
    algo_dst.load_weights(weights, device="cpu")

    dst_sd = algo_dst.noise_actor.actor.state_dict()
    for key, tensor in weights["policy"].items():
        assert torch.equal(dst_sd[key].cpu(), tensor.cpu()), f"{key} mismatch after load_weights"


def test_actor_side_weight_sync_changes_noise_actor():
    algo_src, _ = _make_algorithm()
    algo_src.update(_batch_iterator())
    weights = algo_src.get_weights()

    cfg = _make_diffusion_config()
    policy_actor = DiffusionPolicy(cfg)
    algo_actor = DSRLAlgorithm(policy=policy_actor, config=DSRLAlgorithmConfig.from_policy_config(cfg))
    before = {k: v.clone() for k, v in algo_actor.noise_actor.actor.state_dict().items()}

    algo_actor.load_weights(weights, device="cpu")
    after = algo_actor.noise_actor.actor.state_dict()
    for key, tensor in weights["policy"].items():
        assert torch.equal(after[key].cpu(), tensor.cpu())
    assert any(not torch.equal(before[k], after[k]) for k in before)


# ===========================================================================
# get_observation_features
# ===========================================================================


def test_get_observation_features_returns_none_without_frozen_encoder():
    algorithm, _ = _make_algorithm()
    feat, next_feat = algorithm.get_observation_features(_make_obs(4), _make_obs(4))
    assert feat is None
    assert next_feat is None


# ===========================================================================
# state_dict / load_state_dict (algorithm-side resume)
# ===========================================================================


def test_state_dict_contains_algorithm_owned_tensors():
    algorithm, _ = _make_algorithm()
    sd = algorithm.state_dict()
    assert "log_alpha" in sd
    assert any(k.startswith("noise_actor.") for k in sd)
    assert any(k.startswith("critic_ensemble.") for k in sd)
    assert any(k.startswith("critic_target.") for k in sd)
    # The frozen diffusion policy is owned by the policy, not the algorithm bundle.
    assert not any(k.startswith("diffusion.") for k in sd)
    # Critic encoder weights are not duplicated (saved via the noise actor).
    assert not any(k.startswith("critic_ensemble.encoder.") for k in sd)


def test_load_state_dict_round_trip():
    cfg = _make_diffusion_config()
    src = DSRLAlgorithm(policy=DiffusionPolicy(cfg), config=DSRLAlgorithmConfig.from_policy_config(cfg))
    src.make_optimizers_and_scheduler()
    src.update(_batch_iterator())
    src.update(_batch_iterator())

    dst = DSRLAlgorithm(policy=DiffusionPolicy(cfg), config=DSRLAlgorithmConfig.from_policy_config(cfg))
    dst.make_optimizers_and_scheduler()
    dst.load_state_dict(src.state_dict())

    src_sd, dst_sd = src.state_dict(), dst.state_dict()
    assert set(src_sd) == set(dst_sd)
    for key in src_sd:
        assert torch.allclose(src_sd[key].cpu(), dst_sd[key].cpu()), f"{key} mismatch after round-trip"


def test_load_state_dict_preserves_log_alpha_parameter_identity():
    algorithm, _ = _make_algorithm()
    log_alpha_id = id(algorithm.log_alpha)
    assert id(algorithm.optimizers["temperature"].param_groups[0]["params"][0]) == log_alpha_id

    new_state = algorithm.state_dict()
    new_state["log_alpha"] = torch.tensor([0.42])
    algorithm.load_state_dict(new_state)

    assert id(algorithm.log_alpha) == log_alpha_id
    assert id(algorithm.optimizers["temperature"].param_groups[0]["params"][0]) == log_alpha_id
    assert torch.allclose(algorithm.log_alpha.detach().cpu(), torch.tensor([0.42]))


def test_save_pretrained_round_trip_via_disk(tmp_path):
    cfg = _make_diffusion_config()
    src = DSRLAlgorithm(policy=DiffusionPolicy(cfg), config=DSRLAlgorithmConfig.from_policy_config(cfg))
    src.make_optimizers_and_scheduler()
    src.update(_batch_iterator())

    save_dir = tmp_path / "algorithm"
    src.save_pretrained(save_dir)
    assert (save_dir / "model.safetensors").is_file()
    assert (save_dir / "config.json").is_file()

    dst = DSRLAlgorithm.from_pretrained(save_dir, policy=DiffusionPolicy(cfg))
    src_sd, dst_sd = src.state_dict(), dst.state_dict()
    assert set(src_sd) == set(dst_sd)
    for key in src_sd:
        assert torch.allclose(src_sd[key].cpu(), dst_sd[key].cpu()), f"{key} mismatch after disk round-trip"


# ===========================================================================
# Noise -> action coupling (kills the "drop noise injection" mutation)
# ===========================================================================


def test_select_action_decodes_the_stored_noise():
    """The executed action must equal the frozen policy decoded at the stored noise."""
    algorithm, policy = _make_algorithm()
    obs = _make_obs(1)
    policy.reset()
    action = algorithm.select_action(obs)
    noise = algorithm.get_transition_action(action)
    policy.reset()
    decoded = policy.select_action(obs, noise=noise.reshape(1, HORIZON, ACTION_DIM))
    assert torch.allclose(action, decoded, atol=1e-5)


def test_select_action_matches_decode_of_fixed_noise(monkeypatch):
    """With a fixed noise-actor output, select_action == policy.select_action(obs, noise=w)."""
    algorithm, policy = _make_algorithm()
    fixed = torch.full((1, NOISE_DIM), 0.3)
    monkeypatch.setattr(
        algorithm.noise_actor.actor, "forward", lambda obs, feat: (fixed.clone(), torch.zeros(1), None)
    )
    obs = _make_obs(1)
    policy.reset()
    action = algorithm.select_action(obs)
    policy.reset()
    expected = policy.select_action(obs, noise=fixed.reshape(1, HORIZON, ACTION_DIM))
    assert torch.allclose(action, expected, atol=1e-5)
    assert torch.allclose(algorithm.get_transition_action(action), fixed)


# ===========================================================================
# Train / eval mode (actor-side rollout must disable encoder dropout)
# ===========================================================================


def test_noise_actor_starts_in_eval_mode():
    algorithm, _ = _make_algorithm()
    assert not algorithm.noise_actor.training


def test_update_sets_train_mode_and_select_action_restores_eval():
    algorithm, _ = _make_algorithm()
    algorithm.update(_batch_iterator())
    assert algorithm.noise_actor.training
    policy = algorithm.policy
    policy.reset()
    algorithm.select_action(_make_obs(1))
    assert not algorithm.noise_actor.training


# ===========================================================================
# n_action_steps validation
# ===========================================================================


@pytest.mark.parametrize("n_action_steps", [2, 4, 8])
def test_n_action_steps_greater_than_one_raises(n_action_steps):
    cfg = _make_diffusion_config()
    policy = DiffusionPolicy(cfg)
    algo_cfg = DSRLAlgorithmConfig.from_policy_config(cfg)
    algo_cfg.n_action_steps = n_action_steps
    with pytest.raises(ValueError, match="n_action_steps == 1"):
        DSRLAlgorithm(policy=policy, config=algo_cfg)


# ===========================================================================
# Episode reset
# ===========================================================================


def test_reset_clears_cached_noise_and_policy_queue():
    algorithm, policy = _make_algorithm()
    policy.reset()
    algorithm.select_action(_make_obs(1))
    assert algorithm._last_noise is not None
    algorithm.reset()
    assert algorithm._last_noise is None
    with pytest.raises(RuntimeError):
        algorithm.get_transition_action(torch.randn(1, ACTION_DIM))


# ===========================================================================
# TD truncation at done=1
# ===========================================================================


def test_done_one_truncates_td_bootstrap():
    """With done=1 the TD target is the reward alone (no discounted bootstrap)."""
    algorithm, _ = _make_algorithm()
    algorithm.noise_actor.eval()
    algorithm.critic_ensemble.eval()
    batch = _make_batch(4)
    batch["done"] = torch.ones(4)
    batch["reward"] = torch.full((4,), 0.7)
    fb = algorithm._prepare_forward_batch(batch)
    loss = algorithm._compute_loss_critic(fb)
    q_preds = algorithm._critic_forward(fb["state"], fb[ACTION], use_target=False)
    target = einops.repeat(torch.full((4,), 0.7), "b -> e b", e=q_preds.shape[0])
    expected = F.mse_loss(q_preds, target, reduction="none").mean(dim=1).sum()
    assert torch.allclose(loss, expected, atol=1e-6)


def test_done_zero_bootstraps_differs_from_done_one():
    algorithm, _ = _make_algorithm()
    algorithm.noise_actor.eval()
    algorithm.critic_ensemble.eval()
    batch = _make_batch(4)
    batch["reward"] = torch.full((4,), 0.7)
    batch["done"] = torch.zeros(4)
    loss_boot = algorithm._compute_loss_critic(algorithm._prepare_forward_batch(batch))
    batch["done"] = torch.ones(4)
    loss_trunc = algorithm._compute_loss_critic(algorithm._prepare_forward_batch(batch))
    assert not torch.allclose(loss_boot, loss_trunc)


# ===========================================================================
# Exploration noise
# ===========================================================================


def test_exploration_noise_perturbs_sampled_noise(monkeypatch):
    algorithm, policy = _make_algorithm()
    monkeypatch.setattr(
        algorithm.noise_actor.actor,
        "forward",
        lambda obs, feat: (torch.zeros(1, NOISE_DIM), torch.zeros(1), None),
    )
    algorithm.config.exploration_noise = 0.5
    policy.reset()
    algorithm.select_action(_make_obs(1))
    noise = algorithm.get_transition_action(torch.zeros(1, ACTION_DIM))
    assert noise.abs().sum().item() > 0


def test_zero_exploration_noise_keeps_actor_noise(monkeypatch):
    algorithm, policy = _make_algorithm()
    fixed = torch.full((1, NOISE_DIM), 0.2)
    monkeypatch.setattr(
        algorithm.noise_actor.actor, "forward", lambda obs, feat: (fixed.clone(), torch.zeros(1), None)
    )
    algorithm.config.exploration_noise = 0.0
    policy.reset()
    algorithm.select_action(_make_obs(1))
    assert torch.allclose(algorithm.get_transition_action(torch.zeros(1, ACTION_DIM)), fixed)


# ===========================================================================
# Saved policy config stays consistent with runtime steering settings
# ===========================================================================


def test_policy_config_synced_with_steering_settings():
    algorithm, policy = _make_algorithm()
    assert policy.config.noise_scheduler_type == algorithm.config.noise_scheduler_type == "DDIM"
    assert policy.config.num_inference_steps == algorithm.config.num_inference_steps
    assert policy.config.n_action_steps == algorithm.config.n_action_steps == 1


# ===========================================================================
# Offline dataset guard (DSRL critic lives in noise space, not env-action space)
# ===========================================================================


def test_dsrl_rejects_offline_dataset(monkeypatch):
    monkeypatch.setattr(TrainPipelineConfig, "validate", lambda self: None)
    cfg = _make_diffusion_config()
    pipeline = TrainRLServerPipelineConfig(
        policy=cfg,
        algorithm=DSRLAlgorithmConfig.from_policy_config(cfg),
        dataset=DatasetConfig(repo_id="dummy/offline_demos"),
    )
    with pytest.raises(ValueError, match="noise"):
        pipeline.validate()


def test_dsrl_allows_online_only(monkeypatch):
    monkeypatch.setattr(TrainPipelineConfig, "validate", lambda self: None)
    cfg = _make_diffusion_config()
    pipeline = TrainRLServerPipelineConfig(
        policy=cfg,
        algorithm=DSRLAlgorithmConfig.from_policy_config(cfg),
        dataset=None,
    )
    pipeline.validate()  # must not raise


# ===========================================================================
# Image-observation path (exercises the noise-actor vision encoder + dropout)
# ===========================================================================

IMAGE_SHAPE = (3, 96, 96)


def _make_image_diffusion_config() -> DiffusionConfig:
    return DiffusionConfig(
        input_features={
            OBS_IMAGE: PolicyFeature(type=FeatureType.VISUAL, shape=IMAGE_SHAPE),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
        horizon=HORIZON,
        n_obs_steps=1,
        n_action_steps=1,
        device="cpu",
        num_train_timesteps=10,
        down_dims=(64, 128, 256),
        vision_backbone="resnet18",
        crop_shape=[84, 84],
        pretrained_backbone_weights=None,
        use_group_norm=True,
    )


def _make_image_algorithm() -> tuple[DSRLAlgorithm, DiffusionPolicy]:
    cfg = _make_image_diffusion_config()
    policy = DiffusionPolicy(cfg)
    algorithm = DSRLAlgorithm(policy=policy, config=DSRLAlgorithmConfig.from_policy_config(cfg))
    algorithm.make_optimizers_and_scheduler()
    return algorithm, policy


def _make_image_obs(batch_size: int = 1) -> dict:
    return {
        OBS_IMAGE: torch.randn(batch_size, *IMAGE_SHAPE),
        OBS_STATE: torch.randn(batch_size, STATE_DIM),
    }


def _make_image_batch(batch_size: int = 4) -> dict:
    return {
        ACTION: torch.randn(batch_size, NOISE_DIM),
        "reward": torch.randn(batch_size),
        "state": _make_image_obs(batch_size),
        "next_state": _make_image_obs(batch_size),
        "done": torch.zeros(batch_size),
    }


def test_image_select_action_shape_and_coupling():
    algorithm, policy = _make_image_algorithm()
    obs = _make_image_obs(1)
    policy.reset()
    action = algorithm.select_action(obs)
    assert action.shape == (1, ACTION_DIM)
    noise = algorithm.get_transition_action(action)
    assert noise.shape == (1, NOISE_DIM)
    policy.reset()
    decoded = policy.select_action(obs, noise=noise.reshape(1, HORIZON, ACTION_DIM))
    assert torch.allclose(action, decoded, atol=1e-5)


def test_image_rollout_is_eval_after_update():
    algorithm, _ = _make_image_algorithm()
    algorithm.update(iter([_make_image_batch()]))
    assert algorithm.noise_actor.training
    algorithm.policy.reset()
    algorithm.select_action(_make_image_obs(1))
    assert not algorithm.noise_actor.training


def test_image_update_runs_and_keeps_policy_frozen():
    algorithm, policy = _make_image_algorithm()
    before = {n: p.clone() for n, p in policy.named_parameters()}
    stats = algorithm.update(iter([_make_image_batch()]))
    assert "loss_critic" in stats.losses
    for n, p in policy.named_parameters():
        assert torch.equal(p, before[n])
