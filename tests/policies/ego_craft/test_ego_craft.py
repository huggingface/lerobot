"""EgoCraft config, processors and action expert. Does not download Qwen or DINOv3 weights."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from torch import nn

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.configs.policies import PreTrainedConfig
from lerobot.distributed.factory import set_fsdp_wrap_modules
from lerobot.policies.ego_craft.configuration_ego_craft import CANVAS_DIM, EgoCraftConfig, action_mask
from lerobot.policies.ego_craft.modeling_ego_craft import EgoCraftPolicy
from lerobot.policies.ego_craft.processor_ego_craft import (
    EgoCraftNormalizerProcessorStep,
    EgoCraftPackProcessorStep,
    EgoCraftRoboCasaActionProcessorStep,
    EgoCraftUnnormalizerProcessorStep,
    make_egocraft_pre_post_processors,
    pack_robocasa,
    pack_robotwin,
    robocasa_actions,
    robocasa_env_actions,
    robocasa_state,
)
from lerobot.policies.factory import get_policy_class
from lerobot.processor import PolicyProcessorPipeline
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

HORIZON = 4


def _robotwin_config(tmp_path, **kwargs) -> EgoCraftConfig:
    stats = {
        "state": {"q01": [-1.0] * CANVAS_DIM, "q99": [1.0] * CANVAS_DIM},
        "actions": {"q01": [-0.5] * CANVAS_DIM, "q99": [0.5] * CANVAS_DIM},
    }
    for entry in stats.values():
        for name in ("q01", "q99"):
            entry[name][7:26] = [0.0] * 19
            entry[name][33:] = [0.0] * 19
    path = tmp_path / "norm_stats.json"
    path.write_text(json.dumps({"norm_stats": stats}))
    config = EgoCraftConfig(
        push_to_hub=False,
        embodiment="robotwin",
        norm_stats_path=str(path),
        chunk_size=HORIZON,
        n_action_steps=HORIZON,
        device="cpu",
        **kwargs,
    )
    config.input_features = {
        **{
            f"{OBS_IMAGES}.{name}": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32))
            for name in config.cameras
        },
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(26,)),
    }
    config.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(26,))}
    return config


def _robotwin_values(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    values = rng.uniform(-0.3, 0.3, size=(*shape, 26)).astype(np.float32)
    return values


def test_egocraft_is_registered_and_discovered():
    assert "egocraft" in PreTrainedConfig.get_known_choices()
    assert get_policy_class("egocraft") is EgoCraftPolicy
    assert EgoCraftPolicy.name == "egocraft"
    assert EgoCraftPolicy.config_class is EgoCraftConfig


def test_config_defaults_and_validation():
    config = EgoCraftConfig(push_to_hub=False)
    assert config.qwen_model_name == "Qwen/Qwen3.5-4B"
    assert config.dino_model_name == "facebook/dinov3-vits16-pretrain-lvd1689m"
    assert config.action_delta_indices == list(range(30))
    assert config.image_observation_delta_indices == [0, 30]
    assert set(config.normalization_mapping.values()) == {NormalizationMode.IDENTITY}
    assert EgoCraftConfig(push_to_hub=False, embodiment="robotwin").cameras[0] == "cam_high"
    with pytest.raises(ValueError, match="embodiment"):
        EgoCraftConfig(push_to_hub=False, embodiment="aloha")
    with pytest.raises(ValueError, match="n_action_steps"):
        EgoCraftConfig(push_to_hub=False, n_action_steps=31)
    with pytest.raises(ValueError, match="checkpoint_mode"):
        EgoCraftConfig(push_to_hub=False, checkpoint_mode="all")


def test_action_mask_covers_pose_and_effectors():
    gripper = np.array(action_mask("gripper"))
    wuji = np.array(action_mask("wuji"))
    assert gripper.sum() == 14 and wuji.sum() == 52
    assert gripper[:7].all() and not gripper[7:26].any() and gripper[26:33].all()
    assert action_mask("robotwin") == action_mask("gripper")


def test_history_and_goal_flow_set_the_image_offsets():
    config = EgoCraftConfig(
        push_to_hub=False, observation_history_offsets=(-6, -4, -2, 0), use_goal_image_flow=False
    )
    assert config.image_observation_delta_indices == [-6, -4, -2, 0]
    config = EgoCraftConfig(push_to_hub=False, observation_history_offsets=(-2, 0))
    assert config.image_observation_delta_indices == [-2, 0, 30]
    for offsets in ((), (-2,), (0, -2), (-2, -2, 0)):
        with pytest.raises(ValueError, match="observation_history_offsets"):
            EgoCraftConfig(push_to_hub=False, observation_history_offsets=offsets)


def test_robocasa_and_gr1_embodiments():
    robocasa = np.array(action_mask("robocasa365"))
    assert np.flatnonzero(robocasa).tolist() == [0, 1, 2, 3, 4, 5, 6, 46, 47, 48, 49, 50]
    gr1 = np.array(action_mask("gr1"))
    assert np.flatnonzero(gr1).tolist() == [*range(12), *range(26, 38)]
    assert EgoCraftConfig(push_to_hub=False, embodiment="robocasa365").cameras[1] == "robot0_eye_in_hand"
    assert EgoCraftConfig(push_to_hub=False, embodiment="gr1").cameras == ("ego_view",)


def test_robocasa_checkpoint_declares_the_env_interface():
    config = EgoCraftConfig(push_to_hub=False, embodiment="robocasa365")
    config.input_features = {
        **{
            f"{OBS_IMAGES}.{name}": PolicyFeature(FeatureType.VISUAL, (3, 512, 512))
            for name in config.cameras
        },
        OBS_STATE: PolicyFeature(FeatureType.STATE, (19,)),
    }
    config.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (15,))}
    config.validate_features()
    assert config.robot_state_feature.shape == (16,)
    assert config.action_feature.shape == (12,)


def _rot6d(rotation: Rotation) -> np.ndarray:
    matrix = rotation.as_matrix()
    return np.concatenate([matrix[:, 0], matrix[:, 1]])


def test_robocasa_env_state_matches_training_state():
    rng = np.random.default_rng(3)
    eef, base = Rotation.random(random_state=1), Rotation.random(random_state=2)
    eef_pos, base_pos, fingers = rng.normal(size=3), rng.normal(size=3), np.array([0.03, -0.01])
    env16 = np.concatenate([base_pos, base.as_quat(), eef_pos, eef.as_quat(), fingers])
    opening = np.clip(2 * (fingers[0] - fingers[1]) / 0.1 - 1, -1, 1)
    state19 = np.concatenate([eef_pos, _rot6d(eef), [opening], base_pos, _rot6d(base)])
    np.testing.assert_allclose(robocasa_state(env16), robocasa_state(state19), atol=1e-5)
    packed = robocasa_state(state19)
    np.testing.assert_allclose(packed[3:6], eef.as_rotvec(), atol=1e-5)
    assert not packed[7:46].any()


def test_robocasa_env_actions_round_trip():
    rng = np.random.default_rng(4)
    env12 = rng.uniform(-1, 1, size=(HORIZON, 12)).astype(np.float32)
    env12[:, 4] = np.where(env12[:, 4] > 0, 1.0, -1.0)
    env12[:, 11] = np.where(env12[:, 11] > 0, 1.0, -1.0)
    canvas = robocasa_actions(env12)
    assert not canvas[:, ~np.array(action_mask("robocasa365"))].any()
    np.testing.assert_allclose(robocasa_env_actions(canvas), env12, atol=1e-6)

    gated = robocasa_env_actions(canvas, base_mode_gate=True)
    arm_mode = env12[:, 4] < 0
    assert not gated[arm_mode, 0:3].any()
    np.testing.assert_allclose(gated[~arm_mode], env12[~arm_mode], atol=1e-6)

    rot6d = np.stack([_rot6d(Rotation.from_rotvec(r)) for r in env12[:, 8:11]])
    train15 = np.concatenate([env12[:, 5:8], rot6d, -env12[:, 11:12], env12[:, 0:4], env12[:, 4:5]], axis=-1)
    np.testing.assert_allclose(robocasa_actions(train15), canvas, atol=1e-5)


def test_robocasa_padding_stops_arm_and_base():
    rng = np.random.default_rng(5)
    env12 = rng.uniform(-1, 1, size=(HORIZON, 12)).astype(np.float32)
    pad = np.array([False, True, False, True])
    _, packed = pack_robocasa(np.zeros(16) + [0, 0, 0, 0, 0, 0, 1, *[0] * 6, 1, 0, 0], env12, pad)
    assert not packed[pad][:, [*range(6), 46, 47, 48, 49]].any()
    np.testing.assert_allclose(packed[pad][:, [6, 50]], robocasa_actions(env12)[pad][:, [6, 50]])


def test_robocasa_postprocessor_emits_env_command():
    step = EgoCraftRoboCasaActionProcessorStep()
    canvas = torch.from_numpy(robocasa_actions(np.ones((2, 12), dtype=np.float32)))
    assert step({"action": canvas})["action"].shape == (2, 12)

    from lerobot.configs import PipelineFeatureType

    features = step.transform_features(
        {PipelineFeatureType.ACTION: {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(52,))}}
    )
    assert features[PipelineFeatureType.ACTION][ACTION].shape == (12,)


def test_select_action_stacks_history_every_step():
    policy = EgoCraftPolicy.__new__(EgoCraftPolicy)
    nn.Module.__init__(policy)
    policy.config = EgoCraftConfig(
        push_to_hub=False,
        embodiment="robocasa365",
        observation_history_offsets=(-4, -2, 0),
        use_goal_image_flow=False,
        n_action_steps=2,
    )
    EgoCraftPolicy.reset(policy)
    keys = [f"{OBS_IMAGES}.{name}" for name in policy.config.cameras]
    for step in range(6):
        batch = policy._with_history({key: torch.full((1, 3, 2, 2), float(step)) for key in keys})
    stacked = batch[keys[0]]
    assert stacked.shape == (1, 3, 3, 2, 2)
    assert stacked[0, :, 0, 0, 0].tolist() == [1.0, 3.0, 5.0]

    EgoCraftPolicy.reset(policy)
    first = policy._with_history({key: torch.zeros(1, 3, 2, 2) for key in keys})
    assert first[keys[0]].shape == (1, 3, 3, 2, 2)


def test_camera_images_order_history_then_current():
    policy = EgoCraftPolicy.__new__(EgoCraftPolicy)
    nn.Module.__init__(policy)
    policy.config = EgoCraftConfig(
        push_to_hub=False,
        embodiment="robocasa365",
        observation_history_offsets=(-2, 0),
        use_goal_image_flow=False,
    )
    batch = {
        f"{OBS_IMAGES}.{name}": torch.stack(
            [torch.full((3, 4, 4), (10 * camera + frame) / 255) for frame in range(2)]
        )[None]
        for camera, name in enumerate(policy.config.cameras)
    }
    images, goals = policy._camera_images(batch, training=False)
    assert goals is None
    assert all(image.shape == (448, 448, 3) for image in images[0])
    assert [int(image[0, 0, 0]) for image in images[0]] == [0, 10, 20, 1, 11, 21]


def test_robotwin_packing_holds_pose_on_padded_steps():
    rng = np.random.default_rng(0)
    state = _robotwin_values(rng, ())
    actions = _robotwin_values(rng, (HORIZON,))
    pad = np.array([False, False, True, True])
    packed_state, packed_actions = pack_robotwin(state, actions, pad)
    assert packed_state.shape == (CANVAS_DIM,) and packed_actions.shape == (HORIZON, CANVAS_DIM)
    np.testing.assert_allclose(packed_state[:3], state[14:17])
    np.testing.assert_allclose(packed_state[6], state[6])
    np.testing.assert_allclose(packed_actions[0, :3], actions[0, 14:17] - state[14:17], atol=1e-6)
    np.testing.assert_allclose(packed_actions[2:, :6], 0.0)
    np.testing.assert_allclose(packed_actions[2:, 6], actions[2:, 6])
    mask = np.array(action_mask("robotwin"))
    assert not packed_state[~mask].any() and not packed_actions[:, ~mask].any()


def test_pack_step_matches_function_and_updates_features():
    rng = np.random.default_rng(1)
    state = torch.from_numpy(_robotwin_values(rng, (2,)))
    actions = torch.from_numpy(_robotwin_values(rng, (2, HORIZON)))
    pad = torch.zeros(2, HORIZON, dtype=torch.bool)
    step = EgoCraftPackProcessorStep(embodiment="robotwin")
    out = step(
        {
            "observation": {OBS_STATE: state},
            "action": actions,
            "complementary_data": {f"{ACTION}_is_pad": pad},
        }
    )
    expected_state, expected_actions = pack_robotwin(state[1].numpy(), actions[1].numpy(), pad[1].numpy())
    torch.testing.assert_close(out["observation"][OBS_STATE][1], torch.from_numpy(expected_state))
    torch.testing.assert_close(out["action"][1], torch.from_numpy(expected_actions))

    from lerobot.configs import PipelineFeatureType

    features = step.transform_features(
        {
            PipelineFeatureType.OBSERVATION: {OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(26,))},
            PipelineFeatureType.ACTION: {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(26,))},
        }
    )
    assert features[PipelineFeatureType.OBSERVATION][OBS_STATE].shape == (CANVAS_DIM,)
    assert features[PipelineFeatureType.ACTION][ACTION].shape == (CANVAS_DIM,)


def test_clipped_quantile_normalization_round_trips():
    features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))}
    norm_map = {FeatureType.ACTION: NormalizationMode.QUANTILES}
    stats = {ACTION: {"q01": [-2.0, 0.0], "q99": [2.0, 0.0]}}
    normalize = EgoCraftNormalizerProcessorStep(features=features, norm_map=norm_map, stats=stats)
    unnormalize = EgoCraftUnnormalizerProcessorStep(features=features, norm_map=norm_map, stats=stats)
    action = torch.tensor([[1.0, 0.0], [5.0, 0.0]])
    normalized = normalize({"action": action})["action"]
    span = 4.0 + 1e-6
    torch.testing.assert_close(normalized[0], torch.tensor([3.0 / span * 2 - 1, -1.0]))
    assert normalized[1, 0] == 1.0  # clipped
    restored = unnormalize({"action": normalized[:1]})["action"]
    torch.testing.assert_close(restored[0, 0], action[0, 0])


def test_processors_pack_normalize_and_reload(tmp_path):
    config = _robotwin_config(tmp_path)
    preprocessor, postprocessor = make_egocraft_pre_post_processors(config)
    rng = np.random.default_rng(2)
    batch = {
        OBS_STATE: torch.from_numpy(_robotwin_values(rng, (2,))),
        ACTION: torch.from_numpy(_robotwin_values(rng, (2, HORIZON))) * 0.1,
        f"{ACTION}_is_pad": torch.zeros(2, HORIZON, dtype=torch.bool),
        "task": ["stack blocks", "stack blocks"],
    }
    out = preprocessor(batch)
    assert out[OBS_STATE].shape == (2, CANVAS_DIM) and out[ACTION].shape == (2, HORIZON, CANVAS_DIM)
    assert out[OBS_STATE].abs().max() <= 1.0 and out[ACTION].abs().max() <= 1.0
    # Canvas slots without data have q01 == q99 == 0 and normalize to -1.
    assert (out[ACTION][..., 7:26] == -1.0).all()
    restored = postprocessor(out[ACTION])
    packed = EgoCraftPackProcessorStep(embodiment="robotwin")(
        {
            "observation": {OBS_STATE: batch[OBS_STATE]},
            "action": batch[ACTION],
            "complementary_data": {f"{ACTION}_is_pad": batch[f"{ACTION}_is_pad"]},
        }
    )["action"]
    mask = torch.tensor(action_mask("robotwin"))
    torch.testing.assert_close(restored[..., mask], packed[..., mask], atol=1e-5, rtol=1e-5)

    preprocessor.save_pretrained(tmp_path / "ckpt")
    postprocessor.save_pretrained(tmp_path / "ckpt")
    reloaded = PolicyProcessorPipeline.from_pretrained(
        tmp_path / "ckpt", config_filename="policy_preprocessor.json"
    )
    torch.testing.assert_close(reloaded(batch)[ACTION], out[ACTION])


def test_omx_zscore_roundtrip(tmp_path):
    with pytest.raises(ValueError, match="448"):
        EgoCraftConfig(image_resolution=(224, 224))
    stats = {
        name: {"mean": [mean] * 6 + [0.0] * 46, "std": [2.0] * 6 + [1.0] * 46}
        for name, mean in (("state", 1.0), ("actions", 3.0))
    }
    path = tmp_path / "norm_stats.json"
    path.write_text(json.dumps({"norm_stats": stats}))
    config = EgoCraftConfig(
        embodiment="omx", norm_stats_path=str(path), use_goal_image_flow=False, device="cpu"
    )
    assert config.cameras == ("front", "wrist")
    assert config.image_observation_delta_indices == [0]
    assert action_mask("omx") == (True,) * 6 + (False,) * 46
    pre, post = make_egocraft_pre_post_processors(config)
    actions = torch.arange(24, dtype=torch.float32).reshape(1, 4, 6)
    batch = {OBS_STATE: torch.full((1, 6), 7.0), ACTION: actions.clone()}
    out = pre(batch)
    torch.testing.assert_close(out[OBS_STATE][:, :6], torch.full((1, 6), 3.0))
    torch.testing.assert_close(out[ACTION][..., :6], (actions - 3.0) / 2)
    assert not out[ACTION][..., 6:].any()
    post.save_pretrained(tmp_path / "ckpt")
    restored = PolicyProcessorPipeline.from_pretrained(
        tmp_path / "ckpt",
        config_filename="policy_postprocessor.json",
        to_transition=post.to_transition,
        to_output=post.to_output,
    )
    torch.testing.assert_close(restored(out[ACTION]), actions)


def test_g2_processor_needs_dataset_features(tmp_path):
    config = _robotwin_config(tmp_path)
    config.embodiment = "gripper"
    with pytest.raises(ValueError, match="dataset features"):
        make_egocraft_pre_post_processors(config)


def test_action_expert_forward_and_sampling_shapes():
    pytest.importorskip("diffusers")
    from lerobot.policies.ego_craft.modeling_ego_craft import LayerwiseFlowMatchingHead

    torch.manual_seed(0)
    head = LayerwiseFlowMatchingHead(
        vlm_hidden_dim=16,
        num_vlm_layers=4,
        hidden_dim=64,
        action_dim=CANVAS_DIM,
        state_dim=CANVAS_DIM,
        action_horizon=HORIZON,
        goal_token_dim=8,
        num_goal_tokens=4,
        num_inference_steps=2,
    )
    batch, repeats, tokens = 2, 3, 5
    vl = [torch.randn(batch, tokens, 64) for _ in range(4)]
    vl_mask = torch.ones(batch, tokens, dtype=torch.bool)
    mask = torch.tensor(action_mask("gripper")).expand(batch * repeats, -1)
    action_loss, goal_loss = head(
        vl,
        torch.randn(batch * repeats, HORIZON, CANVAS_DIM),
        torch.randn(batch * repeats, 1, CANVAS_DIM),
        torch.ones(batch * repeats, 1, 1, dtype=torch.bool),
        vl_mask,
        mask,
        torch.randn(batch * repeats, 4, 8),
    )
    (action_loss + goal_loss).backward()
    assert torch.isfinite(action_loss) and torch.isfinite(goal_loss)

    head.eval()
    actions = head.predict_action(vl, torch.randn(batch, 1, CANVAS_DIM), vl_mask, mask[:batch])
    assert actions.shape == (batch, HORIZON, CANVAS_DIM)
    assert not actions[..., ~mask[0]].any()


def test_action_expert_without_goal_flow():
    pytest.importorskip("diffusers")
    from lerobot.policies.ego_craft.modeling_ego_craft import LayerwiseFlowMatchingHead

    torch.manual_seed(0)
    head = LayerwiseFlowMatchingHead(
        vlm_hidden_dim=16,
        num_vlm_layers=4,
        hidden_dim=64,
        action_dim=CANVAS_DIM,
        state_dim=CANVAS_DIM,
        action_horizon=HORIZON,
        num_inference_steps=2,
    )
    assert not hasattr(head, "img_in_proj") and not hasattr(head, "img_out_proj")
    vl = [torch.randn(2, 5, 64) for _ in range(4)]
    vl_mask = torch.ones(2, 5, dtype=torch.bool)
    mask = torch.tensor(action_mask("robocasa365")).expand(2, -1)
    action_loss, goal_loss = head(
        vl, torch.randn(2, HORIZON, CANVAS_DIM), torch.randn(2, 1, CANVAS_DIM), None, vl_mask, mask, None
    )
    action_loss.backward()
    assert torch.isfinite(action_loss) and goal_loss.item() == 0.0
    head.eval()
    actions = head.predict_action(vl, torch.randn(2, 1, CANVAS_DIM), vl_mask, mask)
    assert actions.shape == (2, HORIZON, CANVAS_DIM) and not actions[..., ~mask[0]].any()


def test_fsdp_declaration_is_applied_to_the_plugin():
    plugin = SimpleNamespace(min_num_params=None, transformer_cls_names_to_wrap=None)
    policy = EgoCraftPolicy.__new__(EgoCraftPolicy)
    nn.Module.__init__(policy)
    set_fsdp_wrap_modules(SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin)), policy)
    assert plugin.transformer_cls_names_to_wrap == list(EgoCraftPolicy._fsdp_wrap_modules)


def test_wrap_units_name_real_classes():
    pytest.importorskip("transformers")
    pytest.importorskip("diffusers")
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5VisionBlock

    from lerobot.policies.ego_craft.modeling_ego_craft import BasicTransformerBlock

    for cls in (Qwen3_5DecoderLayer, Qwen3_5VisionBlock, BasicTransformerBlock):
        assert cls.__name__ in EgoCraftPolicy._fsdp_wrap_modules


def test_constructor_asks_for_the_extra(monkeypatch):
    import lerobot.policies.ego_craft.modeling_ego_craft as modeling

    def missing(pkg_name, extra, import_name=None):
        raise ImportError(f"'{pkg_name}' is required. Install it with: pip install 'lerobot[{extra}]'")

    monkeypatch.setattr(modeling, "require_package", missing)
    with pytest.raises(ImportError, match=r"lerobot\[egocraft\]"):
        EgoCraftPolicy(EgoCraftConfig(push_to_hub=False))
