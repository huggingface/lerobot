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

from __future__ import annotations

import os
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import Tensor, nn

pytest.importorskip("transformers")
pytest.importorskip("diffusers")

pytestmark = pytest.mark.filterwarnings(
    "ignore:In CPU autocast, but the target dtype is not supported:UserWarning"
)

from conftest import (  # noqa: E402
    ACTION_DIM,
    ACTION_HORIZON,
    BATCH_SIZE,
    EXPECTED_ACTION_CHUNK_SHAPE,
    EXPECTED_SELECT_ACTION_SHAPE,
    IMAGE_SIZE,
    N_ACTION_STEPS,
    QWEN_HIDDEN_SIZE,
    STATE_DIM,
    TINY_QWEN_IMAGE_SIZE,
    make_config,
    make_inference_batch,
    make_train_batch,
    set_seed_all,
)
from lerobot.policies.common.qwen3_vision import Qwen3VisionGrid  # noqa: E402
from lerobot.policies.vla_jepa.configuration_vla_jepa import VLAJEPAConfig  # noqa: E402
from lerobot.policies.vla_jepa.modeling_vla_jepa import VLAJEPAModel, VLAJEPAPolicy  # noqa: E402
from lerobot.utils.constants import ACTION  # noqa: E402
from tests.policies.common.fixed_grid_checks import data_dependent_nodes  # noqa: E402
from tests.policies.common.qwen3_vl_helpers import STOCK_DEEPSTACK_NODES  # noqa: E402

PRETRAINED_REPO_ID = "ginwind/VLA-JEPA"
PRETRAINED_SUBFOLDER = "LIBERO"

# extended hub tests load the full converted safetensors checkpoints (~5 GB) and are
# skipped by default.  Set VLA_JEPA_EXTENDED=1 to opt in.
_VLA_JEPA_EXTENDED = os.environ.get("VLA_JEPA_EXTENDED", "0") != "0"
extended_test = pytest.mark.skipif(not _VLA_JEPA_EXTENDED, reason="Set VLA_JEPA_EXTENDED=1 to run hub tests")


# ---------------------------------------------------------------------------
# Core training / inference tests
# ---------------------------------------------------------------------------


def test_training_forward_pass(patch_vla_jepa_external_models: None) -> None:
    set_seed_all(42)
    policy = VLAJEPAPolicy(make_config())
    policy.train()

    batch = make_train_batch()
    batch_before = deepcopy(batch)

    loss, logs = policy.forward(batch)

    assert loss.shape == ()
    assert torch.isfinite(loss)
    assert set(logs) == {"action_loss", "wm_loss", "loss"}
    assert logs["action_loss"] > 0
    assert logs["wm_loss"] >= 0

    loss.backward()
    assert any(p.grad is not None for p in policy.model.action_model.parameters() if p.requires_grad)
    # Batch must not be mutated.
    assert set(batch) == set(batch_before)
    for key, value in batch.items():
        if isinstance(value, Tensor):
            assert torch.equal(value, batch_before[key])
        else:
            assert value == batch_before[key]


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_training_forward_various_batch_sizes(patch_vla_jepa_external_models: None, batch_size: int) -> None:
    set_seed_all(42)
    policy = VLAJEPAPolicy(make_config())
    policy.train()
    loss, logs = policy.forward(make_train_batch(batch_size=batch_size))
    assert torch.isfinite(loss) and loss > 0
    assert set(logs) == {"action_loss", "wm_loss", "loss"}


@pytest.mark.parametrize(
    "action_dim,state_dim,action_horizon",
    [
        (3, 4, 4),
        (7, 0, 16),
        (6, 8, 8),
    ],
)
def test_training_forward_various_dims(
    patch_vla_jepa_external_models: None,
    action_dim: int,
    state_dim: int,
    action_horizon: int,
) -> None:
    set_seed_all(42)
    config = make_config(action_dim=action_dim, state_dim=state_dim, action_horizon=action_horizon)
    policy = VLAJEPAPolicy(config)
    policy.train()
    batch = make_train_batch(action_dim=action_dim, state_dim=state_dim, action_horizon=action_horizon)
    loss, _ = policy.forward(batch)
    assert torch.isfinite(loss) and loss > 0


@torch.no_grad()
def test_action_generation_shape(patch_vla_jepa_external_models: None) -> None:
    set_seed_all(42)
    policy = VLAJEPAPolicy(make_config())
    policy.eval()
    batch = make_inference_batch()

    chunk = policy.predict_action_chunk(batch)
    assert tuple(chunk.shape) == EXPECTED_ACTION_CHUNK_SHAPE
    assert chunk.device.type == "cpu"
    assert torch.isfinite(chunk).all()

    a1 = policy.select_action(batch)
    a2 = policy.select_action(batch)
    assert tuple(a1.shape) == EXPECTED_SELECT_ACTION_SHAPE
    assert tuple(a2.shape) == EXPECTED_SELECT_ACTION_SHAPE
    assert torch.isfinite(a1).all() and torch.isfinite(a2).all()


@torch.no_grad()
@pytest.mark.parametrize("action_dim,state_dim", [(3, 4), (7, 0), (6, 8)])
def test_action_generation_various_dims(
    patch_vla_jepa_external_models: None, action_dim: int, state_dim: int
) -> None:
    set_seed_all(42)
    config = make_config(action_dim=action_dim, state_dim=state_dim)
    policy = VLAJEPAPolicy(config)
    policy.eval()
    batch = make_inference_batch(state_dim=state_dim)
    chunk = policy.predict_action_chunk(batch)
    assert chunk.shape[-1] == action_dim
    assert torch.isfinite(chunk).all()


@torch.no_grad()
def test_inference_reproducibility(patch_vla_jepa_external_models: None) -> None:
    set_seed_all(42)
    policy = VLAJEPAPolicy(make_config())
    policy.eval()
    batch = make_inference_batch()

    set_seed_all(123)
    actions_1 = policy.predict_action_chunk(batch)
    set_seed_all(123)
    actions_2 = policy.predict_action_chunk(batch)

    assert tuple(actions_1.shape) == EXPECTED_ACTION_CHUNK_SHAPE
    assert torch.allclose(actions_1, actions_2, atol=1e-6)


@torch.no_grad()
def test_predict_action_chunk_always_finite(patch_vla_jepa_external_models: None) -> None:
    policy = VLAJEPAPolicy(make_config())
    policy.eval()
    for seed in [0, 42, 123]:
        set_seed_all(seed)
        chunk = policy.predict_action_chunk(make_inference_batch())
        assert torch.isfinite(chunk).all(), f"non-finite actions with seed={seed}"


def test_predict_action_exports_on_a_vision_grid(tiny_qwen_config: VLAJEPAConfig) -> None:
    set_seed_all(0)
    policy = VLAJEPAPolicy(tiny_qwen_config).eval()
    batch = make_inference_batch(batch_size=1, image_size=TINY_QWEN_IMAGE_SIZE)
    inputs = policy._prepare_model_inputs(batch, training=False)
    qwen_inputs = policy.model.qwen_inputs(inputs["images"], inputs["instructions"])
    keys = sorted(qwen_inputs)
    state = inputs["state"]
    noise = torch.randn(1, ACTION_HORIZON, ACTION_DIM)

    grid = Qwen3VisionGrid.build(policy.model.qwen.model.model.visual, qwen_inputs["image_grid_thw"])

    class PredictAction(nn.Module):
        def __init__(self, vision_grid: Qwen3VisionGrid | None = grid):
            super().__init__()
            self.vision_grid = vision_grid

        def forward(self, state: Tensor, noise: Tensor, *tensors: Tensor) -> Tensor:
            return policy.model.predict_action(
                dict(zip(keys, tensors, strict=True)), state, noise=noise, vision_grid=self.vision_grid
            )

    inputs = (state, noise, *(qwen_inputs[key] for key in keys))
    with torch.no_grad():
        expected = policy.model.predict_action(qwen_inputs, state, noise=noise)
        assert torch.equal(PredictAction()(*inputs), expected)
        with pytest.raises(ValueError, match="needs a vision_grid"):
            torch.export.export(PredictAction(None), inputs, strict=False)
        exported = torch.export.export(PredictAction(), inputs, strict=False)
        torch.testing.assert_close(exported.module()(*inputs), expected)
        # Other pixels or noise on the same grid: the program must read them, not replay its example output.
        other_pixels = {**qwen_inputs, "pixel_values": qwen_inputs["pixel_values"].flip(0).contiguous()}
        for other, other_noise in ((other_pixels, noise), (qwen_inputs, torch.randn_like(noise))):
            expected_other = policy.model.predict_action(other, state, noise=other_noise)
            assert not torch.equal(expected_other, expected)
            torch.testing.assert_close(
                exported.module()(state, other_noise, *(other[key] for key in keys)), expected_other
            )
        # Another grid with the same token count: the program must check the grid it is called with.
        changed = {**qwen_inputs, "image_grid_thw": qwen_inputs["image_grid_thw"].clone()}
        changed["image_grid_thw"][..., 1:] = torch.tensor([2, 8])
        with pytest.raises(RuntimeError, match="Runtime assertion failed"):
            exported.module()(state, noise, *(changed[key] for key in keys))
    assert data_dependent_nodes(exported) == STOCK_DEEPSTACK_NODES

    # A prompt with fewer or more embodied action tokens is refused, in eager mode and by the program.
    input_ids = qwen_inputs["input_ids"]
    embodied = policy.model.embodied_action_token_id
    fewer = input_ids.masked_fill(input_ids == embodied, 0)
    more = input_ids.index_fill(1, torch.tensor([0]), embodied)
    for wrong in (fewer, more):
        broken = tuple(wrong if key == "input_ids" else qwen_inputs[key] for key in keys)
        with torch.no_grad():
            with pytest.raises(ValueError, match="must hold 3 embodied action tokens"):
                PredictAction()(state, noise, *broken)
            with pytest.raises(RuntimeError, match="Runtime assertion failed"):
                exported.module()(state, noise, *broken)


def test_qwen_inputs_resize_the_images(
    tiny_qwen_config: VLAJEPAConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`qwen_inputs` resizes images to `resize_images_to`, as the policy's input preparation does."""
    size = TINY_QWEN_IMAGE_SIZE
    tiny_qwen_config.resize_images_to = (size, size)
    model = VLAJEPAPolicy(tiny_qwen_config).model
    image = torch.rand(3, 2 * size, 2 * size)
    resized = nn.functional.interpolate(image[None], size=(size, size), mode="area")[0]
    native, expected = (model.qwen_inputs([[img]], ["pick up the cube"]) for img in (image, resized))
    assert native.keys() == expected.keys()
    assert all(torch.equal(native[key], expected[key]) for key in expected)
    # A direct training call resizes too.
    build_inputs, seen = model.qwen.build_inputs, []

    def recorded(images, **kwargs):
        seen.append(images[0][0].shape)
        return build_inputs(images=images, **kwargs)

    monkeypatch.setattr(model.qwen, "build_inputs", recorded)
    with torch.no_grad():
        model.forward([[image]], ["pick up the cube"])
    assert seen == [resized.shape]


def test_embodied_token_states_match_the_nonzero_gather() -> None:
    """Counting finds the tokens `nonzero` does, in order, also in a prompt padded after them."""
    model = SimpleNamespace(
        config=SimpleNamespace(num_embodied_action_tokens_per_instruction=3), embodied_action_token_id=9
    )
    input_ids = torch.tensor([[1, 9, 2, 9, 9, 3, 0], [9, 4, 5, 9, 6, 9, 3]])
    hidden = torch.randn(2, 7, 4)
    expected = hidden[(input_ids == 9).nonzero(as_tuple=True)].view(2, 3, 4)
    assert torch.equal(VLAJEPAModel._embodied_token_states(model, hidden, input_ids), expected)
    # The count is per prompt: a split of 2 and 4 is refused although the batch total is right.
    split = torch.tensor([[1, 9, 2, 9, 3, 0, 0], [9, 9, 5, 9, 6, 9, 3]])
    with pytest.raises(ValueError, match=r"got \[2, 4\]"):
        VLAJEPAModel._embodied_token_states(model, hidden, split)


# ---------------------------------------------------------------------------
# Action queue behaviour
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_select_action_queue_drains_before_refill(patch_vla_jepa_external_models: None) -> None:
    set_seed_all(42)
    policy = VLAJEPAPolicy(make_config())
    policy.eval()
    batch = make_inference_batch()

    # First call fills the queue (n_action_steps items) and pops one.
    a1 = policy.select_action(batch)
    assert len(policy._queues[ACTION]) == N_ACTION_STEPS - 1

    # Second call pops from the existing queue without calling predict_action_chunk.
    a2 = policy.select_action(batch)
    assert tuple(a1.shape) == EXPECTED_SELECT_ACTION_SHAPE
    assert tuple(a2.shape) == EXPECTED_SELECT_ACTION_SHAPE


@torch.no_grad()
def test_reset_clears_action_queue(patch_vla_jepa_external_models: None) -> None:
    set_seed_all(42)
    policy = VLAJEPAPolicy(make_config())
    policy.eval()
    policy.select_action(make_inference_batch())
    assert len(policy._queues[ACTION]) > 0

    policy.reset()
    assert len(policy._queues[ACTION]) == 0


# ---------------------------------------------------------------------------
# Format conversion
# ---------------------------------------------------------------------------


def test_prepare_model_inputs_training_format(patch_vla_jepa_external_models: None) -> None:
    policy = VLAJEPAPolicy(make_config())
    inputs = policy._prepare_model_inputs(make_train_batch())

    assert set(inputs) >= {"images", "instructions", "videos", "actions", "state"}
    # images: per-sample, per-view [C, H, W] float tensors (kept as a list for Qwen messages)
    assert len(inputs["images"]) == BATCH_SIZE and len(inputs["images"][0]) == 1
    img = inputs["images"][0][0]
    assert isinstance(img, torch.Tensor) and img.dtype == torch.float32 and img.ndim == 3
    assert len(inputs["instructions"]) == BATCH_SIZE
    # videos: batched [B, V, T, C, H, W] float
    assert inputs["videos"].ndim == 6 and inputs["videos"].shape[0] == BATCH_SIZE
    assert inputs["videos"].dtype == torch.float32
    assert inputs["actions"].shape == (BATCH_SIZE, ACTION_HORIZON, ACTION_DIM)
    assert inputs["state"].shape == (BATCH_SIZE, 1, STATE_DIM)


def test_prepare_model_inputs_inference_omits_action(patch_vla_jepa_external_models: None) -> None:
    policy = VLAJEPAPolicy(make_config())
    inputs = policy._prepare_model_inputs(make_inference_batch())
    assert "actions" not in inputs and "action_is_pad" not in inputs
    assert {"images", "instructions", "state"} <= set(inputs)


def test_prepare_model_inputs_missing_task_uses_default(patch_vla_jepa_external_models: None) -> None:
    policy = VLAJEPAPolicy(make_config())
    batch = make_inference_batch()
    del batch["task"]
    instructions = policy._prepare_model_inputs(batch)["instructions"]
    assert all(isinstance(s, str) and len(s) > 0 for s in instructions)


def test_prepare_model_inputs_string_task_broadcast(patch_vla_jepa_external_models: None) -> None:
    policy = VLAJEPAPolicy(make_config())
    batch = make_inference_batch()
    batch["task"] = "open the drawer"
    assert policy._prepare_model_inputs(batch)["instructions"] == ["open the drawer"] * BATCH_SIZE


def test_prepare_model_inputs_no_state_omitted(patch_vla_jepa_external_models: None) -> None:
    from lerobot.utils.constants import OBS_STATE

    policy = VLAJEPAPolicy(make_config())
    batch = make_inference_batch()
    del batch[OBS_STATE]
    assert "state" not in policy._prepare_model_inputs(batch)


# ---------------------------------------------------------------------------
# Pretrained checkpoint
# Hub tests (opt-in: VLA_JEPA_EXTENDED=1)
# ---------------------------------------------------------------------------


def _make_hub_train_batch(policy: VLAJEPAPolicy, batch_size: int = 1) -> dict:
    """Build a training batch whose keys/shapes match a hub-loaded policy config."""
    cfg = policy.config
    batch: dict = {"task": ["pick up the cube"] * batch_size}
    for key, feat in cfg.image_features.items():
        h, w = feat.shape[-2], feat.shape[-1]
        batch[key] = torch.rand(batch_size, cfg.num_video_frames, 3, h, w)
    if cfg.robot_state_feature is not None:
        batch["observation.state"] = torch.randn(batch_size, 1, cfg.robot_state_feature.shape[0])
    batch[ACTION] = torch.randn(batch_size, cfg.chunk_size, cfg.action_dim)
    return batch


def _make_hub_inference_batch(policy: VLAJEPAPolicy, batch_size: int = 1) -> dict:
    """Build an inference batch whose keys/shapes match a hub-loaded policy config."""
    cfg = policy.config
    batch: dict = {"task": ["pick up the cube"] * batch_size}
    for key, feat in cfg.image_features.items():
        h, w = feat.shape[-2], feat.shape[-1]
        batch[key] = torch.rand(batch_size, 3, h, w)
    if cfg.robot_state_feature is not None:
        batch["observation.state"] = torch.randn(batch_size, cfg.robot_state_feature.shape[0])
    return batch


_CP_ROOT = "lerobot"

# Each tuple: (repo_id, enable_world_model)
_HUB_VARIANTS = [
    (f"{_CP_ROOT}/VLA-JEPA-LIBERO", True),
    (f"{_CP_ROOT}/VLA-JEPA-Pretrain", True),
    (f"{_CP_ROOT}/VLA-JEPA-SimplerEnv", False),
]


@extended_test
@pytest.mark.parametrize("repo_id,enable_world_model", _HUB_VARIANTS)
def test_hub_checkpoint_loads(repo_id: str, enable_world_model: bool) -> None:
    """Policy loads from the converted safetensors checkpoint on the Hub."""
    policy = VLAJEPAPolicy.from_pretrained(repo_id)
    assert policy.config.enable_world_model == enable_world_model
    assert sum(p.numel() for p in policy.parameters()) > 0


@extended_test
@pytest.mark.parametrize("repo_id,enable_world_model", _HUB_VARIANTS)
def test_hub_checkpoint_forward_pass(repo_id: str, enable_world_model: bool) -> None:
    """Policy loaded from hub produces finite losses with a correctly-shaped batch."""
    policy = VLAJEPAPolicy.from_pretrained(repo_id)
    policy.train()

    batch = _make_hub_train_batch(policy)
    loss, logs = policy.forward(batch)
    assert torch.isfinite(loss)
    assert "action_loss" in logs
    if enable_world_model:
        assert "wm_loss" in logs


@extended_test
def test_hub_freeze_qwen_disables_world_model() -> None:
    """freeze_qwen=True (via cli_overrides) freezes qwen and disables the world model."""
    policy = VLAJEPAPolicy.from_pretrained(f"{_CP_ROOT}/VLA-JEPA-LIBERO", cli_overrides=["freeze_qwen=true"])
    assert not policy.config.enable_world_model
    assert policy.model.video_predictor is None
    qwen_params = list(policy.model.qwen.parameters())
    assert all(not p.requires_grad for p in qwen_params)
    assert any(p.requires_grad for p in policy.model.action_model.parameters())


@extended_test
def test_hub_disable_world_model_loads_simpler_env() -> None:
    """SimplerEnv checkpoint (world model disabled) loads cleanly and runs inference."""
    policy = VLAJEPAPolicy.from_pretrained(f"{_CP_ROOT}/VLA-JEPA-SimplerEnv")
    assert not policy.config.enable_world_model
    assert policy.model.video_predictor is None
    assert policy.model.video_encoder is None


@extended_test
def test_hub_libero_inference_shape() -> None:
    """select_action returns the expected shape using the LIBERO hub checkpoint."""
    policy = VLAJEPAPolicy.from_pretrained(f"{_CP_ROOT}/VLA-JEPA-LIBERO")
    policy.eval()
    batch = _make_hub_inference_batch(policy)
    action = policy.select_action(batch)
    assert action.shape[-1] == policy.config.action_dim


# ---------------------------------------------------------------------------
# Postprocessor unnormalization tests
#
# These tests verify that the postprocessor pipeline (clip → unnorm → binarize)
# correctly applies MIN_MAX unnormalization after predict_action_chunk.
# ---------------------------------------------------------------------------


def _make_dataset_stats(action_dim: int = ACTION_DIM) -> dict:
    """Returns sample dataset_stats with a simple [i, i+10] range per action dim."""
    from lerobot.utils.constants import ACTION

    return {
        ACTION: {
            "min": torch.tensor([float(i) for i in range(action_dim)], dtype=torch.float32),
            "max": torch.tensor([float(i) + 10.0 for i in range(action_dim)], dtype=torch.float32),
        }
    }


@torch.no_grad()
def test_postprocessor_unnormalizes_actions(patch_vla_jepa_external_models: None) -> None:
    """UnnormalizerProcessorStep with MIN_MAX produces the correct inverse of MIN_MAX normalization."""
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.processor import UnnormalizerProcessorStep
    from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
    from lerobot.utils.constants import ACTION

    dataset_stats = _make_dataset_stats()

    rng = np.random.default_rng(7)
    actions_np = rng.uniform(-1.0, 1.0, (2, ACTION_HORIZON, ACTION_DIM)).astype(np.float32)

    a_min = dataset_stats[ACTION]["min"].numpy()
    a_max = dataset_stats[ACTION]["max"].numpy()
    expected = (actions_np + 1.0) / 2.0 * (a_max - a_min) + a_min

    features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))}
    unnorm_step = UnnormalizerProcessorStep(
        features=features,
        norm_map={FeatureType.ACTION: NormalizationMode.MIN_MAX},
        stats=dataset_stats,
    )

    actions_tensor = torch.from_numpy(actions_np)
    transition = policy_action_to_transition(actions_tensor)
    result = transition_to_policy_action(unnorm_step(transition)).numpy()

    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)


@torch.no_grad()
def test_postprocessor_clip_clamps_before_unnorm(patch_vla_jepa_external_models: None) -> None:
    """ClipActionsProcessorStep clamps to [-1, 1] before unnormalization."""
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.policies.vla_jepa.processor_vla_jepa import ClipActionsProcessorStep
    from lerobot.processor import UnnormalizerProcessorStep
    from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
    from lerobot.utils.constants import ACTION

    dataset_stats = _make_dataset_stats()
    a_min = dataset_stats[ACTION]["min"].numpy()
    a_max = dataset_stats[ACTION]["max"].numpy()

    # Deliberately out-of-range inputs
    actions_np = np.array([[[2.0] * ACTION_DIM, [-3.0] * ACTION_DIM]], dtype=np.float32)
    clipped = np.clip(actions_np, -1.0, 1.0)
    expected = (clipped + 1.0) / 2.0 * (a_max - a_min) + a_min

    features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))}
    clip_step = ClipActionsProcessorStep()
    unnorm_step = UnnormalizerProcessorStep(
        features=features,
        norm_map={FeatureType.ACTION: NormalizationMode.MIN_MAX},
        stats=dataset_stats,
    )

    transition = policy_action_to_transition(torch.from_numpy(actions_np))
    transition = clip_step(transition)
    result = transition_to_policy_action(unnorm_step(transition)).numpy()

    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)


@torch.no_grad()
def test_postprocessor_applied_after_predict_action_chunk(
    patch_vla_jepa_external_models: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """predict_action_chunk returns raw actions; the postprocessor applies unnormalization.

    Verifies the split: predict_action_chunk returns normalized actions, and calling the
    postprocessor on them produces the correctly unnormalized result.
    """
    from lerobot.policies.vla_jepa.processor_vla_jepa import make_vla_jepa_pre_post_processors

    raw_actions = torch.zeros((BATCH_SIZE, ACTION_HORIZON, ACTION_DIM), dtype=torch.float32)

    cfg = make_config()
    cfg.clip_normalized_actions = False
    cfg.binarize_gripper_action = False
    policy = VLAJEPAPolicy(cfg)
    policy.eval()
    monkeypatch.setattr(policy.model, "predict_action", lambda *a, **kw: raw_actions.clone())

    dataset_stats = _make_dataset_stats()
    _, postprocessor = make_vla_jepa_pre_post_processors(cfg, dataset_stats)

    batch = make_inference_batch()
    chunk = policy.predict_action_chunk(batch)

    # predict_action_chunk returns raw (normalized) actions
    assert torch.allclose(chunk, torch.zeros_like(chunk), atol=1e-6), (
        "predict_action_chunk should return raw actions without unnormalization applied."
    )

    # Postprocessor applies unnormalization: 0 → (0+1)/2 * (max-min) + min = 5 + i
    unnormed = postprocessor(chunk)
    from lerobot.utils.constants import ACTION

    a_min = dataset_stats[ACTION]["min"].numpy()
    a_max = dataset_stats[ACTION]["max"].numpy()
    expected_first = 0.5 * (0.0 + 1.0) * (a_max[0] - a_min[0]) + a_min[0]
    assert unnormed[0, 0, 0].item() == pytest.approx(expected_first, abs=1e-5)


# ---------------------------------------------------------------------------
# World-model view adjustment (padding / trimming) tests
# ---------------------------------------------------------------------------


_MULTIVIEW_NUM_FRAMES = 4  # must be >= 2 * jepa_tubelet_size (=2) for world-model tests


def _make_multiview_config(num_views: int, jepa_tubelet_size: int = 2) -> VLAJEPAConfig:
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

    config = VLAJEPAConfig(
        input_features={
            **{
                f"{OBS_IMAGES}.cam{i}": PolicyFeature(
                    type=FeatureType.VISUAL, shape=(3, IMAGE_SIZE, IMAGE_SIZE)
                )
                for i in range(num_views)
            },
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
        device="cpu",
        chunk_size=ACTION_HORIZON,
        n_action_steps=N_ACTION_STEPS,
        action_dim=ACTION_DIM,
        state_dim=STATE_DIM,
        num_video_frames=_MULTIVIEW_NUM_FRAMES,
        num_action_tokens_per_timestep=2,
        num_embodied_action_tokens_per_instruction=3,
        num_inference_timesteps=2,
        action_hidden_size=QWEN_HIDDEN_SIZE,
        action_model_type="DiT-test",
        action_num_layers=1,
        predictor_depth=1,
        predictor_num_heads=2,
        predictor_mlp_ratio=2.0,
        jepa_tubelet_size=jepa_tubelet_size,
    )
    config.validate_features()
    return config


def _make_multiview_train_batch(num_views: int, batch_size: int = BATCH_SIZE) -> dict:
    from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

    batch = {
        f"{OBS_IMAGES}.cam{i}": torch.rand(batch_size, _MULTIVIEW_NUM_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE)
        for i in range(num_views)
    }
    batch[OBS_STATE] = torch.randn(batch_size, 1, STATE_DIM)
    batch[ACTION] = torch.randn(batch_size, ACTION_HORIZON, ACTION_DIM)
    batch["task"] = ["pick up the cube"] * batch_size
    return batch


@pytest.mark.parametrize(
    "num_views",
    [
        1,  # fewer views than jepa_tubelet_size → first view duplicated
        2,  # exact match → unchanged
        3,  # more views than jepa_tubelet_size → trimmed to first two
    ],
)
def test_training_forward_world_model_view_adjustment(
    patch_vla_jepa_external_models: None,
    num_views: int,
) -> None:
    """World-model view padding/trimming must not break the training forward pass."""
    set_seed_all(42)
    policy = VLAJEPAPolicy(_make_multiview_config(num_views=num_views, jepa_tubelet_size=2))
    policy.train()
    loss, logs = policy.forward(_make_multiview_train_batch(num_views=num_views))
    assert torch.isfinite(loss)
    assert logs["wm_loss"] >= 0


def test_single_view_is_duplicated_for_world_model(patch_vla_jepa_external_models: None) -> None:
    """With one dataset view and jepa_tubelet_size=2, the view must be duplicated before encoding."""
    set_seed_all(42)
    policy = VLAJEPAPolicy(_make_multiview_config(num_views=1, jepa_tubelet_size=2))
    policy.train()

    captured_videos: list = []
    original_processor = policy.model.video_processor

    class _CapturingProcessor:
        def __call__(self, videos: list, return_tensors: str, **kwargs) -> dict:
            captured_videos.extend(videos)
            return original_processor(videos=videos, return_tensors=return_tensors, **kwargs)

    policy.model.video_processor = _CapturingProcessor()
    policy.forward(_make_multiview_train_batch(num_views=1))

    # reshape is batch-major: (b0v0, b0v1, b1v0, b1v1, …)
    assert len(captured_videos) == BATCH_SIZE * 2
    for i in range(BATCH_SIZE):
        np.testing.assert_array_equal(captured_videos[2 * i], captured_videos[2 * i + 1])


def test_excess_views_trimmed_for_world_model(patch_vla_jepa_external_models: None) -> None:
    """With three dataset views and jepa_tubelet_size=2, only the first two views reach the encoder."""
    set_seed_all(42)
    policy = VLAJEPAPolicy(_make_multiview_config(num_views=3, jepa_tubelet_size=2))
    policy.train()

    captured_videos: list = []
    original_processor = policy.model.video_processor

    class _CapturingProcessor:
        def __call__(self, videos: list, return_tensors: str, **kwargs) -> dict:
            captured_videos.extend(videos)
            return original_processor(videos=videos, return_tensors=return_tensors, **kwargs)

    policy.model.video_processor = _CapturingProcessor()
    policy.forward(_make_multiview_train_batch(num_views=3))

    # Only B*2 items must reach the encoder, not B*3.
    assert len(captured_videos) == BATCH_SIZE * 2


# ---------------------------------------------------------------------------
# Causal world-model context (#4153): the default single shared V-JEPA2 pass lets
# bidirectional attention leak future frames into the predictor's context input.
# ---------------------------------------------------------------------------


class _LeakyVideoEncoder(torch.nn.Module):
    """Stand-in for V-JEPA2's bidirectional attention: every position returned by a call pools
    over *all* frames passed to that call, so a single shared pass leaks future frames into every
    position (the bug in #4153). A prefix-only call is blind to frames it was never given."""

    def __init__(self, tubelet_size: int = 1) -> None:
        super().__init__()
        self.config = SimpleNamespace(tubelet_size=tubelet_size)

    def get_vision_features(self, pixel_values_videos: Tensor) -> Tensor:
        batch_size, num_frames = pixel_values_videos.shape[:2]
        pooled = pixel_values_videos.float().mean(dim=(2, 3, 4))  # [B, T]
        leaked = pooled.mean(dim=1, keepdim=True).expand(batch_size, num_frames)  # every position sees all T
        return leaked.unsqueeze(-1)  # [B, T, 1]


def test_causal_video_embeddings_blind_to_future_frames(patch_vla_jepa_external_models: None) -> None:
    """Regression test for #4153.

    Perturbing only the last (future) frame must not change the causally-encoded context
    positions, even though it changes those same positions under the legacy shared pass.
    """
    set_seed_all(42)
    policy = VLAJEPAPolicy(make_config())
    policy.model.video_encoder = _LeakyVideoEncoder(tubelet_size=1)

    num_frames = 4
    video_pixels = torch.rand(1, num_frames, 3, IMAGE_SIZE, IMAGE_SIZE)  # [B*V, T, C, H, W]
    perturbed = video_pixels.clone()
    perturbed[:, -1] = torch.rand_like(perturbed[:, -1])  # only the future-most frame changes

    # Bug: a single shared pass over the full clip leaks the future perturbation into every position.
    legacy = policy.model.video_encoder.get_vision_features(pixel_values_videos=video_pixels)
    legacy_perturbed = policy.model.video_encoder.get_vision_features(pixel_values_videos=perturbed)
    assert not torch.allclose(legacy[:, :-1], legacy_perturbed[:, :-1])

    # Fix: causal per-position prefix encoding of the context positions is blind to later frames.
    causal = policy.model._causal_video_embeddings(video_pixels, tubelet_size=1, num_positions=num_frames - 1)
    causal_perturbed = policy.model._causal_video_embeddings(
        perturbed, tubelet_size=1, num_positions=num_frames - 1
    )
    assert torch.allclose(causal, causal_perturbed)

    # Positive control: a past-frame perturbation must change the causal embeddings.
    # Without this, a degenerate _causal_video_embeddings that ignored its input
    # (e.g. returning zeros) would pass the invariance assert above.
    perturbed_past = video_pixels.clone()
    perturbed_past[:, 0] = torch.rand_like(perturbed_past[:, 0])
    causal_past = policy.model._causal_video_embeddings(
        perturbed_past, tubelet_size=1, num_positions=num_frames - 1
    )
    assert not torch.allclose(causal, causal_past)


def test_world_model_loss_causal_context_calls_encoder_per_context_position(
    patch_vla_jepa_external_models: None,
) -> None:
    """Enabling `causal_world_model_context` must recompute `input_states` with `t_enc_ctx` extra
    encoder calls (one prefix pass per context position) instead of slicing the single shared pass,
    and the training forward pass must keep working end to end."""
    set_seed_all(42)
    config = make_config()
    config.causal_world_model_context = True
    policy = VLAJEPAPolicy(config)
    policy.train()

    call_count = 0
    original_get_vision_features = policy.model.video_encoder.get_vision_features

    def _counting_get_vision_features(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return original_get_vision_features(*args, **kwargs)

    policy.model.video_encoder.get_vision_features = _counting_get_vision_features

    loss, logs = policy.forward(make_train_batch())

    tubelet_size = policy.model.video_encoder.config.tubelet_size
    t_enc_total = config.num_video_frames // tubelet_size
    t_enc_ctx = t_enc_total - 1
    # 1 shared pass (for gt_states) + 1 causal prefix pass per context position.
    assert call_count == 1 + t_enc_ctx
    assert torch.isfinite(loss)
    assert logs["wm_loss"] >= 0


def test_world_model_loss_feeds_causal_context_to_predictor(
    patch_vla_jepa_external_models: None,
) -> None:
    """The flag must change what actually reaches the predictor, not just how many encoder
    calls happen. Uses a leaky encoder so the legacy slice would be detectably variant
    to a future-only perturbation."""
    from conftest import _FakeVideoEncoder
    from lerobot.utils.constants import OBS_IMAGES

    class _LeakyFakeVideoEncoder(_FakeVideoEncoder):
        def get_vision_features(self, pixel_values_videos: Tensor) -> Tensor:
            local = super().get_vision_features(pixel_values_videos)
            return local.mean(dim=1, keepdim=True).expand_as(local)  # every position sees all frames

    set_seed_all(42)
    config = make_config()
    config.causal_world_model_context = True
    policy = VLAJEPAPolicy(config)
    policy.train()
    policy.model.video_encoder = _LeakyFakeVideoEncoder()

    captured: list[Tensor] = []
    policy.model.video_predictor.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach().clone())
    )

    video_key = f"{OBS_IMAGES}.laptop"
    batch = make_train_batch()
    perturbed = deepcopy(batch)
    perturbed[video_key][:, -1] = torch.rand_like(perturbed[video_key][:, -1])

    policy.forward(batch)
    policy.forward(perturbed)
    assert len(captured) == 2
    # Future-only perturbation: the context reaching the predictor must be unchanged.
    assert torch.allclose(captured[0], captured[1])

    # Positive control: a past-frame perturbation must reach the predictor's context.
    perturbed_past = deepcopy(batch)
    perturbed_past[video_key][:, 0] = torch.rand_like(perturbed_past[video_key][:, 0])
    policy.forward(perturbed_past)
    assert not torch.allclose(captured[0], captured[2])


# ---------------------------------------------------------------------------
# Multi-view merge alignment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("causal_context", [False, True])
def test_world_model_view_merge_keeps_each_sample_with_its_own_views(
    patch_vla_jepa_external_models: None,
    causal_context: bool,
) -> None:
    """The [B*V, N, H] -> [B, N, V*H] merge must not mix features across samples.

    `videos.reshape(b * v, ...)` flattens (B, V) row-major, i.e. view-fastest, so a
    `torch.cat(torch.chunk(x, chunks=v, dim=0), dim=2)` merge (which assumes view-slowest)
    pairs one sample's camera with a different sample's camera. Both orderings are
    shape-valid, and both are correct when B == 1 or V == 1, so only values expose it.

    Both the shared-pass and the `causal_world_model_context` (#4381) branch merge views, so
    both are parametrized here: they must agree on the ordering.

    Asserts on what `_world_model_loss` actually hands the predictor, by spying on it.
    """
    config = make_config(num_video_frames=2)
    config.jepa_tubelet_size = 1
    config.world_model_num_views = 3
    config.enable_world_model = True
    config.causal_world_model_context = causal_context
    model = VLAJEPAModel(config)

    b, v = 2, 3
    hidden = model.video_encoder.config.hidden_size

    # The fake encoder derives features from each clip's pixel mean, so a constant-valued
    # clip per (sample, view) tags its own features: value == sample * 10 + view.
    videos = torch.zeros(b, v, config.num_video_frames, 3, 16, 16)
    for sample in range(b):
        for view in range(v):
            videos[sample, view] = sample * 10 + view

    seen: dict[str, torch.Tensor] = {}

    class _SpyPredictor(nn.Module):
        def forward(self, frame_tokens: torch.Tensor, action_tokens: torch.Tensor) -> torch.Tensor:
            seen["frame_tokens"] = frame_tokens.detach().clone()
            return torch.zeros_like(frame_tokens)

    model.video_predictor = _SpyPredictor()

    action_tokens = torch.zeros(b, config.num_action_tokens_per_timestep, 8)
    model._world_model_loss(videos, action_tokens)

    frame_tokens = seen["frame_tokens"]
    assert frame_tokens.shape[0] == b
    assert frame_tokens.shape[-1] == v * hidden
    for sample in range(b):
        blocks = [frame_tokens[sample, 0, view * hidden].item() for view in range(v)]
        assert blocks == [sample * 10 + view for view in range(v)], (
            f"sample {sample} received views from other samples: {blocks}"
        )
