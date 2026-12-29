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
"""EgoCraft processors.

The preprocessor packs the raw state and action onto the 52-d head-frame canvas and
quantile-normalizes them with canvas statistics.

Per arm the canvas holds 26 slots: end-effector xyz and rotation vector in the head-camera
frame (6), then up to 20 effector joints. Left arm is ``[0, 26)``, right arm ``[26, 52)``.
Actions are deltas of the end-effector pose relative to the current state; effectors stay
absolute. Steps past the episode end (``action_is_pad``) hold the pose (zero delta). Those statistics are part of the saved
processor, so a checkpoint carries everything inference needs. The postprocessor maps the
predicted canvas actions back to canvas units.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

from lerobot.configs import FeatureType, NormalizationMode, PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import EnvTransition, TransitionKey
from lerobot.processor import (
    NormalizerProcessorStep,
    PolicyAction,
    PolicyActionProcessorStep,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    UnnormalizerProcessorStep,
    make_default_policy_processor_steps,
    make_policy_processor_pipelines,
)
from lerobot.processor.normalize_processor import _NormalizationMixin
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.import_utils import _scipy_available, require_package

from .configuration_ego_craft import ARM_DIM, CANVAS_DIM, POSE_DIM, EgoCraftConfig, effector_dim

if TYPE_CHECKING or _scipy_available:
    from scipy.spatial.transform import Rotation
else:
    Rotation = None

_RELATIVE_SLICES = (slice(0, POSE_DIM), slice(ARM_DIM, ARM_DIM + POSE_DIM))
_G2_URDF = Path(__file__).resolve().parent / "assets" / "G2_t2_crsB.urdf"

# Fields (in this order) taken from the LeRobot `field_descriptions` of G2 datasets.
_G2_STATE_FIELDS = (
    "state/joint/position",
    "state/left_effector/position",
    "state/right_effector/position",
    "state/head/position",
    "state/waist/position",
    "state/end/wrench",
    "state/end/arm_position",
    "state/end/arm_orientation",
)
_G2_ACTION_FIELDS = (
    "action/joint/position",
    "action/left_effector/position",
    "action/right_effector/position",
    "action/head/position",
    "action/waist/position",
    "action/robot/velocity",
    "action/end/position",
    "action/end/orientation",
)


def g2_reindex(features: dict[str, Any]) -> tuple[list[int], list[int]]:
    """State and action indices that put a G2 dataset into the adapter's field order."""
    state = features["observation.state"].get("field_descriptions") or {}
    action = features["action"].get("field_descriptions") or {}
    if not state or not action:
        raise ValueError("G2 datasets need `field_descriptions` on observation.state and action.")
    state_indices = [i for name in _G2_STATE_FIELDS for i in state.get(name, {}).get("indices", [])]
    action_indices = [i for name in _G2_ACTION_FIELDS for i in action.get(name, {}).get("indices", [])]
    return state_indices, action_indices


def _pose(position: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    pose[:3, 3] = position
    return pose


class G2Kinematics:
    """Arm-base and head-camera poses of the G2 robot from its waist and head joints."""

    def __init__(self, urdf_file: Path = _G2_URDF):
        require_package("pin", extra="egocraft", import_name="pinocchio")
        import pinocchio

        self._pin = pinocchio
        self._model = pinocchio.buildModelFromUrdf(str(urdf_file))
        self._data = self._model.createData()

    def base_frames(self, head_joints: np.ndarray, waist_joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = self._pin.neutral(self._model)
        q[:5] = waist_joints
        q[5:8] = head_joints
        self._pin.forwardKinematics(self._model, self._data, q)
        self._pin.updateFramePlacements(self._model, self._data)

        def frame(name: str) -> np.ndarray:
            placement = self._data.oMf[self._model.getFrameId(name)]
            out = np.eye(4)
            out[:3, :3] = placement.rotation
            out[:3, 3] = placement.translation
            return out

        return frame("arm_base_link"), frame("head_link3")


@functools.cache
def _g2_kinematics() -> G2Kinematics:
    return G2Kinematics()


def pack_g2(
    state: np.ndarray, actions: np.ndarray | None, action_is_pad: np.ndarray | None, num_effectors: int
) -> tuple[np.ndarray, np.ndarray | None]:
    """Pack a reindexed G2 sample (gripper or Wuji hand) into head-frame canvas vectors."""
    state = np.asarray(state)
    if state.shape[0] not in (48 + 2 * num_effectors, 60 + 2 * num_effectors):
        raise ValueError(f"Unexpected G2 state width {state.shape[0]} for {num_effectors} effectors per arm.")
    kinematics = _g2_kinematics()
    head_start = 14 + 2 * num_effectors
    waist_start = head_start + 3
    state_arm_base, state_head = kinematics.base_frames(
        state[head_start:waist_start], state[waist_start : waist_start + 5]
    )
    head_base = np.linalg.inv(state_head)
    eef_pos, eef_quat = state[-14:-8], state[-8:]
    current = [
        head_base @ state_arm_base @ _pose(eef_pos[:3], eef_quat[:4]),
        head_base @ state_arm_base @ _pose(eef_pos[3:], eef_quat[4:]),
    ]
    effectors = (state[14 : 14 + num_effectors], state[14 + num_effectors : 14 + 2 * num_effectors])
    packed_state = np.zeros(CANVAS_DIM, dtype=np.float32)
    for side, pose, effector in zip((0, ARM_DIM), current, effectors, strict=True):
        packed_state[side : side + 3] = pose[:3, 3]
        packed_state[side + 3 : side + 6] = Rotation.from_matrix(pose[:3, :3]).as_rotvec()
        packed_state[side + 6 : side + 6 + num_effectors] = effector
    if actions is None:
        return packed_state, None

    actions = np.asarray(actions)
    if actions.shape[1] != 42 + 2 * num_effectors:
        raise ValueError(
            f"Unexpected G2 action width {actions.shape[1]} for {num_effectors} effectors per arm."
        )
    packed_actions = np.zeros((len(actions), CANVAS_DIM), dtype=np.float32)
    for t, row in enumerate(actions):
        arm_base_t, _ = kinematics.base_frames(
            row[head_start:waist_start], row[waist_start : waist_start + 5]
        )
        future = [
            head_base @ arm_base_t @ _pose(row[-14:-11], row[-8:-4]),
            head_base @ arm_base_t @ _pose(row[-11:-8], row[-4:]),
        ]
        row_effectors = (row[14 : 14 + num_effectors], row[14 + num_effectors : 14 + 2 * num_effectors])
        for side, now, target, effector in zip((0, ARM_DIM), current, future, row_effectors, strict=True):
            packed_actions[t, side : side + 3] = target[:3, 3] - now[:3, 3]
            packed_actions[t, side + 3 : side + 6] = Rotation.from_matrix(
                target[:3, :3] @ now[:3, :3].T
            ).as_rotvec()
            packed_actions[t, side + 6 : side + 6 + num_effectors] = effector
    _hold_pose_on_pad(packed_actions, action_is_pad)
    return packed_state, packed_actions


# RoboTwin (Aloha) stores 14 joints, then per arm xyz + rotvec in the head frame, then the
# two grippers at joint slots 6 and 13.
_ROBOTWIN_EEF = [*range(14, 20), 6, *range(20, 26), 13]
_ROBOTWIN_SLOTS = [*range(POSE_DIM + 1), *range(ARM_DIM, ARM_DIM + POSE_DIM + 1)]


def _robotwin_eef(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.shape[-1] != 26 or not np.isfinite(values).all():
        raise ValueError(
            f"Expected 26 finite RoboTwin joint and head-frame EEF channels, got {values.shape}."
        )
    return values[..., _ROBOTWIN_EEF]


def _robotwin_canvas(values: np.ndarray) -> np.ndarray:
    packed = np.zeros((*values.shape[:-1], CANVAS_DIM), dtype=np.float32)
    packed[..., _ROBOTWIN_SLOTS] = values
    return packed


def pack_robotwin(
    state: np.ndarray, actions: np.ndarray | None, action_is_pad: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Pack RoboTwin's recorded head-frame EEF (absolute poses) into canvas vectors."""
    current = _robotwin_eef(state)
    if actions is None:
        return _robotwin_canvas(current), None
    targets = _robotwin_eef(actions)
    deltas = np.array(targets, dtype=np.float32, copy=True)
    for start in (0, POSE_DIM + 1):
        deltas[..., start : start + 3] -= current[..., start : start + 3]
        now, future = np.broadcast_arrays(
            current[..., start + 3 : start + 6], targets[..., start + 3 : start + 6]
        )
        relative = (
            Rotation.from_rotvec(future.reshape(-1, 3)) * Rotation.from_rotvec(now.reshape(-1, 3)).inv()
        )
        deltas[..., start + 3 : start + 6] = relative.as_rotvec().reshape(future.shape)
    packed_actions = _robotwin_canvas(deltas)
    _hold_pose_on_pad(packed_actions, action_is_pad)
    return _robotwin_canvas(current), packed_actions


def _rot6d_to_rotvec(basis: np.ndarray) -> np.ndarray:
    """Gram-Schmidt the first two rotation-matrix columns, then convert to a rotation vector."""
    x, y = basis[..., :3], basis[..., 3:]
    x = x / np.linalg.norm(x, axis=-1, keepdims=True)
    y = y - np.sum(x * y, axis=-1, keepdims=True) * x
    y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    matrix = np.stack([x, y, np.cross(x, y)], axis=-1)
    return Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_rotvec().reshape(*basis.shape[:-1], 3)


def _quat_to_rotvec(quaternion: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(quaternion.reshape(-1, 4)).as_rotvec().reshape(*quaternion.shape[:-1], 3)


def robocasa_state(state: np.ndarray) -> np.ndarray:
    """RoboCasa365 state on the canvas.

    Accepts the 19-d training layout (eef xyz, eef rot6d, gripper opening, base xyz, base rot6d)
    or the 16-d LeRobot env layout (base xyz, base quat, eef xyz, eef quat, two finger joints).
    """
    state = np.asarray(state, dtype=np.float32)
    packed = np.zeros((*state.shape[:-1], CANVAS_DIM), dtype=np.float32)
    if state.shape[-1] == 19:
        packed[..., 0:3], packed[..., 3:6] = state[..., 0:3], _rot6d_to_rotvec(state[..., 3:9])
        packed[..., 6] = state[..., 9]
        packed[..., 46:49], packed[..., 49:52] = state[..., 10:13], _rot6d_to_rotvec(state[..., 13:19])
    elif state.shape[-1] == 16:
        packed[..., 0:3], packed[..., 3:6] = state[..., 7:10], _quat_to_rotvec(state[..., 10:14])
        # Finger separation mapped to the [-1, 1] gripper opening of the training data.
        packed[..., 6] = np.clip(2.0 * (state[..., 14] - state[..., 15]) / 0.1 - 1.0, -1.0, 1.0)
        packed[..., 46:49], packed[..., 49:52] = state[..., 0:3], _quat_to_rotvec(state[..., 3:7])
    else:
        raise ValueError(f"Expected a 19-d or 16-d RoboCasa365 state, got {state.shape[-1]}.")
    return packed


def robocasa_actions(actions: np.ndarray) -> np.ndarray:
    """RoboCasa365 controller commands on the canvas.

    Accepts the 15-d training layout (eef delta xyz, rot6d, gripper opening, base motion,
    control mode) or the 12-d LeRobot env layout (base motion, control mode, eef delta xyz,
    eef delta rotation vector, gripper close).
    """
    actions = np.asarray(actions, dtype=np.float32)
    packed = np.zeros((*actions.shape[:-1], CANVAS_DIM), dtype=np.float32)
    if actions.shape[-1] == 15:
        packed[..., 0:3], packed[..., 3:6] = actions[..., 0:3], _rot6d_to_rotvec(actions[..., 3:9])
        packed[..., 6] = actions[..., 9]
        packed[..., 46:51] = actions[..., 10:15]
    elif actions.shape[-1] == 12:
        packed[..., 0:6], packed[..., 6] = actions[..., 5:11], -actions[..., 11]
        packed[..., 46:51] = actions[..., 0:5]
    else:
        raise ValueError(f"Expected a 15-d or 12-d RoboCasa365 action, got {actions.shape[-1]}.")
    return packed


def robocasa_env_actions(packed: np.ndarray, base_mode_gate: bool = False) -> np.ndarray:
    """Canvas actions to the 12-d LeRobot RoboCasa env command, discretizing gripper and mode."""
    packed = np.asarray(packed, dtype=np.float32)
    out = np.empty((*packed.shape[:-1], 12), dtype=np.float32)
    mode = np.where(packed[..., 50] >= 0.5, 1.0, -1.0)
    out[..., 0:4] = packed[..., 46:50]
    if base_mode_gate:
        out[..., 0:3] = np.where((mode < 0)[..., None], 0.0, out[..., 0:3])
    out[..., 4] = mode
    out[..., 5:11] = np.clip(packed[..., 0:6], -1.0, 1.0)
    out[..., 11] = np.where(-packed[..., 6] >= 0.5, 1.0, -1.0)
    return out


def pack_robocasa(
    state: np.ndarray, actions: np.ndarray | None, action_is_pad: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Pack RoboCasa365 absolute commands; ``action_is_pad`` steps stop the arm and the base."""
    if actions is None:
        return robocasa_state(state), None
    packed_actions = robocasa_actions(actions)
    if action_is_pad is not None:
        pad = np.asarray(action_is_pad, dtype=bool).reshape(-1)
        packed_actions[pad, 0:6] = 0
        packed_actions[pad, 46:50] = 0
    return robocasa_state(state), packed_actions


def _hold_pose_on_pad(actions: np.ndarray, action_is_pad: np.ndarray | None) -> None:
    if action_is_pad is None:
        return
    pad = np.asarray(action_is_pad, dtype=bool).reshape(-1)
    if pad.shape[0] != actions.shape[0]:
        raise ValueError(f"action_is_pad length {pad.shape[0]} != action horizon {actions.shape[0]}.")
    for relative in _RELATIVE_SLICES:
        actions[pad, relative] = 0


def pack_sample(
    embodiment: str,
    state: np.ndarray,
    actions: np.ndarray | None,
    action_is_pad: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    if embodiment == "omx":
        # Native absolute joint targets. LeRobot repeats the final target at episode boundaries.
        def pack_joints(values):
            values = np.asarray(values, dtype=np.float32)
            if values.shape[-1] != 6:
                raise ValueError("OMX requires six joints")
            canvas = np.zeros((*values.shape[:-1], CANVAS_DIM), dtype=np.float32)
            canvas[..., :6] = values
            return canvas

        return pack_joints(state), None if actions is None else pack_joints(actions)
    if embodiment == "robotwin":
        return pack_robotwin(state, actions, action_is_pad)
    if embodiment == "robocasa365":
        return pack_robocasa(state, actions, action_is_pad)
    if embodiment == "gr1":
        # The open-sourced GR1 checkpoint expects canvas vectors; packing from the
        # native 30/33-d EEF layout stays in the dataset / serving adapters.
        state = np.asarray(state, dtype=np.float32)
        if state.shape[-1] != CANVAS_DIM:
            raise ValueError(f"Expected a 52-d GR1 canvas state, got {state.shape[-1]}.")
        if actions is None:
            return state, None
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape[-1] != CANVAS_DIM:
            raise ValueError(f"Expected 52-d GR1 canvas actions, got {actions.shape[-1]}.")
        if action_is_pad is not None:
            pad = np.asarray(action_is_pad, dtype=bool).reshape(-1)
            actions = np.array(actions, copy=True)
            actions[pad, 0:6] = 0
            actions[pad, 26:32] = 0
        return state, actions
    return pack_g2(state, actions, action_is_pad, effector_dim(embodiment))


_QUANTILE_EPS = 1e-6


@ProcessorStepRegistry.register(name="egocraft_pack_processor")
@dataclass
class EgoCraftPackProcessorStep(ProcessorStep):
    """Pack ``observation.state`` and ``action`` onto the 52-d head-frame canvas.

    G2 datasets are first reordered with ``state_indices`` / ``action_indices`` (taken from the
    dataset ``field_descriptions``). Actions become end-effector deltas from the current state;
    ``action_is_pad`` steps hold the pose.
    """

    embodiment: str = "gripper"
    state_indices: list[int] | None = None
    action_indices: list[int] | None = None

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()
        observation = dict(transition.get(TransitionKey.OBSERVATION) or {})
        state = observation.get(OBS_STATE)
        if state is None:
            raise ValueError("EgoCraft needs observation.state.")
        action = transition.get(TransitionKey.ACTION)
        complementary = transition.get(TransitionKey.COMPLEMENTARY_DATA) or {}
        action_is_pad = complementary.get(f"{ACTION}_is_pad")

        states = _to_numpy(state)
        actions = _to_numpy(action) if isinstance(action, Tensor) else None
        pads = _to_numpy(action_is_pad) if action_is_pad is not None and actions is not None else None
        if self.state_indices is not None:
            states = states[..., self.state_indices]
        if actions is not None and self.action_indices is not None:
            actions = actions[..., self.action_indices]

        packed_states, packed_actions = [], []
        for index in range(states.shape[0]):
            packed_state, packed_action = pack_sample(
                self.embodiment,
                states[index],
                None if actions is None else actions[index],
                None if pads is None else pads[index],
            )
            packed_states.append(packed_state)
            packed_actions.append(packed_action)

        observation[OBS_STATE] = torch.from_numpy(np.stack(packed_states)).to(device=state.device)
        transition[TransitionKey.OBSERVATION] = observation
        if isinstance(action, Tensor):
            transition[TransitionKey.ACTION] = torch.from_numpy(np.stack(packed_actions)).to(
                device=action.device
            )
        return transition

    def get_config(self) -> dict[str, Any]:
        return {
            "embodiment": self.embodiment,
            "state_indices": self.state_indices,
            "action_indices": self.action_indices,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        for feature_type, key in (
            (PipelineFeatureType.OBSERVATION, OBS_STATE),
            (PipelineFeatureType.ACTION, ACTION),
        ):
            feature = features.get(feature_type, {}).get(key)
            if feature is not None:
                features[feature_type][key] = PolicyFeature(type=feature.type, shape=(CANVAS_DIM,))
        return features


@ProcessorStepRegistry.register(name="egocraft_omx_action_processor")
@dataclass
class EgoCraftOMXActionProcessorStep(PolicyActionProcessorStep):
    skip_if_missing = True

    def action(self, action: PolicyAction) -> PolicyAction:
        return action[..., :6]

    def transform_features(self, features):
        feature = features.get(PipelineFeatureType.ACTION, {}).get(ACTION)
        if feature is not None:
            features[PipelineFeatureType.ACTION][ACTION] = PolicyFeature(type=feature.type, shape=(6,))
        return features


@ProcessorStepRegistry.register(name="egocraft_robocasa_action_processor")
@dataclass
class EgoCraftRoboCasaActionProcessorStep(PolicyActionProcessorStep):
    """Map unnormalized canvas actions to the 12-d command of the LeRobot RoboCasa env."""

    skip_if_missing = True

    base_mode_gate: bool = False

    def action(self, action: PolicyAction) -> PolicyAction:
        commands = robocasa_env_actions(_to_numpy(action.float()), self.base_mode_gate)
        return torch.from_numpy(commands).to(device=action.device)

    def get_config(self) -> dict[str, Any]:
        return {"base_mode_gate": self.base_mode_gate}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        feature = features.get(PipelineFeatureType.ACTION, {}).get(ACTION)
        if feature is not None:
            features[PipelineFeatureType.ACTION][ACTION] = PolicyFeature(type=feature.type, shape=(12,))
        return features


class _ClippedQuantileMixin(_NormalizationMixin):
    """Quantile normalization to ``[-1, 1]`` with the span widened by ``eps`` and the output clipped."""

    def _apply_transform(
        self, tensor: Tensor, key: str, feature_type: FeatureType, *, inverse: bool = False
    ) -> Tensor:
        if self.norm_map.get(feature_type) != NormalizationMode.QUANTILES or key not in self._tensor_stats:
            return super()._apply_transform(tensor, key, feature_type, inverse=inverse)
        stats = self._tensor_stats[key]
        q01 = stats["q01"].to(device=tensor.device, dtype=tensor.dtype)
        q99 = stats["q99"].to(device=tensor.device, dtype=tensor.dtype)
        span = q99 - q01 + self.eps
        if inverse:
            return (tensor + 1.0) / 2.0 * span + q01
        return ((tensor - q01) / span * 2.0 - 1.0).clamp(-1.0, 1.0)


@ProcessorStepRegistry.register(name="egocraft_normalizer_processor")
@dataclass
class EgoCraftNormalizerProcessorStep(_ClippedQuantileMixin, NormalizerProcessorStep):
    eps: float = _QUANTILE_EPS


@ProcessorStepRegistry.register(name="egocraft_unnormalizer_processor")
@dataclass
class EgoCraftUnnormalizerProcessorStep(_ClippedQuantileMixin, UnnormalizerProcessorStep):
    eps: float = _QUANTILE_EPS


def load_canvas_stats(path: str | Path) -> dict[str, dict[str, list[float]]]:
    """Read ``norm_stats.json`` (``{"norm_stats": {"state": ..., "actions": ...}}``) as LeRobot stats."""
    path = Path(path)
    if path.is_dir():
        path = path / "norm_stats.json"
    stats = json.loads(path.read_text())["norm_stats"]
    canvas = {OBS_STATE: stats["state"], ACTION: stats["actions"]}
    names = ("q01", "q99") if "q01" in canvas[ACTION] else ("mean", "std")
    for key, entry in canvas.items():
        for name in names:
            if len(entry.get(name) or []) != CANVAS_DIM:
                raise ValueError(f"{path}: {key}.{name} must have {CANVAS_DIM} values.")
            values = np.asarray(entry[name])
            if not np.isfinite(values).all() or (name == "std" and (values <= 0).any()):
                raise ValueError(f"Invalid {key}.{name}")
    return {key: {name: entry[name] for name in names} for key, entry in canvas.items()}


def _canvas_features() -> tuple[dict[str, PolicyFeature], dict[str, PolicyFeature]]:
    return (
        {OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(CANVAS_DIM,))},
        {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(CANVAS_DIM,))},
    )


def make_egocraft_pre_post_processors(
    config: EgoCraftConfig,
    dataset_stats: dict[str, dict[str, Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Build the EgoCraft pipelines.

    Preprocessor: rename, add batch dim, the (identity) default normalizer, pack onto the
    52-d canvas, canvas normalization, move to device.
    Postprocessor: canvas unnormalization, then move to CPU.

    Canvas statistics come from ``config.norm_stats_path``. The dataset statistics only feed
    the default normalizer, which is identity for EgoCraft.
    """
    if not config.norm_stats_path:
        raise ValueError("EgoCraft needs --policy.norm_stats_path pointing at the canvas norm_stats.json.")
    canvas_stats = load_canvas_stats(config.norm_stats_path)
    state_features, action_features = _canvas_features()
    mode = NormalizationMode.MEAN_STD if "std" in canvas_stats[ACTION] else NormalizationMode.QUANTILES
    norm_map = {FeatureType.STATE: mode, FeatureType.ACTION: mode}

    state_indices = action_indices = None
    if config.embodiment in ("gripper", "wuji"):
        features = getattr(config, "_dataset_features", None)
        if features is None:
            raise ValueError("EgoCraft needs the dataset features to reorder G2 state and action fields.")
        state_indices, action_indices = g2_reindex(features)

    steps = make_default_policy_processor_steps(config, dataset_stats)
    input_steps: list[ProcessorStep] = [
        steps.rename_observations,
        steps.add_batch_dim,
        steps.normalize,
        EgoCraftPackProcessorStep(
            embodiment=config.embodiment, state_indices=state_indices, action_indices=action_indices
        ),
        EgoCraftNormalizerProcessorStep(
            features={**state_features, **action_features}, norm_map=norm_map, stats=canvas_stats
        ),
        steps.to_device,
    ]
    output_steps: list[ProcessorStep] = [
        EgoCraftUnnormalizerProcessorStep(features=action_features, norm_map=norm_map, stats=canvas_stats),
        steps.unnormalize,
    ]
    if config.embodiment == "robocasa365":
        output_steps.append(EgoCraftRoboCasaActionProcessorStep(base_mode_gate=config.base_mode_gate))
    if config.embodiment == "omx":
        output_steps.append(EgoCraftOMXActionProcessorStep())
    output_steps.append(steps.to_cpu)
    return make_policy_processor_pipelines(input_steps=input_steps, output_steps=output_steps)


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


__all__ = [
    "EgoCraftNormalizerProcessorStep",
    "EgoCraftPackProcessorStep",
    "EgoCraftRoboCasaActionProcessorStep",
    "EgoCraftUnnormalizerProcessorStep",
    "load_canvas_stats",
    "make_egocraft_pre_post_processors",
]
