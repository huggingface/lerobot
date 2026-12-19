# Copyright 2026 Kyutai and The HuggingFace Inc. team. All rights reserved.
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

"""Pre- and post-processor steps for the REKI Vision-Language-Action policy."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError
from torch import Tensor

from lerobot.configs import FeatureType, NormalizationMode, PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import EnvTransition, PolicyAction, TransitionKey
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    ComplementaryDataProcessorStep,
    DeviceProcessorStep,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    RelativeActionsProcessorStep,
    load_pretrained_policy_processors,
    make_default_policy_processor_steps,
    make_policy_processor_pipelines,
)
from lerobot.utils.constants import (
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
    POLICY_POSTPROCESSOR_DEFAULT_NAME,
    POLICY_PREPROCESSOR_DEFAULT_NAME,
)
from lerobot.utils.import_utils import _transformers_available, require_package
from lerobot.utils.rotation import Rotation

from .configuration_reki import (
    CAMERA_ROLE_TOKEN_IDS,
    CANONICAL_CAMERA_RANKING,
    CANONICAL_CAMERA_ROLES,
    RekiConfig,
)

if TYPE_CHECKING or _transformers_available:
    from transformers import AutoProcessor
    from transformers.image_utils import SizeDict
else:
    AutoProcessor = None
    SizeDict = None

REKI_SEQ_LENS = "reki_seq_lens"
REKI_PIXEL_VALUES = "reki_pixel_values"
REKI_IMAGE_GRIDS = "reki_image_grid_thw"
REKI_IMAGES_PER_SEG = "reki_images_per_seg"
REKI_MM_TOKEN_TYPE_IDS = "reki_mm_token_type_ids"  # nosec B105
REKI_GROUP_INDEX = "reki_group_index"
REKI_FRAME_POS = "reki_frame_pos"
REKI_K_EFF = "reki_k_eff"

PROCESSOR_STEP_NAME = "reki_preprocessor"
PROCESSOR_ALLOW_PATTERNS: list[str] = [
    "tokenizer*",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template*",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "config.json",
]


def rotvec_to_quat_xyzw(rotvec: np.ndarray) -> np.ndarray:
    """Convert `(N, 3)` axis-angle rotation vectors (radians) to `(N, 4)` unit `xyzw` quaternions."""
    rv = np.asarray(rotvec, dtype=np.float64).reshape(-1, 3)
    angle = np.linalg.norm(rv, axis=-1, keepdims=True)
    small = angle < 1e-8
    safe_angle = np.where(small, 1.0, angle)
    half = 0.5 * angle
    scale = np.where(small, 0.5, np.sin(half) / safe_angle)
    xyz = rv * scale
    w = np.where(small, 1.0, np.cos(half))
    return Rotation._unit_quat_xyzw(np.concatenate([xyz, w], axis=-1))


def quat_xyzw_to_rotvec(quat: np.ndarray) -> np.ndarray:
    """Convert `(N, 4)` `xyzw` quaternions to `(N, 3)` axis-angle rotation vectors (radians)."""
    q = Rotation._unit_quat_xyzw(np.asarray(quat, dtype=np.float64).reshape(-1, 4))
    q = np.where(q[:, 3:4] < 0.0, -q, q)
    xyz = q[:, :3]
    sin_half = np.linalg.norm(xyz, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(sin_half, q[:, 3:4])
    small = sin_half < 1e-8
    safe_sin = np.where(small, 1.0, sin_half)
    scale = np.where(small, 2.0, angle / safe_sin)
    return xyz * scale


def rotvec_to_euler_xyz_np(rotvec: np.ndarray) -> np.ndarray:
    """Convert `(..., 3)` axis-angle vectors to extrinsic `xyz` Euler angles in radians."""
    orig_shape = rotvec.shape
    euler = Rotation.matrix_to_euler_xyz(Rotation.quat_xyzw_to_matrix(rotvec_to_quat_xyzw(rotvec)))
    return euler.reshape(orig_shape)


def euler_xyz_to_rotvec_np(euler: np.ndarray) -> np.ndarray:
    """Convert `(..., 3)` extrinsic `xyz` Euler angles in radians to axis-angle vectors."""
    orig_shape = euler.shape
    rotvec = quat_xyzw_to_rotvec(Rotation.euler_xyz_to_quat_xyzw(euler))
    return rotvec.reshape(orig_shape)


def gather_with_pad_tensor(x: Tensor, slice_spec: list[int | None]) -> Tensor:
    """Gather indices along the last axis of `x`, filling `None` entries with zeros."""
    out = x.new_zeros(*x.shape[:-1], len(slice_spec))
    for dst_idx, src_idx in enumerate(slice_spec):
        if src_idx is not None:
            out[..., dst_idx] = x[..., src_idx]
    return out


def axisangle_to_euler_tensor(x: Tensor, blocks: list[list[int]]) -> Tensor:
    """Convert each `[lo, hi]` 3D block of `x` from axis-angle to extrinsic `xyz` Euler angles."""
    out = x.clone()
    for lo, hi in blocks:
        rot = x[..., lo:hi]
        eul = rotvec_to_euler_xyz_np(rot.detach().cpu().numpy())
        out[..., lo:hi] = torch.as_tensor(eul, dtype=x.dtype, device=x.device)
    return out


def euler_to_axisangle_tensor(x: Tensor, blocks: list[list[int]]) -> Tensor:
    """Convert each `[lo, hi]` 3D block of `x` from extrinsic `xyz` Euler angles to axis-angle."""
    out = x.clone()
    for lo, hi in blocks:
        eul = x[..., lo:hi]
        rv = euler_xyz_to_rotvec_np(eul.detach().cpu().numpy())
        out[..., lo:hi] = torch.as_tensor(rv, dtype=x.dtype, device=x.device)
    return out


def recenter_euler_roll_inplace(x: Tensor | np.ndarray, blocks: list[list[int]]) -> None:
    """Shift the roll coordinate (`lo`) of each Euler block by `pi` into `[-pi, pi]`."""
    two_pi = 2.0 * math.pi
    for lo, _ in blocks:
        x[..., lo] = x[..., lo] % two_pi - math.pi


def negate_dims_inplace(x: Tensor, flip_idxs: list[int] | None) -> None:
    """Negate selected trailing dimensions of `x` in place."""
    if not flip_idxs:
        return
    for idx in flip_idxs:
        if x.shape[-1] > idx:
            x[..., idx] = -x[..., idx]


def normalize_task(text: str) -> str:
    """Capitalize the first character of `text` and ensure terminal punctuation."""
    stripped = text.strip()
    if not stripped:
        return stripped
    out = stripped[0].upper() + stripped[1:]
    if not out.endswith((".", "!", "?")):
        out += "."
    return out


def clean_task_text(task_text: str) -> str:
    """Strip whitespace and replace underscores and newlines with spaces."""
    return task_text.strip().replace("_", " ").replace("\n", " ")


def structured_prompt(
    task_text: str,
    robot_type: str,
    fps: float,
    control_mode: str = "",
    *,
    speed_bin: int | None = None,
    drop_embodiment: bool = False,
    drop_fps: bool = False,
) -> str:
    """Format REKI's multi-line structured robot prompt."""
    lines: list[str] = []
    if not drop_embodiment:
        lines.append(f"embodiment: {robot_type}")
    lines.append(f"instruction: {clean_task_text(task_text)}")
    if speed_bin is not None:
        lines.append(f"speed: {speed_bin}")
    if not drop_fps:
        lines.append(f"fps: {round(fps)}")
    if control_mode:
        lines.append(f"control mode: {control_mode}")
    return "\n".join(lines) + "\n"


def resolve_camera_keys_and_roles(
    image_feature_keys: list[str],
    camera_map: dict[str, str] | None = None,
    camera_order: list[str] | None = None,
    max_cameras: int | None = None,
) -> tuple[list[str], list[str | None]]:
    """Determine the ordered visual feature keys and their canonical REKI camera roles."""
    if camera_order is not None:
        ordered = [k for k in camera_order if k in image_feature_keys]
    elif camera_map:
        mapped = [k for k in image_feature_keys if k in camera_map]

        def _rank(key: str) -> int:
            canon = camera_map[key].rsplit(".", 1)[-1]
            return CANONICAL_CAMERA_RANKING.index(canon) if canon in CANONICAL_CAMERA_RANKING else 99

        ordered = sorted(mapped, key=_rank)
        if not ordered:
            ordered = list(image_feature_keys)
    else:
        ordered = list(image_feature_keys)

    if max_cameras is not None:
        ordered = ordered[:max_cameras]

    roles: list[str | None] = []
    used_wrists: set[str] = set()
    has_overhead = False
    for idx, key in enumerate(ordered):
        if camera_map and key in camera_map:
            canon = camera_map[key].rsplit(".", 1)[-1]
            role = CANONICAL_CAMERA_ROLES.get(canon, "side")
            roles.append(role)
            if role == "overhead":
                has_overhead = True
            elif role in ("wrist_left", "wrist_right"):
                used_wrists.add(role)
            continue

        low = key.rsplit(".", 1)[-1].lower()
        if "depth" in low:
            roles.append(None)
        elif "wrist" in low or "hand" in low or "eye_in_hand" in low:
            if "right" in low or ("wrist_left" in used_wrists and "wrist_right" not in used_wrists):
                roles.append("wrist_right")
                used_wrists.add("wrist_right")
            else:
                roles.append("wrist_left")
                used_wrists.add("wrist_left")
        elif "side" in low:
            roles.append("side")
        elif not has_overhead and (
            idx == 0 or any(tok in low for tok in ("top", "high", "front", "overhead"))
        ):
            roles.append("overhead")
            has_overhead = True
        elif "wrist_left" not in used_wrists:
            roles.append("wrist_left")
            used_wrists.add("wrist_left")
        elif "wrist_right" not in used_wrists:
            roles.append("wrist_right")
            used_wrists.add("wrist_right")
        else:
            roles.append("side")

    return ordered, roles


@dataclass
@ProcessorStepRegistry.register(name="reki_state_action_transform_processor")
class RekiStateActionTransformStep(ProcessorStep):
    """Apply optional state slicing and axis-angle -> Euler `xyz` conversion before normalization."""

    state_slice: list[int | None] | None = None
    state_euler_blocks: list[list[int]] | None = None
    state_recenter_roll: bool = False
    action_euler_blocks: list[list[int]] | None = None

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """Transform `observation.state` and training `action` into REKI's pre-normalization space."""
        if self.state_slice is None and not self.state_euler_blocks and not self.action_euler_blocks:
            return transition

        new_transition = transition.copy()
        obs = new_transition.get(TransitionKey.OBSERVATION)
        if obs is not None and OBS_STATE in obs:
            new_obs = dict(obs)
            state = torch.as_tensor(new_obs[OBS_STATE], dtype=torch.float32)
            if self.state_slice is not None:
                state = gather_with_pad_tensor(state, self.state_slice)
            if self.state_euler_blocks:
                state = axisangle_to_euler_tensor(state, self.state_euler_blocks)
                if self.state_recenter_roll:
                    recenter_euler_roll_inplace(state, self.state_euler_blocks)
            new_obs[OBS_STATE] = state
            new_transition[TransitionKey.OBSERVATION] = new_obs

        action = new_transition.get(TransitionKey.ACTION)
        if action is not None and self.action_euler_blocks:
            act_t = torch.as_tensor(action, dtype=torch.float32)
            new_transition[TransitionKey.ACTION] = axisangle_to_euler_tensor(act_t, self.action_euler_blocks)
        return new_transition

    def get_config(self) -> dict[str, Any]:
        """Return JSON-serializable step parameters."""
        return {
            "state_slice": self.state_slice,
            "state_euler_blocks": self.state_euler_blocks,
            "state_recenter_roll": self.state_recenter_roll,
            "action_euler_blocks": self.action_euler_blocks,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """Update `observation.state` width when `state_slice` changes dimensionality."""
        if self.state_slice is None:
            return features
        new_features = {ft: dict(feats) for ft, feats in features.items()}
        obs_feats = new_features.get(PipelineFeatureType.OBSERVATION, {})
        if OBS_STATE in obs_feats:
            obs_feats[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(len(self.state_slice),))
        return new_features


@dataclass
@ProcessorStepRegistry.register(name="reki_clamp_and_gripper_processor")
class RekiClampAndGripperStep(ProcessorStep):
    """Clamp quantile-normalized state and action tensors to `[-1, 1]` and apply gripper flips."""

    gripper_flip_state: list[int] | None = None
    gripper_flip_action: list[int] | None = None

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """Clamp normalized `observation.state` and `action` to `[-1, 1]` and negate flipped grippers."""
        new_transition = transition.copy()
        obs = new_transition.get(TransitionKey.OBSERVATION)
        if obs is not None and OBS_STATE in obs:
            new_obs = dict(obs)
            state = torch.as_tensor(new_obs[OBS_STATE]).clamp(-1.0, 1.0).clone()
            negate_dims_inplace(state, self.gripper_flip_state)
            new_obs[OBS_STATE] = state
            new_transition[TransitionKey.OBSERVATION] = new_obs

        action = new_transition.get(TransitionKey.ACTION)
        if action is not None:
            act = torch.as_tensor(action).clamp(-1.0, 1.0).clone()
            negate_dims_inplace(act, self.gripper_flip_action)
            new_transition[TransitionKey.ACTION] = act
        return new_transition

    def get_config(self) -> dict[str, Any]:
        """Return JSON-serializable step parameters."""
        return {
            "gripper_flip_state": self.gripper_flip_state,
            "gripper_flip_action": self.gripper_flip_action,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """Feature definitions are unchanged."""
        return features


@dataclass
@ProcessorStepRegistry.register(name="reki_action_decode_processor")
class RekiActionDecodeStep(ProcessorStep):
    """Undo normalized gripper sign flips and clamp predicted actions to `[-1, 1]` in `float32`."""

    gripper_flip_action: list[int] | None = None

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """Prepare model-predicted normalized actions for `UnnormalizerProcessorStep`."""
        new_transition = transition.copy()
        action = new_transition.get(TransitionKey.ACTION)
        if action is not None:
            act = torch.as_tensor(action).to(torch.float32).clone()
            negate_dims_inplace(act, self.gripper_flip_action)
            new_transition[TransitionKey.ACTION] = act.clamp(-1.0, 1.0)
        return new_transition

    def get_config(self) -> dict[str, Any]:
        """Return JSON-serializable step parameters."""
        return {"gripper_flip_action": self.gripper_flip_action}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """Feature definitions are unchanged."""
        return features


@dataclass
@ProcessorStepRegistry.register(name="reki_euler_to_axisangle_processor")
class RekiEulerToAxisAngleStep(ProcessorStep):
    """Convert unnormalized Euler `xyz` action slices back to axis-angle rotation vectors."""

    action_euler_blocks: list[list[int]] | None = None

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """Invert `axisangle_to_euler_tensor` on unnormalized predicted actions."""
        if not self.action_euler_blocks:
            return transition
        new_transition = transition.copy()
        action = new_transition.get(TransitionKey.ACTION)
        if action is not None:
            act = torch.as_tensor(action).to(torch.float32)
            new_transition[TransitionKey.ACTION] = euler_to_axisangle_tensor(act, self.action_euler_blocks)
        return new_transition

    def get_config(self) -> dict[str, Any]:
        """Return JSON-serializable step parameters."""
        return {"action_euler_blocks": self.action_euler_blocks}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """Feature definitions are unchanged."""
        return features


@dataclass
@ProcessorStepRegistry.register(name=PROCESSOR_STEP_NAME)
class RekiPreprocessorStep(ComplementaryDataProcessorStep):
    """Tokenize REKI prompts and patchify multi-camera / multi-frame images for Qwen3.5."""

    processor_dir: str
    camera_keys: list[str]
    camera_roles: list[str | None]
    image_size: int = 448
    use_camera_role_tokens: bool = True
    prompt_verbosity: int = 1
    robot_type: str = "unknown"
    fps: float = 10.0
    control_mode: str = ""
    camera_dropout_prob: float = 0.0
    pin_overhead_camera: bool = False
    shuffle_cameras: bool = False
    embodiment_dropout_prob: float = 0.0
    fps_dropout_prob: float = 0.0
    use_speed_metadata: bool = False
    speed_dropout_prob: float = 0.0
    speed_bin: int | None = None
    episode_speed_bins: dict[str, int] | None = None

    _processor: Any = field(default=None, init=False, repr=False)
    _image_pad_id: int = field(default=0, init=False, repr=False)
    _video_pad_id: int = field(default=0, init=False, repr=False)
    _vision_start_id: int = field(default=0, init=False, repr=False)
    _embed_vocab_size: int | None = field(default=None, init=False, repr=False)
    _token_cache: dict[tuple[Any, ...], Tensor] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        require_package("transformers", extra="reki")
        max_pixels = self.image_size * self.image_size
        self._processor = AutoProcessor.from_pretrained(self.processor_dir, max_pixels=max_pixels)
        ip = self._processor.image_processor
        ip.temporal_patch_size = 1
        size_obj = getattr(ip, "size", None)
        cur_min: Any = getattr(size_obj, "shortest_edge", None) if size_obj is not None else None
        if cur_min is None and isinstance(size_obj, dict):
            cur_min = size_obj.get("shortest_edge")
        if cur_min is None:
            cur_min = getattr(ip, "min_pixels", None)
        min_pixels = min(int(cur_min) if cur_min is not None else 56 * 56, max_pixels)
        if SizeDict is not None:
            ip.size = SizeDict(shortest_edge=min_pixels, longest_edge=max_pixels)
        if hasattr(ip, "min_pixels"):
            ip.min_pixels = min_pixels
        if hasattr(ip, "max_pixels"):
            ip.max_pixels = max_pixels
        tok = self._processor.tokenizer
        if self.use_camera_role_tokens and min(CAMERA_ROLE_TOKEN_IDS.values()) < len(tok):
            raise ValueError(
                f"Camera-role token IDs {sorted(CAMERA_ROLE_TOKEN_IDS.values())} collide with "
                f"tokenizer vocabulary ({len(tok)} tokens)."
            )
        cfg_path = Path(self.processor_dir) / "config.json"
        if cfg_path.is_file():
            raw_cfg = json.loads(cfg_path.read_text())
            text_cfg = raw_cfg.get("text_config", raw_cfg)
            vocab_sz = text_cfg.get("vocab_size")
            if vocab_sz is not None:
                self._embed_vocab_size = int(vocab_sz)
        self._image_pad_id = int(tok.convert_tokens_to_ids("<|image_pad|>"))
        self._video_pad_id = int(tok.convert_tokens_to_ids("<|video_pad|>"))
        self._vision_start_id = int(tok.convert_tokens_to_ids("<|vision_start|>"))

    def _infer_device(self, observation: dict[str, Any]) -> torch.device:
        for val in observation.values():
            if isinstance(val, Tensor):
                return val.device
        return torch.device("cpu")

    def _determine_k_eff(
        self,
        batch_idx: int,
        k_total: int,
        observation: dict[str, Any],
        complementary_data: dict[str, Any],
    ) -> int:
        """Return the number of non-padded trailing history frames (`1 <= k_eff <= k_total`)."""
        if k_total <= 1:
            return 1
        pad_masks: list[Tensor] = []
        for key in (*self.camera_keys, OBS_STATE):
            pad_key = f"{key}_is_pad"
            pad_val = complementary_data.get(pad_key)
            if pad_val is None:
                pad_val = observation.get(pad_key)
            if isinstance(pad_val, Tensor) and pad_val.ndim == 2 and pad_val.shape[1] == k_total:
                pad_masks.append(pad_val[batch_idx].bool())
        if not pad_masks:
            return k_total
        combined_pad = pad_masks[0]
        for pm in pad_masks[1:]:
            combined_pad = combined_pad | pm
        # Count contiguous non-padded frames extending backwards from the current anchor frame.
        k_eff = 1
        for f_idx in range(k_total - 2, -1, -1):
            if bool(combined_pad[f_idx].item()):
                break
            k_eff += 1
        return k_eff

    def _select_group_cameras(
        self, is_training: bool
    ) -> tuple[list[str], list[str | None], list[int | None]]:
        """Choose cameras, roles, and role-token IDs for one sample group."""
        indices = list(range(len(self.camera_keys)))
        if is_training and self.camera_dropout_prob > 0.0 and len(indices) > 1:
            survivors = [
                i
                for i in indices
                if (self.pin_overhead_camera and self.camera_roles[i] == "overhead")
                or random.random() >= self.camera_dropout_prob
            ]
            indices = survivors if survivors else [indices[0]]
        if is_training and self.shuffle_cameras and len(indices) > 1:
            random.shuffle(indices)

        keys = [self.camera_keys[i] for i in indices]
        roles = [self.camera_roles[i] for i in indices]
        role_ids: list[int | None] = [
            CAMERA_ROLE_TOKEN_IDS[r] if (self.use_camera_role_tokens and r in CAMERA_ROLE_TOKEN_IDS) else None
            for r in roles
        ]
        return keys, roles, role_ids

    def _resolve_speed_bin(
        self,
        batch_idx: int,
        is_training_batch: bool,
        apply_stochastic_aug: bool,
        complementary_data: dict[str, Any],
    ) -> int | None:
        if not is_training_batch:
            return self.speed_bin
        if not self.use_speed_metadata or not self.episode_speed_bins:
            return None
        if (
            apply_stochastic_aug
            and self.speed_dropout_prob > 0.0
            and random.random() < self.speed_dropout_prob
        ):
            return None
        ep_val = complementary_data.get("episode_index")
        if ep_val is None:
            return None
        if isinstance(ep_val, Tensor):
            ep_idx = int(ep_val[batch_idx].reshape(-1)[0].item())
        elif isinstance(ep_val, (list, tuple)):
            ep_idx = int(ep_val[batch_idx])
        else:
            ep_idx = int(ep_val)
        return self.episode_speed_bins.get(str(ep_idx))

    def _format_task_prompt(
        self, raw_task: str, apply_stochastic_aug: bool, *, speed_bin: int | None = None
    ) -> str:
        norm_task = normalize_task(raw_task)
        if self.prompt_verbosity != 1:
            return clean_task_text(norm_task)
        drop_emb = (
            apply_stochastic_aug
            and self.embodiment_dropout_prob > 0.0
            and random.random() < self.embodiment_dropout_prob
        )
        drop_fps = (
            apply_stochastic_aug and self.fps_dropout_prob > 0.0 and random.random() < self.fps_dropout_prob
        )
        return structured_prompt(
            norm_task,
            self.robot_type,
            self.fps,
            self.control_mode,
            speed_bin=speed_bin,
            drop_embodiment=drop_emb,
            drop_fps=drop_fps,
        )

    def _build_token_ids(
        self,
        prompt_text: str,
        image_grid_thw: Tensor,
        role_ids: list[int | None],
        use_cache: bool,
    ) -> Tensor:
        cache_key = (
            prompt_text,
            tuple(int(x) for x in image_grid_thw.reshape(-1).tolist()),
            tuple(role_ids),
        )
        if use_cache and cache_key in self._token_cache:
            return self._token_cache[cache_key].clone()

        n_imgs = int(image_grid_thw.shape[0])
        content: list[dict[str, Any]] = [{"type": "image"} for _ in range(n_imgs)]
        content.append({"type": "text", "text": prompt_text})
        messages = [{"role": "user", "content": content}]
        rendered = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        rendered = rendered.replace("<think>\n\n</think>\n\n", "")

        merge_len = int(self._processor.image_processor.merge_size) ** 2
        parts = rendered.split("<|image_pad|>")
        if len(parts) - 1 != n_imgs:
            raise ValueError(
                f"Chat template produced {len(parts) - 1} image placeholders for {n_imgs} images."
            )
        pieces = [parts[0]]
        for img_i, tail in enumerate(parts[1:]):
            n_tok = int(image_grid_thw[img_i].prod().item()) // merge_len
            pieces.append("<|image_pad|>" * n_tok)
            pieces.append(tail)
        expanded_text = "".join(pieces)

        input_ids: Tensor = self._processor.tokenizer([expanded_text], return_tensors="pt")[
            "input_ids"
        ].squeeze(0)

        if self.use_camera_role_tokens and any(tid is not None for tid in role_ids):
            vs_positions = (input_ids == self._vision_start_id).nonzero(as_tuple=True)[0].tolist()
            if len(vs_positions) != n_imgs:
                raise ValueError(f"Expected {n_imgs} `<|vision_start|>` markers, got {len(vs_positions)}.")
            for img_i in range(n_imgs - 1, -1, -1):
                tid = role_ids[img_i]
                # Skip spare role tokens when a synthetic tiny test VLM has a smaller embedding table.
                if tid is None or (self._embed_vocab_size is not None and tid >= self._embed_vocab_size):
                    continue
                pos = vs_positions[img_i]
                input_ids = torch.cat(
                    [input_ids[:pos], torch.tensor([tid], dtype=input_ids.dtype), input_ids[pos:]]
                )

        if use_cache:
            if len(self._token_cache) >= 64:
                self._token_cache.clear()
            self._token_cache[cache_key] = input_ids
            return input_ids.clone()
        return input_ids

    def complementary_data(self, complementary_data: dict[str, Any]) -> dict[str, Any]:
        """Build packed Qwen3.5 `input_ids` and single-frame vision patch tensors."""
        observation = self.transition.get(TransitionKey.OBSERVATION) or {}
        action = self.transition.get(TransitionKey.ACTION)
        is_training_batch = action is not None
        apply_stochastic_aug = is_training_batch and torch.is_grad_enabled()

        ref_device = self._infer_device(observation)
        present_cams = [k for k in self.camera_keys if k in observation]
        if not present_cams:
            raise ValueError(
                f"None of configured camera keys {self.camera_keys} found in observation {sorted(observation)}."
            )
        first_cam = observation[present_cams[0]]
        batch_size = int(first_cam.shape[0])
        has_time_dim = first_cam.ndim == 5
        k_total = int(first_cam.shape[1]) if has_time_dim else 1

        raw_tasks = complementary_data.get("task")
        if raw_tasks is None:
            tasks = [""] * batch_size
        elif isinstance(raw_tasks, str):
            tasks = [raw_tasks] * batch_size
        else:
            tasks = [str(t) for t in raw_tasks]

        all_token_ids: list[Tensor] = []
        all_mm_ids: list[Tensor] = []
        seq_lens: list[int] = []
        imgs_per_seg: list[int] = []
        group_indices: list[int] = []
        frame_positions: list[int] = []
        k_eff_per_sample: list[int] = []
        flat_images: list[Any] = []
        segment_specs: list[tuple[int, int, int, list[int | None]]] = []

        for b_idx in range(batch_size):
            k_eff = (
                self._determine_k_eff(b_idx, k_total, observation, complementary_data)
                if is_training_batch
                else 1
            )
            k_eff_per_sample.append(k_eff)

            sel_keys, _, role_ids = self._select_group_cameras(apply_stochastic_aug)
            # Filter to cameras actually present in this observation dict.
            valid_pairs = [(k, rid) for k, rid in zip(sel_keys, role_ids, strict=True) if k in observation]
            sel_keys = [t[0] for t in valid_pairs]
            role_ids = [t[1] for t in valid_pairs]

            cam_slices = [
                observation[cam_key][b_idx][-k_eff:]
                if has_time_dim
                else observation[cam_key][b_idx].unsqueeze(0)
                for cam_key in sel_keys
            ]
            for f_pos in range(k_eff):
                for cam_seq in cam_slices:
                    flat_images.append(cam_seq[f_pos])
                segment_specs.append((b_idx, f_pos, len(sel_keys), role_ids))

        all_floating = all(isinstance(im, Tensor) and torch.is_floating_point(im) for im in flat_images)
        all_uint8_or_pil = all(not isinstance(im, Tensor) or im.dtype == torch.uint8 for im in flat_images)
        if all_floating:
            proc_images = [im.clamp(0.0, 1.0) for im in flat_images]
            do_rescale = False
        elif all_uint8_or_pil:
            proc_images = flat_images
            do_rescale = True
        else:
            proc_images = [
                im.clamp(0.0, 1.0)
                if (isinstance(im, Tensor) and torch.is_floating_point(im))
                else (im.to(torch.float32) * (1.0 / 255.0) if isinstance(im, Tensor) else im)
                for im in flat_images
            ]
            do_rescale = not all(isinstance(im, Tensor) for im in proc_images)

        img_out = self._processor.image_processor(
            images=proc_images,
            do_rescale=do_rescale,
            return_tensors="pt",
        )
        all_pixel_values: Tensor = img_out["pixel_values"]
        all_image_grids: Tensor = img_out["image_grid_thw"]

        img_cursor = 0
        for b_idx, f_pos, n_imgs, role_ids in segment_specs:
            grid_thw = all_image_grids[img_cursor : img_cursor + n_imgs]
            img_cursor += n_imgs
            sp_bin = self._resolve_speed_bin(
                b_idx, is_training_batch, apply_stochastic_aug, complementary_data
            )
            prompt = self._format_task_prompt(tasks[b_idx], apply_stochastic_aug, speed_bin=sp_bin)
            tok_ids = self._build_token_ids(prompt, grid_thw, role_ids, use_cache=not apply_stochastic_aug)
            mm_ids = torch.zeros_like(tok_ids, dtype=torch.int32)
            mm_ids[tok_ids == self._image_pad_id] = 1
            mm_ids[tok_ids == self._video_pad_id] = 2

            all_token_ids.append(tok_ids)
            all_mm_ids.append(mm_ids)
            seq_lens.append(int(tok_ids.shape[0]))
            imgs_per_seg.append(n_imgs)
            group_indices.append(b_idx)
            frame_positions.append(f_pos)

        new_comp = dict(complementary_data)
        new_comp[OBS_LANGUAGE_TOKENS] = torch.cat(all_token_ids, dim=0).to(
            device=ref_device, dtype=torch.long
        )
        new_comp[REKI_MM_TOKEN_TYPE_IDS] = torch.cat(all_mm_ids, dim=0).to(
            device=ref_device, dtype=torch.int32
        )
        new_comp[REKI_PIXEL_VALUES] = all_pixel_values.to(device=ref_device, dtype=torch.float32)
        new_comp[REKI_IMAGE_GRIDS] = all_image_grids.to(device=ref_device, dtype=torch.long)
        new_comp[REKI_SEQ_LENS] = torch.tensor(seq_lens, device=ref_device, dtype=torch.int32)
        new_comp[REKI_IMAGES_PER_SEG] = torch.tensor(imgs_per_seg, device=ref_device, dtype=torch.int32)
        new_comp[REKI_GROUP_INDEX] = torch.tensor(group_indices, device=ref_device, dtype=torch.long)
        new_comp[REKI_FRAME_POS] = torch.tensor(frame_positions, device=ref_device, dtype=torch.long)
        new_comp[REKI_K_EFF] = torch.tensor(k_eff_per_sample, device=ref_device, dtype=torch.int32)
        return new_comp

    def get_config(self) -> dict[str, Any]:
        """Return JSON-serializable step configuration."""
        return {
            "processor_dir": self.processor_dir,
            "camera_keys": self.camera_keys,
            "camera_roles": self.camera_roles,
            "image_size": self.image_size,
            "use_camera_role_tokens": self.use_camera_role_tokens,
            "prompt_verbosity": self.prompt_verbosity,
            "robot_type": self.robot_type,
            "fps": self.fps,
            "control_mode": self.control_mode,
            "camera_dropout_prob": self.camera_dropout_prob,
            "pin_overhead_camera": self.pin_overhead_camera,
            "shuffle_cameras": self.shuffle_cameras,
            "embodiment_dropout_prob": self.embodiment_dropout_prob,
            "fps_dropout_prob": self.fps_dropout_prob,
            "use_speed_metadata": self.use_speed_metadata,
            "speed_dropout_prob": self.speed_dropout_prob,
            "speed_bin": self.speed_bin,
            "episode_speed_bins": self.episode_speed_bins,
        }

    def save_artifacts(self, save_directory: Path) -> dict[str, str]:
        """Save the Qwen3.5 tokenizer and image processor into `vlm/` for offline reloading."""
        vlm_dir = save_directory / "vlm"
        self._processor.save_pretrained(vlm_dir)
        src_cfg = Path(self.processor_dir) / "config.json"
        if src_cfg.is_file():
            (vlm_dir / "config.json").write_text(src_cfg.read_text())
        elif self._embed_vocab_size is not None:
            (vlm_dir / "config.json").write_text(
                json.dumps({"text_config": {"vocab_size": self._embed_vocab_size}})
            )
        return {"processor_dir": "vlm"}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """Feature definitions are unchanged."""
        return features


def _download_processor_folder(model_id: str, revision: str | None) -> Path:
    """Resolve `model_id` to a local directory containing the Qwen3.5 processor files."""
    local = Path(model_id)
    if local.is_dir():
        return local
    return Path(
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            allow_patterns=PROCESSOR_ALLOW_PATTERNS,
        )
    )


def _prepare_reki_stats(
    dataset_stats: dict[str, dict[str, Any]] | None,
    *,
    state_slice: list[int | None] | None = None,
    slice_state_stats: bool = True,
) -> dict[str, dict[str, Tensor]] | None:
    """Copy `qk*` keys onto `q*` and optionally slice raw `observation.state` stats by `state_slice`."""
    if dataset_stats is None:
        return None
    out: dict[str, dict[str, Tensor]] = {}
    for feat_key, block in dataset_stats.items():
        copied: dict[str, Tensor] = {
            stat_k: torch.as_tensor(stat_v, dtype=torch.float32) for stat_k, stat_v in block.items()
        }
        for q in ("01", "10", "50", "90", "99"):
            if f"qk{q}" in copied:
                copied[f"q{q}"] = copied[f"qk{q}"]
        if feat_key == OBS_STATE and state_slice is not None and slice_state_stats:
            copied = {
                stat_k: stat_v if stat_v.numel() <= 1 else gather_with_pad_tensor(stat_v, state_slice)
                for stat_k, stat_v in copied.items()
            }
        out[feat_key] = copied
    return out


def _validate_reki_quantile_stats(
    config: RekiConfig,
    prepared_stats: dict[str, dict[str, Tensor]],
) -> None:
    """Ensure every active `QUANTILES` / `QUANTILE10` feature has required quantile tensors."""
    all_features: dict[str, PolicyFeature] = {}
    if config.input_features:
        all_features.update(config.input_features)
    if config.output_features:
        all_features.update(config.output_features)

    for feat_key, feat in all_features.items():
        if feat_key == OBS_STATE and config.state_encoding == "none":
            continue
        mode = config.normalization_mapping.get(feat.type.value)
        if mode == NormalizationMode.QUANTILES:
            required = ("q01", "q99")
        elif mode == NormalizationMode.QUANTILE10:
            required = ("q10", "q90")
        else:
            continue
        block = prepared_stats.get(feat_key)
        if block is None or any(req not in block for req in required):
            present = sorted(block.keys()) if block is not None else None
            raise ValueError(
                f"REKI {mode.value} normalization requires {required} statistics for {feat_key!r}, "
                f"but dataset_stats provided {present}. Recompute quantile statistics offline with "
                "`lerobot-edit-dataset --repo_id <dataset> --operation.type recompute_stats`."
            )


def _has_processor_config_file(
    pretrained_path: str | Path,
    filename: str,
    *,
    revision: str | None = None,
) -> bool:
    """Return `True` if `filename` exists inside local directory or Hub repository `pretrained_path`."""
    path = Path(pretrained_path)
    if path.is_dir():
        return (path / filename).is_file()
    raw = str(pretrained_path)
    if raw.startswith(("/", ".", "~")) or raw.count("/") != 1:
        return False
    try:
        hf_hub_download(repo_id=raw, filename=filename, revision=revision)
        return True
    except (EntryNotFoundError, HfHubHTTPError, OSError):
        return False


def _compute_episode_speed_bins(dataset_meta: Any, bin_width: int) -> dict[str, int] | None:
    """Compute `{str(episode_index): round(episode_length / bin_width)}` from `dataset_meta.episodes`."""
    if dataset_meta is None or bin_width <= 0:
        return None
    eps = getattr(dataset_meta, "episodes", None)
    if eps is None:
        return None
    try:
        col_names = set(getattr(eps, "column_names", None) or eps.keys())
        if "dataset_from_index" not in col_names or "dataset_to_index" not in col_names:
            return None
        from_idx = [int(f) for f in eps["dataset_from_index"]]
        to_idx = [int(t) for t in eps["dataset_to_index"]]
        ep_indices = (
            [int(e) for e in eps["episode_index"]]
            if "episode_index" in col_names
            else list(range(len(from_idx)))
        )
        return {
            str(ep): round((t - f) / bin_width) for ep, f, t in zip(ep_indices, from_idx, to_idx, strict=True)
        }
    except Exception:
        return None


def _preprocessor_runtime_settings(config: RekiConfig, dataset_meta: Any = None) -> dict[str, Any]:
    """Build runtime prompt and camera kwargs from `config`."""
    cam_keys, cam_roles = resolve_camera_keys_and_roles(
        list(config.image_features.keys()),
        camera_map=config.camera_map,
        camera_order=config.camera_order,
        max_cameras=config.max_cameras,
    )
    effective_fps = config.fps if config.fps is not None else float(config.chunk_size)
    speed_bins = (
        _compute_episode_speed_bins(dataset_meta, config.speed_bin_width)
        if config.use_speed_metadata
        else None
    )
    return {
        "camera_keys": cam_keys,
        "camera_roles": cam_roles,
        "image_size": config.image_size,
        "use_camera_role_tokens": config.use_camera_role_tokens,
        "prompt_verbosity": config.prompt_verbosity,
        "robot_type": config.robot_type,
        "fps": effective_fps,
        "control_mode": config.control_mode,
        "camera_dropout_prob": config.camera_dropout_prob,
        "pin_overhead_camera": config.pin_overhead_camera,
        "shuffle_cameras": config.shuffle_cameras,
        "embodiment_dropout_prob": config.embodiment_dropout_prob,
        "fps_dropout_prob": config.fps_dropout_prob,
        "use_speed_metadata": config.use_speed_metadata,
        "speed_dropout_prob": config.speed_dropout_prob,
        "speed_bin": config.speed_bin,
        "episode_speed_bins": speed_bins,
    }


def make_reki_pre_post_processors(
    config: RekiConfig,
    dataset_stats: dict[str, dict[str, Tensor]] | None = None,
    dataset_meta: Any = None,
    *,
    stats_already_transformed: bool = False,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Construct the pre-processor and post-processor pipelines for `RekiPolicy`."""
    dataset_meta = dataset_meta or getattr(config, "_runtime_dataset_meta", None)
    config.sync_with_dataset_meta(dataset_meta)

    prepared_stats = _prepare_reki_stats(
        dataset_stats,
        state_slice=config.state_slice,
        slice_state_stats=not stats_already_transformed,
    )
    if prepared_stats is not None:
        _validate_reki_quantile_stats(config, prepared_stats)

    # Ensure NormalizerProcessorStep sees the post-slice state feature width when state_slice is set.
    norm_config = config
    if (
        config.state_slice is not None
        and config.input_features is not None
        and OBS_STATE in config.input_features
        and config.input_features[OBS_STATE].shape != (len(config.state_slice),)
    ):
        from copy import copy

        norm_config = copy(config)
        norm_config.input_features = dict(config.input_features)
        norm_config.input_features[OBS_STATE] = PolicyFeature(
            type=FeatureType.STATE, shape=(len(config.state_slice),)
        )

    relative_step = RelativeActionsProcessorStep(
        enabled=config.use_relative_actions,
        exclude_joints=config.relative_exclude_joints,
        action_names=config.action_feature_names,
    )
    steps = make_default_policy_processor_steps(norm_config, prepared_stats)
    processor_folder = _download_processor_folder(config.vlm_model_id, config.vlm_revision)

    reki_step = RekiPreprocessorStep(
        processor_dir=str(processor_folder),
        **_preprocessor_runtime_settings(config, dataset_meta),
    )

    input_steps: list[ProcessorStep] = [
        steps.rename_observations,
        steps.add_batch_dim,
        relative_step,
        RekiStateActionTransformStep(
            state_slice=config.state_slice,
            state_euler_blocks=config.state_euler_blocks,
            state_recenter_roll=config.state_recenter_roll,
            action_euler_blocks=config.action_euler_blocks,
        ),
        steps.to_device,
        steps.normalize,
        RekiClampAndGripperStep(
            gripper_flip_state=config.gripper_flip_state,
            gripper_flip_action=config.gripper_flip_action,
        ),
        reki_step,
    ]

    output_steps: list[ProcessorStep] = [
        RekiActionDecodeStep(gripper_flip_action=config.gripper_flip_action),
        steps.unnormalize,
        RekiEulerToAxisAngleStep(action_euler_blocks=config.action_euler_blocks),
        AbsoluteActionsProcessorStep(enabled=config.use_relative_actions, relative_step=relative_step),
        steps.to_cpu,
    ]
    return make_policy_processor_pipelines(input_steps=input_steps, output_steps=output_steps)


def make_reki_pre_post_processors_from_pretrained(
    config: RekiConfig,
    pretrained_path: str | Path,
    *,
    revision: str | None = None,
    dataset_stats: dict[str, dict[str, Tensor]] | None = None,
    dataset_meta: Any = None,
    preprocessor_overrides: dict[str, Any] | None = None,
    postprocessor_overrides: dict[str, Any] | None = None,
    preprocessor_config_filename: str = f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json",
    postprocessor_config_filename: str = f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json",
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Load saved REKI pre/post-processors or build fresh ones when fine-tuning a base checkpoint."""
    dataset_meta = dataset_meta or getattr(config, "_runtime_dataset_meta", None)

    if _has_processor_config_file(pretrained_path, preprocessor_config_filename, revision=revision):
        pre_overrides = dict(preprocessor_overrides or {})
        post_overrides = dict(postprocessor_overrides or {})

        # When fine-tuning on a new dataset (dataset_stats provided), refresh stats, prompt settings,
        # and transform steps; leave saved checkpoint pipelines untouched during --resume=true.
        if dataset_stats is not None:
            config.sync_with_dataset_meta(dataset_meta)
            refreshed = _prepare_reki_stats(dataset_stats, state_slice=config.state_slice)
            assert refreshed is not None
            _validate_reki_quantile_stats(config, refreshed)

            pre_overrides[PROCESSOR_STEP_NAME] = _preprocessor_runtime_settings(
                config, dataset_meta
            ) | pre_overrides.get(PROCESSOR_STEP_NAME, {})
            pre_overrides.setdefault(
                "reki_state_action_transform_processor",
                {
                    "state_slice": config.state_slice,
                    "state_euler_blocks": config.state_euler_blocks,
                    "state_recenter_roll": config.state_recenter_roll,
                    "action_euler_blocks": config.action_euler_blocks,
                },
            )
            pre_overrides.setdefault(
                "reki_clamp_and_gripper_processor",
                {
                    "gripper_flip_state": config.gripper_flip_state,
                    "gripper_flip_action": config.gripper_flip_action,
                },
            )
            post_overrides.setdefault(
                "reki_action_decode_processor",
                {
                    "gripper_flip_action": config.gripper_flip_action,
                },
            )
            post_overrides.setdefault(
                "reki_euler_to_axisangle_processor",
                {
                    "action_euler_blocks": config.action_euler_blocks,
                },
            )
            pre_overrides.setdefault("normalizer_processor", {})["stats"] = refreshed
            post_overrides.setdefault("unnormalizer_processor", {})["stats"] = refreshed
            if (
                config.state_slice is not None
                and "normalizer_processor" in pre_overrides
                and "features" in pre_overrides["normalizer_processor"]
            ):
                norm_feats = dict(pre_overrides["normalizer_processor"]["features"])
                if OBS_STATE in norm_feats:
                    norm_feats[OBS_STATE] = PolicyFeature(
                        type=FeatureType.STATE, shape=(len(config.state_slice),)
                    )
                pre_overrides["normalizer_processor"]["features"] = norm_feats

        return load_pretrained_policy_processors(
            pretrained_path,
            revision=revision,
            preprocessor_overrides=pre_overrides or None,
            postprocessor_overrides=post_overrides or None,
            preprocessor_config_filename=preprocessor_config_filename,
            postprocessor_config_filename=postprocessor_config_filename,
            trust_remote_code=config.trust_remote_code,
        )

    # Cross-embodiment base checkpoint (`lerobot/reki-2b`) has no saved processor pipeline:
    # fine-tuning must provide `dataset_stats` (never silently run unnormalized at inference).
    if dataset_stats is None:
        raise ValueError(
            f"Checkpoint {str(pretrained_path)!r} has no saved `{preprocessor_config_filename}` and "
            "`dataset_stats` was not provided. Use a fine-tuned REKI checkpoint for inference or "
            "pass `dataset_stats` when fine-tuning the base checkpoint."
        )

    local_vlm = Path(pretrained_path) / "vlm"
    if local_vlm.is_dir():
        from copy import copy

        config = copy(config)
        config.vlm_model_id = str(local_vlm)

    pre, post = make_reki_pre_post_processors(
        config,
        dataset_stats=dataset_stats,
        dataset_meta=dataset_meta,
    )
    rename_override = (
        (preprocessor_overrides or {}).get("rename_observations_processor", {}).get("rename_map")
    )
    if rename_override:
        for step in pre.steps:
            if hasattr(step, "rename_map"):
                step.rename_map = dict(rename_override)
    device_override = (preprocessor_overrides or {}).get("device_processor", {}).get("device")
    if device_override is not None:
        for step in pre.steps:
            if isinstance(step, DeviceProcessorStep):
                step.device = str(device_override)
                step.__post_init__()
    return pre, post
