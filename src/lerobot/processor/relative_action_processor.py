# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import EnvTransition, PolicyAction, TransitionKey
from lerobot.utils.constants import OBS_STATE

from .delta_action_processor import MapDeltaActionToRobotActionStep, MapTensorToDeltaActionDictStep
from .pipeline import PolicyActionProcessorStep, PolicyProcessorPipeline, ProcessorStep, ProcessorStepRegistry

if TYPE_CHECKING:  # a runtime import would be circular: ``pretrained`` imports from this package
    from lerobot.policies import PreTrainedPolicy

# Re-export for backward compatibility
__all__ = [
    "MapDeltaActionToRobotActionStep",
    "MapTensorToDeltaActionDictStep",
    "RelativeActionsProcessorStep",
    "AbsoluteActionsProcessorStep",
    "bind_relative_anchor",
    "to_relative_actions",
    "to_absolute_actions",
]


def _state_offset(
    actions: Tensor, state: Tensor, mask: Sequence[bool], state_index: Sequence[int | None] | None
) -> Tensor:
    """The state laid out over the action dims, zero wherever the action stays absolute.

    Action dim ``i`` is anchored on state dim ``state_index[i]``, or on state dim ``i`` when
    ``state_index`` is None. A relative action dim without a state dim is an error.
    """
    # _last_state is cached before DeviceProcessorStep moves the transition, so it can be on CPU
    # while the actions are on CUDA.
    state = state.to(device=actions.device, dtype=actions.dtype)
    # A temporally stacked observation (a policy whose ``observation_delta_indices`` spans several
    # frames, e.g. VLA-JEPA or LingBot-VA) hands over a (B, T_obs, state_dim) state. The anchor is
    # the CURRENT frame -- delta 0, i.e. index 0.
    if state.ndim == 3:
        state = state[:, 0]
    anchors = list(range(state.shape[-1])) if state_index is None else list(state_index)
    unanchored = [i for i, m in enumerate(mask) if m and (i >= len(anchors) or anchors[i] is None)]
    if unanchored:
        raise ValueError(
            f"Action dims {unanchored} are set to be relative but have no state dim to anchor on. "
            "Keep them absolute with `exclude_joints`."
        )
    # Lay the state out in action order; a dim without an anchor reads dim 0 under a zero mask.
    state = state[..., [0 if j is None else j for j in anchors]]
    dims = min(len(mask), len(anchors), actions.shape[-1])
    mask_t = torch.tensor(mask[:dims], dtype=actions.dtype, device=actions.device)
    offset = actions.new_zeros(*state.shape[:-1], actions.shape[-1])
    offset[..., :dims] = state[..., :dims] * mask_t
    # Broadcast the anchor over the action horizon.
    return offset.unsqueeze(-2) if actions.ndim == 3 else offset


def to_relative_actions(
    actions: Tensor, state: Tensor, mask: Sequence[bool], state_index: Sequence[int | None] | None = None
) -> Tensor:
    """Convert absolute actions to relative: relative = action - state (for masked dims).

    Args:
        actions: (B, T, action_dim) or (B, action_dim).
        state: (B, state_dim), or (B, T_obs, state_dim) for a temporally stacked
            observation (collapsed to the current frame). Broadcast across time dimension.
        mask: Which dims to convert. Can be shorter than action_dim.
        state_index: The state dim each action dim is anchored on (None for an absolute dim).
            Defaults to the same index, i.e. the state lists the action's joints first, in order.
    """
    return actions - _state_offset(actions, state, mask, state_index)


def to_absolute_actions(
    actions: Tensor, state: Tensor, mask: Sequence[bool], state_index: Sequence[int | None] | None = None
) -> Tensor:
    """Convert relative actions back to absolute: absolute = relative + state (for masked dims).

    Args:
        actions: (B, T, action_dim) or (B, action_dim).
        state: (B, state_dim), or (B, T_obs, state_dim) for a temporally stacked
            observation (collapsed to the current frame). Broadcast across time dimension.
        mask: Which dims to convert. Can be shorter than action_dim.
        state_index: The state dim each action dim is anchored on (None for an absolute dim).
            Defaults to the same index, i.e. the state lists the action's joints first, in order.
    """
    return actions + _state_offset(actions, state, mask, state_index)


@ProcessorStepRegistry.register("relative_actions_processor")
@dataclass
class RelativeActionsProcessorStep(ProcessorStep):
    """Converts absolute actions to relative actions (action -= state) for masked dimensions.

    Mirrors OpenPI's DeltaActions transform. Applied during preprocessing so the model
    trains on relative offsets instead of absolute positions.
    Caches the last seen state so a paired AbsoluteActionsProcessorStep can reverse
    the conversion during postprocessing.

    Each action dim is anchored on the state dim of the same name. Without names for both
    features, action dim ``i`` is anchored on state dim ``i``.

    Attributes:
        enabled: Whether to apply the relative conversion.
        exclude_joints: Joint names to keep absolute (not converted to relative).
        action_names: Action dimension names from dataset metadata, used to build
            the mask from exclude_joints and to pair action dims with state dims.
        state_names: State dimension names from dataset metadata, used to pair action dims
            with state dims.
    """

    enabled: bool = False
    exclude_joints: list[str] = field(default_factory=list)
    action_names: list[str] | None = None
    state_names: list[str] | None = None
    _last_state: torch.Tensor | None = field(default=None, init=False, repr=False)
    _count_queued_actions: Callable[[], int] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # Grouped metadata ({"motors": [...]}) keeps the per-dim names in its values.
        for attr in ("action_names", "state_names"):
            names = getattr(self, attr)
            if isinstance(names, dict):
                setattr(self, attr, [name for group in names.values() for name in group])

    def _build_mask(self, action_dim: int) -> list[bool]:
        if not self.exclude_joints or self.action_names is None:
            return [True] * action_dim

        exclude_tokens = [str(name).lower() for name in self.exclude_joints if name]
        if not exclude_tokens:
            return [True] * action_dim

        mask = []
        for name in self.action_names[:action_dim]:
            action_name = str(name).lower()
            is_excluded = any(token == action_name or token in action_name for token in exclude_tokens)
            mask.append(not is_excluded)

        if len(mask) < action_dim:
            mask.extend([True] * (action_dim - len(mask)))

        return mask

    def _state_index(self, action_dim: int, state_dim: int) -> list[int | None] | None:
        """The state dim of the same name as each action dim, or None when the names can't pair them."""
        action_names, state_names = self.action_names, self.state_names
        if (
            not action_names
            or not state_names
            or len(action_names) != action_dim
            or len(state_names) != state_dim
        ):
            return None
        position: dict[str, int] = {}
        for j, name in enumerate(state_names):
            position.setdefault(name, j)
        index = [position.get(name) for name in action_names]
        mask = self._build_mask(action_dim)
        unpaired = [name for name, j, m in zip(action_names, index, mask, strict=True) if m and j is None]
        if unpaired:
            raise ValueError(
                f"Relative actions anchor each action dim on the state dim of the same name, and the state "
                f"has no {unpaired}. Keep them absolute with `exclude_joints`."
            )
        return index

    def _anchors(self, action: Tensor, state: Tensor) -> tuple[list[bool], list[int | None] | None]:
        mask = self._build_mask(action.shape[-1])
        return mask, self._state_index(action.shape[-1], state.shape[-1])

    def to_relative(self, action: Tensor, state: Tensor) -> Tensor:
        """``action`` relative to ``state``, with this step's excluded joints and name pairing."""
        return to_relative_actions(action, state, *self._anchors(action, state))

    def to_absolute(self, action: Tensor, state: Tensor) -> Tensor:
        """Inverse of :meth:`to_relative`."""
        return to_absolute_actions(action, state, *self._anchors(action, state))

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        observation = transition.get(TransitionKey.OBSERVATION, {})
        state = observation.get(OBS_STATE) if observation else None

        # Cache state for the paired AbsoluteActionsProcessorStep -- but hold it for as long
        # as the policy is still serving the chunk that was generated against it. A fresh
        # chunk re-anchors on the tick the queue runs dry.
        if state is not None and not self._chunk_in_flight():
            self._last_state = state

        if not self.enabled:
            return transition

        new_transition = transition.copy()
        action = new_transition.get(TransitionKey.ACTION)
        if action is None or state is None:
            return new_transition
        if not isinstance(action, torch.Tensor):
            raise ValueError(f"RelativeActionsProcessorStep expects a tensor action, got {type(action)}")

        new_transition[TransitionKey.ACTION] = self.to_relative(action, state)
        return new_transition

    def reset(self) -> None:
        self._last_state = None

    def _chunk_in_flight(self) -> bool:
        """Whether the policy still holds actions generated against the cached anchor."""
        return self._count_queued_actions is not None and self._count_queued_actions() > 0

    def bind_action_queue(self, count_queued_actions: Callable[[], int] | None) -> None:
        self._count_queued_actions = count_queued_actions

    def get_cached_state(self) -> torch.Tensor | None:
        """Return the cached ``observation.state`` used as the reference point for relative/absolute action conversions."""
        return self._last_state

    def get_config(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "exclude_joints": self.exclude_joints,
            "action_names": self.action_names,
            "state_names": self.state_names,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


@ProcessorStepRegistry.register("absolute_actions_processor")
@dataclass
class AbsoluteActionsProcessorStep(PolicyActionProcessorStep):
    """Converts relative actions back to absolute actions (action += state) for all dimensions.

    Mirrors OpenPI's AbsoluteActions transform. Applied during postprocessing so
    predicted relative offsets are converted back to absolute positions for execution.
    Reads the cached state from its paired RelativeActionsProcessorStep.

    Attributes:
        enabled: Whether to apply the absolute conversion.
        relative_step: Reference to the paired RelativeActionsProcessorStep that caches state.
    """

    enabled: bool = False
    relative_step: RelativeActionsProcessorStep | None = field(default=None, repr=False)

    skip_if_missing = True

    def action(self, action: PolicyAction) -> PolicyAction:
        if not self.enabled:
            return action

        if self.relative_step is None:
            raise RuntimeError(
                "AbsoluteActionsProcessorStep requires a paired RelativeActionsProcessorStep "
                "but relative_step is None. Ensure relative_step is set when constructing the postprocessor."
            )

        cached_state = self.relative_step.get_cached_state()
        if cached_state is None:
            raise RuntimeError(
                "AbsoluteActionsProcessorStep requires state from RelativeActionsProcessorStep "
                "but no state has been cached. Ensure the preprocessor runs before the postprocessor."
            )

        return self.relative_step.to_absolute(action, cached_state)

    def get_config(self) -> dict[str, Any]:
        return {"enabled": self.enabled}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


def bind_relative_anchor(
    policy: "PreTrainedPolicy", pipeline: PolicyProcessorPipeline[Any, Any]
) -> RelativeActionsProcessorStep | None:
    """Let ``pipeline``'s relative-action step hold a chunk's anchor until the chunk drains.

    Call once wherever a policy and its preprocessor are built together; a disabled step counts
    as absent. Returns the step that was bound, or ``None`` if the pipeline has no enabled one.
    """
    step = next((s for s in pipeline.get_steps(RelativeActionsProcessorStep) if s.enabled), None)
    if step is not None:
        step.bind_action_queue(policy.count_queued_actions)
    return step
