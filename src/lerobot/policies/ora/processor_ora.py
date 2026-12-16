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
"""Ora processors: recipe rendering, the conversation of a training window or of one step, and the factories."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import EnvTransition, TransitionKey
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    NormalizerProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    RelativeActionsProcessorStep,
    RenameObservationsProcessorStep,
    RenderRuntimeMessagesStep,
    RenderTrainingMessagesStep,
    UnnormalizerProcessorStep,
    load_pretrained_policy_processors,
    policy_action_to_transition,
    to_absolute_actions,
    to_relative_actions,
    transition_to_policy_action,
)
from lerobot.utils.constants import (
    ACTION,
    MESSAGES_RENDERED,
    OBS_LANGUAGE,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
    POLICY_POSTPROCESSOR_DEFAULT_NAME,
    POLICY_PREPROCESSOR_DEFAULT_NAME,
    QUERY_KIND,
)
from lerobot.utils.language import semantic_message_content_text

from .configuration_ora import OraConfig
from .conversation_ora import (
    ASSISTANT_HEADER,
    TURN_END,
    expand_image_pads,
    image_grid,
    image_token_count,
    load_ora_tokenizer,
    mrope_positions,
    protocol_token_ids,
    reasoning_turn_text,
    state_text,
    user_turn_text,
)

# Training windows: the layout of each sample's token stream.
ORA_POSITION_IDS = f"{OBS_LANGUAGE}.position_ids"
ORA_STEP_IDS = f"{OBS_LANGUAGE}.step_ids"
ORA_PRESERVED = f"{OBS_LANGUAGE}.preserved"
ORA_LOSS_MASK = f"{OBS_LANGUAGE}.loss_mask"
ORA_ACTION_SLOTS = f"{OBS_LANGUAGE}.action_slots"
ORA_IMAGE_STEPS = f"{OBS_LANGUAGE}.image_steps"
# Inference: the user turn of a later step, which carries no task (the opening turn is OBS_LANGUAGE_TOKENS).
ORA_STEP_TOKENS = f"{OBS_LANGUAGE}.step_tokens"
ORA_STEP_ATTENTION_MASK = f"{OBS_LANGUAGE}.step_attention_mask"
# Inference: the opening turn's prompt alone, so the policy sees when the instruction changes mid-episode.
ORA_PROMPT_TOKENS = f"{OBS_LANGUAGE}.prompt_tokens"
ORA_PROMPT_ATTENTION_MASK = f"{OBS_LANGUAGE}.prompt_attention_mask"


@dataclass
class _Step:
    """One policy step of a training window: its tokens, and what each token is for."""

    tokens: list[int] = field(default_factory=list)
    loss: list[bool] = field(default_factory=list)
    slots: list[int] = field(default_factory=list)
    preserved: bool = False
    window_step: int = 0

    def add(self, tokens: Sequence[int], loss: bool = False, slots: Sequence[int] | None = None) -> None:
        self.tokens.extend(tokens)
        self.loss.extend([loss] * len(tokens))
        self.slots.extend(slots if slots is not None else [-1] * len(tokens))


def _batched(value: Any, batch_size: int) -> list:
    if value is None:
        return [None] * batch_size
    if isinstance(value, str) or (isinstance(value, list) and value and isinstance(value[0], dict)):
        return [value] * batch_size
    return list(value)


def _conversation_text(messages: Sequence[dict] | None, targets: Sequence[int] | None, task: str | None):
    """Ora's reading of rendered recipe messages: the user messages make the opening prompt (the task when there
    are none) and each assistant message becomes a reasoning turn, supervised when it is a recipe target."""
    if not messages:
        return task or "", []
    supervised = set(targets or [])
    prompt = "\n".join(
        text
        for message in messages
        if message.get("role") == "user"
        and (text := semantic_message_content_text(message.get("content")).strip())
    )
    reasoning = [
        (text, index in supervised)
        for index, message in enumerate(messages)
        if message.get("role") == "assistant"
        and (text := semantic_message_content_text(message.get("content")).strip())
    ]
    return prompt or task or "", reasoning


def _pad(rows: list[list], value, dtype: torch.dtype) -> Tensor:
    length = max(len(row) for row in rows)
    return torch.tensor([row + [value] * (length - len(row)) for row in rows], dtype=dtype)


@ProcessorStepRegistry.register(name="ora_conversation_processor")
@dataclass
class OraConversationStep(ProcessorStep):
    """Write Ora's conversation as token ids.

    Training (a window of `n_history_steps` steps, state of shape (B, K, D)): the first step that is not padding
    opens the conversation with the task and stays in context; each later step is a user observation turn
    answered with an action turn, which leaves the context of the next steps. Recipe assistant messages become a
    reasoning turn of the window's last step, after which the same observation is sent again and answered with
    the action. Action tokens are placeholders the policy fills with the codec's ids of the window's actions
    (`ORA_ACTION_SLOTS`); with probability `action_history_mask_prob` a past step's action tokens are
    `<|action_mask|>` instead. A step whose whole action chunk lies after the episode's end (`action_is_pad`) is
    answered with `<|robot_task_done|>` and ends the window. Outputs the token ids, padding mask, gapped M-RoPE
    positions, step ids, kept flags, supervised tokens and the window step whose images each observation turn
    shows.

    Inference (state of shape (B, D)): the opening user turn (with the task, or the question of a text query) in
    OBS_LANGUAGE_TOKENS and the user turn of a later step in ORA_STEP_TOKENS, both followed by the assistant
    header, and the prompt alone in ORA_PROMPT_TOKENS.
    """

    tokenizer_name: str
    image_keys: list[str]
    action_tokens_per_step: int
    action_history_mask_prob: float = 0.0
    image_min_pixels: int = 65_536
    image_max_pixels: int = 2_097_152
    tokenizer_revision: str | None = None

    def __post_init__(self) -> None:
        self.tokenizer = load_ora_tokenizer(self.tokenizer_name, self.tokenizer_revision)
        self.token_ids = protocol_token_ids(self.tokenizer)
        self.camera_labels = [key.rsplit(".", 1)[-1] for key in self.image_keys]
        self._header = self._encode(ASSISTANT_HEADER)
        self._turn_end = self._encode(TURN_END)

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _user_turn(self, state: str, prompt: str, image_counts: list[int]) -> list[int]:
        tokens = self._encode(user_turn_text(self.camera_labels, state, prompt))
        return expand_image_pads(tokens, self.token_ids["image_pad"], image_counts)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        observation = dict(transition.get(TransitionKey.OBSERVATION) or {})
        complementary = transition.get(TransitionKey.COMPLEMENTARY_DATA) or {}
        state = observation.get(OBS_STATE)
        if state is None:
            raise ValueError(f"Ora writes the robot state in its prompt, so it needs '{OBS_STATE}'.")
        missing = [key for key in self.image_keys if key not in observation]
        if missing:
            raise ValueError(f"Ora's cameras {missing} are missing from the observation.")
        grids = [
            image_grid(
                observation[key].shape[-2],
                observation[key].shape[-1],
                self.image_min_pixels,
                self.image_max_pixels,
            )
            for key in self.image_keys
        ]
        image_counts = [image_token_count(grid) for grid in grids]
        batch_size = state.shape[0]
        tasks = _batched(complementary.get("task"), batch_size)
        messages = _batched(complementary.get(MESSAGES_RENDERED), batch_size)
        targets = _batched(complementary.get("target_message_indices"), batch_size)
        conversations = [_conversation_text(messages[b], targets[b], tasks[b]) for b in range(batch_size)]

        if state.ndim == 3:
            observation.update(self._training_window(transition, state, grids, image_counts, conversations))
        else:
            states = state_text(state)
            opening = [
                self._user_turn(states[b], conversations[b][0], image_counts) + self._header
                for b in range(batch_size)
            ]
            later = [self._user_turn(states[b], "", image_counts) + self._header for b in range(batch_size)]
            pad = self.token_ids["pad"]
            observation[OBS_LANGUAGE_TOKENS] = _pad(opening, pad, torch.long)
            observation[OBS_LANGUAGE_ATTENTION_MASK] = _pad(
                [[True] * len(t) for t in opening], False, torch.bool
            )
            observation[ORA_STEP_TOKENS] = _pad(later, pad, torch.long)
            observation[ORA_STEP_ATTENTION_MASK] = _pad([[True] * len(t) for t in later], False, torch.bool)
            prompts = [self._encode(conversations[b][0]) for b in range(batch_size)]
            observation[ORA_PROMPT_TOKENS] = _pad(prompts, pad, torch.long)
            observation[ORA_PROMPT_ATTENTION_MASK] = _pad(
                [[True] * len(t) for t in prompts], False, torch.bool
            )

        new_transition = transition.copy()
        new_transition[TransitionKey.OBSERVATION] = observation
        return new_transition

    def _training_window(
        self,
        transition: EnvTransition,
        state: Tensor,
        grids: list[tuple[int, int]],
        image_counts: list[int],
        conversations: list[tuple[str, list[tuple[str, bool]]]],
    ) -> dict[str, Tensor]:
        complementary = transition.get(TransitionKey.COMPLEMENTARY_DATA) or {}
        batch_size, window = state.shape[:2]
        if transition.get(TransitionKey.ACTION) is None:
            raise ValueError("Ora's training windows need the window's actions.")
        is_pad = complementary.get(f"{OBS_STATE}_is_pad")
        is_pad = torch.zeros(batch_size, window, dtype=torch.bool) if is_pad is None else is_pad.bool().cpu()
        # A step whose whole action chunk lies after the episode's last frame ends the task.
        action_pad = complementary.get(f"{ACTION}_is_pad")
        ended = (
            torch.zeros(batch_size, window, dtype=torch.bool)
            if action_pad is None
            else action_pad.bool().cpu().reshape(batch_size, window, -1).all(-1)
        )
        states = state_text(state.reshape(batch_size * window, -1))
        ids = self.token_ids
        action_mask = [ids["action_mask"]] * self.action_tokens_per_step

        rows: dict[str, list[list]] = {key: [] for key in ("tokens", "loss", "slots", "steps", "kept", "pos")}
        image_steps = []
        for b in range(batch_size):
            prompt, reasoning = conversations[b]
            first = int((~is_pad[b]).float().argmax()) if bool((~is_pad[b]).any()) else window - 1
            steps: list[_Step] = []
            for k in range(first, window):
                observation_text = states[b * window + k]
                opening = k == first
                if bool(ended[b, k]):
                    step = _Step(preserved=opening, window_step=k)
                    step.add(self._user_turn(observation_text, prompt if opening else "", image_counts))
                    step.add(self._header)
                    step.add([ids["task_done"]], loss=True)
                    steps.append(step)
                    break
                if k == window - 1 and reasoning:
                    # A reasoning turn ends its step; the same observation then opens the acting step.
                    step = _Step(preserved=True, window_step=k)
                    step.add(self._user_turn(observation_text, prompt if opening else "", image_counts))
                    step.add(self._header)
                    for text, supervised in reasoning:
                        body = self._encode(reasoning_turn_text(text))
                        step.add(body[:-1], loss=supervised)
                        step.add(body[-1:])
                    steps.append(step)
                    opening = False
                step = _Step(preserved=opening, window_step=k)
                step.add(self._user_turn(observation_text, prompt if opening else "", image_counts))
                step.add(self._header)
                if k < window - 1 and bool(torch.rand(()) < self.action_history_mask_prob):
                    step.add(action_mask)
                    step.add(self._turn_end)
                else:
                    first_slot = k * self.action_tokens_per_step
                    step.add(
                        [ids["first_action"]] * self.action_tokens_per_step,
                        loss=True,
                        slots=range(first_slot, first_slot + self.action_tokens_per_step),
                    )
                    step.add(self._turn_end[:1], loss=True)
                    step.add(self._turn_end[1:])
                steps.append(step)

            tokens, loss, slots, step_ids, kept, positions = [], [], [], [], [], []
            preserved_end = 0
            for index, step in enumerate(steps):
                step_positions, end = mrope_positions(step.tokens, grids, preserved_end, ids["image_pad"])
                if step.preserved:
                    preserved_end = end
                tokens += step.tokens
                loss += step.loss
                slots += step.slots
                step_ids += [index] * len(step.tokens)
                kept += [step.preserved] * len(step.tokens)
                positions.append(step_positions)
            rows["tokens"].append(tokens)
            rows["loss"].append(loss)
            rows["slots"].append(slots)
            rows["steps"].append(step_ids)
            rows["kept"].append(kept)
            rows["pos"].append(torch.cat(positions, dim=1).T.tolist())
            image_steps.append([step.window_step for step in steps])

        return {
            OBS_LANGUAGE_TOKENS: _pad(rows["tokens"], ids["pad"], torch.long),
            OBS_LANGUAGE_ATTENTION_MASK: _pad(
                [[True] * len(row) for row in rows["tokens"]], False, torch.bool
            ),
            ORA_LOSS_MASK: _pad(rows["loss"], False, torch.bool),
            ORA_ACTION_SLOTS: _pad(rows["slots"], -1, torch.long),
            ORA_STEP_IDS: _pad(rows["steps"], -1, torch.long),
            ORA_PRESERVED: _pad(rows["kept"], False, torch.bool),
            ORA_POSITION_IDS: _pad(rows["pos"], [0, 0, 0], torch.long).permute(0, 2, 1),
            ORA_IMAGE_STEPS: _pad(image_steps, -1, torch.long),
        }

    def get_config(self) -> dict[str, Any]:
        return {
            "tokenizer_name": self.tokenizer_name,
            "image_keys": self.image_keys,
            "action_tokens_per_step": self.action_tokens_per_step,
            "action_history_mask_prob": self.action_history_mask_prob,
            "image_min_pixels": self.image_min_pixels,
            "image_max_pixels": self.image_max_pixels,
            "tokenizer_revision": self.tokenizer_revision,
        }

    def save_artifacts(self, save_directory: Path) -> dict[str, str]:
        """Save the tokenizer so that the checkpoint loads without the Hub."""
        self.tokenizer.save_pretrained(save_directory / "tokenizer")
        return {"tokenizer_name": "tokenizer"}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


# An arm's block in an end-effector pose: position, 6D rotation (the first two columns of the rotation matrix),
# gripper (absolute).
POSE_POSITION, POSE_ROTATION, POSE_SIZE = slice(0, 3), slice(3, 9), 10


def rot6d_to_matrix(rot6d: Tensor) -> Tensor:
    """Rotation matrices (..., 3, 3) from 6D rotations (..., 6), orthonormalized as upstream (Gram-Schmidt)."""
    first = torch.nn.functional.normalize(rot6d[..., :3], dim=-1)
    third = torch.nn.functional.normalize(torch.cross(first, rot6d[..., 3:], dim=-1), dim=-1)
    second = torch.cross(third, first, dim=-1)
    return torch.stack([first, second, third], dim=-1)


def matrix_to_rot6d(matrix: Tensor) -> Tensor:
    return torch.cat([matrix[..., :, 0], matrix[..., :, 1]], dim=-1)


@ProcessorStepRegistry.register(name="ora_relative_actions_processor")
@dataclass
class OraRelativeActionsProcessorStep(RelativeActionsProcessorStep):
    """Relative actions, with one anchor per step of a training window and end-effector poses composed as poses.

    A window's actions (B, K * chunk, D) hold one chunk per step; each chunk becomes relative to its own step's
    state (B, K, D). The arm blocks starting at `pose_arms` are end-effector poses [x, y, z, 6D rotation,
    gripper], as in the released checkpoint: the action's position is relative to the state's, its rotation is
    `R_action @ R_state^T` and its gripper stays absolute. Other dimensions follow `RelativeActionsProcessorStep`.

    Bound to the policy's action queue (synchronous rollouts and evaluation), the anchor of the chunk being
    played is the state cached `anchor_lag` chunks earlier, matching `OraPolicy.select_action`, which plays the
    chunk predicted `chunk_lag` predictions ago. Unbound (chunk inference), each chunk uses the latest state.
    """

    pose_arms: list[int] = field(default_factory=list)
    anchor_lag: int = 0
    _anchors: deque[Tensor] = field(default_factory=deque, init=False, repr=False)

    def _additive_mask(self, action_dim: int) -> list[bool]:
        mask = self._build_mask(action_dim)
        for start in self.pose_arms:
            mask[start : start + POSE_SIZE] = [False] * POSE_SIZE
        return mask

    def _poses(self, actions: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """The action and state pose blocks, (B, [T,] arms, POSE_SIZE), the state broadcast over time."""
        state = state.to(device=actions.device, dtype=actions.dtype)
        index = torch.tensor(
            [[start + i for i in range(POSE_SIZE)] for start in self.pose_arms], device=actions.device
        )
        action_poses, state_poses = actions[..., index], state[..., index]
        if actions.ndim == 3:
            state_poses = state_poses.unsqueeze(1)
        return action_poses, state_poses.expand_as(action_poses)

    def _write_poses(self, actions: Tensor, poses: Tensor) -> Tensor:
        for arm, start in enumerate(self.pose_arms):
            actions[..., start : start + POSE_SIZE] = poses[..., arm, :]
        return actions

    def relative(self, actions: Tensor, state: Tensor) -> Tensor:
        """Actions relative to `state` (B, D): actions (B, D) or (B, T, D)."""
        relative = to_relative_actions(actions, state, self._additive_mask(actions.shape[-1]))
        if not self.pose_arms:
            return relative
        target, anchor = self._poses(actions, state)
        poses = target.clone()
        poses[..., POSE_POSITION] = target[..., POSE_POSITION] - anchor[..., POSE_POSITION]
        rotation = (
            rot6d_to_matrix(target[..., POSE_ROTATION]) @ rot6d_to_matrix(anchor[..., POSE_ROTATION]).mT
        )
        poses[..., POSE_ROTATION] = matrix_to_rot6d(rotation)
        return self._write_poses(relative, poses)

    def still(self, row: Tensor) -> Tensor:
        """The relative action that holds the anchor: no motion on the relative dimensions (the identity rotation
        on pose arms), `row`'s values on the absolute ones, such as grippers."""
        still = torch.where(torch.tensor(self._additive_mask(row.shape[-1]), device=row.device), 0.0, row)
        for start in self.pose_arms:
            still[..., start + POSE_POSITION.start : start + POSE_POSITION.stop] = 0.0
            still[..., start + POSE_ROTATION.start : start + POSE_ROTATION.stop] = matrix_to_rot6d(
                torch.eye(3, dtype=row.dtype, device=row.device)
            )
        return still

    def absolute(self, actions: Tensor, state: Tensor) -> Tensor:
        """The inverse of `relative`."""
        absolute = to_absolute_actions(actions, state, self._additive_mask(actions.shape[-1]))
        if not self.pose_arms:
            return absolute
        delta, anchor = self._poses(actions, state)
        poses = delta.clone()
        poses[..., POSE_POSITION] = anchor[..., POSE_POSITION] + delta[..., POSE_POSITION]
        rotation = rot6d_to_matrix(delta[..., POSE_ROTATION]) @ rot6d_to_matrix(anchor[..., POSE_ROTATION])
        poses[..., POSE_ROTATION] = matrix_to_rot6d(rotation)
        return self._write_poses(absolute, poses)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        observation = transition.get(TransitionKey.OBSERVATION) or {}
        state = observation.get(OBS_STATE)
        # A text query's observation starts no chunk: it must not take an anchor.
        query = (transition.get(TransitionKey.COMPLEMENTARY_DATA) or {}).get(QUERY_KIND)
        if state is not None and query is None and not self._chunk_in_flight():
            lag = self.anchor_lag if self._count_queued_actions is not None else 0
            self._anchors.append(state)
            while len(self._anchors) > lag + 1:
                self._anchors.popleft()
            self._last_state = self._anchors[0]
        action = transition.get(TransitionKey.ACTION)
        if not self.enabled or state is None or action is None:
            return transition
        if not isinstance(action, Tensor):
            raise ValueError(f"Ora's relative actions need a tensor action, got {type(action)}")
        new_transition = transition.copy()
        if state.ndim == 3:
            batch_size, window, state_dim = state.shape
            chunks = action.reshape(batch_size * window, action.shape[1] // window, action.shape[-1])
            relative = self.relative(chunks, state.reshape(batch_size * window, state_dim))
            new_transition[TransitionKey.ACTION] = relative.reshape(action.shape)
        else:
            new_transition[TransitionKey.ACTION] = self.relative(action, state)
        return new_transition

    def reset(self) -> None:
        super().reset()
        self._anchors.clear()

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "pose_arms": self.pose_arms, "anchor_lag": self.anchor_lag}


@ProcessorStepRegistry.register(name="ora_absolute_actions_processor")
@dataclass
class OraAbsoluteActionsProcessorStep(AbsoluteActionsProcessorStep):
    """Absolute actions from the anchor its paired `OraRelativeActionsProcessorStep` cached, poses included."""

    def action(self, action: PolicyAction) -> PolicyAction:
        if not self.enabled:
            return action
        if not isinstance(self.relative_step, OraRelativeActionsProcessorStep):
            raise RuntimeError(
                "OraAbsoluteActionsProcessorStep needs its paired OraRelativeActionsProcessorStep."
            )
        state = self.relative_step.get_cached_state()
        if state is None:
            raise RuntimeError("No anchor state is cached: run the preprocessor before the postprocessor.")
        return self.relative_step.absolute(action, state)


def _conversation_step(config: OraConfig) -> OraConversationStep:
    if config.action_codec_config is None:
        raise ValueError("Build the Ora policy first: its processors need the action codec's configuration.")
    codec = config.action_codec_config
    return OraConversationStep(
        tokenizer_name=config.vlm,
        tokenizer_revision=config.vlm_revision,
        image_keys=list(config.image_features),
        action_tokens_per_step=int(codec["latent_positions"]) * int(codec["fsq_groups"]),
        action_history_mask_prob=config.action_history_mask_prob,
        image_min_pixels=config.image_min_pixels,
        image_max_pixels=config.image_max_pixels,
    )


def make_ora_pre_post_processors(
    config: OraConfig,
    dataset_stats: dict[str, dict[str, Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    if config.input_features is None or config.output_features is None or config.device is None:
        raise ValueError("Ora's processors need the policy's input and output features and a device.")
    recipe = None
    if config.recipe is not None:
        from lerobot.datasets import TrainingRecipe  # recipes need the dataset extra

        recipe = TrainingRecipe.from_dict(config.recipe)
    action_dim = config.output_features[ACTION].shape[-1]
    if any(start < 0 or start + POSE_SIZE > action_dim for start in config.pose_action_arms):
        raise ValueError(
            f"pose_action_arms {config.pose_action_arms} must start {POSE_SIZE}-dim blocks in the action."
        )
    relative_step = OraRelativeActionsProcessorStep(
        enabled=config.use_relative_actions,
        exclude_joints=config.relative_exclude_joints,
        action_names=config.action_feature_names,
        pose_arms=config.pose_action_arms,
        anchor_lag=config.chunk_lag,
    )
    input_steps = [
        RenameObservationsProcessorStep(rename_map={}),
        AddBatchDimensionProcessorStep(),
        relative_step,
        NormalizerProcessorStep(
            features={**config.input_features, **config.output_features},
            norm_map=config.normalization_mapping,
            stats=dataset_stats,
        ),
        RenderRuntimeMessagesStep(recipe=recipe),
        RenderTrainingMessagesStep(recipe=recipe),
        _conversation_step(config),
        DeviceProcessorStep(device=config.device),
    ]
    output_steps = [
        UnnormalizerProcessorStep(
            features=config.output_features, norm_map=config.normalization_mapping, stats=dataset_stats
        ),
        OraAbsoluteActionsProcessorStep(enabled=config.use_relative_actions, relative_step=relative_step),
        DeviceProcessorStep(device="cpu"),
    ]
    return (
        PolicyProcessorPipeline[dict[str, Any], dict[str, Any]](
            steps=input_steps, name=POLICY_PREPROCESSOR_DEFAULT_NAME
        ),
        PolicyProcessorPipeline[PolicyAction, PolicyAction](
            steps=output_steps,
            name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        ),
    )


def make_ora_pre_post_processors_from_pretrained(
    config: OraConfig,
    pretrained_path: str,
    *,
    revision: str | None = None,
    dataset_stats: dict[str, dict[str, Tensor]] | None = None,
    dataset_meta: Any | None = None,
    preprocessor_overrides: dict[str, Any] | None = None,
    postprocessor_overrides: dict[str, Any] | None = None,
    preprocessor_config_filename: str = f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json",
    postprocessor_config_filename: str = f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json",
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Load the checkpoint's pipelines, re-pinning the settings the active config owns.

    A fine-tuning run's cameras, action codec, history masking and relative actions come from its config, not
    from the saved pipeline: fine-tuning the released checkpoint, whose actions are relative poses, on a
    joint-space robot must not keep its pose arms. Overrides lerobot-train passes for the generic relative and
    absolute action steps go to Ora's.
    """
    del dataset_stats, dataset_meta
    codec = config.action_codec_config or {}
    overrides: dict[str, dict[str, Any]] = {
        "ora_conversation_processor": {
            "image_keys": list(config.image_features),
            "action_tokens_per_step": int(codec.get("latent_positions", 0)) * int(codec.get("fsq_groups", 0)),
            "action_history_mask_prob": config.action_history_mask_prob,
            "image_min_pixels": config.image_min_pixels,
            "image_max_pixels": config.image_max_pixels,
        },
        "ora_relative_actions_processor": {
            "enabled": config.use_relative_actions,
            "exclude_joints": config.relative_exclude_joints,
            "action_names": config.action_feature_names,
            "pose_arms": config.pose_action_arms,
            "anchor_lag": config.chunk_lag,
        },
    }
    for step, values in (preprocessor_overrides or {}).items():
        name = "ora_relative_actions_processor" if step == "relative_actions_processor" else step
        overrides[name] = {**overrides.get(name, {}), **values}
    output_overrides: dict[str, dict[str, Any]] = {
        "ora_absolute_actions_processor": {"enabled": config.use_relative_actions}
    }
    for step, values in (postprocessor_overrides or {}).items():
        name = "ora_absolute_actions_processor" if step == "absolute_actions_processor" else step
        output_overrides[name] = {**output_overrides.get(name, {}), **values}
    return load_pretrained_policy_processors(
        pretrained_path,
        revision=revision,
        preprocessor_overrides=overrides,
        postprocessor_overrides=output_overrides,
        preprocessor_config_filename=preprocessor_config_filename,
        postprocessor_config_filename=postprocessor_config_filename,
        trust_remote_code=config.trust_remote_code,
    )
