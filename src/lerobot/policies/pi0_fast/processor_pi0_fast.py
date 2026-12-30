#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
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

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import snapshot_download

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import TransitionKey
from lerobot.processor import (
    ACTION_TOKENIZER_DIR,
    AbsoluteActionsProcessorStep,
    ActionTokenizerProcessorStep,
    ComplementaryDataProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    RelativeActionsProcessorStep,
    TokenizerProcessorStep,
    decode_fast_actions,
    load_pretrained_policy_processors,
    make_default_policy_processor_steps,
    make_policy_processor_pipelines,
    paligemma_ids_to_fast_ids,
)
from lerobot.utils.constants import OBS_STATE
from lerobot.utils.hub import split_hub_reference

from .configuration_pi0_fast import PI0FastConfig


@ProcessorStepRegistry.register(name="pi0_fast_prepare_state_tokenizer_processor_step")
@dataclass
class Pi0FastPrepareStateAndLanguageTokenizerProcessorStep(ComplementaryDataProcessorStep):
    """
    Processor step to prepare the state and tokenize the language input.
    """

    max_state_dim: int = 32
    task_key: str = "task"

    def complementary_data(self, complementary_data: dict[str, Any]) -> dict[str, Any]:
        state = (self.transition.get(TransitionKey.OBSERVATION) or {}).get(OBS_STATE)
        if state is None:
            raise ValueError("State is required for PI0Fast")
        tasks = complementary_data.get(self.task_key)
        if tasks is None:
            raise ValueError("No task found in complementary data")

        # State should already be normalized to [-1, 1] by the NormalizerProcessorStep that runs before this step
        # Discretize into 256 bins (see openpi `PaligemmaTokenizer.tokenize()`)
        state_np: np.ndarray = state.cpu().numpy()
        discretized_states = np.asarray(np.digitize(state_np, bins=np.linspace(-1, 1, 256 + 1)[:-1])) - 1

        full_prompts = []
        for i, task in enumerate(tasks):
            cleaned_text = task.strip().replace("_", " ").replace("\n", " ")
            state_str = " ".join(map(str, discretized_states[i]))
            full_prompt = f"Task: {cleaned_text}, State: {state_str};\n"
            full_prompts.append(full_prompt)

        complementary_data[self.task_key] = full_prompts
        return complementary_data

    def get_config(self) -> dict[str, Any]:
        return {"task_key": self.task_key, "max_state_dim": self.max_state_dim}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """
        This step does not alter the feature definitions.
        """
        return features


def make_pi0_fast_pre_post_processors(
    config: PI0FastConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """
    Constructs pre-processor and post-processor pipelines for the PI0Fast policy.

    The pre-processing pipeline prepares input data for the model by:
    1. Renaming features to match pretrained configurations.
    2. Normalizing input and output features based on dataset statistics.
    3. Adding a batch dimension.
    4. Appending a newline character to the task description for tokenizer compatibility.
    5. Tokenizing the text prompt using the PaliGemma tokenizer.
    6. Moving all data to the specified device.

    The post-processing pipeline handles the model's output by:
    1. Moving data to the CPU.
    2. Unnormalizing the output features to their original scale.

    Args:
        config: The configuration object for the PI0Fast policy.
        dataset_stats: A dictionary of statistics for normalization.
        preprocessor_kwargs: Additional arguments for the pre-processor pipeline.
        postprocessor_kwargs: Additional arguments for the post-processor pipeline.

    Returns:
        A tuple containing the configured pre-processor and post-processor pipelines.
    """
    relative_step = RelativeActionsProcessorStep(
        enabled=config.use_relative_actions,
        exclude_joints=getattr(config, "relative_exclude_joints", []),
        action_names=getattr(config, "action_feature_names", None),
    )

    steps = make_default_policy_processor_steps(config, dataset_stats)

    # Pi0Fast order: relative → normalize → tokenize → model → unnormalize → absolute
    # This matches pi0/pi0.5: RelativeActionsProcessorStep runs first on raw absolute actions,
    # caching the raw state. NormalizerProcessorStep then normalizes the raw relative actions,
    # so the normalizer (and action tokenizer) sees delta values — relative stats are required.
    # NOTE: RelativeActionsProcessorStep only modifies the action in the transition; it reads
    # state from the observation but does not change it. NormalizerProcessorStep still runs
    # before Pi0FastPrepareStateAndLanguageTokenizerProcessorStep, so the state tokenizer
    # continues to receive normalized state in [-1, 1] as expected.
    input_steps: list[ProcessorStep] = [
        steps.rename_observations,  # To mimic the same processor as pretrained one
        steps.add_batch_dim,
        relative_step,
        steps.normalize,
        Pi0FastPrepareStateAndLanguageTokenizerProcessorStep(max_state_dim=config.max_state_dim),
        TokenizerProcessorStep(
            tokenizer_name=config.text_tokenizer_name,
            max_length=config.tokenizer_max_length,
            padding_side="right",
            padding="max_length",
        ),
        _make_action_tokenizer(config, config.action_tokenizer_name),
        steps.to_device,
    ]

    output_steps: list[ProcessorStep] = [
        steps.unnormalize,
        AbsoluteActionsProcessorStep(enabled=config.use_relative_actions, relative_step=relative_step),
        steps.to_cpu,
    ]

    return make_policy_processor_pipelines(input_steps=input_steps, output_steps=output_steps)


def _make_action_tokenizer(config: PI0FastConfig, name: str) -> ActionTokenizerProcessorStep:
    return ActionTokenizerProcessorStep(
        action_tokenizer_name=name,
        trust_remote_code=config.trust_remote_code,
        max_action_tokens=config.max_action_tokens,
        fast_skip_tokens=config.fast_skip_tokens,
        paligemma_tokenizer_name=config.text_tokenizer_name,
    )


class PI0FastActionDecoder:
    """Convert generated PaliGemma IDs to normalized action chunks without policy weights."""

    def __init__(self, tokenizer: ActionTokenizerProcessorStep, *, validate_prefix: bool) -> None:
        self.text_tokenizer = tokenizer.paligemma_tokenizer
        self.action_tokenizer = tokenizer.action_tokenizer
        self.fast_skip_tokens = tokenizer.fast_skip_tokens
        self.validate_prefix = validate_prefix
        self.bos_token_id = self.text_tokenizer.bos_token_id
        self.end_token_id = self.text_tokenizer.convert_tokens_to_ids("|")
        self.prefix = self.text_tokenizer.encode("Action: ", add_special_tokens=False)

    @classmethod
    def from_config(cls, config: PI0FastConfig) -> "PI0FastActionDecoder":
        """Use the tokenizer saved with the checkpoint unless the user selected another one."""
        name = config.action_tokenizer_name
        if config.pretrained_path is not None:
            name = (
                find_saved_action_tokenizer(config.pretrained_path, name, revision=config.pretrained_revision)
                or name
            )
        try:
            tokenizer = _make_action_tokenizer(config, name)
        except (OSError, ValueError, RuntimeError) as error:
            hint = (
                ""
                if config.trust_remote_code
                else (" If the tokenizer needs custom code, review it before setting trust_remote_code=True.")
            )
            raise RuntimeError(f"Failed to load required tokenizers for π0-FAST.{hint}") from error
        return cls(tokenizer, validate_prefix=config.validate_action_token_prefix)

    def decode(self, tokens: torch.Tensor, action_horizon: int, action_dim: int) -> torch.Tensor:
        """Decode one sequence or a batch on the input device using the full training horizon."""
        single = tokens.ndim == 1
        rows = tokens.unsqueeze(0) if single else tokens

        # FAST runs on the CPU. Transfer the batch once and keep the IDs there until after the inverse DCT.
        sequences = []
        for row in rows.tolist():
            if self.validate_prefix and self.text_tokenizer.convert_ids_to_tokens(row[:2]) != ["Action", ":"]:
                raise ValueError("Expected generated action tokens to start with 'Action:'.")
            if self.end_token_id in row:
                row = row[: row.index(self.end_token_id)]
            # A model can repeat the prefix inside a sequence.
            ids = []
            i = 0
            while i < len(row):
                if self.prefix and row[i : i + len(self.prefix)] == self.prefix:
                    i += len(self.prefix)
                else:
                    ids.append(
                        paligemma_ids_to_fast_ids(
                            row[i], self.text_tokenizer.vocab_size, self.fast_skip_tokens
                        )
                    )
                    i += 1
            sequences.append(ids)

        decoded = decode_fast_actions(
            self.action_tokenizer, sequences, action_dim, time_horizon=action_horizon, relaxed=True
        )
        actions = torch.as_tensor(decoded, dtype=torch.float32, device=tokens.device)
        return actions[0] if single else actions


def find_saved_action_tokenizer(
    pretrained_path: str | Path, action_tokenizer_name: str, *, revision: str | None = None
) -> str | None:
    """Return the FAST tokenizer folder the processor saved in a checkpoint, if it can be used.

    The policy decodes with this folder and the processor encodes with it, so both sides use the
    same tokenizer.

    Args:
        pretrained_path: Local checkpoint directory or Hub repository.
        action_tokenizer_name: Tokenizer the policy is configured with.
        revision: Hub revision of the checkpoint.

    Returns:
        The saved folder, or ``None`` when the checkpoint has none (checkpoints saved before the
        processor stored its tokenizer) or was trained with a different ``action_tokenizer_name``.
    """
    if Path(pretrained_path).is_dir():
        root = Path(pretrained_path)
    else:
        try:
            root = Path(
                snapshot_download(
                    str(pretrained_path),
                    allow_patterns=["config.json", f"{ACTION_TOKENIZER_DIR}/*"],
                    revision=revision,
                )
            )
        except OSError:
            # Missing from the Hub, or not cached while offline: use the configured tokenizer.
            return None
    folder = root / ACTION_TOKENIZER_DIR
    config_file = root / "config.json"
    if not (folder / "processor_config.json").is_file() or not config_file.is_file():
        return None
    # Fine-tuning with another tokenizer keeps the configured one.
    if json.loads(config_file.read_text()).get("action_tokenizer_name") != action_tokenizer_name:
        return None
    return str(folder)


def make_pi0_fast_pre_post_processors_from_pretrained(
    config: PI0FastConfig, pretrained_path: str, **kwargs: Any
) -> tuple[PolicyProcessorPipeline, PolicyProcessorPipeline]:
    """Apply repo@revision overrides before loading saved processor steps.

    The action tokenizer step also encodes with the tokenizer the policy decodes with: the copy saved
    in the checkpoint, or ``config.action_tokenizer_name`` when fine-tuning with another tokenizer.
    """
    kwargs.pop("dataset_stats", None)
    kwargs.pop("dataset_meta", None)
    overrides = deepcopy(kwargs.pop("preprocessor_overrides", None) or {})
    for step, key, name in (
        ("tokenizer_processor", "tokenizer_name", config.text_tokenizer_name),
        ("action_tokenizer_processor", "paligemma_tokenizer_name", config.text_tokenizer_name),
    ):
        if split_hub_reference(name)[1] is not None:
            overrides.setdefault(step, {}).setdefault(key, name)
    # A pinned action_tokenizer_name is applied below only without a saved copy, so a checkpoint
    # never downloads the tokenizer it already holds.
    saved_tokenizer = find_saved_action_tokenizer(
        pretrained_path, config.action_tokenizer_name, revision=kwargs.get("revision")
    )
    if saved_tokenizer is None:
        overrides.setdefault("action_tokenizer_processor", {}).setdefault(
            "action_tokenizer_name", config.action_tokenizer_name
        )
    return load_pretrained_policy_processors(
        pretrained_path,
        preprocessor_overrides=overrides,
        trust_remote_code=config.trust_remote_code,
        **kwargs,
    )
