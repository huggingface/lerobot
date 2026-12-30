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
"""A policy as one step of a processor pipeline: preprocess, predict, postprocess."""

from __future__ import annotations

from typing import Any

import torch

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import EnvTransition, PolicyPrediction
from lerobot.policies import PreTrainedPolicy
from lerobot.processor import DataProcessorPipeline, ProcessorStep, batch_to_transition, transition_to_batch
from lerobot.utils.constants import ACTION, PREDICTED_ACTION, PREDICTION, PREDICTION_PREFIX


class PolicyProcessorStep(ProcessorStep):
    """Runs a policy's ``predict_action_chunk`` on the preprocessed batch.

    The policy returns ``action`` (its chunk, in model coordinates) and possibly ``prediction.*``
    keys. The transition's prediction keeps all of it untouched, the chunk as ``prediction.action``,
    and its ``action`` starts from a copy of the chunk, which the postprocessor steps turn into
    the command to execute.

    Not serializable: pipelines saved with a checkpoint hold the processors around it.
    """

    def __init__(self, policy: PreTrainedPolicy) -> None:
        """Wrap ``policy``."""
        self.policy = policy

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """Predict a chunk from the transition's observation and complementary data."""
        return batch_to_transition(self.predict(transition_to_batch(transition)))

    def predict(self, batch: dict[str, Any]) -> dict[str, Any]:
        """The preprocessed batch with the policy's ``action`` and ``prediction`` added."""
        output = dict(self.policy.predict_action_chunk(batch))
        action = output.pop(ACTION, None)
        name = type(self.policy).__name__
        if not isinstance(action, torch.Tensor):
            raise TypeError(f"{name}.predict_action_chunk must return an action tensor.")
        if PREDICTED_ACTION in output:
            raise ValueError(f"{PREDICTED_ACTION!r} is reserved for the original action chunk.")
        if unknown := [key for key in output if not key.startswith(PREDICTION_PREFIX)]:
            raise ValueError(f"{name}.predict_action_chunk returned keys outside prediction.*: {unknown}.")
        return with_actions(batch, action, output)

    def reset(self) -> None:
        """Start a new episode."""
        self.policy.reset()

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """The policy adds the action; observation features pass through."""
        return features


def with_actions(
    batch: dict[str, Any], action: torch.Tensor, predictions: PolicyPrediction | None = None
) -> dict[str, Any]:
    """Keep the original model actions separate from the copy for postprocessing."""
    prediction: PolicyPrediction = {PREDICTED_ACTION: action, **(predictions or {})}
    return {**batch, ACTION: action.clone(), PREDICTION: prediction}


def make_inference_pipeline(
    preprocessor: DataProcessorPipeline,
    policy: PreTrainedPolicy,
    postprocessor: DataProcessorPipeline,
) -> DataProcessorPipeline[dict[str, Any], dict[str, Any]]:
    """One pipeline from a raw batch to the command to execute: ``pre -> policy -> post``.

    Its output batch holds ``action`` (canonical, ready to execute) and ``prediction`` (what
    the policy returned, its chunk as ``prediction.action`` in model coordinates).
    ``reset()`` resets the processors and the policy.
    """
    return DataProcessorPipeline(
        steps=[*preprocessor.steps, PolicyProcessorStep(policy), *postprocessor.steps],
        name="inference",
        to_transition=preprocessor.to_transition,
        to_output=postprocessor.to_output,
    )
