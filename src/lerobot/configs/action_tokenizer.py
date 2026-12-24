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
"""Action tokenizers that `lerobot-train-tokenizer` trains, selected with `--tokenizer.type`."""

import abc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import draccus
import numpy as np

from .types import NormalizationMode


@dataclass
class ActionTokenizerConfig(draccus.ChoiceRegistry, abc.ABC):
    """An action tokenizer trained on a dataset's action chunks.

    `lerobot-train-tokenizer` extracts the chunks (episode sampling, relative transform, encoded dimensions,
    normalization), then calls `train`. A subclass registers with `@ActionTokenizerConfig.register_subclass(name)`
    and holds its own options, set on the command line as `--tokenizer.type=<name> --tokenizer.<option>=...`.
    """

    @property
    def type(self) -> str:
        choice_name = self.get_choice_name(self.__class__)
        if not isinstance(choice_name, str):
            raise TypeError(f"Expected string from get_choice_name, got {type(choice_name)}")
        return choice_name

    @property
    @abc.abstractmethod
    def default_normalization_mode(self) -> NormalizationMode:
        """The normalization applied to the chunks when `--normalization_mode` is not set."""

    @property
    def supported_normalization_modes(self) -> tuple[NormalizationMode, ...] | None:
        """The normalizations the tokenizer accepts, or None for any."""
        return None

    @abc.abstractmethod
    def train(
        self, chunks: np.ndarray, action_names: list[str], relative_names: list[str], output_dir: Path
    ) -> dict[str, Any]:
        """Train on chunks of shape (N, horizon, action_dim) and save the tokenizer to `output_dir`.

        `action_names` names the chunks' last dimension, `relative_names` those of its dimensions made relative to
        the state. Returns metadata about the trained tokenizer (for
        instance compression or reconstruction statistics), written with the run's options to `metadata.json`.
        """
