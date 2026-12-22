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

from typing import Any

from lerobot.utils.constants import ACTION, OBS_PREFIX, REWARD


class DeltaIndicesMixin:
    """Define default frame offsets for observations, actions and rewards."""

    @property
    def observation_delta_indices(self) -> list[int] | None:
        return None

    @property
    def action_delta_indices(self) -> list[int] | None:
        return None

    @property
    def reward_delta_indices(self) -> list[int] | None:
        return None

    def get_delta_indices(self, features: dict[str, dict[str, Any]]) -> dict[str, list[int] | None]:
        """Return the model's default frame offsets by feature key.

        To customize a window, call `super().get_delta_indices(features)` and update the desired key.

        Args:
            features (`dict[str, dict[str, Any]]`):
                Feature definitions by key, such as `ds_meta.features`. Text features are skipped.

        Returns:
            `dict[str, list[int] | None]`: Frame offsets relative to the current frame.
            Omit a key or use `None` for the current frame alone. Use `[0]` to include a time mask.

        Example:
            ```python
            >>> from lerobot.policies import DiffusionConfig
            >>> class ForceConfig(DiffusionConfig):
            ...     def get_delta_indices(self, features):
            ...         delta_indices = super().get_delta_indices(features)
            ...         if "observation.force" in features:
            ...             delta_indices["observation.force"] = [-2, -1, 0]
            ...         return delta_indices
            >>> cfg = ForceConfig(device="cpu", n_obs_steps=2)
            >>> delta_indices = cfg.get_delta_indices({"observation.state": {}, "observation.force": {}})
            >>> delta_indices["observation.state"], delta_indices["observation.force"]
            ([-1, 0], [-2, -1, 0])

            ```
        """
        delta_indices: dict[str, list[int] | None] = {}
        for key, feature in features.items():
            if feature.get("dtype") in ("language", "string"):
                continue
            if key == ACTION:
                indices = self.action_delta_indices
            elif key == REWARD:
                indices = self.reward_delta_indices
            elif key.startswith(OBS_PREFIX):
                indices = self.observation_delta_indices
            else:
                continue
            delta_indices[key] = list(indices) if indices is not None else None
        return delta_indices
