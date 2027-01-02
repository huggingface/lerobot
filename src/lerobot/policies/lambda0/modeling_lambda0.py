# Copyright 2027 The HuggingFace Inc. team. All rights reserved.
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


"""LeRobot training and action-queue interface for Lambda0."""

from collections import deque
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from lerobot.policies import PreTrainedPolicy
from lerobot.utils.import_utils import _transformers_available, require_package

from .action_specs import action_space_specs_from_config
from .configuration_lambda0 import Lambda0Config

if TYPE_CHECKING or _transformers_available:
    from .configuration_lambda0_model import Lambda0ModelConfig
    from .lambda0_model import Lambda0
else:
    Lambda0ModelConfig = None
    Lambda0 = None


class Lambda0Policy(PreTrainedPolicy):
    """Predict fifty normalized actions and serve a configurable execution prefix."""

    config_class = Lambda0Config
    name = "lambda0"

    def __init__(self, config: Lambda0Config, **kwargs: Any) -> None:
        require_package("transformers", extra="lambda0")
        super().__init__(config)
        config.validate_features()
        if not config.model_config:
            raise ValueError(
                "Convert an OpenLambda checkpoint first; model_config must contain its architecture."
            )
        self.config = config
        self.model = Lambda0(Lambda0ModelConfig.from_dict(config.model_config))
        # Casting the entire module also rounds FP32 rotary buffers, changing
        # predictions. Only learned parameters should use the configured dtype.
        if config.dtype is not None:
            for parameter in self.model.parameters():
                parameter.data = parameter.data.to(dtype=config.dtype)
        if config.freeze_vlm:
            self.model.freeze_vlm_backbone()
        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        self._action_dim = action_space_specs_from_config(config.model_config.get("action_space_specs"))[
            config.action_space_id
        ].action_dim
        self.reset()

    def reset(self) -> None:
        """Clear all actions queued from the previous episode."""
        self._action_queue: deque[Tensor] = deque()

    def get_optim_params(self):
        """Optimize all trainable parameters with the configured AdamW preset."""
        return (parameter for parameter in self.parameters() if parameter.requires_grad)

    def _autocast(self):
        parameter = next(self.model.parameters())
        if parameter.device.type in {"cuda", "cpu"} and parameter.dtype in {torch.bfloat16, torch.float16}:
            return torch.autocast(parameter.device.type, dtype=parameter.dtype)
        return nullcontext()

    @staticmethod
    def _inputs(batch: dict[str, Any]) -> dict[str, Tensor]:
        names = (
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_grid_thw",
            "mm_token_type_ids",
            "proprio",
            "proprio_valid_mask",
            "action_space_id",
            "embodiment_id",
            "aux_pixel_values",
            "aux_image_grid_thw",
            "aux_image_owner",
        )
        return {key: batch[key] for key in names if key in batch}

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        """Return the released masked loss and detached per-block diagnostics."""
        with self._autocast():
            metrics = self.model(
                **self._inputs(batch),
                action=batch["action"],
                action_valid_mask=batch["action_valid_mask"],
                rtc_max_delay=self.config.rtc_max_delay,
                action_expert_noise_samples=self.config.action_expert_noise_samples,
            )
        return metrics["loss"], {
            key: value.detach().item() for key, value in metrics.items() if key != "loss"
        }

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], *, noise: Tensor | None = None) -> Tensor:
        """Generate a normalized chunk with the selected embodiment's true width."""
        self.eval()
        with self._autocast():
            actions = self.model.generate_actions(
                **self._inputs(batch), steps=self.config.num_inference_steps, noise=noise
            )
        return actions[..., : self._action_dim]

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], *, noise: Tensor | None = None) -> Tensor:
        """Serve the next queued action, predicting a new chunk when necessary."""
        if not self._action_queue:
            chunk = self.predict_action_chunk(batch, noise=noise)
            self._action_queue.extend(chunk[:, : self.config.n_action_steps].transpose(0, 1))
        return self._action_queue.popleft()
