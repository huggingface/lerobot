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

"""In-process adapter around LightNav's checkpoint loader and navigation model.

The upstream runtime owns image preparation, temporal history, generation and
trajectory-token decoding. This module owns only the LeRobot policy interface.
"""

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

from lerobot.optim import OptimizerParams
from lerobot.utils.import_utils import _lightnav_available, require_package

from ..chunk import ChunkPolicySpec
from ..pretrained import PreTrainedPolicy
from .configuration_lightnav import LightNavConfig

if TYPE_CHECKING or _lightnav_available:
    from lightnav.tracking import build_tracking_agent


class LightNavPolicy(PreTrainedPolicy):
    """Predict native waypoint chunks using a local Hugging Face model backend.

    One instance owns one navigation episode. Calls are synchronous and must be
    serialized; frame sampling must match the checkpoint's observation_fps.
    """

    config_class = LightNavConfig
    name = "lightnav"

    def __init__(self, config: LightNavConfig, **kwargs: Any) -> None:
        super().__init__(config)
        config.validate_features()
        if not config.model_path:
            raise ValueError("LightNav model_path must name a local upstream checkpoint directory.")
        model_path = Path(config.model_path).expanduser().resolve()
        if not model_path.is_dir():
            raise FileNotFoundError(f"LightNav checkpoint directory does not exist: {model_path}")
        try:
            require_package("lightnav", extra="lightnav")
        except ImportError:
            # Upstream's Python/Transformers pins currently preclude a resolvable
            # LeRobot extra. Do not suggest an install command that cannot work.
            raise ImportError(
                "The optional LightNav Python runtime is required. Its upstream dependency pins "
                "need compatibility work for LeRobot; see docs/source/lightnav.mdx."
            ) from None
        self.config = replace(config, model_path=str(model_path))
        self._agent = build_tracking_agent(
            model_path=str(model_path),
            backend="hf",
            task_key="vlnce",
            max_new_tokens=config.max_new_tokens,
            device=config.device,
        )
        if config.chunk_size != self._agent.H:
            raise ValueError(
                f"LightNav checkpoint predicts {self._agent.H} waypoints; "
                f"configured chunk_size is {config.chunk_size}."
            )
        # Register the actual model so standard nn.Module device/eval operations
        # and parameter inspection reach the upstream weights.
        self.model = self._agent.engine.bundle.model
        self.reset()
        self.eval()

    @property
    def observation_fps(self) -> float:
        """Checkpoint sampling rate used to timestamp the upstream frame history."""
        return float(self._agent.engine.bundle.video_fps)

    def reset(self) -> None:
        """Clear the upstream frame history and inference caches for a new episode."""
        self._agent.reset()

    def chunk_inference_spec(self) -> ChunkPolicySpec:
        # Do not admit this stateful policy to the current-frame remote runner.
        # Preserving history at the checkpoint cadence needs a separate integration.
        return ChunkPolicySpec(
            prediction_steps=self.config.chunk_size,
            execution_steps=1,
            current_observation_only=False,
            retains_session_state=True,
        )

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Any], **kwargs: Any) -> Tensor:
        """Observe one RGB frame, then return [1, H, 3] cumulative local waypoints.

        Columns are forward metres, lateral metres (left), and yaw radians (CCW).
        All rows share the current image's origin. No velocity conversion, clipping,
        wall-clock playback, or network transport occurs here.
        """
        if kwargs:
            raise ValueError(f"LightNav does not support chunk inference options: {sorted(kwargs)}")
        task = batch.get("task")
        if (
            not isinstance(task, (list, tuple))
            or len(task) != 1
            or not isinstance(task[0], str)
            or not task[0].strip()
        ):
            raise ValueError('LightNav requires one non-empty navigation instruction in batch["task"].')
        image = batch[self.config.camera_key]
        if (
            not isinstance(image, Tensor)
            or image.ndim != 4
            or image.shape[:2] != (1, 3)
            or image.numel() == 0
        ):
            raise ValueError("LightNav requires one BCHW RGB image with shape (1, 3, H, W).")
        if (
            not image.is_floating_point()
            or not torch.isfinite(image).all()
            or image.min() < 0
            or image.max() > 1
        ):
            raise ValueError("LightNav expects finite RGB floats in [0, 1].")
        if task[0] != self._agent.instruction:
            self._agent.reset(instruction=task[0])
        # The HF backend's inputs follow the registered model after policy.to(...).
        device = next(self.model.parameters()).device
        self._agent.engine.bundle.device = device
        frame = image[0].detach().to(device="cpu").permute(1, 2, 0).mul(255).round().to(torch.uint8).numpy()
        self._agent.observe(frame)
        waypoints, _, _ = self._agent.predict_waypoints(task[0], task_type="vlnce_traj")
        waypoints = np.asarray(waypoints, dtype=np.float32)
        if waypoints.shape != (self.config.chunk_size, 3) or not np.isfinite(waypoints).all():
            raise ValueError(
                f"LightNav returned invalid waypoints; expected finite ({self.config.chunk_size}, 3)."
            )
        return torch.tensor(waypoints, device=device).unsqueeze(0)

    def select_action(self, batch: dict[str, Any], **kwargs: Any) -> Tensor:
        """Infer from the current frame and return its first waypoint [1, 3].

        There is no playback queue: successive chunks have different local origins.
        Robot command generation belongs to a separate controller.
        """
        return self.predict_action_chunk(batch, **kwargs)[:, 0, :]

    def get_optim_params(self) -> OptimizerParams:
        raise NotImplementedError("The LightNav adapter supports inference only.")

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        raise NotImplementedError("Train LightNav using the upstream project.")

    def _save_pretrained(self, save_directory: Path) -> None:
        """Save adapter configuration referencing the external upstream checkpoint.

        Model weights, tokenizer, eval_config and action decoder remain in model_path.
        This is not a standalone export of those assets.
        """
        self.config._save_pretrained(save_directory)

    @classmethod
    def from_pretrained(
        cls, pretrained_name_or_path: str | Path, *, config: LightNavConfig | None = None, **kwargs: Any
    ) -> "LightNavPolicy":
        """Load adapter configuration and construct the referenced local model."""
        if config is None:
            config = LightNavConfig.from_pretrained(pretrained_name_or_path, **kwargs)
        return cls(config)
