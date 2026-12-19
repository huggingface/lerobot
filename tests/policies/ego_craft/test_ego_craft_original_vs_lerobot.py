"""The LeRobot EgoCraft RoboCasa365 checkpoint against actions of the original implementation.

``tests/artifacts/policies/egocraft_robocasa365/actions.safetensors`` holds the 12-d env commands
the original training-framework policy produced for the seeded inputs below (bf16 weights, CUDA,
noise seed 7). Set ``EGOCRAFT_ROBOCASA365_PATH`` to the converted ``pretrained_model`` (or its Hub
id) to run the comparison; it needs a GPU with about 16 GB.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("diffusers")
pytest.importorskip("scipy")

from scipy.spatial.transform import Rotation  # noqa: E402

from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.policies.ego_craft import EgoCraftPolicy  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE  # noqa: E402
from tests.utils import require_cuda  # noqa: E402

CHECKPOINT = os.environ.get("EGOCRAFT_ROBOCASA365_PATH")
ARTIFACT = Path(__file__).parents[2] / "artifacts/policies/egocraft_robocasa365/actions.safetensors"
TASKS = ["open the fridge", "pick the cup"]


def _rot6d(rotation: Rotation) -> np.ndarray:
    matrix = rotation.as_matrix()
    return np.concatenate([matrix[:, 0], matrix[:, 1]])


def robocasa365_inputs() -> tuple[np.ndarray, np.ndarray]:
    """Two 19-d training-layout states and ``(camera, batch, history, H, W, 3)`` uint8 frames."""
    rng = np.random.default_rng(0)
    states = [
        np.concatenate(
            [
                rng.uniform(-0.3, 0.3, 3),
                _rot6d(Rotation.random(random_state=int(rng.integers(1 << 30)))),
                [rng.uniform(-1, 1)],
                rng.uniform(-1, 1, 3),
                _rot6d(Rotation.from_euler("z", rng.uniform(-np.pi, np.pi))),
            ]
        ).astype(np.float32)
        for _ in range(2)
    ]
    images = rng.integers(0, 256, size=(3, 2, 4, 512, 512, 3), dtype=np.uint8)
    return np.stack(states), images


@require_cuda
@pytest.mark.skipif(CHECKPOINT is None, reason="Set EGOCRAFT_ROBOCASA365_PATH to the converted checkpoint.")
def test_robocasa365_matches_original_implementation():
    from safetensors.torch import load_file

    config = PreTrainedConfig.from_pretrained(CHECKPOINT)
    config.dtype = torch.bfloat16
    config.device = "cuda"
    policy = EgoCraftPolicy.from_pretrained(CHECKPOINT, config=config).eval()
    preprocessor, postprocessor = make_pre_post_processors(config, pretrained_path=CHECKPOINT)

    states, images = robocasa365_inputs()
    batch = {OBS_STATE: torch.from_numpy(states), "task": TASKS}
    for camera, frames in zip(config.cameras, images, strict=True):
        batch[f"{OBS_IMAGES}.{camera}"] = torch.from_numpy(frames).permute(0, 1, 4, 2, 3).float() / 255
    torch.manual_seed(7)
    actions = postprocessor(policy.predict_action_chunk(preprocessor(batch))).cpu()

    expected = load_file(ARTIFACT)["actions"]
    assert actions.shape == expected.shape == (2, 30, 12)
    continuous = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10]
    torch.testing.assert_close(actions[..., continuous], expected[..., continuous], atol=1e-3, rtol=0)
    # Control mode and gripper are discretized to +-1.
    torch.testing.assert_close(actions[..., [4, 11]], expected[..., [4, 11]])
