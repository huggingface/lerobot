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

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.inference.history import policy_history
from lerobot.policies.dm05.configuration_dm05 import DM05Config
from lerobot.policies.dm05.processor_dm05 import DM05TokenizerProcessorStep
from lerobot.processor import create_transition
from lerobot.utils.constants import ACTION, OBS_STATE

CAMERA = "observation.images.cam_high"


def memory_config(**kwargs) -> DM05Config:
    config = DM05Config(chunk_size=25, n_action_steps=25, device="cpu", **kwargs)
    config.input_features = {
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        CAMERA: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 2, 2)),
    }
    return config


def test_memory_windows_the_main_camera_for_training_and_inference():
    config = memory_config(use_memory=True, memory_image_key=CAMERA, memory_frames=20, memory_stride=25)
    window = tuple(range(-500, 1, 25))
    assert config.training_sampler.offsets.windows({CAMERA: FeatureType.VISUAL, ACTION: None}) == {
        CAMERA: window,
        ACTION: tuple(range(25)),
    }
    # Inference records the 20 past frames; the current one arrives with the observation.
    assert policy_history(config) == {CAMERA: window[:-1]}
    assert policy_history(memory_config()) == {}


def tokenizer_step(camera: str | None) -> DM05TokenizerProcessorStep:
    step = DM05TokenizerProcessorStep(
        processor_name_or_path="unused",
        image_keys=[CAMERA],
        memory_frames=1,
        memory_image_key=camera,
        add_state=False,
    )
    step._tokenization = SimpleNamespace(
        tokenize_robot_batch=lambda samples: {
            "input_ids": torch.ones(1, 1, dtype=torch.long),
            "pixel_values": torch.ones(1, 3, 2, 2),
        }
    )
    return step


@pytest.mark.parametrize("camera", [None, "observation.images.missing"])
def test_memory_processor_requires_an_active_camera(camera):
    observation = {OBS_STATE: torch.zeros(1, 2), CAMERA: torch.zeros(1, 2, 3, 2, 2)}
    with pytest.raises(ValueError, match="active camera"):
        tokenizer_step(camera)(create_transition(observation=observation))


@pytest.mark.parametrize(
    ("images", "match"),
    [(torch.zeros(1, 3, 2, 2), r"\[B,2,C,H,W\]"), (torch.zeros(1, 2, 3, 2, 2), r"pad\.time\.")],
)
def test_memory_processor_requires_the_windowed_camera(images, match):
    observation = {OBS_STATE: torch.zeros(1, 2), CAMERA: images}
    with pytest.raises(ValueError, match=match):
        tokenizer_step(CAMERA)(create_transition(observation=observation))
