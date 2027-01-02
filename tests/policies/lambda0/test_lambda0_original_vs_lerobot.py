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


"""Opt-in real checkpoint parity against an independently loaded OpenLambda model.

Set LAMBDA0_ORIGINAL_CHECKPOINT, LAMBDA0_CONVERTED_CHECKPOINT and LAMBDA0_OBSERVATION.
Install the pinned OpenLambda source without replacing LeRobot's dependencies, or
make its ``lambda0`` package importable. The observation NPZ contains state,
instruction and an RGB image (or a same-stem PNG). No shared model or processor.
"""

import gc
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image


def test_real_checkpoint_parity(tmp_path):
    required = ["LAMBDA0_ORIGINAL_CHECKPOINT", "LAMBDA0_CONVERTED_CHECKPOINT", "LAMBDA0_OBSERVATION"]
    if not all(os.environ.get(key) for key in required):
        pytest.skip("Set the three LAMBDA0 checkpoint/observation variables for the real-weight check.")
    if not torch.cuda.is_available():
        pytest.skip("Real checkpoint parity requires CUDA.")
    from lambda0.data.normalization import DatasetNormalizer
    from lambda0.models import Lambda0, Lambda0Processor

    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.lambda0.modeling_lambda0 import Lambda0Policy

    torch.set_num_threads(4)
    original = Path(os.environ[required[0]])
    converted = Path(os.environ[required[1]])
    observation_path = Path(os.environ[required[2]])
    payload = np.load(observation_path, allow_pickle=False)
    state = payload["state"].astype(np.float32).reshape(1, -1)
    instruction = str(payload["instruction"].item())
    image = (
        payload["image"]
        if "image" in payload
        else np.asarray(Image.open(observation_path.with_suffix(".png")).convert("RGB"))
    )
    cfg = json.loads((converted / "config.json").read_text())
    stats_path = tmp_path / "stats.json"
    stats_path.write_text(json.dumps(cfg["normalization"]))
    normalizer = DatasetNormalizer(stats_path)
    state_normalized = torch.from_numpy(normalizer.normalize_proprio(state))
    processor = Lambda0Processor.from_pretrained(str(original))
    reference_inputs = processor(
        images=[image],
        language_instruction=[instruction],
        proprio=state_normalized,
        proprio_valid_mask=torch.ones_like(state_normalized, dtype=torch.bool),
    )
    reference = Lambda0.from_pretrained(original, dtype=torch.bfloat16).to("cuda").eval()
    reference_inputs.update(
        proprio=torch.nn.functional.pad(state_normalized, (0, reference.max_proprio_dim - state.shape[-1])),
        proprio_valid_mask=torch.nn.functional.pad(
            torch.ones_like(state_normalized, dtype=torch.bool),
            (0, reference.max_proprio_dim - state.shape[-1]),
        ),
        action_space_id=torch.tensor([cfg["action_space_id"]]),
        embodiment_id=torch.tensor([cfg["embodiment_id"]]),
    )
    reference_inputs = {key: value.to("cuda") for key, value in reference_inputs.items()}
    seed = 42
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        expected = (
            reference.generate_actions(
                **reference_inputs, steps=10, generator=torch.Generator(device="cuda").manual_seed(seed)
            )
            .float()
            .cpu()
        )
    expected_physical = normalizer.denormalize_action(expected.numpy())
    reference_inputs = {key: value.cpu() for key, value in reference_inputs.items()}
    del reference
    gc.collect()
    torch.cuda.empty_cache()

    policy = Lambda0Policy.from_pretrained(converted, strict=True)
    policy.to("cuda").eval()
    policy.config.device = "cuda"
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=converted,
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )
    batch = pre(
        {
            "observation.state": torch.from_numpy(state),
            cfg["camera_keys"][0]: torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0),
            "task": [instruction],
        }
    )
    for key, value in reference_inputs.items():
        torch.testing.assert_close(batch[key].cpu(), value, rtol=0, atol=0)
    noise = torch.randn(
        (1, 50, policy.model.max_action_dim),
        device="cuda",
        dtype=torch.float32,
        generator=torch.Generator(device="cuda").manual_seed(seed),
    )
    actual = policy.predict_action_chunk(batch, noise=noise).float().cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(post(actual).numpy(), expected_physical, rtol=1e-5, atol=1e-6)
    report = {
        "normalized_max_abs": (actual - expected).abs().max().item(),
        "shape": list(actual.shape),
        "seed": seed,
        "steps": 10,
        "independently_loaded": True,
    }
    print(json.dumps(report))
    if destination := os.environ.get("LAMBDA0_PARITY_REPORT"):
        Path(destination).write_text(json.dumps(report, indent=2) + "\n")
