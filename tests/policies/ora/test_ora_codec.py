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

import json

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from lerobot.policies.ora.action_codec_ora import OraActionCodec, load_ora_codec  # noqa: E402

pytestmark = pytest.mark.dataset

TINY_CODEC = {
    "action_dim": 20,
    "chunk_length": 5,
    "width": 16,
    "depth": 1,
    "decoder_depth": 1,
    "heads": 2,
    "latent_positions": 5,
    "fsq_groups": 1,
    "fsq_levels": [4, 4],
    "clip_value": 4.0,
    "mu_law": 30.0,
}

# Outputs of upstream's fsq/{model,transformer,quantizer}.py (amazon-far/Ora@a5a61e68) for a codec built with
# torch.manual_seed(0) at the TINY_CODEC sizes (identical parameter creation order), offset 0, scale 1 and
# gripper dims 9 and 19, on the input linspace(-1.5, 1.5, 300).reshape(3, 5, 20) with those dims made absolute.
UPSTREAM_IDS = [[5, 5, 5, 5, 1], [5, 5, 5, 5, 1], [9, 9, 9, 9, 10]]
UPSTREAM_FIRST_FRAME = [
    0.09981714189052582, 0.004921007435768843, 0.044957127422094345, -0.17377400398254395,
    0.015416434966027737, -0.1169021874666214, -0.07441270351409912, 0.008881106041371822,
    0.03994126617908478, 0.7562224268913269, -0.021165985614061356, -0.05197436735033989,
    -0.1960548460483551, 0.05631823092699051, -0.1425236612558365, 0.08820178359746933,
    0.0346970371901989, -0.13902802765369415, 0.1503770351409912, 0.49363335967063904,
]  # fmt: skip
UPSTREAM_DECODED_SUM = 15.57206916809082


def test_codec_matches_upstream():
    torch.manual_seed(0)
    codec = OraActionCodec(TINY_CODEC).eval()
    gripper = torch.zeros(20, dtype=torch.bool)
    gripper[[9, 19]] = True
    codec.set_statistics(torch.zeros(20), torch.ones(20), gripper)
    chunks = torch.linspace(-1.5, 1.5, 300).reshape(3, 5, 20)
    chunks[..., gripper] = chunks[..., gripper].abs()

    with torch.no_grad():
        ids = codec.encode(chunks)
        decoded = codec.decode(ids)

    assert ids.tolist() == UPSTREAM_IDS
    torch.testing.assert_close(decoded[0, 0], torch.tensor(UPSTREAM_FIRST_FRAME), atol=1e-6, rtol=0)
    assert decoded.sum().item() == pytest.approx(UPSTREAM_DECODED_SUM, abs=1e-4)


def test_lerobot_train_tokenizer_trains_an_ora_codec(tmp_path, empty_lerobot_dataset_factory):
    from lerobot.scripts.lerobot_train_tokenizer import TokenizerTrainingConfig, train_tokenizer

    names = ["joint_0", "joint_1", "gripper"]
    features = {
        "observation.state": {"dtype": "float32", "shape": (3,), "names": names},
        # Grouped names, as robots with a separate gripper record them.
        "action": {"dtype": "float32", "shape": (3,), "names": {"arm": names[:2], "gripper": names[2:]}},
    }
    dataset = empty_lerobot_dataset_factory(root=tmp_path / "data", features=features, use_videos=False)
    rng = np.random.default_rng(0)
    for _ in range(2):
        for t in range(40):
            state = np.array([np.sin(t / 7), np.cos(t / 5), t % 2], dtype=np.float32)
            action = state + rng.normal(scale=0.01, size=3).astype(np.float32)
            dataset.add_frame({"observation.state": state, "action": action, "task": "move"})
        dataset.save_episode()
    dataset.finalize()

    from lerobot.policies.ora.configuration_ora import OraFSQTokenizerConfig

    output = tmp_path / "codec"
    cfg = TokenizerTrainingConfig(
        repo_id=dataset.repo_id,
        root=str(dataset.root),
        action_horizon=5,
        start_offset_range=(0, 2),
        sample_fraction=1.0,
        encoded_dims="0:3",
        use_relative_transform=True,
        relative_dims="0,1",
        tokenizer=OraFSQTokenizerConfig(
            width=16, depth=1, decoder_depth=1, heads=2, fsq_levels=[4, 4], steps=3
        ),
        output_dir=str(output),
    )
    train_tokenizer(cfg)

    codec = load_ora_codec(output)
    assert codec.config["action_names"] == names
    assert codec.gripper_mask.tolist() == [False, False, True]
    assert codec.config["relative_action_names"] == ["joint_0", "joint_1"]
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["tokenizer_type"] == "ora_fsq"
    chunk = torch.zeros(1, 5, 3)
    assert codec.decode(codec.encode(chunk)).shape == (1, 5, 3)


def test_removed_tokenizer_flags_raise():
    from lerobot.scripts.lerobot_train_tokenizer import reject_removed_flags

    with pytest.raises(ValueError, match="--tokenizer.vocab_size"):
        reject_removed_flags(["--repo_id=x", "--vocab_size=512"])
    with pytest.raises(ValueError, match="--tokenizer.scale"):
        reject_removed_flags(["--scale", "5"])
    reject_removed_flags(["--repo_id=x", "--tokenizer.type=fast", "--tokenizer.vocab_size=512"])
