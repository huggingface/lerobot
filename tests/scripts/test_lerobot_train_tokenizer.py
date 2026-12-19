#!/usr/bin/env python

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

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.scripts import lerobot_train_tokenizer
from lerobot.scripts.lerobot_train_tokenizer import (
    FASTTokenizerConfig,
    TokenizerTrainingConfig,
    train_tokenizer,
)

pytestmark = pytest.mark.dataset


def test_fast_tokenizer_trains_on_quantile_normalized_chunks(
    tmp_path, monkeypatch, empty_lerobot_dataset_factory
):
    """`--tokenizer.type=fast` gets the chunks the script extracted, normalized with FAST's default."""
    names = ["joint_0", "joint_1", "gripper"]
    features = {
        "observation.state": {"dtype": "float32", "shape": (3,), "names": names},
        "action": {"dtype": "float32", "shape": (3,), "names": names},
    }
    dataset = empty_lerobot_dataset_factory(root=tmp_path / "data", features=features, use_videos=False)
    for t in range(40):
        action = np.array([t, 2 * t, t % 2], dtype=np.float32)
        dataset.add_frame({"observation.state": action, "action": action, "task": "move"})
    dataset.save_episode()
    dataset.finalize()

    fitted = {}

    class FittedTokenizer:
        def save_pretrained(self, output_dir):
            (output_dir / "processor_config.json").write_text("{}")

    def fit(chunks, vocab_size, scale):
        fitted.update(chunks=chunks, vocab_size=vocab_size, scale=scale)
        return FittedTokenizer()

    # FAST's fit downloads its tokenizer code from the Hub; what is checked here is what the script feeds it.
    monkeypatch.setattr(lerobot_train_tokenizer, "train_fast_tokenizer", fit)
    monkeypatch.setattr(lerobot_train_tokenizer, "compute_compression_stats", lambda tokenizer, chunks: {})

    output = tmp_path / "fast"
    train_tokenizer(
        TokenizerTrainingConfig(
            repo_id=dataset.repo_id,
            root=str(dataset.root),
            action_horizon=5,
            sample_fraction=1.0,
            encoded_dims="0:2",
            tokenizer=FASTTokenizerConfig(vocab_size=256, scale=5.0),
            output_dir=str(output),
        )
    )

    chunks = fitted["chunks"]
    assert chunks.shape[1:] == (5, 2)
    assert (fitted["vocab_size"], fitted["scale"]) == (256, 5.0)
    assert -1.0 <= chunks.min() < -0.8 and 0.8 < chunks.max() <= 1.0
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["tokenizer_type"] == "fast"
    assert metadata["normalization_mode"] == "QUANTILES"
    assert metadata["action_names"] == ["joint_0", "joint_1"]
