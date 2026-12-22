# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

"""Train Diffusion Policy on the PushT dataset."""

from pathlib import Path

import torch

from lerobot.configs import DatasetConfig, FeatureType
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata, resolve_delta_timestamps
from lerobot.policies import make_pre_post_processors
from lerobot.policies.diffusion import DiffusionConfig, DiffusionPolicy
from lerobot.utils.feature_utils import dataset_to_policy_features


def main():
    output_directory = Path("outputs/train/example_pusht_diffusion")
    output_directory.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")  # or "mps" or "cpu"

    training_steps = 5000
    log_freq = 1

    # Use the dataset features to define the policy inputs and action targets.
    dataset_cfg = DatasetConfig(repo_id="lerobot/pusht")
    dataset_metadata = LeRobotDatasetMetadata(dataset_cfg.repo_id)
    features = dataset_to_policy_features(dataset_metadata.features)
    output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    input_features = {key: ft for key, ft in features.items() if key not in output_features}

    model_cfg = DiffusionConfig(input_features=input_features, output_features=output_features)
    policy = DiffusionPolicy(model_cfg)
    policy.train()
    policy.to(device)

    # Use the dataset statistics to normalize inputs and denormalize actions.
    preprocessor, postprocessor = make_pre_post_processors(model_cfg, dataset_stats=dataset_metadata.stats)

    # Set dataset_cfg.delta_indices to override frame offsets by feature key.
    delta_timestamps = resolve_delta_timestamps(model_cfg, dataset_cfg, dataset_metadata)
    dataset = LeRobotDataset(dataset_cfg.repo_id, delta_timestamps=delta_timestamps)

    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=4,
        batch_size=64,
        shuffle=True,
        pin_memory=device.type != "cpu",
        drop_last=True,
    )

    step = 0
    done = False
    while not done:
        for batch in dataloader:
            batch = preprocessor(batch)
            loss, _ = policy.forward(batch)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            if step % log_freq == 0:
                print(f"step: {step} loss: {loss.item():.3f}")
            step += 1
            if step >= training_steps:
                done = True
                break

    # Save both processors with the policy.
    policy.save_pretrained(output_directory)
    preprocessor.save_pretrained(output_directory)
    postprocessor.save_pretrained(output_directory)


if __name__ == "__main__":
    main()
