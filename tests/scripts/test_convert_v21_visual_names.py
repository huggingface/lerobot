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
"""v2.1 -> v3.0 conversion of info.json: axis names of visual features (#3786)."""

import json

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

pytestmark = pytest.mark.dataset

from lerobot.datasets import INFO_PATH  # noqa: E402
from lerobot.scripts.convert_dataset_v21_to_v30 import (  # noqa: E402
    convert_info,
    infer_visual_names,
)
from lerobot.utils.feature_utils import dataset_to_policy_features  # noqa: E402

HWC = ["height", "width", "channels"]
CHW = ["channels", "height", "width"]


@pytest.mark.parametrize(
    "shape,expected",
    [
        ([480, 640, 3], HWC),
        ([480, 640, 1], HWC),
        ([3, 480, 640], CHW),
        ([3, 480, 3], None),  # ambiguous
        ([480, 640, 7], None),  # no channel axis
        ([480, 640], None),
    ],
)
def test_infer_visual_names(shape, expected):
    assert infer_visual_names(shape) == expected


def _convert_camera(tmp_path, camera):
    """Run convert_info on a v2.1 info.json with one camera and return the converted features."""
    info = {
        "codebase_version": "v2.1",
        "robot_type": "so100",
        "total_episodes": 1,
        "total_frames": 10,
        "total_tasks": 1,
        "total_videos": 1,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 30,
        "splits": {"train": "0:1"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.images.front": camera,
            "action": {"dtype": "float32", "shape": [2], "names": ["j0", "j1"]},
        },
    }
    root, new_root = tmp_path / "v21", tmp_path / "v30"
    (root / INFO_PATH).parent.mkdir(parents=True)
    (root / INFO_PATH).write_text(json.dumps(info))
    convert_info(root, new_root, data_file_size_in_mb=100, video_file_size_in_mb=500)
    features = json.loads((new_root / INFO_PATH).read_text())["features"]
    assert features["action"]["names"] == ["j0", "j1"]
    return features


@pytest.mark.parametrize("dtype", ["image", "video"])
@pytest.mark.parametrize(
    "names",
    [
        {},
        {"names": None},
        {"names": ["video"]},
        {"names": ["height", "width", "rgb"]},
        {"names": [["height", "width", "channel"]]},
        {"names": HWC},
    ],
)
@pytest.mark.parametrize("channels", [1, 3, 4])
def test_converted_camera_loads_for_training(tmp_path, dtype, names, channels):
    features = _convert_camera(tmp_path, {"dtype": dtype, "shape": [480, 640, channels], **names})
    assert features["observation.images.front"]["names"] == HWC
    assert dataset_to_policy_features(features)["observation.images.front"].shape == (channels, 480, 640)


def test_converted_channels_first_camera_loads_for_training(tmp_path):
    features = _convert_camera(tmp_path, {"dtype": "image", "shape": [3, 480, 640], "names": None})
    assert features["observation.images.front"]["names"] == CHW
    assert tuple(dataset_to_policy_features(features)["observation.images.front"].shape) == (3, 480, 640)


@pytest.mark.parametrize(
    "shape,names",
    [
        ([480, 640, 3], ["height", "width", "channel"]),  # legacy spelling
        ([3, 3, 3], ["channels", "height", "width", "channel"]),  # tactile sensor seen on the Hub
        ([3, 480, 3], None),  # ambiguous
        ([3, 3, 3], ["a", "b", "c", "d"]),  # ambiguous, loads today
    ],
)
def test_names_kept_when_channel_is_named_or_ambiguous(tmp_path, shape, names):
    features = _convert_camera(tmp_path, {"dtype": "image", "shape": shape, "names": names})
    assert features["observation.images.front"]["names"] == names
