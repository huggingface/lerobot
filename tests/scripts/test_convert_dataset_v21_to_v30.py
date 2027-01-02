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

"""Regression tests for the v2.1 -> v3.0 dataset converter.

Converted data shards must carry one parquet row group per episode (the v3.0
layout), so an episode can be fetched with a single byte-range read instead
of decoding the whole shard.
"""

from io import BytesIO

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from PIL import Image  # noqa: E402

from lerobot.scripts.convert_dataset_v21_to_v30 import concat_data_files  # noqa: E402

pytestmark = pytest.mark.dataset


def _image_bytes(episode_index, frame_index):
    """A distinct PNG per (episode, frame), so swapped/dropped frames are visible."""
    buffer = BytesIO()
    color = (10 + episode_index * 100, 20 + frame_index * 100, 30)
    Image.new("RGB", (4 + frame_index, 4 + episode_index), color=color).save(buffer, format="PNG")
    return buffer.getvalue()


def _write_episode_parquet(path, episode_index, num_frames, image_key=None):
    data = {
        "episode_index": [episode_index] * num_frames,
        "frame_index": list(range(num_frames)),
    }
    if image_key is not None:
        data[image_key] = [
            {"bytes": _image_bytes(episode_index, frame_index), "path": None}
            for frame_index in range(num_frames)
        ]
    pd.DataFrame(data).to_parquet(path, index=False)
    return path


def _converted_shard(new_root):
    shards = sorted((new_root / "data").rglob("*.parquet"))
    assert len(shards) == 1
    return shards[0]


def _row_group_sizes(shard):
    metadata = pq.ParquetFile(shard).metadata
    return [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)]


def test_concat_data_files_one_row_group_per_episode(tmp_path):
    episode_lengths = [2, 3, 1]
    paths = [
        _write_episode_parquet(tmp_path / f"episode_{ep:06d}.parquet", ep, length)
        for ep, length in enumerate(episode_lengths)
    ]

    concat_data_files(paths, tmp_path / "v30", 0, 0, image_keys=[])

    shard = _converted_shard(tmp_path / "v30")
    assert _row_group_sizes(shard) == episode_lengths
    converted = pd.read_parquet(shard)
    assert converted["episode_index"].tolist() == [0, 0, 1, 1, 1, 2]
    assert converted["frame_index"].tolist() == [0, 1, 0, 1, 2, 0]


def test_concat_data_files_with_images_one_row_group_per_episode(tmp_path):
    image_key = "observation.images.cam"
    episode_lengths = [2, 1]
    paths = [
        _write_episode_parquet(tmp_path / f"episode_{ep:06d}.parquet", ep, length, image_key=image_key)
        for ep, length in enumerate(episode_lengths)
    ]

    concat_data_files(paths, tmp_path / "v30", 0, 0, image_keys=[image_key])

    shard = _converted_shard(tmp_path / "v30")
    assert _row_group_sizes(shard) == episode_lengths
    converted = pd.read_parquet(shard)
    assert converted["episode_index"].tolist() == [0, 0, 1]
    expected_bytes = [
        _image_bytes(episode_index, frame_index)
        for episode_index, length in enumerate(episode_lengths)
        for frame_index in range(length)
    ]
    assert [image["bytes"] for image in converted[image_key]] == expected_bytes
