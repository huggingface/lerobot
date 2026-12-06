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

"""Test that the sharded v2.1 -> v3.0 conversion reproduces the sequential conversion."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lerobot.datasets.utils import DEFAULT_DATA_FILE_SIZE_IN_MB, DEFAULT_VIDEO_FILE_SIZE_IN_MB
from lerobot.scripts import convert_dataset_v21_to_v30 as convert_module

FPS = 30
FEATURES = {
    "observation.state": {"dtype": "float32", "shape": [2]},
    "action": {"dtype": "float32", "shape": [2]},
    "timestamp": {"dtype": "float32", "shape": [1]},
}


def _make_v21_dataset(root: Path, num_episodes: int = 8) -> None:
    """Create a minimal synthetic v2.1 dataset without videos."""
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)

    rng = np.random.default_rng(0)
    episodes = []
    episodes_stats = []
    total_frames = 0
    for ep_idx in range(num_episodes):
        length = int(rng.integers(3, 7))
        state = rng.normal(size=(length, 2)).astype(np.float32)
        action = rng.normal(size=(length, 2)).astype(np.float32)
        frame = pd.DataFrame(
            {
                "episode_index": np.full(length, ep_idx, dtype=np.int64),
                "frame_index": np.arange(length, dtype=np.int64),
                "timestamp": (np.arange(length) / FPS).astype(np.float32),
                "task_index": np.full(length, 0, dtype=np.int64),
                "observation.state": [list(row) for row in state],
                "action": [list(row) for row in action],
            }
        )
        frame.to_parquet(root / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet", index=False)

        episodes.append({"episode_index": ep_idx, "tasks": ["synthetic task"], "length": length})
        stats = {}
        for key, values in (("observation.state", state), ("action", action)):
            stats[key] = {
                "min": float(values.min()),
                "max": float(values.max()),
                "mean": float(values.mean()),
                "std": float(values.std()),
                "count": int(values.size),
            }
        episodes_stats.append({"episode_index": ep_idx, "stats": stats})
        total_frames += length

    info = {
        "codebase_version": "v2.1",
        "fps": FPS,
        "features": FEATURES,
        "total_episodes": num_episodes,
        "total_frames": total_frames,
        "total_tasks": 1,
        "total_chunks": 1,
        "total_videos": 0,
        "video_path": None,
        "splits": {"train": f"0:{num_episodes}"},
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    with (root / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as handle:
        for item in episodes:
            handle.write(json.dumps(item) + "\n")
    with (root / "meta" / "episodes_stats.jsonl").open("w", encoding="utf-8") as handle:
        for item in episodes_stats:
            handle.write(json.dumps(item) + "\n")
    with (root / "meta" / "tasks.jsonl").open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"task_index": 0, "task": "synthetic task"}) + "\n")


def _convert_sequential(root: Path, new_root: Path) -> None:
    episodes_metadata = convert_module.convert_data(root, new_root, DEFAULT_DATA_FILE_SIZE_IN_MB)
    episodes_video_metadata = convert_module.convert_videos(root, new_root, DEFAULT_VIDEO_FILE_SIZE_IN_MB)
    convert_module.convert_episodes_metadata(root, new_root, episodes_metadata, episodes_video_metadata)
    convert_module.convert_tasks(root, new_root)
    convert_module.convert_info(root, new_root, DEFAULT_DATA_FILE_SIZE_IN_MB, DEFAULT_VIDEO_FILE_SIZE_IN_MB)


def _convert_sharded(root: Path, new_root: Path, num_shards: int) -> None:
    for shard_id in range(num_shards):
        convert_module.convert_dataset_shard(
            root, shard_id, num_shards, DEFAULT_DATA_FILE_SIZE_IN_MB, DEFAULT_VIDEO_FILE_SIZE_IN_MB
        )
    convert_module.pool_shards(
        root, new_root, num_shards, DEFAULT_DATA_FILE_SIZE_IN_MB, DEFAULT_VIDEO_FILE_SIZE_IN_MB
    )


def _read_data_frames(root: Path) -> pd.DataFrame:
    return pd.concat(
        [pd.read_parquet(path) for path in sorted((root / "data").glob("*/*.parquet"))], ignore_index=True
    )


def _read_episodes(root: Path) -> pd.DataFrame:
    return pd.read_parquet(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")


@pytest.mark.parametrize("num_shards", [2, 3])
def test_sharded_conversion_matches_sequential(tmp_path: Path, num_shards: int) -> None:
    root = tmp_path / "dataset_v21"
    _make_v21_dataset(root)

    sequential_root = tmp_path / "dataset_v21_v30_sequential"
    _convert_sequential(root, sequential_root)

    sharded_root = tmp_path / "dataset_v21_v30_sharded"
    _convert_sharded(root, sharded_root, num_shards)

    baseline = _read_data_frames(sequential_root)
    sharded = _read_data_frames(sharded_root)
    assert len(baseline) == len(sharded)
    for key in ("observation.state", "action", "timestamp"):
        expected = np.asarray([np.asarray(x, dtype=np.float32) for x in baseline[key]])
        actual = np.asarray([np.asarray(x, dtype=np.float32) for x in sharded[key]])
        assert np.allclose(expected, actual), (
            f"feature {key} differs between sharded and sequential conversion"
        )

    meta_baseline = _read_episodes(sequential_root)
    meta_sharded = _read_episodes(sharded_root)
    assert meta_baseline["episode_index"].tolist() == meta_sharded["episode_index"].tolist()
    assert meta_baseline["dataset_from_index"].tolist() == meta_sharded["dataset_from_index"].tolist()
    assert meta_baseline["dataset_to_index"].tolist() == meta_sharded["dataset_to_index"].tolist()
    assert meta_baseline["length"].tolist() == meta_sharded["length"].tolist()
    assert meta_baseline["tasks"].tolist() == meta_sharded["tasks"].tolist()
    stat_columns = sorted(column for column in meta_baseline.columns if column.startswith("stats/"))
    assert meta_baseline[stat_columns].equals(meta_sharded[stat_columns])


def test_shard_with_no_episodes_raises(tmp_path: Path) -> None:
    root = tmp_path / "dataset_v21"
    _make_v21_dataset(root, num_episodes=4)
    with pytest.raises(ValueError, match="has no episodes"):
        convert_module.convert_dataset_shard(
            root,
            shard_id=2,
            num_shards=3,
            data_file_size_in_mb=DEFAULT_DATA_FILE_SIZE_IN_MB,
            video_file_size_in_mb=DEFAULT_VIDEO_FILE_SIZE_IN_MB,
        )
