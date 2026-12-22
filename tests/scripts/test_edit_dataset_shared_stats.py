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
"""Tests for `lerobot-edit-dataset --operation.type recompute_stats` over several datasets."""

import json

import numpy as np
import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

import pandas as pd

from lerobot.datasets import LeRobotDataset
from lerobot.scripts.lerobot_edit_dataset import EditDatasetConfig, RecomputeStatsConfig, edit_dataset
from lerobot.utils.constants import ACTION, OBS_STATE

pytestmark = pytest.mark.dataset

NAMES = ["joint", "gripper"]
# In metres while frames are read in millimetres: rewriting it through the reader would convert it.
DEPTH_STATS = {"mean": [[[0.5]]], "count": [3]}


def make_dataset(root, episodes, names=NAMES):
    """Write a dataset from one list of (action, state) frames per episode."""
    features = {key: {"dtype": "float32", "shape": (2,), "names": names} for key in (ACTION, OBS_STATE)}
    dataset = LeRobotDataset.create(f"org/{root.name}", fps=10, root=root, features=features)
    for episode in episodes:
        for action, state in episode:
            frame = {ACTION: np.float32(action), OBS_STATE: np.float32(state), "task": "task"}
            dataset.add_frame(frame)
        dataset.save_episode()
    dataset.finalize()
    stats_path = root / "meta" / "stats.json"
    stats_path.write_text(json.dumps(read_stats(root) | {"observation.images.depth": DEPTH_STATS}))
    return root


def read_stats(root):
    return json.loads((root / "meta" / "stats.json").read_text())


def read_files(directory):
    return {path: path.read_bytes() for path in directory.rglob("*") if path.is_file()}


def recompute(roots, new_roots, push_to_hub=False, **kwargs):
    operation = RecomputeStatsConfig(
        repo_ids=[f"org/{root.name}" for root in roots],
        roots=[str(root) for root in roots],
        new_roots=[str(root) for root in new_roots],
        **kwargs,
    )
    edit_dataset(EditDatasetConfig(operation=operation, push_to_hub=push_to_hub))


def test_shared_absolute_stats(tmp_path, monkeypatch):
    values = {"a": [0, 2], "b": [4, 6, 8], "c": [10], "d": [12, 14]}
    roots = [
        make_dataset(tmp_path / name, [[((v, 0), (v, 1)) for v in episode]])
        for name, episode in values.items()
    ]
    before = {root: (read_stats(root), read_files(root)) for root in roots}
    (roots[3] / "meta" / "stats.json").chmod(0o664)
    pushed = []
    monkeypatch.setattr(LeRobotDataset, "push_to_hub", lambda self: pushed.append(self.repo_id))

    # The first three are copied, the last one is updated in place.
    new_roots = [tmp_path / "out" / root.name for root in roots[:3]] + roots[3:]
    recompute(roots, new_roots, overwrite=True, push_to_hub=True)

    for root, new_root in zip(roots, new_roots, strict=True):
        original_stats, original_files = before[root]
        stats = read_stats(new_root)
        for key in (ACTION, OBS_STATE):
            assert stats[key] == read_stats(new_roots[0])[key]
            np.testing.assert_allclose((stats[key]["mean"][0], stats[key]["std"][0]), (7, 21**0.5))
            assert stats[key]["count"] == [8]
            assert stats.pop(key) != original_stats.pop(key)
        assert stats == original_stats
        if new_root != root:
            assert read_files(root) == original_files
    # The in-place update keeps the first original file, and the permissions of a shared folder.
    assert (roots[3] / "meta" / "stats.json").stat().st_mode & 0o777 == 0o664
    original_path = roots[3] / "meta" / "stats.original.json"
    assert original_path.read_bytes() == before[roots[3]][1][roots[3] / "meta" / "stats.json"]
    assert pushed == ["org/a_recomputed_stats", "org/b_recomputed_stats", "org/c_recomputed_stats", "org/d"]


def test_shared_relative_stats(tmp_path):
    long = make_dataset(tmp_path / "long", [[((11, 1), (10, 0)), ((14, 2), (12, 0)), ((19, 3), (16, 0))]])
    # Too short for a chunk: only its state counts. Grouped names describe the same dimensions.
    short = make_dataset(
        tmp_path / "short", [[((99, 9), (18, 0))]], names={"arm": NAMES[:1], "hand": NAMES[1:]}
    )
    # Split the episode so that its second chunk starts in one file and ends in the next.
    data_path = long / "data" / "chunk-000" / "file-000.parquet"
    frames = pd.read_parquet(data_path)
    frames[:2].to_parquet(data_path)
    frames[2:].to_parquet(data_path.with_name("file-001.parquet"))

    recompute(
        [long, short], [tmp_path / "long_new", tmp_path / "short_new"], relative_action=True, chunk_size=2
    )

    stats = read_stats(tmp_path / "short_new")
    # Chunks: joint [11, 14] - 10 and [14, 19] - 12, gripper kept absolute as [1, 2] and [2, 3].
    np.testing.assert_allclose(stats[ACTION]["mean"], [3.5, 2])
    assert (stats[ACTION]["min"], stats[ACTION]["max"], stats[ACTION]["count"]) == ([1, 1], [7, 3], [4])
    np.testing.assert_allclose(stats[OBS_STATE]["mean"], [14, 0])
    assert stats[OBS_STATE]["count"] == [4]


@pytest.mark.parametrize(
    "new_names, second_action, kwargs, match",
    [
        (["a", "new_b"], 1, {}, "in-place"),
        (["new", "new/b"], 1, {}, "overlap"),
        (["new_a", "new_b"], np.nan, {}, "non-finite"),
        (["new_a", "new_b"], 1, {"relative_action": True, "chunk_size": 3}, "chunk_size=3"),
    ],
)
def test_shared_stats_failure_writes_nothing(tmp_path, new_names, second_action, kwargs, match):
    roots = [
        make_dataset(tmp_path / name, [[((action, 0), (0, 0)), ((2, 1), (1, 1))]])
        for name, action in (("a", 0), ("b", second_action))
    ]
    before = read_files(tmp_path)

    with pytest.raises(ValueError, match=match):
        recompute(roots, [tmp_path / name for name in new_names], **kwargs)

    assert read_files(tmp_path) == before
