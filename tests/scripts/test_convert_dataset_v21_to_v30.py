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

import numpy as np
import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")
pytest.importorskip("jsonlines", reason="jsonlines is required (install lerobot[dataset])")

import pyarrow.parquet as pq
from datasets import Array3D, Dataset, Features, Image, Value

from lerobot.datasets.utils import DEFAULT_DATA_PATH
from lerobot.scripts.convert_dataset_v21_to_v30 import concat_data_files


def test_concat_data_files_keeps_arraynd_columns(tmp_path):
    """v2.1 episode files with a fixed-shape ArrayND column (e.g. a (3, 1, 1) bool flag) concatenate into one file."""
    features = Features({"flag": Array3D(shape=(3, 1, 1), dtype="bool"), "episode_index": Value("int64")})
    paths = []
    for ep in range(2):
        flags = np.zeros((2, 3, 1, 1), dtype=bool)
        flags[:, ep] = True
        path = tmp_path / f"episode_{ep:06d}.parquet"
        Dataset.from_dict({"flag": flags, "episode_index": [ep, ep]}, features=features).to_parquet(path)
        paths.append(path)

    concat_data_files(paths, tmp_path / "v30", chunk_idx=0, file_idx=0, image_keys=[])

    table = pq.read_table(tmp_path / "v30" / DEFAULT_DATA_PATH.format(chunk_index=0, file_index=0))
    assert table.column("episode_index").to_pylist() == [0, 0, 1, 1]
    flags = np.array(table.column("flag").to_pylist(), dtype=bool)
    assert flags.shape == (4, 3, 1, 1)
    assert flags[:2, 0].all() and not flags[:2, 1:].any()
    assert flags[2:, 1].all() and not flags[2:, [0, 2]].any()


def test_concat_data_files_keeps_image_columns(tmp_path):
    """Image columns are still typed as images after concatenation."""
    features = Features({"observation.image": Image(), "episode_index": Value("int64")})
    paths = []
    for ep in range(2):
        img = np.full((4, 4, 3), ep * 100, dtype=np.uint8)
        path = tmp_path / f"episode_{ep:06d}.parquet"
        Dataset.from_dict({"observation.image": [img], "episode_index": [ep]}, features=features).to_parquet(
            path
        )
        paths.append(path)

    concat_data_files(paths, tmp_path / "v30", chunk_idx=0, file_idx=0, image_keys=["observation.image"])

    out = Dataset.from_parquet(str(tmp_path / "v30" / DEFAULT_DATA_PATH.format(chunk_index=0, file_index=0)))
    assert isinstance(out.features["observation.image"], Image)
    assert [np.asarray(row["observation.image"])[0, 0, 0] for row in out] == [0, 100]
