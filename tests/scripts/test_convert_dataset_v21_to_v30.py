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

import io

import numpy as np
import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")
pytest.importorskip("jsonlines", reason="jsonlines is required (install lerobot[dataset])")

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Array3D, Dataset, Features, Image, Value
from PIL import Image as PILImage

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


def test_concat_data_files_casts_raw_images_alongside_arraynd(tmp_path):
    features = Features(
        {
            "flag": Array3D(shape=(3, 1, 1), dtype="bool"),
            "observation.image": {"bytes": Value("binary"), "path": Value("string")},
            "episode_index": Value("int64"),
        }
    )
    paths = []
    expected_flags = []
    for ep in range(2):
        pixels = np.full((4, 4, 3), 30 + 100 * ep, dtype=np.uint8)
        encoded = io.BytesIO()
        PILImage.fromarray(pixels).save(encoded, format="PNG")
        flag = np.zeros((3, 1, 1), dtype=bool)
        flag[ep] = True
        expected_flags.append(flag)
        path = tmp_path / f"episode_{ep:06d}.parquet"
        Dataset.from_dict(
            {
                "flag": [flag],
                "observation.image": [{"bytes": encoded.getvalue(), "path": None}],
                "episode_index": [ep],
            },
            features=features,
        ).to_parquet(path)
        paths.append(path)
    concat_data_files(paths, tmp_path / "v30", chunk_idx=0, file_idx=0, image_keys=["observation.image"])
    output_path = tmp_path / "v30" / DEFAULT_DATA_PATH.format(chunk_index=0, file_index=0)
    out = Dataset.from_parquet(str(output_path))
    assert isinstance(out.features["observation.image"], Image)
    assert out.features["flag"] == features["flag"]
    assert out["episode_index"] == [0, 1]
    for ep, row in enumerate(out):
        np.testing.assert_array_equal(row["flag"], expected_flags[ep])
        np.testing.assert_array_equal(
            np.asarray(row["observation.image"]), np.full((4, 4, 3), 30 + 100 * ep, dtype=np.uint8)
        )


def test_concat_data_files_promotes_mixed_float_width(tmp_path):
    # pd.concat upcast float32 + float64 episodes to float64; a strict Arrow concat raises ArrowInvalid.
    first = tmp_path / "episode_000000.parquet"
    second = tmp_path / "episode_000001.parquet"
    pq.write_table(pa.table({"action": pa.array([0.5, 1.5], type=pa.float32()), "index": [0, 1]}), first)
    pq.write_table(pa.table({"action": pa.array([2.5, 3.5], type=pa.float64()), "index": [2, 3]}), second)

    concat_data_files([first, second], tmp_path / "new", 0, 0, image_keys=[])

    table = pq.read_table(tmp_path / "new" / DEFAULT_DATA_PATH.format(chunk_index=0, file_index=0))
    assert table.schema.field("action").type == pa.float64()
    assert table["action"].to_pylist() == [0.5, 1.5, 2.5, 3.5]
    assert table["index"].to_pylist() == [0, 1, 2, 3]


def test_concat_data_files_aligns_reordered_columns(tmp_path):
    # pd.concat matched columns by name; a strict Arrow concat rejects a different column order.
    first = tmp_path / "episode_000000.parquet"
    second = tmp_path / "episode_000001.parquet"
    features = Features(
        {"observation.depth": Array3D(shape=(2, 2, 1), dtype="float32"), "index": Value("int64")}
    )
    Dataset.from_dict(
        {"observation.depth": np.zeros((2, 2, 2, 1), dtype=np.float32), "index": [0, 1]}, features=features
    ).to_parquet(first)
    reordered = Features(
        {"index": Value("int64"), "observation.depth": Array3D(shape=(2, 2, 1), dtype="float32")}
    )
    Dataset.from_dict(
        {"index": [2, 3], "observation.depth": np.ones((2, 2, 2, 1), dtype=np.float32)}, features=reordered
    ).to_parquet(second)

    concat_data_files([first, second], tmp_path / "new", 0, 0, image_keys=[])

    table = pq.read_table(tmp_path / "new" / DEFAULT_DATA_PATH.format(chunk_index=0, file_index=0))
    assert table.column_names == ["observation.depth", "index"]
    assert table["index"].to_pylist() == [0, 1, 2, 3]
    depth = np.asarray(table["observation.depth"].to_pylist(), dtype=np.float32)
    assert depth.shape == (4, 2, 2, 1)
    assert depth[:2].sum() == 0 and depth[2:].sum() == 8
