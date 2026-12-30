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
"""Annotating a Lance dataset in place gives the same dataset as annotating its Parquet source."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")
pytest.importorskip("lancedb")
pytest.importorskip("lerobot_lancedb", reason="lerobot-lancedb converts the test fixtures")

import lancedb
from lerobot_lancedb.convert import convert

from lerobot.annotations.steerable_pipeline.config import AnnotationPipelineConfig
from lerobot.annotations.steerable_pipeline.executor import Executor
from lerobot.annotations.steerable_pipeline.frames import VideoFrameProvider
from lerobot.annotations.steerable_pipeline.staging import EpisodeStaging
from lerobot.annotations.steerable_pipeline.storage import make_annotation_storage
from lerobot.annotations.steerable_pipeline.validator import StagingValidator
from lerobot.annotations.steerable_pipeline.writer import LanguageColumnsWriter, speech_atom
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import LANGUAGE_COLUMNS, LANGUAGE_PERSISTENT
from tests.fixtures.constants import DUMMY_CAMERA_FEATURES, DUMMY_REPO_ID

pytestmark = pytest.mark.dataset


def _annotate(root: Path, staging_dir: Path, text: str, only_episodes: tuple[int, ...] | None = None) -> None:
    """Stage a subtask, a plan refresh, an interjection and its spoken reply, then run the pipeline."""
    for record in make_annotation_storage(root).iter_episodes(only_episodes):
        staging = EpisodeStaging(staging_dir, record.episode_index)
        start, later = record.frame_timestamps[0], record.frame_timestamps[3]
        row = {"role": "assistant", "camera": None, "tool_calls": None}
        staging.write(
            "plan",
            [
                {**row, "style": "subtask", "content": f"{text} {record.episode_index}", "timestamp": start},
                {**row, "style": "plan", "content": "first, then", "timestamp": later},
            ],
        )
        interjection = {**row, "role": "user", "style": "interjection", "content": "wait", "timestamp": later}
        staging.write("interjections", [interjection, speech_atom(later, "ok")])
    disabled = SimpleNamespace(enabled=False)
    config = AnnotationPipelineConfig(root=root, staging_dir=staging_dir, only_episodes=only_episodes)
    Executor(config, disabled, disabled, disabled, LanguageColumnsWriter(), StagingValidator()).run(root)


def test_annotates_lance_in_place(tmp_path: Path, lerobot_dataset_factory) -> None:
    source, root = tmp_path / "source", tmp_path / "lance"
    lerobot_dataset_factory(
        root=source, total_episodes=3, total_frames=90, use_videos=False, camera_features={}
    )
    convert(root, root=source)
    frame_files = {path: path.stat().st_mtime_ns for path in (root / "frames.lance" / "data").iterdir()}

    _annotate(source, tmp_path / "stage", "grasp")
    _annotate(root, tmp_path / "stage", "grasp")

    expected = LeRobotDataset(DUMMY_REPO_ID, root=source)
    annotated = LeRobotDataset(DUMMY_REPO_ID, root=root)
    before = [annotated[i] for i in range(len(annotated))]
    for i, item in enumerate(before):
        assert set(item) == set(expected[i])
        assert {key: item[key] for key in LANGUAGE_COLUMNS} == {
            key: expected[i][key] for key in LANGUAGE_COLUMNS
        }
        assert torch.equal(item["index"], expected[i]["index"])
    assert {path: path.stat().st_mtime_ns for path in frame_files} == frame_files
    meta = lancedb.connect(str(root)).open_table("meta").search().where("path = 'info.json'").to_list()
    assert [row["data"] for row in meta] == [(root / "meta" / "info.json").read_bytes()]

    # Editing one episode keeps the annotations of the others.
    _annotate(root, tmp_path / "stage", "release", only_episodes=(1,))
    edited = LeRobotDataset(DUMMY_REPO_ID, root=root)
    for i, old in enumerate(before):
        if old["episode_index"] == 1:
            assert edited[i][LANGUAGE_PERSISTENT][0]["content"] == "release 1"
        else:
            assert {key: edited[i][key] for key in LANGUAGE_COLUMNS} == {
                key: old[key] for key in LANGUAGE_COLUMNS
            }


def test_decodes_the_same_frames_from_lance(tmp_path: Path, lerobot_dataset_factory) -> None:
    source, root = tmp_path / "source", tmp_path / "lance"
    lerobot_dataset_factory(
        root=source, total_episodes=2, total_frames=40, camera_features=DUMMY_CAMERA_FEATURES
    )
    convert(root, root=source)

    def frames(dataset_root: Path) -> list[torch.Tensor]:
        provider = VideoFrameProvider(root=dataset_root, video_backend="pyav")
        record = list(make_annotation_storage(dataset_root).iter_episodes())[1]
        return [
            frame for key in provider.camera_keys for frame in provider.frames_at(record, [0.0, 0.2], key)
        ]

    actual, expected = frames(root), frames(source)
    assert len(actual) == 2 * len(DUMMY_CAMERA_FEATURES)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
