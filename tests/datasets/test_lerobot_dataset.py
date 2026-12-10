#!/usr/bin/env python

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
"""Contract tests for the LeRobotDataset facade.

Tests focus on mode contracts (read-only, write-only, resume), guards,
property delegation, and the full create-record-finalize-read lifecycle.
"""

import logging
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from packaging.version import Version

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

import lerobot.datasets.dataset_metadata as dataset_metadata_module
import lerobot.datasets.lerobot_dataset as lerobot_dataset_module
import lerobot.datasets.utils as dataset_utils_module
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.dataset_reader import DatasetReader
from lerobot.datasets.dataset_tools import merge_datasets, split_dataset
from lerobot.datasets.dataset_writer import DatasetWriter
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import ACTION
from tests.fixtures.constants import DEFAULT_FPS, DUMMY_REPO_ID

pytestmark = pytest.mark.dataset

SIMPLE_FEATURES = {
    "state": {"dtype": "float32", "shape": (2,), "names": None},
}
SNAPSHOT_MAIN_FEATURES = {
    **SIMPLE_FEATURES,
    "test": {"dtype": "float32", "shape": (2,), "names": None},
}


def _make_frame(task: str = "Dummy task") -> dict:
    return {"task": task, "state": torch.randn(2)}


def _set_default_cache_root(monkeypatch: pytest.MonkeyPatch, cache_root: Path) -> None:
    monkeypatch.setattr(dataset_metadata_module, "HF_LEROBOT_HOME", cache_root)
    monkeypatch.setattr(dataset_metadata_module, "HF_LEROBOT_HUB_CACHE", cache_root / "hub")
    monkeypatch.setattr(lerobot_dataset_module, "HF_LEROBOT_HUB_CACHE", cache_root / "hub")


def _write_dataset_tree(
    root: Path,
    *,
    motor_features: dict[str, dict],
    info_factory,
    stats_factory,
    tasks_factory,
    episodes_factory,
    hf_dataset_factory,
    create_info,
    create_stats,
    create_tasks,
    create_episodes,
    create_hf_dataset,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    info = info_factory(
        total_episodes=1,
        total_frames=3,
        total_tasks=1,
        use_videos=False,
        motor_features=motor_features,
        camera_features={},
    )
    tasks = tasks_factory(total_tasks=1)
    episodes = episodes_factory(
        features=info.features,
        fps=info.fps,
        total_episodes=1,
        total_frames=3,
        tasks=tasks,
    )
    stats = stats_factory(features=info.features)
    hf_dataset = hf_dataset_factory(
        features=info.features,
        tasks=tasks,
        episodes=episodes,
        fps=info.fps,
    )

    create_info(root, info)
    create_stats(root, stats)
    create_tasks(root, tasks)
    create_episodes(root, episodes)
    create_hf_dataset(root, hf_dataset)


# ── Read-only mode (via __init__) ────────────────────────────────────


def test_init_creates_reader_no_writer(tmp_path, lerobot_dataset_factory):
    """__init__() sets reader to a DatasetReader and writer to None."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=1, total_frames=10, use_videos=False
    )
    assert isinstance(dataset.reader, DatasetReader)
    assert dataset.writer is None


def test_init_loads_data(tmp_path, lerobot_dataset_factory):
    """After __init__(), the dataset has data and len > 0."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=1, total_frames=10, use_videos=False
    )
    assert len(dataset) > 0


def test_getitem_works_in_read_mode(tmp_path, lerobot_dataset_factory):
    """dataset[0] returns a dict with expected keys in read-only mode."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=1, total_frames=10, use_videos=False
    )
    item = dataset[0]
    assert isinstance(item, dict)
    assert "index" in item
    assert "task" in item


def test_len_matches_num_frames(tmp_path, lerobot_dataset_factory):
    """len(dataset) equals dataset.num_frames."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=2, total_frames=30, use_videos=False
    )
    assert len(dataset) == dataset.num_frames


@pytest.mark.parametrize("subfolder", [None, "datasets/dataset-a"])
def test_metadata_without_root_uses_hub_cache_snapshot_download(
    subfolder,
    tmp_path,
    info_factory,
    stats_factory,
    tasks_factory,
    episodes_factory,
    hf_dataset_factory,
    create_info,
    create_stats,
    create_tasks,
    create_episodes,
    create_hf_dataset,
    monkeypatch,
):
    """Metadata refresh uses the dedicated Hub cache instead of a shared local_dir mirror."""
    repo_id = DUMMY_REPO_ID
    cache_root = tmp_path / "lerobot_cache"
    snapshot_root = cache_root / "hub" / "datasets--dummy--repo" / "snapshots" / "commit-main"
    _write_dataset_tree(
        snapshot_root / (subfolder or ""),
        motor_features=SNAPSHOT_MAIN_FEATURES,
        info_factory=info_factory,
        stats_factory=stats_factory,
        tasks_factory=tasks_factory,
        episodes_factory=episodes_factory,
        hf_dataset_factory=hf_dataset_factory,
        create_info=create_info,
        create_stats=create_stats,
        create_tasks=create_tasks,
        create_episodes=create_episodes,
        create_hf_dataset=create_hf_dataset,
    )

    _set_default_cache_root(monkeypatch, cache_root)
    snapshot_download = Mock(return_value=str(snapshot_root))
    monkeypatch.setattr(dataset_metadata_module, "snapshot_download", snapshot_download)

    meta = LeRobotDatasetMetadata(
        repo_id=repo_id, revision="main", force_cache_sync=True, subfolder=subfolder
    )

    assert meta.subfolder == subfolder
    assert meta.root == snapshot_root / (subfolder or "")
    assert meta.url_root == f"hf://datasets/{repo_id}" + (f"/{subfolder}" if subfolder else "")
    assert snapshot_download.call_count == 1
    assert snapshot_download.call_args.args == (repo_id,)
    assert snapshot_download.call_args.kwargs == {
        "repo_type": "dataset",
        "revision": "main",
        "cache_dir": cache_root / "hub",
        "allow_patterns": f"{subfolder}/meta/" if subfolder else "meta/",
        "ignore_patterns": None,
    }


def test_lerobot_dataset_rejects_bucket_subfolder_before_remote_io(monkeypatch):
    def unexpected_localize(*_args, **_kwargs):
        pytest.fail("localize_remote_root must not run for bucket subfolder")

    monkeypatch.setattr(lerobot_dataset_module, "localize_remote_root", unexpected_localize)
    with pytest.raises(ValueError, match="StreamingLeRobotDataset"):
        LeRobotDataset(DUMMY_REPO_ID, repo_type="bucket", subfolder="datasets/dataset-a")


@pytest.mark.parametrize("token", ["hf_test_token", True, False])
def test_metadata_download_forwards_token(tmp_path, monkeypatch, token):
    snapshot_root = tmp_path / "snapshot"
    snapshot_download = Mock(return_value=str(snapshot_root))
    get_safe_version = Mock(return_value="v3.0")
    load_metadata = Mock(side_effect=[FileNotFoundError, None])
    monkeypatch.setattr(dataset_metadata_module, "snapshot_download", snapshot_download)
    monkeypatch.setattr(dataset_metadata_module, "get_safe_version", get_safe_version)
    monkeypatch.setattr(LeRobotDatasetMetadata, "_load_metadata", load_metadata)

    meta = LeRobotDatasetMetadata(
        repo_id=DUMMY_REPO_ID,
        revision="v3.0",
        token=token,
    )

    assert meta.root == snapshot_root
    assert not hasattr(meta, "_token")
    get_safe_version.assert_called_once_with(DUMMY_REPO_ID, "v3.0", token=token)
    assert snapshot_download.call_args.kwargs["token"] is token


@pytest.mark.parametrize(
    ("revision", "versions_side_effect", "expected_revision", "expected_error", "expect_warning"),
    [
        (None, [[]], "main", None, True),
        ("v3.0", [[]], None, dataset_utils_module.MissingVersionTagError, False),
        (None, [[Version("3.0")]], "v3.0", None, False),
        (None, [ConnectionError("hub unavailable")], None, ConnectionError, False),
    ],
)
def test_metadata_untagged_repo_revision_resolution(
    tmp_path,
    monkeypatch,
    caplog,
    revision,
    versions_side_effect,
    expected_revision,
    expected_error,
    expect_warning,
):
    snapshot_root = tmp_path / "snapshot"
    snapshot_download = Mock(return_value=str(snapshot_root))
    monkeypatch.setattr(dataset_utils_module, "get_repo_versions", Mock(side_effect=versions_side_effect))
    monkeypatch.setattr(dataset_metadata_module, "snapshot_download", snapshot_download)
    monkeypatch.setattr(LeRobotDatasetMetadata, "_load_metadata", Mock(side_effect=[FileNotFoundError, None]))

    with caplog.at_level(logging.WARNING, logger=dataset_metadata_module.__name__):
        if expected_error is not None:
            with pytest.raises(expected_error):
                LeRobotDatasetMetadata(repo_id=DUMMY_REPO_ID, revision=revision)
            snapshot_download.assert_not_called()
            return
        meta = LeRobotDatasetMetadata(repo_id=DUMMY_REPO_ID, revision=revision)

    assert meta.revision == expected_revision
    assert snapshot_download.call_args.kwargs["revision"] == expected_revision
    assert (f"No version tags found for {DUMMY_REPO_ID}" in caplog.text) is expect_warning


def test_dataset_and_resume_fall_back_on_untagged_repo(tmp_path, monkeypatch):
    snapshot_root = tmp_path / "snapshot"
    source = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=SIMPLE_FEATURES, root=snapshot_root
    )
    source.add_frame(_make_frame())
    source.save_episode()
    source.finalize()

    get_versions = Mock(return_value=[])
    meta_download = Mock(return_value=str(snapshot_root))
    data_download = Mock(return_value=str(snapshot_root))
    monkeypatch.setattr(dataset_utils_module, "get_repo_versions", get_versions)
    monkeypatch.setattr(dataset_metadata_module, "snapshot_download", meta_download)
    monkeypatch.setattr(lerobot_dataset_module, "snapshot_download", data_download)

    dataset = LeRobotDataset(repo_id=DUMMY_REPO_ID, force_cache_sync=True, download_videos=False)
    assert dataset.revision == "main"
    assert dataset.meta.revision == "main"
    assert get_versions.call_count == 1
    assert meta_download.call_args.kwargs["revision"] == "main"
    assert data_download.call_args.kwargs["revision"] == "main"

    meta_only_root = tmp_path / "meta_only"
    shutil.copytree(snapshot_root / "meta", meta_only_root / "meta")
    downloaded_revisions: list[str | None] = []

    def _copy_data(*args, local_dir, revision, **kwargs):
        downloaded_revisions.append(revision)
        shutil.copytree(snapshot_root / "data", Path(local_dir) / "data", dirs_exist_ok=True)
        return str(local_dir)

    monkeypatch.setattr(lerobot_dataset_module, "snapshot_download", _copy_data)
    local_meta_ds = LeRobotDataset(repo_id=DUMMY_REPO_ID, root=meta_only_root, download_videos=False)
    assert local_meta_ds.revision == "main"
    assert local_meta_ds.meta.revision == "main"
    assert downloaded_revisions == ["main"]

    resume_root = tmp_path / "resume_ds"
    shutil.copytree(snapshot_root, resume_root)
    monkeypatch.setattr(dataset_metadata_module, "snapshot_download", Mock(return_value=str(resume_root)))
    resumed = LeRobotDataset.resume(repo_id=DUMMY_REPO_ID, root=resume_root, force_cache_sync=True)
    assert resumed.revision == "main"
    assert resumed.meta.revision == "main"


@pytest.mark.parametrize("token", ["hf_test_token", True, False])
def test_data_download_forwards_token(tmp_path, monkeypatch, token):
    snapshot_root = tmp_path / "snapshot"
    snapshot_download = Mock(return_value=str(snapshot_root))
    monkeypatch.setattr(lerobot_dataset_module, "snapshot_download", snapshot_download)

    dataset = LeRobotDataset.__new__(LeRobotDataset)
    dataset.repo_id = DUMMY_REPO_ID
    dataset.revision = "main"
    dataset.episodes = None
    dataset._requested_root = None
    dataset.meta = SimpleNamespace(root=None, subfolder=None)
    dataset.reader = SimpleNamespace(root=None)

    dataset._download(token=token)

    assert dataset.root == snapshot_root
    assert snapshot_download.call_args.kwargs["token"] is token


@pytest.mark.parametrize("episodes", [None, [0]])
@pytest.mark.parametrize("download_videos", [True, False])
def test_data_download_excludes_scores(tmp_path, monkeypatch, episodes, download_videos):
    snapshot_root = tmp_path / "snapshot"
    snapshot_download = Mock(return_value=str(snapshot_root))
    monkeypatch.setattr(lerobot_dataset_module, "snapshot_download", snapshot_download)

    dataset = LeRobotDataset.__new__(LeRobotDataset)
    dataset.repo_id = DUMMY_REPO_ID
    dataset.revision = "main"
    dataset.episodes = episodes
    dataset._requested_root = None
    dataset.meta = SimpleNamespace(root=None, subfolder=None)
    dataset.reader = SimpleNamespace(
        root=None,
        get_episodes_file_paths=Mock(return_value=["data/chunk-000/file-000.parquet"]),
    )

    dataset._download(download_videos=download_videos)

    patterns = snapshot_download.call_args.kwargs
    if episodes is None:
        assert patterns["allow_patterns"] is None
    else:
        assert "scores/" not in patterns["allow_patterns"]
    assert "scores/" in patterns["ignore_patterns"]
    assert ("videos/" in patterns["ignore_patterns"]) is not download_videos


def test_push_to_hub_ignores_unpublished_score_parts(tmp_path, monkeypatch):
    from huggingface_hub.utils import filter_repo_objects

    hub_api = Mock()
    monkeypatch.setattr(lerobot_dataset_module, "HfApi", Mock(return_value=hub_api))
    monkeypatch.setattr(lerobot_dataset_module, "create_lerobot_dataset_card", Mock())

    dataset = LeRobotDataset.__new__(LeRobotDataset)
    dataset.repo_id = DUMMY_REPO_ID
    dataset.root = tmp_path
    dataset.meta = SimpleNamespace(storage_format="lerobot", info={}, subfolder=None)

    dataset.push_to_hub(tag_version=False)

    ignore_patterns = hub_api.upload_folder.call_args.kwargs["ignore_patterns"]
    paths = [
        "scores/progress.parquet",
        "scores/.progress.parquet.parts/manifest.json",
        "scores/.progress.parquet.parts/episode-000000.parquet",
        "scores/.progress.parquet.abc123.tmp",
    ]
    assert list(filter_repo_objects(paths, ignore_patterns=ignore_patterns)) == ["scores/progress.parquet"]


def test_without_root_reads_different_revisions_from_distinct_snapshot_roots(
    tmp_path,
    info_factory,
    stats_factory,
    tasks_factory,
    episodes_factory,
    hf_dataset_factory,
    create_info,
    create_stats,
    create_tasks,
    create_episodes,
    create_hf_dataset,
    monkeypatch,
):
    """Different revisions resolve to different on-disk snapshot roots."""
    repo_id = DUMMY_REPO_ID
    old_revision = "b59010db93eb6cc3cf06ef2f7cae1bbe62b726d9"
    cache_root = tmp_path / "lerobot_cache"
    main_root = cache_root / "hub" / "datasets--dummy--repo" / "snapshots" / "commit-main"
    old_root = cache_root / "hub" / "datasets--dummy--repo" / "snapshots" / "commit-old"

    _write_dataset_tree(
        main_root,
        motor_features=SNAPSHOT_MAIN_FEATURES,
        info_factory=info_factory,
        stats_factory=stats_factory,
        tasks_factory=tasks_factory,
        episodes_factory=episodes_factory,
        hf_dataset_factory=hf_dataset_factory,
        create_info=create_info,
        create_stats=create_stats,
        create_tasks=create_tasks,
        create_episodes=create_episodes,
        create_hf_dataset=create_hf_dataset,
    )
    _write_dataset_tree(
        old_root,
        motor_features=SIMPLE_FEATURES,
        info_factory=info_factory,
        stats_factory=stats_factory,
        tasks_factory=tasks_factory,
        episodes_factory=episodes_factory,
        hf_dataset_factory=hf_dataset_factory,
        create_info=create_info,
        create_stats=create_stats,
        create_tasks=create_tasks,
        create_episodes=create_episodes,
        create_hf_dataset=create_hf_dataset,
    )

    _set_default_cache_root(monkeypatch, cache_root)
    snapshot_roots = {
        "main": main_root,
        old_revision: old_root,
    }
    meta_snapshot_download = Mock(
        side_effect=lambda repo_id, **kwargs: str(snapshot_roots[kwargs["revision"]])
    )
    data_snapshot_download = Mock(
        side_effect=lambda repo_id, **kwargs: str(snapshot_roots[kwargs["revision"]])
    )
    monkeypatch.setattr(dataset_metadata_module, "snapshot_download", meta_snapshot_download)
    monkeypatch.setattr(lerobot_dataset_module, "snapshot_download", data_snapshot_download)

    main_dataset = LeRobotDataset(
        repo_id=repo_id, revision="main", download_videos=False, force_cache_sync=True
    )
    old_dataset = LeRobotDataset(
        repo_id=repo_id, revision=old_revision, download_videos=False, force_cache_sync=True
    )

    assert main_dataset.root == main_root
    assert old_dataset.root == old_root
    assert "test" in main_dataset.hf_dataset.column_names
    assert "test" not in old_dataset.hf_dataset.column_names

    # Metadata downloads use cache_dir, not local_dir
    assert meta_snapshot_download.call_count == 2
    for download_call in meta_snapshot_download.call_args_list:
        assert download_call.kwargs["cache_dir"] == cache_root / "hub"
        assert "local_dir" not in download_call.kwargs

    # Data downloads also use cache_dir, not local_dir
    assert data_snapshot_download.call_count == 2
    for download_call in data_snapshot_download.call_args_list:
        assert download_call.kwargs["cache_dir"] == cache_root / "hub"
        assert "local_dir" not in download_call.kwargs


@pytest.mark.parametrize("subfolder", [None, "datasets/dataset-a"])
def test_metadata_without_root_ignores_legacy_local_dir_cache(
    subfolder,
    tmp_path,
    info_factory,
    stats_factory,
    tasks_factory,
    episodes_factory,
    hf_dataset_factory,
    create_info,
    create_stats,
    create_tasks,
    create_episodes,
    create_hf_dataset,
    monkeypatch,
):
    """Legacy local-dir mirrors are bypassed in favor of revision-safe snapshots."""
    repo_id = DUMMY_REPO_ID
    cache_root = tmp_path / "lerobot_cache"
    legacy_root = cache_root / repo_id
    snapshot_root = cache_root / "hub" / "datasets--dummy--repo" / "snapshots" / "commit-main"

    _write_dataset_tree(
        legacy_root / (subfolder or ""),
        motor_features=SIMPLE_FEATURES,
        info_factory=info_factory,
        stats_factory=stats_factory,
        tasks_factory=tasks_factory,
        episodes_factory=episodes_factory,
        hf_dataset_factory=hf_dataset_factory,
        create_info=create_info,
        create_stats=create_stats,
        create_tasks=create_tasks,
        create_episodes=create_episodes,
        create_hf_dataset=create_hf_dataset,
    )
    (legacy_root / ".cache" / "huggingface" / "download").mkdir(parents=True, exist_ok=True)
    _write_dataset_tree(
        snapshot_root / (subfolder or ""),
        motor_features=SNAPSHOT_MAIN_FEATURES,
        info_factory=info_factory,
        stats_factory=stats_factory,
        tasks_factory=tasks_factory,
        episodes_factory=episodes_factory,
        hf_dataset_factory=hf_dataset_factory,
        create_info=create_info,
        create_stats=create_stats,
        create_tasks=create_tasks,
        create_episodes=create_episodes,
        create_hf_dataset=create_hf_dataset,
    )

    _set_default_cache_root(monkeypatch, cache_root)
    snapshot_download = Mock(return_value=str(snapshot_root))
    monkeypatch.setattr(dataset_metadata_module, "snapshot_download", snapshot_download)

    meta = LeRobotDatasetMetadata(repo_id=repo_id, revision="main", subfolder=subfolder)

    assert meta.root == snapshot_root / (subfolder or "")
    assert "test" in meta.features
    assert snapshot_download.call_count == 1


@pytest.mark.parametrize("subfolder", [None, "datasets/dataset-a"])
def test_download_without_root_uses_hub_cache(
    subfolder,
    tmp_path,
    info_factory,
    stats_factory,
    tasks_factory,
    episodes_factory,
    hf_dataset_factory,
    create_info,
    create_stats,
    create_tasks,
    create_episodes,
    create_hf_dataset,
    monkeypatch,
):
    """LeRobotDataset._download() uses cache_dir (not local_dir) when root is not provided."""
    repo_id = DUMMY_REPO_ID
    cache_root = tmp_path / "lerobot_cache"
    snapshot_root = cache_root / "hub" / "datasets--dummy--repo" / "snapshots" / "commit-main"

    # Pre-populate snapshot directory so metadata loads succeed, but leave
    # data absent so that _download() is triggered.
    _write_dataset_tree(
        snapshot_root / (subfolder or ""),
        motor_features=SIMPLE_FEATURES,
        info_factory=info_factory,
        stats_factory=stats_factory,
        tasks_factory=tasks_factory,
        episodes_factory=episodes_factory,
        hf_dataset_factory=hf_dataset_factory,
        create_info=create_info,
        create_stats=create_stats,
        create_tasks=create_tasks,
        create_episodes=create_episodes,
        create_hf_dataset=create_hf_dataset,
    )

    _set_default_cache_root(monkeypatch, cache_root)
    meta_snapshot_download = Mock(return_value=str(snapshot_root))
    monkeypatch.setattr(dataset_metadata_module, "snapshot_download", meta_snapshot_download)

    # Mock the data snapshot_download to return the same root (data already
    # exists there from _write_dataset_tree).
    data_snapshot_download = Mock(return_value=str(snapshot_root))
    monkeypatch.setattr(lerobot_dataset_module, "snapshot_download", data_snapshot_download)

    dataset = LeRobotDataset(
        repo_id=repo_id, revision="main", force_cache_sync=True, download_videos=False, subfolder=subfolder
    )

    # _download() should have called snapshot_download with cache_dir
    assert dataset.root == snapshot_root / (subfolder or "")
    assert data_snapshot_download.call_count == 1
    call_kwargs = data_snapshot_download.call_args.kwargs
    assert call_kwargs["cache_dir"] == cache_root / "hub"
    assert "local_dir" not in call_kwargs
    prefix = f"{subfolder}/" if subfolder else ""
    assert call_kwargs["allow_patterns"] == ([prefix] if subfolder else None)
    assert call_kwargs["ignore_patterns"] == [f"{prefix}scores/", f"{prefix}videos/"]


def test_push_to_hub_uploads_into_the_dataset_subfolder(tmp_path, monkeypatch, lerobot_dataset_factory):
    subfolder = "datasets/dataset-a"
    reference = lerobot_dataset_factory(root=tmp_path / subfolder, total_episodes=2, total_frames=40)
    hub_api = Mock()
    monkeypatch.setattr(lerobot_dataset_module, "HfApi", lambda: hub_api)

    dataset = LeRobotDataset(DUMMY_REPO_ID, root=tmp_path, subfolder=subfolder)
    dataset.push_to_hub()

    assert dataset.root == tmp_path / subfolder
    assert torch.equal(dataset[5][ACTION], reference[5][ACTION])
    assert hub_api.upload_folder.call_args.kwargs["folder_path"] == tmp_path / subfolder
    assert hub_api.upload_folder.call_args.kwargs["path_in_repo"] == subfolder
    assert hub_api.upload_file.call_args.kwargs["path_in_repo"] == f"{subfolder}/README.md"
    hub_api.create_tag.assert_called_once()

    hub_api.reset_mock()
    resumed = LeRobotDataset.resume(DUMMY_REPO_ID, root=tmp_path, subfolder=subfolder)
    resumed.finalize()
    resumed.push_to_hub()

    assert resumed.root == tmp_path / subfolder
    assert hub_api.upload_folder.call_args.kwargs["folder_path"] == tmp_path / subfolder
    assert hub_api.upload_folder.call_args.kwargs["path_in_repo"] == subfolder
    assert hub_api.upload_file.call_args.kwargs["path_in_repo"] == f"{subfolder}/README.md"


# ── Write-only mode (via create()) ──────────────────────────────────


def test_create_sets_writer_no_reader(tmp_path):
    """create() sets writer to a DatasetWriter and reader to None."""
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=SIMPLE_FEATURES, root=tmp_path / "ds"
    )
    assert isinstance(dataset.writer, DatasetWriter)
    assert dataset.reader is None


def test_create_initial_counts_zero(tmp_path):
    """After create(), num_episodes == 0 and num_frames == 0."""
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=SIMPLE_FEATURES, root=tmp_path / "ds"
    )
    assert dataset.num_episodes == 0
    assert dataset.num_frames == 0


def test_create_propagates_video_files_size_in_mb(tmp_path):
    """video_files_size_in_mb passed to create() is reflected in the dataset metadata."""
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID,
        fps=DEFAULT_FPS,
        features=SIMPLE_FEATURES,
        root=tmp_path / "ds",
        video_files_size_in_mb=42.0,
    )
    assert dataset.meta.video_files_size_in_mb == 42.0


def test_add_frame_works_in_write_mode(tmp_path):
    """add_frame() succeeds on a dataset created via create()."""
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=SIMPLE_FEATURES, root=tmp_path / "ds"
    )
    dataset.add_frame(_make_frame())  # should not raise


def test_custom_episode_metadata_round_trip_and_resume(tmp_path):
    root = tmp_path / "ds"
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID,
        fps=DEFAULT_FPS,
        features=SIMPLE_FEATURES,
        root=root,
        use_videos=False,
        metadata_buffer_size=1,
    )
    for metadata in [
        {"object_id": 2, "mass": 0.25, "length": 12},
        {"mass": 0.5, "length": 23, "object_id": 3},
    ]:
        for _ in range(2):
            dataset.add_frame(_make_frame())
        dataset.save_episode(episode_metadata=metadata)
    dataset.finalize()

    resumed = LeRobotDataset.resume(DUMMY_REPO_ID, root=root)
    for _ in range(2):
        resumed.add_frame(_make_frame())
    # The order of the input mapping does not affect the schema across shards.
    resumed.save_episode(episode_metadata={"mass": 0.75, "object_id": 4, "length": 34})
    resumed.finalize()

    loaded = LeRobotDataset(DUMMY_REPO_ID, root=root)
    assert list(loaded.meta.episodes["custom/object_id"]) == [2, 3, 4]
    assert list(loaded.meta.episodes["custom/mass"]) == [0.25, 0.5, 0.75]
    assert loaded.meta.episodes.features["custom/object_id"].dtype == "int64"
    assert loaded.meta.episodes.features["custom/mass"].dtype == "float64"
    assert "custom/object_id" not in loaded.features
    assert list(loaded.meta.episodes["length"]) == [2, 2, 2]
    assert list(loaded.meta.episodes["custom/length"]) == [12, 23, 34]


@pytest.mark.parametrize(
    "invalid, message",
    [
        ({"stats/state/mean": 0.5}, "metadata name"),
        ({"object_id": 2**63}, "64-bit"),
        ({"object_id": float("nan")}, "finite"),
        ({"object_id": float("inf")}, "finite"),
        ({"object_id": ["blue"]}, "scalar"),
        ({"object_id": True}, "same names and types"),
        ({}, "same names and types"),
    ],
)
def test_invalid_custom_episode_metadata_leaves_episode_available_for_retry(tmp_path, invalid, message):
    dataset = LeRobotDataset.create(DUMMY_REPO_ID, DEFAULT_FPS, SIMPLE_FEATURES, root=tmp_path / "ds")
    for _ in range(2):
        dataset.add_frame(_make_frame())
    dataset.save_episode(episode_metadata={"object_id": 1})

    for _ in range(3):
        dataset.add_frame(_make_frame())
    with pytest.raises(ValueError, match=message):
        dataset.save_episode(episode_metadata=invalid)
    assert dataset.num_episodes == 1
    assert dataset.num_frames == 2

    dataset.save_episode(episode_metadata={"object_id": 2})
    dataset.finalize()
    assert dataset.num_episodes == 2
    assert dataset.num_frames == 5


@pytest.mark.parametrize("invalid", [{"surface": "\ud800"}, {"\ud800": "wood"}], ids=["value", "name"])
def test_invalid_utf8_episode_metadata_can_be_retried(tmp_path, invalid):
    dataset = LeRobotDataset.create(
        DUMMY_REPO_ID, DEFAULT_FPS, SIMPLE_FEATURES, root=tmp_path / "ds", metadata_buffer_size=1
    )
    for _ in range(2):
        dataset.add_frame(_make_frame())

    with pytest.raises(ValueError, match="valid UTF-8"):
        dataset.save_episode(episode_metadata=invalid)

    assert dataset.num_episodes == 0
    assert not list(dataset.root.glob("data/**/*.parquet"))
    dataset.save_episode(episode_metadata={"surface": "wood"})
    dataset.finalize()

    loaded = LeRobotDataset(DUMMY_REPO_ID, root=dataset.root)
    assert loaded.meta.episodes[0]["custom/surface"] == "wood"
    assert loaded.num_frames == 2


def test_custom_episode_metadata_cannot_be_added_after_first_episode(tmp_path):
    dataset = LeRobotDataset.create(DUMMY_REPO_ID, DEFAULT_FPS, SIMPLE_FEATURES, root=tmp_path / "ds")
    for _ in range(2):
        dataset.add_frame(_make_frame())
    dataset.save_episode()

    for _ in range(2):
        dataset.add_frame(_make_frame())
    with pytest.raises(ValueError, match="same names and types"):
        dataset.save_episode(episode_metadata={"object_id": 1})

    dataset.save_episode()
    dataset.finalize()


def test_split_preserves_custom_episode_metadata(tmp_path):
    dataset = LeRobotDataset.create(DUMMY_REPO_ID, DEFAULT_FPS, SIMPLE_FEATURES, root=tmp_path / "ds")
    for surface in ["wood", "metal"]:
        for _ in range(2):
            dataset.add_frame(_make_frame())
        dataset.save_episode(episode_metadata={"surface": surface, "has_grip": True})
    dataset.finalize()

    split = split_dataset(dataset, {"val": [1]}, output_dir=tmp_path / "split")["val"]

    assert split.meta.episodes[0]["episode_index"] == 0
    assert split.meta.episodes[0]["custom/surface"] == "metal"
    assert split.meta.episodes[0]["custom/has_grip"] is True


def test_merge_requires_compatible_custom_episode_metadata(tmp_path):
    left = LeRobotDataset.create("local/left", DEFAULT_FPS, SIMPLE_FEATURES, root=tmp_path / "left")
    right = LeRobotDataset.create("local/right", DEFAULT_FPS, SIMPLE_FEATURES, root=tmp_path / "right")
    for _ in range(2):
        left.add_frame(_make_frame())
        right.add_frame(_make_frame())
    left.save_episode(episode_metadata={"mass": 1})
    left.finalize()
    right.save_episode(episode_metadata={"mass": 1.5})
    right.finalize()

    merged_root = tmp_path / "merged"
    with pytest.raises(ValueError, match="custom episode metadata schema"):
        merge_datasets([left, right], "local/merged", output_dir=merged_root)
    assert not merged_root.exists()


def test_merge_preserves_compatible_custom_episode_metadata(tmp_path):
    inputs = []
    for surface in ["wood", "metal"]:
        dataset = LeRobotDataset.create(
            f"local/{surface}", DEFAULT_FPS, SIMPLE_FEATURES, root=tmp_path / surface
        )
        for _ in range(2):
            dataset.add_frame(_make_frame())
        dataset.save_episode(episode_metadata={"surface": surface})
        dataset.finalize()
        inputs.append(dataset)

    merged = merge_datasets(inputs, "local/merged", output_dir=tmp_path / "merged")

    assert list(merged.meta.episodes["custom/surface"]) == ["wood", "metal"]


# ── Resume mode ──────────────────────────────────────────────────────


def test_resume_freshly_created_empty_dataset(tmp_path):
    """resume() accepts a local dataset created before any episode was recorded."""
    root = tmp_path / "resume_empty_ds"
    LeRobotDataset.create(repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=SIMPLE_FEATURES, root=root)

    resumed = LeRobotDataset.resume(repo_id=DUMMY_REPO_ID, root=root)

    assert isinstance(resumed.writer, DatasetWriter)
    assert resumed.meta.total_episodes == 0
    assert resumed.meta.total_frames == 0
    assert resumed.meta.tasks is None
    assert resumed.meta.episodes is None


def test_resume_creates_writer(tmp_path):
    """After resume(), writer is a DatasetWriter."""
    root = tmp_path / "resume_ds"
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=SIMPLE_FEATURES, root=root
    )
    for _ in range(3):
        dataset.add_frame(_make_frame())
    dataset.save_episode()
    dataset.finalize()

    resumed = LeRobotDataset.resume(repo_id=DUMMY_REPO_ID, root=root)
    assert isinstance(resumed.writer, DatasetWriter)


def test_resume_preserves_episode_count(tmp_path):
    """After resume(), existing episodes are counted."""
    root = tmp_path / "resume_ds"
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=SIMPLE_FEATURES, root=root
    )
    for _ in range(3):
        dataset.add_frame(_make_frame())
    dataset.save_episode()
    dataset.finalize()

    resumed = LeRobotDataset.resume(repo_id=DUMMY_REPO_ID, root=root)
    assert resumed.meta.total_episodes == 1


@pytest.mark.parametrize("subfolder", [None, "datasets/dataset-a"])
def test_resume_can_add_more_episodes(tmp_path, subfolder):
    """After resume(), new episodes can be added."""
    root = tmp_path / "resume_ds"
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=SIMPLE_FEATURES, root=root, subfolder=subfolder
    )
    for _ in range(3):
        dataset.add_frame(_make_frame())
    dataset.save_episode()
    dataset.finalize()

    resumed = LeRobotDataset.resume(repo_id=DUMMY_REPO_ID, root=root, subfolder=subfolder)
    for _ in range(2):
        resumed.add_frame(_make_frame())
    resumed.save_episode()
    resumed.finalize()

    assert dataset._requested_root == root
    assert dataset.root == root / (subfolder or "")
    assert resumed.root == root / (subfolder or "")
    assert resumed.meta.subfolder == subfolder
    assert resumed.meta.total_episodes == 2


# ── Writer guard ─────────────────────────────────────────────────────


def test_add_frame_raises_without_writer(tmp_path, lerobot_dataset_factory):
    """add_frame() raises RuntimeError on a read-only dataset."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=1, total_frames=5, use_videos=False
    )
    with pytest.raises(RuntimeError, match="read-only"):
        dataset.add_frame(_make_frame())


def test_save_episode_raises_without_writer(tmp_path, lerobot_dataset_factory):
    """save_episode() raises RuntimeError on a read-only dataset."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=1, total_frames=5, use_videos=False
    )
    with pytest.raises(RuntimeError, match="read-only"):
        dataset.save_episode()


def test_clear_episode_buffer_raises_without_writer(tmp_path, lerobot_dataset_factory):
    """clear_episode_buffer() raises RuntimeError on a read-only dataset."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=1, total_frames=5, use_videos=False
    )
    with pytest.raises(RuntimeError, match="read-only"):
        dataset.clear_episode_buffer()


# ── Reader guard ─────────────────────────────────────────────────────


def test_getitem_raises_before_finalize(tmp_path):
    """dataset[0] raises RuntimeError while recording (before finalize)."""
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=SIMPLE_FEATURES, root=tmp_path / "ds"
    )
    for _ in range(3):
        dataset.add_frame(_make_frame())
    dataset.save_episode()

    with pytest.raises(RuntimeError, match="finalize"):
        dataset[0]


def test_getitem_works_after_finalize(tmp_path):
    """After finalize(), dataset[0] returns data."""
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=SIMPLE_FEATURES, root=tmp_path / "ds"
    )
    for _ in range(3):
        dataset.add_frame(_make_frame())
    dataset.save_episode()
    dataset.finalize()

    item = dataset[0]
    assert "state" in item
    assert "task" in item


def test_getitem_after_finalize_with_delta_timestamps(tmp_path):
    """After finalize(), dataset[0] works when delta_timestamps require episode metadata.

    Regression test for https://github.com/huggingface/lerobot/pull/3305.
    The create -> write -> finalize -> read path left meta.episodes as None
    because the write path flushes episodes to disk without updating them
    in memory.  Features that access meta.episodes (video decoding,
    delta_timestamps) would crash with a TypeError.
    """
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=SIMPLE_FEATURES, root=tmp_path / "ds"
    )
    for _ in range(5):
        dataset.add_frame(_make_frame())
    dataset.save_episode()
    dataset.finalize()

    # Set delta_timestamps so get_item() accesses meta.episodes via _get_query_indices
    dataset.delta_timestamps = {"state": [0.0]}

    item = dataset[0]
    assert "state" in item
    assert "state_is_pad" in item


# ── Property delegation ──────────────────────────────────────────────


def test_fps_delegates_to_meta(tmp_path, lerobot_dataset_factory):
    """dataset.fps == dataset.meta.fps."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=1, total_frames=5, use_videos=False
    )
    assert dataset.fps == dataset.meta.fps


def test_features_delegates_to_meta(tmp_path, lerobot_dataset_factory):
    """dataset.features is dataset.meta.features."""
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds", total_episodes=1, total_frames=5, use_videos=False
    )
    assert dataset.features is dataset.meta.features


def test_num_frames_uses_meta_in_write_mode(tmp_path):
    """In write-only mode (reader=None), num_frames comes from metadata."""
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=SIMPLE_FEATURES, root=tmp_path / "ds"
    )
    assert dataset.reader is None
    assert dataset.num_frames == dataset.meta.total_frames


# ── Lifecycle ────────────────────────────────────────────────────────


def test_finalize_is_idempotent(tmp_path):
    """Calling finalize() twice does not raise."""
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=SIMPLE_FEATURES, root=tmp_path / "ds"
    )
    dataset.finalize()
    dataset.finalize()


def test_has_pending_frames_lifecycle(tmp_path):
    """has_pending_frames: False -> True (add_frame) -> False (save_episode)."""
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=SIMPLE_FEATURES, root=tmp_path / "ds"
    )
    assert dataset.has_pending_frames() is False

    dataset.add_frame(_make_frame())
    assert dataset.has_pending_frames() is True

    dataset.save_episode()
    assert dataset.has_pending_frames() is False


def test_create_record_finalize_read_roundtrip(tmp_path):
    """End-to-end: create, record 2 episodes, finalize, re-open, verify data."""
    root = tmp_path / "roundtrip"
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=SIMPLE_FEATURES, root=root
    )

    # Episode 0: 3 frames with known values
    ep0_states = []
    for i in range(3):
        state = torch.tensor([float(i), float(i * 2)])
        ep0_states.append(state)
        dataset.add_frame({"task": "Task A", "state": state})
    dataset.save_episode()

    # Episode 1: 2 frames
    ep1_states = []
    for i in range(2):
        state = torch.tensor([float(i + 100), float(i + 200)])
        ep1_states.append(state)
        dataset.add_frame({"task": "Task B", "state": state})
    dataset.save_episode()

    dataset.finalize()

    # Re-open as read-only
    reopened = LeRobotDataset(repo_id=DUMMY_REPO_ID, root=root)
    assert len(reopened) == 5
    assert reopened.num_episodes == 2

    # Verify episode 0
    for i in range(3):
        item = reopened[i]
        assert torch.allclose(item["state"], ep0_states[i], atol=1e-5)
        assert item["episode_index"].item() == 0

    # Verify episode 1
    for i in range(2):
        item = reopened[3 + i]
        assert torch.allclose(item["state"], ep1_states[i], atol=1e-5)
        assert item["episode_index"].item() == 1
