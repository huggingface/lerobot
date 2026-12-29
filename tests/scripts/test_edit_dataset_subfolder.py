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
"""Edit one dataset of a repository that holds several of them."""

from pathlib import Path
from unittest.mock import MagicMock

import draccus
import numpy as np
import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets.dataset_tools import delete_episodes
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts.lerobot_edit_dataset import EditDatasetConfig, edit_dataset

pytestmark = pytest.mark.dataset

REPO_ID = "lab/cup"


@pytest.fixture
def repo_root(tmp_path) -> Path:
    """Three datasets in one repository. The action of every frame identifies its source episode."""
    root = tmp_path / REPO_ID
    features = {"action": {"dtype": "float32", "shape": (1,), "names": None}}
    for offset, (subfolder, num_episodes) in enumerate(
        {"real/history": 4, "real/corrections": 3, "sim": 2}.items()
    ):
        dataset = LeRobotDataset.create(
            REPO_ID, fps=10, features=features, root=root, subfolder=subfolder, use_videos=False
        )
        for episode in range(num_episodes):
            for _ in range(5):
                action = np.array([10 * offset + episode], dtype=np.float32)
                dataset.add_frame({"action": action, "task": f"{subfolder} {episode}"})
            dataset.save_episode()
        dataset.finalize()
    return root


def _edit(*args: str) -> None:
    edit_dataset(draccus.parse(EditDatasetConfig, args=list(args)))


def _files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _episodes(root: Path, subfolder: str) -> list[int]:
    """Reopen a dataset and return the source episode of each of its episodes."""
    dataset = LeRobotDataset(REPO_ID, root=root, subfolder=subfolder)
    assert [int(item["index"]) for item in dataset] == list(range(5 * dataset.num_episodes))
    return [int(dataset[i]["action"]) for i in range(0, len(dataset), 5)]


def test_save_to_a_new_subfolder_then_merge(repo_root, tmp_path, monkeypatch):
    # The repository was downloaded to its default location, and no root is given: the local copy is used.
    for module in ("datasets.dataset_metadata", "scripts.lerobot_edit_dataset"):
        monkeypatch.setattr(f"lerobot.{module}.HF_LEROBOT_HOME", tmp_path)
    (repo_root / ".cache/huggingface/download").mkdir(parents=True)
    originals = _files(repo_root)
    hub_api = MagicMock()
    monkeypatch.setattr("lerobot.datasets.lerobot_dataset.HfApi", lambda: hub_api)

    _edit(
        f"--repo_id={REPO_ID}",
        "--subfolder=real/corrections",
        f"--new_repo_id={REPO_ID}",
        "--new_subfolder=release/corrections",
        "--operation.type=delete_episodes",
        "--operation.episode_indices=[1]",
        "--push_to_hub=true",
    )
    assert _episodes(repo_root, "release/corrections") == [10, 12]
    upload = hub_api.upload_folder.call_args.kwargs
    assert upload["folder_path"] == repo_root / "release/corrections"
    assert upload["path_in_repo"] == "release/corrections"

    merge = [
        f"--new_repo_id={REPO_ID}",
        "--new_subfolder=release/all",
        "--operation.type=merge",
        f"--operation.repo_ids=[{REPO_ID}, {REPO_ID}]",
    ]
    with pytest.raises(ValueError, match="operation.subfolders"):
        _edit(*merge, "--subfolder=real/history")
    _edit(*merge, "--operation.subfolders=[real/history, release/corrections]")
    assert _episodes(repo_root, "release/all") == [0, 1, 2, 3, 10, 12]

    # The Python functions write to output_dir itself unless they are given a subfolder.
    sim = LeRobotDataset(REPO_ID, root=repo_root, subfolder="sim")
    assert delete_episodes(sim, [0], output_dir=tmp_path / "python").root == tmp_path / "python"

    assert originals.items() <= _files(repo_root).items()


def test_in_place_edit_only_touches_the_subfolder(repo_root, monkeypatch):
    originals = _files(repo_root)
    source = [f"--root={repo_root}", "--subfolder=real/corrections"]
    args = [
        f"--repo_id={REPO_ID}",
        f"--new_root={repo_root}",
        "--new_subfolder=real/corrections",
        "--operation.type=delete_episodes",
        "--operation.episode_indices=[1]",
    ]

    # A link to the dataset is refused before anything is moved.
    (repo_root / "link").symlink_to(repo_root / "real/corrections")
    with pytest.raises(ValueError, match="same dataset"):
        _edit(*source, *args, "--new_subfolder=link")
    assert _files(repo_root) == originals

    _edit(*source, *args)
    assert _episodes(repo_root, "real/corrections") == [10, 12]
    edited = _files(repo_root)
    for path, content in originals.items():
        assert edited[path.replace("real/corrections/", "real/corrections_old/")] == content

    # The backup may be another dataset of the repository: it is never replaced.
    for same_source in (source, [f"--root={repo_root}/real/corrections"]):
        with pytest.raises(FileExistsError, match="corrections_old"):
            _edit(*same_source, *args)
        assert _files(repo_root) == edited

    # modify_tasks has no other mode, so it refuses to save to another folder.
    with pytest.raises(ValueError, match="new_subfolder"):
        _edit(
            *source,
            f"--repo_id={REPO_ID}",
            "--new_subfolder=release",
            "--operation.type=modify_tasks",
            "--operation.new_task=pick",
        )
    # It also refuses the Hub cache, where the datasets of a repository share their identical files.
    monkeypatch.setattr("lerobot.scripts.lerobot_edit_dataset.HF_LEROBOT_HUB_CACHE", repo_root)
    with pytest.raises(ValueError, match="Hub cache"):
        _edit(*source, f"--repo_id={REPO_ID}", "--operation.type=modify_tasks", "--operation.new_task=pick")
    assert _files(repo_root) == edited

    # Missing files come from the input repository.
    hub_data = (repo_root / "sim/data").rename(repo_root.parent / "hub_data")

    def download(repo_id, **kwargs):
        assert repo_id == REPO_ID
        hub_data.rename(repo_root / "sim/data")

    monkeypatch.setattr("lerobot.datasets.dataset_metadata.get_safe_version", lambda *args: "v3.0")
    monkeypatch.setattr("lerobot.datasets.lerobot_dataset.snapshot_download", download)
    # The upload follows the output location, even when the source names the same folder differently.
    hub_api = MagicMock()
    monkeypatch.setattr("lerobot.datasets.lerobot_dataset.HfApi", lambda: hub_api)
    _edit(
        f"--repo_id={REPO_ID}",
        f"--root={repo_root}/sim",
        "--new_repo_id=lab/new",
        f"--new_root={repo_root}",
        "--new_subfolder=sim",
        "--operation.type=recompute_stats",
        "--operation.overwrite=true",
        "--push_to_hub=true",
    )
    upload = hub_api.upload_folder.call_args.kwargs
    assert (upload["repo_id"], upload["path_in_repo"]) == ("lab/new", "sim")


@pytest.mark.parametrize("new_subfolder, error", [("sim", FileExistsError), ("link/stats", ValueError)])
def test_output_never_replaces_or_enters_another_dataset(repo_root, new_subfolder, error):
    (repo_root / "link").symlink_to(repo_root / "real/corrections")
    originals = _files(repo_root)
    with pytest.raises(error, match=new_subfolder):
        _edit(
            f"--repo_id={REPO_ID}",
            f"--root={repo_root}",
            f"--new_root={repo_root}",
            "--subfolder=real/corrections",
            f"--new_subfolder={new_subfolder}",
            "--operation.type=recompute_stats",
        )
    assert _files(repo_root) == originals
