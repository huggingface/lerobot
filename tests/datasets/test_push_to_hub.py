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

import logging
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from huggingface_hub import CommitInfo, DatasetCard
from huggingface_hub.utils import filter_repo_objects

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

import lerobot.datasets.lerobot_dataset as lerobot_dataset_module
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_metadata import CODEBASE_VERSION

pytestmark = pytest.mark.dataset

REPO_ID = "dummy/dataset"
SUBFOLDER = "datasets/example"
PR_URL = f"https://huggingface.co/datasets/{REPO_ID}/discussions/42"


def _commit_info(pr_url: str | None = None) -> CommitInfo:
    oid = "a" * 40
    return CommitInfo(
        commit_url=f"https://huggingface.co/datasets/{REPO_ID}/commit/{oid}",
        commit_message="Upload dataset",
        commit_description="",
        oid=oid,
        pr_url=pr_url,
    )


def _file_contents(root: Path) -> dict[Path, bytes]:
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def dataset(tmp_path, request) -> LeRobotDataset:
    dataset = LeRobotDataset.create(
        repo_id=REPO_ID,
        fps=10,
        features={"state": {"dtype": "float32", "shape": (1,), "names": ["joint"]}},
        root=tmp_path / "dataset",
        subfolder=getattr(request, "param", None),
        use_videos=False,
    )
    for index in range(3):
        dataset.add_frame({"state": torch.tensor([float(index)]), "task": "Move the joint"})
    dataset.save_episode()
    dataset.finalize()
    return dataset


@pytest.fixture
def hub():
    with (
        patch.object(lerobot_dataset_module, "HfApi", autospec=True) as api_class,
        patch.object(DatasetCard, "push_to_hub", autospec=True) as push_card,
    ):
        api = api_class.return_value
        api.upload_folder.return_value = _commit_info(PR_URL)
        yield api, push_card


@pytest.mark.parametrize("dataset", [None, SUBFOLDER], indirect=True)
@pytest.mark.parametrize("branch", [None, "main"])
def test_push_to_hub_creates_pr_with_dataset_and_card(dataset, hub, branch, caplog):
    api, push_card = hub
    before = _file_contents(dataset.root)

    with caplog.at_level(logging.INFO):
        result = dataset.push_to_hub(
            branch=branch,
            create_pr=True,
            allow_patterns=["meta/**", "data/**"],
            push_videos=False,
            tags=["test-tag"],
            license="mit",
            dataset_description="Dataset proposed for review.",
        )

    assert result is None
    api.upload_folder.assert_called_once()
    folder_upload = api.upload_folder.call_args.kwargs
    assert folder_upload.get("create_pr") is True
    assert folder_upload["repo_id"] == REPO_ID
    assert folder_upload["repo_type"] == "dataset"
    assert folder_upload["revision"] == branch
    assert folder_upload["folder_path"] == dataset.root
    assert folder_upload["path_in_repo"] == dataset.meta.subfolder
    assert folder_upload["allow_patterns"] == ["meta/**", "data/**"]
    assert "videos/" in folder_upload["ignore_patterns"]
    api.create_repo.assert_not_called()
    api.create_branch.assert_not_called()
    api.delete_tag.assert_not_called()
    api.create_tag.assert_not_called()

    if dataset.meta.subfolder is None:
        push_card.assert_called_once()
        api.upload_file.assert_not_called()
        card = push_card.call_args.args[0]
        card_upload = push_card.call_args.kwargs
    else:
        push_card.assert_not_called()
        api.upload_file.assert_called_once()
        card_upload = api.upload_file.call_args.kwargs
        assert card_upload["path_in_repo"] == f"{SUBFOLDER}/README.md"
        card = DatasetCard(card_upload["path_or_fileobj"].decode())
    assert card_upload["repo_id"] == REPO_ID
    assert card_upload["repo_type"] == "dataset"
    assert card_upload["revision"] == "refs/pr/42"
    assert not card_upload.get("create_pr")
    assert "test-tag" in card.data.tags
    assert card.data.license == "mit"
    assert "Dataset proposed for review." in card.text
    assert PR_URL in caplog.text
    assert _file_contents(dataset.root) == before
    assert [row["state"].item() for row in dataset[:]] == [0.0, 1.0, 2.0]


@pytest.mark.parametrize(
    ("dataset", "branch", "tag_version"),
    [(None, None, True), (SUBFOLDER, "publication", True), (None, "publication", False)],
    indirect=["dataset"],
)
def test_push_to_hub_direct_upload_preserves_branch_and_tags(dataset, hub, branch, tag_version):
    api, push_card = hub
    api.upload_folder.return_value = _commit_info()

    assert dataset.push_to_hub(branch=branch, private=True, tag_version=tag_version) is None

    api.create_repo.assert_called_once_with(repo_id=REPO_ID, private=True, repo_type="dataset", exist_ok=True)
    if branch is None:
        api.create_branch.assert_not_called()
    else:
        api.create_branch.assert_called_once()
        assert api.create_branch.call_args.kwargs["branch"] == branch
    api.upload_folder.assert_called_once()
    folder_upload = api.upload_folder.call_args.kwargs
    assert not folder_upload.get("create_pr")
    assert folder_upload["revision"] == branch
    assert list(filter_repo_objects(["README.md"], ignore_patterns=folder_upload["ignore_patterns"])) == [
        "README.md"
    ]
    card_upload = push_card if dataset.meta.subfolder is None else api.upload_file
    card_upload.assert_called_once()
    assert card_upload.call_args.kwargs["revision"] == branch
    if tag_version:
        api.delete_tag.assert_called_once_with(REPO_ID, tag=CODEBASE_VERSION, repo_type="dataset")
        api.create_tag.assert_called_once_with(
            REPO_ID, tag=CODEBASE_VERSION, revision=branch, repo_type="dataset"
        )
    else:
        api.delete_tag.assert_not_called()
        api.create_tag.assert_not_called()


def test_push_to_hub_rejects_non_default_pr_target_before_writes(dataset, hub):
    api, push_card = hub

    with pytest.raises(ValueError, match="default branch"):
        dataset.push_to_hub(branch="publication", create_pr=True)

    assert not api.mock_calls
    push_card.assert_not_called()


@pytest.mark.parametrize("dataset", [None, SUBFOLDER], indirect=True)
@pytest.mark.parametrize("card_changed", [True, False])
def test_push_to_hub_can_open_pr_for_only_the_card(dataset, hub, card_changed, caplog):
    api, push_card = hub
    api.upload_folder.return_value = _commit_info()
    card_upload = push_card if dataset.meta.subfolder is None else api.upload_file
    card_upload.return_value = _commit_info(PR_URL if card_changed else None)

    with caplog.at_level(logging.INFO):
        assert dataset.push_to_hub(branch="main", create_pr=True) is None

    api.upload_folder.assert_called_once()
    folder_upload = api.upload_folder.call_args.kwargs
    assert folder_upload["create_pr"] is True
    files = ["README.md", "calibration/README.md", "data/chunk-000/file-000.parquet"]
    assert list(filter_repo_objects(files, ignore_patterns=folder_upload["ignore_patterns"])) == files[1:]
    card_upload.assert_called_once()
    assert card_upload.call_args.kwargs["create_pr"] is True
    assert card_upload.call_args.kwargs["revision"] is None
    if card_changed:
        assert PR_URL in caplog.text
    else:
        assert not [record for record in caplog.records if record.name == lerobot_dataset_module.__name__]
    api.create_repo.assert_not_called()
    api.create_branch.assert_not_called()
    api.delete_tag.assert_not_called()
    api.create_tag.assert_not_called()


def test_push_to_hub_stops_after_upload_error(dataset, hub):
    api, push_card = hub
    upload_error = ConnectionError("Upload failed")
    api.upload_folder.side_effect = upload_error

    with pytest.raises(ConnectionError) as raised:
        dataset.push_to_hub(create_pr=True)
    assert raised.value is upload_error

    api.upload_folder.assert_called_once()
    push_card.assert_not_called()
    api.upload_file.assert_not_called()
    api.delete_tag.assert_not_called()
    api.create_tag.assert_not_called()


@pytest.mark.parametrize("dataset", [None, SUBFOLDER], indirect=True)
def test_push_to_hub_reports_pr_if_card_upload_fails(dataset, hub, caplog):
    api, push_card = hub
    card_upload = push_card if dataset.meta.subfolder is None else api.upload_file
    upload_error = ConnectionError("Card upload failed")
    card_upload.side_effect = upload_error

    with caplog.at_level(logging.INFO), pytest.raises(ConnectionError) as raised:
        dataset.push_to_hub(create_pr=True)

    assert raised.value is upload_error
    assert PR_URL in caplog.text
    assert card_upload.call_args.kwargs["revision"] == "refs/pr/42"
    assert not card_upload.call_args.kwargs["create_pr"]
    api.create_repo.assert_not_called()
    api.create_branch.assert_not_called()
    api.delete_tag.assert_not_called()
    api.create_tag.assert_not_called()


def test_push_to_hub_rejects_unsupported_storage_before_writes(dataset, hub):
    api, push_card = hub
    dataset.meta.info.storage_format = "lance"

    with pytest.raises(NotImplementedError, match="storage_format"):
        dataset.push_to_hub(create_pr=True)

    assert not api.mock_calls
    push_card.assert_not_called()
