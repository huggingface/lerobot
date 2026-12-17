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

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Literal

# Root parsing is shared with the streaming primitives, which cannot depend on this package.
from lerobot.streaming import (
    LocationKind,
    StorageLocation,
    hf_bucket_uri,
    hf_dataset_uri,
)

if TYPE_CHECKING:
    from .dataset_metadata import LeRobotDatasetMetadata
    from .dataset_reader import BaseDatasetReader

DEFAULT_STORAGE_FORMAT = "lerobot"

# Supported non-default storage formats and the module implementing each.
# Modules are imported lazily so their optional dependencies stay optional;
# each must expose a ``DATASET_READER`` class implementing
# :class:`~lerobot.datasets.dataset_reader.BaseDatasetReader` (constructed with
# the keyword arguments ``meta``, ``root``, ``episodes``, ``delta_timestamps``,
# ``image_transforms``, ``tolerance_s``, ``revision``, ``return_uint8``,
# ``depth_output_unit`` and ``token``) and a ``localize_root`` hook for
# object-store roots. Non-empty ``storage_options`` are forwarded to both the
# reader and the hook when supplied by the caller.
_DATASET_READER_MODULES: dict[str, str] = {}


def register_dataset_reader(storage_format: str, module: str) -> None:
    """Register ``module`` (implementing the contract above) to serve ``storage_format``."""
    existing = _DATASET_READER_MODULES.get(storage_format, module)
    if storage_format == DEFAULT_STORAGE_FORMAT or existing != module:
        raise ValueError(f"storage_format {storage_format!r} is already registered.")
    _DATASET_READER_MODULES[storage_format] = module


register_dataset_reader("lance", "lerobot.datasets.lance_backend")


def is_remote_uri(root: str | Path) -> bool:
    """True for object-store style roots (``hf://…``, ``gfs://…``, ``goosefs://…``, ``file://…``, …)."""
    return StorageLocation.parse(root).is_remote


def is_goosefs_uri(root: str | Path) -> bool:
    """True for GooseFS URI roots (``gfs://…`` or ``goosefs://…``)."""
    return StorageLocation.parse(root).is_goosefs


def dataset_location(
    repo_id: str,
    root: str | Path | None = None,
    repo_type: Literal["dataset", "bucket"] = "dataset",
    subfolder: str | None = None,
) -> StorageLocation:
    """Where a dataset's files live: an explicit ``root``, else its Hub repository or bucket."""
    if root is not None:
        return StorageLocation.parse(root)
    return StorageLocation.parse(
        hf_bucket_uri(repo_id, subfolder)
        if repo_type == "bucket"
        else hf_dataset_uri(repo_id, path=subfolder)
    )


def is_bucket_root(repo_id: str, root: str | Path | None) -> bool:
    """True when ``root`` is the ``hf://buckets/OWNER/BUCKET`` URI of ``repo_id``'s bucket.

    The inverse of ``LeRobotDataset`` deriving ``hf://buckets/{repo_id}`` from
    ``repo_type="bucket"``: streaming readers treat such a root as bucket mode.
    """
    if root is None:
        return False
    location = StorageLocation.parse(root)
    if location.kind is not LocationKind.HF_BUCKET:
        return False
    if location.path_in_repo:
        raise ValueError(
            f"Expected a bucket root of the form {hf_bucket_uri('OWNER/BUCKET')}, got {str(root)!r}. "
            f"Pass the path inside the bucket as subfolder={location.path_in_repo!r}."
        )
    if location.repo_id != repo_id:
        raise ValueError(f"Bucket root {str(root)!r} does not match repo_id {repo_id!r}.")
    return True


def _reader_module(storage_format: str):
    module_name = _DATASET_READER_MODULES.get(storage_format)
    if module_name is None:
        raise ValueError(
            f"Unknown storage_format {storage_format!r}. Supported formats: "
            f"{[DEFAULT_STORAGE_FORMAT, *_DATASET_READER_MODULES]}."
        )
    return importlib.import_module(module_name)


def make_dataset_reader(storage_format: str, **kwargs) -> BaseDatasetReader:
    """Instantiate the reader class serving ``storage_format``."""
    if storage_format == DEFAULT_STORAGE_FORMAT:
        from .dataset_reader import DatasetReader  # noqa: PLC0415  (import cycle)

        return DatasetReader(**kwargs)
    return _reader_module(storage_format).DATASET_READER(**kwargs)


def localize_goosefs_metadata(
    root: str | Path,
    *,
    force_cache_sync: bool = False,
    storage_options: dict[str, str] | None = None,
) -> Path:
    """Materialize ``meta/`` from a GooseFS default-format dataset into a local cache directory."""
    import hashlib
    import shutil

    from lerobot.utils.constants import HF_LEROBOT_HOME

    from .goosefs_storage import INFO_REL_PATH, create_remote_dataset_store  # noqa: PLC0415

    store = create_remote_dataset_store(root, storage_options=storage_options)
    try:
        if not store.exists(INFO_REL_PATH):
            raise FileNotFoundError(f"GooseFS dataset metadata not found at {store.root_uri}/{INFO_REL_PATH}")
        digest = hashlib.sha256(f"{store.config.master_addr}:{store.config.base_path}".encode()).hexdigest()[
            :16
        ]
        local_dir = HF_LEROBOT_HOME / "cache" / "goosefs" / digest
        info_local = local_dir / INFO_REL_PATH
        if force_cache_sync or not info_local.is_file():
            meta_dir = local_dir / "meta"
            if meta_dir.exists():
                shutil.rmtree(meta_dir)
            store.pull_directory("meta", meta_dir)
        return local_dir
    finally:
        store.close()


def localize_remote_root(
    repo_id: str | None,
    root: str | Path,
    revision: str | None = None,
    token: str | bool | None = None,
    force_cache_sync: bool = False,
    *,
    storage_options: dict[str, str] | None = None,
) -> Path:
    """Materialize ``meta/`` for an object-store dataset and return the local dir holding it.

    The format cannot be read from ``meta/info.json`` before ``meta/`` exists
    locally, so each backend is asked in turn to recognize and localize the
    root. Data files are never downloaded — backends read them in place.
    ``storage_options`` configures the connection used to read remote metadata.
    """
    errors = []
    options_kwargs = {"storage_options": storage_options} if storage_options else {}
    for storage_format in _DATASET_READER_MODULES:
        try:
            return _reader_module(storage_format).localize_root(
                repo_id, root, revision, token=token, force_cache_sync=force_cache_sync, **options_kwargs
            )
        except (FileNotFoundError, ImportError) as error:
            # ImportError: this format's optional dependencies are missing, which
            # must not stop the probe from reaching other registered formats.
            errors.append(f"{storage_format}: {error}")
    if is_goosefs_uri(root):
        try:
            return localize_goosefs_metadata(
                root,
                force_cache_sync=force_cache_sync,
                storage_options=storage_options,
            )
        except (FileNotFoundError, ImportError) as error:
            errors.append(f"goosefs: {error}")
    raise FileNotFoundError(
        f"No dataset found at {str(root)!r}. Tried {errors}. "
        f"For {DEFAULT_STORAGE_FORMAT!r} datasets on an HF Storage Bucket, use "
        "repo_type='bucket' with dataset.streaming=true."
    )


def load_dataset_metadata(
    repo_id: str,
    root: str | Path | None = None,
    revision: str | None = None,
    repo_type: Literal["dataset", "bucket"] = "dataset",
    token: str | bool | None = None,
    force_cache_sync: bool = False,
    *,
    storage_options: dict[str, str] | None = None,
    subfolder: str | None = None,
) -> LeRobotDatasetMetadata:
    """Load dataset metadata wherever the dataset lives.

    Same as constructing :class:`LeRobotDatasetMetadata` directly, except that a
    remote object-store ``root`` has its ``meta/`` localized first.
    """
    from .dataset_metadata import LeRobotDatasetMetadata  # noqa: PLC0415  (import cycle)

    if root is not None and is_remote_uri(root):
        if subfolder is not None:
            raise ValueError(
                f"subfolder={subfolder!r} cannot be combined with object-store root {str(root)!r}. "
                "Include the subfolder in root for remote map-style loading, or use StreamingLeRobotDataset "
                "for default-format buckets."
            )
        root = localize_remote_root(
            repo_id,
            root,
            revision,
            token=token,
            force_cache_sync=force_cache_sync,
            storage_options=storage_options,
        )
        force_cache_sync = False  # the localized meta/ is already fresh
    return LeRobotDatasetMetadata(
        repo_id,
        root=root,
        revision=revision,
        repo_type=repo_type,
        token=token,
        force_cache_sync=force_cache_sync,
        subfolder=subfolder,
    )
