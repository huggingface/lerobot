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
import contextlib
import json
import logging
import os
import posixpath
import shutil
import time
import uuid
from collections.abc import Callable, Iterable
from copy import deepcopy
from pathlib import Path
from typing import Literal

import numpy as np
import packaging.version
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download, sync_bucket
from huggingface_hub.constants import DEFAULT_REVISION
from huggingface_hub.utils import WeakFileLock

from lerobot.configs import DEPTH_METER_UNIT, VideoEncoderConfig, is_depth_map
from lerobot.utils.constants import DEFAULT_FEATURES, HF_LEROBOT_HOME, HF_LEROBOT_HUB_CACHE, LANGUAGE_COLUMNS
from lerobot.utils.feature_utils import _validate_feature_names
from lerobot.utils.hub import validate_dataset_subfolder
from lerobot.utils.utils import flatten_dict

from .compute_stats import aggregate_stats
from .depth_utils import MM_PER_METRE
from .feature_utils import canonicalize_depth_marker, create_empty_dataset_info
from .goosefs_storage import (
    INFO_BAK_REL_PATH,
    INFO_REL_PATH,
    STATS_REL_PATH,
    TMP_PREFIX,
    GoosefsCommitConflictError,
    GoosefsCommitManifest,
    RemoteDatasetStore,
    acquire_writer_lock,
    commit_rel_path,
    create_remote_dataset_store,
    find_latest_commit,
    generation_rel_dir,
    materialize_committed_metadata,
    project_v3_metadata_view,
    prune_old_generations,
    release_writer_lock,
    verify_writer_lock,
)
from .io_utils import (
    get_file_size_in_mb,
    load_episodes,
    load_info,
    load_stats,
    load_tasks,
    write_info,
    write_stats,
    write_tasks,
)
from .language import DEFAULT_TOOLS
from .storage import DEFAULT_STORAGE_FORMAT, dataset_location, is_goosefs_uri
from .utils import (
    DEFAULT_EPISODES_PATH,
    DEFAULT_TASKS_PATH,
    INFO_PATH,
    MissingVersionTagError,
    check_version_compatibility,
    get_safe_version,
    has_legacy_hub_download_metadata,
    is_valid_version,
    update_chunk_file_indices,
)
from .video_utils import get_video_info

logger = logging.getLogger(__name__)

CODEBASE_VERSION = "v3.0"


class LeRobotDatasetMetadata:
    """Metadata container for a LeRobot dataset.

    Manages the ``info.json``, ``stats.json``, ``tasks.parquet``, and
    ``episodes/`` parquet files that describe a dataset's structure, content,
    and statistics.
    """

    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        revision: str | None = None,
        force_cache_sync: bool = False,
        metadata_buffer_size: int = 10,
        *,
        repo_type: Literal["dataset", "bucket"] = "dataset",
        token: str | bool | None = None,
        subfolder: str | None = None,
        storage_options: dict[str, str] | None = None,
        staging_dir: str | Path | None = None,
        for_write: bool = False,
        _remote_store: RemoteDatasetStore | None = None,
    ) -> None:
        """Load or download metadata for an existing LeRobot dataset.

        Attempts to load metadata from local disk. If files are missing or
        ``force_cache_sync`` is ``True``, downloads the ``meta/`` directory from
        the Hub (or from GooseFS when ``root`` is a ``gfs://`` / ``goosefs://`` URI).
        """
        if repo_type not in ("dataset", "bucket"):
            raise ValueError(f"repo_type must be 'dataset' or 'bucket', got {repo_type!r}")
        validate_dataset_subfolder(subfolder)
        self.subfolder = subfolder

        self.repo_id = repo_id
        self.repo_type = repo_type
        self._storage_options = dict(storage_options) if storage_options else None
        self._requested_revision: str | None = revision or None
        self.revision: str | None = self._requested_revision or CODEBASE_VERSION
        self._pq_writer: pq.ParquetWriter | None = None
        self.latest_episode: dict | None = None
        self._metadata_buffer: list[dict] = []
        self._metadata_buffer_size = metadata_buffer_size
        self._finalized = False
        self._remote_store: RemoteDatasetStore | None = None
        self._dirty_episode_meta_files: set[str] = set()
        self._uploaded_episode_meta_files: set[str] = set()
        self._committed_meta_files: dict[str, str] = {}
        self._commit_version: int = 0
        self._keep_staging: bool = True
        self._staging_managed: bool = False
        self._writing_session_id: str | None = None

        if root is not None and is_goosefs_uri(root):
            if subfolder is not None:
                raise ValueError(
                    f"subfolder={subfolder!r} cannot be combined with GooseFS root {str(root)!r}. "
                    "Include the subfolder directly in the GooseFS URI path."
                )
            store = (
                _remote_store
                if _remote_store is not None
                else create_remote_dataset_store(
                    root, storage_options=storage_options, staging_dir=staging_dir
                )
            )
            staging_root = self._prepare_staging_root(store, allow_existing=not for_write)
            self._requested_root = None
            self.root = staging_root
            self._keep_staging = store.config.keep_staging
            self._staging_managed = for_write

            latest_commit = find_latest_commit(store)
            if latest_commit is None and not store.exists(INFO_REL_PATH):
                if store.exists(INFO_BAK_REL_PATH):
                    raise FileNotFoundError(
                        f"GooseFS dataset at {store.root_uri} is missing {INFO_REL_PATH}, but "
                        f"{INFO_BAK_REL_PATH} exists (previous finalize likely crashed mid-swap). "
                        f"Inspect and restore {INFO_BAK_REL_PATH} to {INFO_REL_PATH} before resuming."
                    )
                raise FileNotFoundError(
                    f"GooseFS dataset metadata not found at {store.root_uri}/{INFO_REL_PATH}"
                )

            had_writing_marker = False
            if for_write:
                self._writing_session_id = uuid.uuid4().hex
                had_writing_marker = acquire_writer_lock(
                    store,
                    session_id=self._writing_session_id,
                    base_version=latest_commit.version if latest_commit is not None else 0,
                    allow_takeover=not store.config.strict_lock,
                )
                latest_commit = find_latest_commit(store)

            manifest = materialize_committed_metadata(store, self.root, latest_commit=latest_commit)
            if manifest is not None:
                self._commit_version = manifest.version
                self._committed_meta_files = dict(manifest.files)
                self._uploaded_episode_meta_files = {
                    rel for rel in manifest.files if rel.startswith("meta/episodes/")
                }
            else:
                episodes_dir = self.root / "meta" / "episodes"
                if episodes_dir.is_dir():
                    for pq_file in sorted(episodes_dir.rglob("*.parquet")):
                        rel = pq_file.relative_to(self.root).as_posix()
                        self._committed_meta_files[rel] = rel
                        self._uploaded_episode_meta_files.add(rel)

            self._load_metadata()
            self._rollback_uncommitted_episode_metadata(store if for_write else None)

            if for_write:
                self._remote_store = store
                if self._keep_staging:
                    self._materialize_committed_remote_shards(store)
                if had_writing_marker:
                    self._cleanup_remote_temp_meta(store)
                    self._cleanup_uncommitted_remote_orphans()
                    if self._commit_version > 0:
                        prune_old_generations(store, latest_version=self._commit_version)
                if manifest is not None and self._v3_projection_needs_repair(store, manifest):
                    logger.warning(
                        "Repairing standard v3 metadata view at %s from committed manifest v%d.",
                        store.root_uri,
                        manifest.version,
                    )
                    project_v3_metadata_view(
                        store,
                        self.root,
                        manifest,
                        session_id=self._writing_session_id,
                    )
            else:
                store.close()
            return

        self._requested_root = Path(root) if root is not None else None
        if self._requested_root is not None:
            repo_root = self._requested_root
        elif self.repo_type == "bucket":
            repo_root = HF_LEROBOT_HUB_CACHE / ("buckets--" + self.repo_id.replace("/", "--"))
        else:
            repo_root = HF_LEROBOT_HOME / repo_id
        self.root = repo_root / (self.subfolder or "")

        metadata_lock = contextlib.nullcontext()
        if self.repo_type == "bucket":
            self.root.parent.mkdir(parents=True, exist_ok=True)
            metadata_lock = WeakFileLock(self.root.parent / f".{self.root.name}.lock")

        with metadata_lock:
            try:
                if force_cache_sync or (
                    self._requested_root is None and has_legacy_hub_download_metadata(repo_root)
                ):
                    raise FileNotFoundError
                self._load_metadata()
            except (FileNotFoundError, NotADirectoryError):
                self.revision = self._resolve_revision(token=token)

                meta_pattern = f"{self.subfolder}/meta/" if self.subfolder else "meta/"
                self._pull_from_repo(allow_patterns=meta_pattern, token=token)
                self._load_metadata()

    @staticmethod
    def _prepare_staging_root(store: RemoteDatasetStore, *, allow_existing: bool = False) -> Path:
        staging_root = store.config.default_staging_root()
        if staging_root.exists() and not allow_existing and any(staging_root.iterdir()):
            # Ensure a clean workspace for each write session if a previous run with the same PID exited.
            staging_root = staging_root.parent / f"{staging_root.name}-{uuid.uuid4().hex[:8]}"
        staging_root.mkdir(parents=True, exist_ok=True)
        target_info = {
            "remote_root": store.root_uri,
            "base_path": store.config.base_path,
            "pid": os.getpid(),
            "created_at": time.time(),
        }
        (staging_root / ".goosefs_target.json").write_text(
            json.dumps(target_info, indent=2), encoding="utf-8"
        )
        return staging_root

    @staticmethod
    def _cleanup_remote_temp_meta(store: RemoteDatasetStore) -> None:
        meta_files = store.list_files("meta", recursive=True)
        stale_tmps = [rel for rel in meta_files if posixpath.basename(rel).startswith(TMP_PREFIX)]
        if stale_tmps:
            logger.info(
                "Removing %d stale temporary metadata file(s) from %s", len(stale_tmps), store.root_uri
            )
            store.batch_delete(stale_tmps)

    def _committed_remote_files(self) -> set[str]:
        """Build the authoritative set of shard paths referenced by committed ``self.episodes``."""
        committed: set[str] = set()
        if self.episodes is None or len(self.episodes) == 0:
            return committed
        committed_n = min(len(self.episodes), int(self.info.total_episodes))
        for idx in range(committed_n):
            ep = self.episodes[idx]
            committed.add(
                self.data_path.format(
                    chunk_index=int(ep["data/chunk_index"]),
                    file_index=int(ep["data/file_index"]),
                )
            )
            committed.add(
                DEFAULT_EPISODES_PATH.format(
                    chunk_index=int(ep["meta/episodes/chunk_index"]),
                    file_index=int(ep["meta/episodes/file_index"]),
                )
            )
            if not self.is_reference_video_mode and self.video_path is not None:
                for vid_key in self.video_keys:
                    c_key = f"videos/{vid_key}/chunk_index"
                    f_key = f"videos/{vid_key}/file_index"
                    if c_key in ep and f_key in ep and ep[c_key] is not None and ep[f_key] is not None:
                        committed.add(
                            self.video_path.format(
                                video_key=vid_key,
                                chunk_index=int(ep[c_key]),
                                file_index=int(ep[f_key]),
                            )
                        )
        return committed

    def _cleanup_uncommitted_remote_orphans(self) -> list[str]:
        """Delete remote shard files under data/, videos/, meta/episodes/ not referenced by committed episodes."""
        if self._remote_store is None:
            return []
        committed = self._committed_remote_files()
        orphans: list[str] = []
        # Reference mode does not own files under videos/; video_root may overlap that prefix.
        prefixes = (
            ("data", "meta/episodes") if self.is_reference_video_mode else ("data", "videos", "meta/episodes")
        )
        for prefix in prefixes:
            for rel in self._remote_store.list_files(prefix, recursive=True):
                if rel not in committed:
                    orphans.append(rel)
        if orphans:
            logger.warning(
                "Deleting %d uncommitted orphan shard(s) at %s before resuming: %s",
                len(orphans),
                self._remote_store.root_uri,
                orphans[:10],
            )
            self._remote_store.batch_delete(orphans)
        return orphans

    def _rollback_uncommitted_episode_metadata(self, store: RemoteDatasetStore | None) -> None:
        """Drop episode rows past ``info.total_episodes`` and publish that rollback when writing."""
        episodes = self.episodes
        if episodes is None or len(episodes) <= int(self.info.total_episodes):
            return
        committed_n = int(self.info.total_episodes)
        logger.warning(
            "Episode metadata has %d rows but info.total_episodes=%d at %s; "
            "rolling back uncommitted rows before resume.",
            len(episodes),
            committed_n,
            self.root,
        )
        episodes_root = self.root / "meta" / "episodes"
        changed: list[Path] = []
        if episodes_root.is_dir():
            for pq_file in sorted(episodes_root.rglob("*.parquet")):
                df = pd.read_parquet(pq_file)
                if "episode_index" not in df.columns:
                    continue
                kept = df[df["episode_index"] < committed_n]
                if len(kept) == len(df):
                    continue
                if len(kept) == 0:
                    pq_file.unlink()
                else:
                    kept.to_parquet(pq_file)
                changed.append(pq_file)
        self._load_metadata()
        if store is None:
            return
        for path in changed:
            rel = path.relative_to(self.root).as_posix()
            if path.is_file():
                store.put_file(path, rel, overwrite=True, atomic=True)
            elif store.exists(rel):
                store.delete(rel)

    def _materialize_committed_remote_shards(self, store: RemoteDatasetStore) -> None:
        """Download committed data/video shards when local staging is retained for read-back."""
        for rel in sorted(self._committed_remote_files()):
            local = self.root / rel
            if local.is_file():
                continue
            local.parent.mkdir(parents=True, exist_ok=True)
            try:
                store.get_file(rel, local)
            except FileNotFoundError:
                logger.warning("Committed shard %s is missing at %s", rel, store.root_uri)

    @staticmethod
    def _v3_projection_needs_repair(store: RemoteDatasetStore, manifest: GoosefsCommitManifest) -> bool:
        if not store.exists(INFO_REL_PATH) or store.exists(INFO_BAK_REL_PATH):
            return True
        try:
            raw_info = json.loads(store.read_bytes(INFO_REL_PATH).decode("utf-8"))
        except Exception:
            return True
        return (
            int(raw_info.get("total_episodes", -1)) != manifest.total_episodes
            or int(raw_info.get("total_frames", -1)) != manifest.total_frames
        )

    @property
    def remote_root(self) -> str | None:
        """Normalized remote GooseFS URI when writing to GooseFS, else ``None``."""
        return self._remote_store.root_uri if self._remote_store is not None else None

    @property
    def is_remote_write(self) -> bool:
        """True when this metadata instance is bound to a remote GooseFS write session."""
        return self._remote_store is not None

    @property
    def video_mode(self) -> str:
        """Video storage mode: ``'encode'`` (default) or ``'reference'``."""
        return self.info.video_mode or "encode"

    @property
    def video_root(self) -> str | None:
        """Default prefix for external videos in ``'reference'`` mode, else ``None``."""
        return self.info.video_root

    @property
    def is_reference_video_mode(self) -> bool:
        """True when videos are referenced in place rather than encoded under ``videos/``."""
        return self.video_mode == "reference"

    def mark_episode_meta_dirty(self, rel_path: str) -> None:
        """Mark a local ``meta/episodes/`` parquet file as needing upload to remote GooseFS."""
        self._dirty_episode_meta_files.add(rel_path)

    def _flush_metadata_buffer(self) -> None:
        """Write all buffered episode metadata to parquet file."""
        if not hasattr(self, "_metadata_buffer") or len(self._metadata_buffer) == 0:
            return

        combined_dict: dict[str, list] = {}
        for episode_dict in self._metadata_buffer:
            for key, value in episode_dict.items():
                if key not in combined_dict:
                    combined_dict[key] = []
                # Extract value and serialize numpy arrays
                # because PyArrow's from_pydict function doesn't support numpy arrays
                val = value[0] if isinstance(value, list) else value
                combined_dict[key].append(val.tolist() if isinstance(val, np.ndarray) else val)

        first_ep = self._metadata_buffer[0]
        chunk_idx = first_ep["meta/episodes/chunk_index"][0]
        file_idx = first_ep["meta/episodes/file_index"][0]

        table = pa.Table.from_pydict(combined_dict)
        rel_path = DEFAULT_EPISODES_PATH.format(chunk_index=chunk_idx, file_index=file_idx)

        if not self._pq_writer:
            path = Path(self.root / rel_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._pq_writer = pq.ParquetWriter(
                path, schema=table.schema, compression="snappy", use_dictionary=True
            )
        else:
            # Column order in `combined_dict` follows the source episode dict's insertion
            # order, which can differ between batches (e.g. episodes originally stored in
            # different parquet shards with different column orders). Realign to the
            # writer's established schema so `write_table` doesn't reject a reordered match.
            table = table.select(self._pq_writer.schema.names)

        self._pq_writer.write_table(table)
        self._dirty_episode_meta_files.add(rel_path)

        self.latest_episode = self._metadata_buffer[-1]
        self._metadata_buffer.clear()

    def _close_writer(self) -> None:
        """Close and cleanup the parquet writer if it exists."""
        self._flush_metadata_buffer()

        writer = getattr(self, "_pq_writer", None)
        if writer is not None:
            writer.close()
            self._pq_writer = None

    def sync_to_remote(self, *, publish_info: bool = True, clear_marker: bool = False) -> None:
        """Atomically commit local metadata artifacts to the bound GooseFS store.

        Protocol (when ``publish_info=True``):
          1. Verify this session still owns ``.lerobot_writing``.
          2. Upload dirty ``meta/episodes/chunk-XXX/file-YYY.parquet`` shards without
             overwriting any previously published file (new shards go straight to
             ``meta/episodes/...``; modified shards go to an immutable generation copy).
          3. Upload immutable generation copies of ``tasks.parquet``, ``stats.json``, and
             ``info.json`` under ``meta/generations/{next_version:012d}-{session_id}/``.
          4. Atomically commit ``meta/commits/{next_version:012d}.json`` via
             ``put_bytes_if_not_exists`` (Master no-replace rename). If another writer
             already claimed ``next_version``, clean up the unreferenced generation and
             raise :class:`GoosefsCommitConflictError` without modifying standard ``meta/*``.
          5. Project the committed snapshot onto standard LeRobot v3 ``meta/*`` paths
             (with ``meta/info.json`` published last) and prune old generations beyond
             the retention window.
          6. Release ``.lerobot_writing`` if ``clear_marker=True`` and still owned.
        """
        store = self._remote_store
        if store is None:
            return

        if not publish_info:
            for rel_path in sorted(self._dirty_episode_meta_files):
                local_file = self.root / rel_path
                if not local_file.is_file():
                    continue
                overwrite = rel_path in self._uploaded_episode_meta_files
                store.put_file(local_file, rel_path, overwrite=overwrite, atomic=False)
                self._uploaded_episode_meta_files.add(rel_path)
            self._dirty_episode_meta_files.clear()
            tasks_local = self.root / DEFAULT_TASKS_PATH
            if tasks_local.is_file():
                store.put_file(tasks_local, DEFAULT_TASKS_PATH, overwrite=True, atomic=True)
            stats_local = self.root / STATS_REL_PATH
            if stats_local.is_file():
                store.put_file(stats_local, STATS_REL_PATH, overwrite=True, atomic=True)
            if clear_marker and self._writing_session_id is not None:
                release_writer_lock(store, session_id=self._writing_session_id)
            return

        info_local = self.root / INFO_PATH
        if not info_local.is_file():
            if clear_marker and self._writing_session_id is not None:
                release_writer_lock(store, session_id=self._writing_session_id)
            return

        session_id = self._writing_session_id or uuid.uuid4().hex
        if self._writing_session_id is not None:
            verify_writer_lock(store, session_id=self._writing_session_id)

        next_version = self._commit_version + 1
        gen_dir = generation_rel_dir(next_version, session_id)
        manifest_files: dict[str, str] = {}
        newly_uploaded_episodes: dict[str, str] = {}

        # 1. Episode metadata parquet shards (immutable on remote)
        episodes_dir = self.root / "meta" / "episodes"
        if episodes_dir.is_dir():
            for local_ep in sorted(episodes_dir.rglob("*.parquet")):
                rel_path = local_ep.relative_to(self.root).as_posix()
                if rel_path in self._dirty_episode_meta_files:
                    if rel_path not in self._uploaded_episode_meta_files and not store.exists(rel_path):
                        store.put_file(local_ep, rel_path, overwrite=False, atomic=False)
                        remote_rel = rel_path
                    else:
                        remote_rel = f"{gen_dir}/{rel_path}"
                        store.put_file(local_ep, remote_rel, overwrite=False, atomic=False)
                    newly_uploaded_episodes[rel_path] = remote_rel
                else:
                    remote_rel = self._committed_meta_files.get(rel_path, rel_path)
                manifest_files[rel_path] = remote_rel

        # 2. Immutable generation copies of tasks.parquet, stats.json, and info.json
        tasks_local = self.root / DEFAULT_TASKS_PATH
        if tasks_local.is_file():
            tasks_remote = f"{gen_dir}/tasks.parquet"
            store.put_file(tasks_local, tasks_remote, overwrite=False, atomic=False)
            manifest_files[DEFAULT_TASKS_PATH] = tasks_remote

        stats_local = self.root / STATS_REL_PATH
        if stats_local.is_file():
            stats_remote = f"{gen_dir}/stats.json"
            store.put_file(stats_local, stats_remote, overwrite=False, atomic=False)
            manifest_files[STATS_REL_PATH] = stats_remote

        info_remote = f"{gen_dir}/info.json"
        store.put_file(info_local, info_remote, overwrite=False, atomic=False)
        manifest_files[INFO_REL_PATH] = info_remote

        # 3. Atomic no-replace commit of meta/commits/{next_version:012d}.json
        manifest = GoosefsCommitManifest(
            version=next_version,
            parent_version=self._commit_version,
            session_id=session_id,
            committed_at=time.time(),
            total_episodes=int(self.info.total_episodes),
            total_frames=int(self.info.total_frames),
            files=manifest_files,
        )
        commit_rel = commit_rel_path(next_version)
        try:
            store.put_bytes_if_not_exists(manifest.to_bytes(), commit_rel)
        except FileExistsError as exc:
            with contextlib.suppress(Exception):
                store.delete(gen_dir, recursive=True)
            raise GoosefsCommitConflictError(
                f"Concurrent commit conflict at {store.root_uri}: commit {commit_rel} "
                f"already exists (session_id={session_id!r})."
            ) from exc

        self._commit_version = next_version
        self._committed_meta_files = dict(manifest_files)
        self._uploaded_episode_meta_files.update(newly_uploaded_episodes.keys())
        self._dirty_episode_meta_files.clear()

        # 4. Project committed snapshot onto standard LeRobot v3 meta/* paths (info.json last)
        project_v3_metadata_view(store, self.root, manifest, session_id=self._writing_session_id)

        # 5. Best-effort GC of old generations beyond retention window (commit log kept permanently)
        with contextlib.suppress(Exception):
            prune_old_generations(store, latest_version=next_version)

        # 6. Release exclusive writer lock on finalize (only if still owned by this session)
        if clear_marker and self._writing_session_id is not None:
            release_writer_lock(store, session_id=self._writing_session_id)

    def cleanup_staging(self) -> None:
        """Remove local staging workspace after a successful remote finalize when configured."""
        if (
            self._remote_store is not None
            and self._staging_managed
            and not self._keep_staging
            and self.root.exists()
        ):
            shutil.rmtree(self.root, ignore_errors=True)

    def finalize(self) -> None:
        """Flush metadata buffer, close the parquet writer, and publish remote metadata if bound.

        Idempotent — safe to call multiple times.
        """
        if getattr(self, "_finalized", False):
            return
        self._close_writer()
        if self._remote_store is not None:
            self.sync_to_remote(publish_info=True, clear_marker=True)
            self._finalized = True
            self.cleanup_staging()
            self._remote_store.close()
        else:
            self._finalized = True

    def __del__(self):
        """Safety net: close local parquet writer on GC; never auto-publish remote metadata."""
        # During interpreter shutdown, referenced objects may already be collected.
        with contextlib.suppress(Exception):
            if getattr(self, "_remote_store", None) is not None:
                # Never auto-commit meta/info.json to GooseFS during GC.
                self._close_writer()
                if not getattr(self, "_finalized", False):
                    logger.warning(
                        "LeRobotDatasetMetadata for GooseFS target %s was garbage-collected without "
                        "finalize(); remote meta/info.json was NOT published.",
                        self.remote_root,
                    )
                self._remote_store.close()
            else:
                self.finalize()

    def _load_metadata(self):
        self.info = load_info(self.root)
        check_version_compatibility(self.repo_id, self._version, CODEBASE_VERSION)
        self.tasks = load_tasks(self.root) if self.total_tasks > 0 else None
        self.episodes = load_episodes(self.root) if self.total_episodes > 0 else None
        self.stats = load_stats(self.root)

    def ensure_readable(self) -> None:
        """Guarantee metadata is fully loaded for read operations.

        Idempotent — when metadata is already in memory this is a single
        ``is None`` check.  Call this before transitioning from write to
        read mode on the same instance.
        """
        if self.episodes is None:
            self._load_metadata()

    def filter_episodes(
        self,
        predicate: Callable[[dict], bool],
        candidates: list[int] | None = None,
    ) -> list[int]:
        """Filter episodes whose metadata satisfies a given predicate.

        Args:
            predicate: Predicate over per-episode metadata rows used to select episodes.
            candidates: Optional list of episode indices to restrict evaluation to.

        Returns:
            List of sorted episode indices that satisfy the predicate.
        """
        self.ensure_readable()
        if candidates is not None:
            candidate_set = set(candidates)
            combined = lambda ep: ep["episode_index"] in candidate_set and predicate(ep)  # noqa: E731
        else:
            combined = predicate
        filtered = self.episodes.filter(combined, keep_in_memory=True, load_from_cache_file=False)
        return sorted(int(idx) for idx in filtered["episode_index"])

    def _resolve_revision(self, *, token: str | bool | None = None) -> str | None:
        if self.repo_type == "bucket" or self.revision is None or not is_valid_version(self.revision):
            return self.revision
        try:
            if token is None:
                return get_safe_version(self.repo_id, self.revision)
            return get_safe_version(self.repo_id, self.revision, token=token)
        except MissingVersionTagError:
            if self._requested_revision is not None:
                raise
            logger.warning(
                "No version tags found for %s. Falling back to %r.",
                self.repo_id,
                DEFAULT_REVISION,
            )
            return DEFAULT_REVISION

    def _pull_from_repo(
        self,
        allow_patterns: list[str] | str | None = None,
        ignore_patterns: list[str] | str | None = None,
        *,
        token: str | bool | None = None,
    ) -> None:
        if self.repo_type == "bucket":
            self.root.mkdir(parents=True, exist_ok=True)
            sync_bucket(
                f"{self.url_root}/meta",
                str(self.root / "meta"),
                delete=True,
                quiet=True,
                token=token,
            )
            return
        token_kwargs = {} if token is None else {"token": token}
        if self._requested_root is None:
            self.root = Path(
                snapshot_download(
                    self.repo_id,
                    repo_type="dataset",
                    revision=self.revision,
                    cache_dir=HF_LEROBOT_HUB_CACHE,
                    allow_patterns=allow_patterns,
                    ignore_patterns=ignore_patterns,
                    **token_kwargs,
                )
            ) / (self.subfolder or "")
            return

        self._requested_root.mkdir(exist_ok=True, parents=True)
        snapshot_download(
            self.repo_id,
            repo_type="dataset",
            revision=self.revision,
            local_dir=self._requested_root,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            **token_kwargs,
        )
        self.root = self._requested_root / (self.subfolder or "")

    @property
    def url_root(self) -> str:
        """Hugging Face Hub URL root for this dataset."""
        return dataset_location(self.repo_id, repo_type=self.repo_type, subfolder=self.subfolder).uri

    @property
    def _version(self) -> packaging.version.Version:
        """Codebase version used to create this dataset."""
        return packaging.version.parse(self.info.codebase_version)

    def get_data_file_path(self, ep_index: int) -> Path:
        """Return the relative parquet file path for the given episode index.

        Args:
            ep_index: Zero-based episode index.

        Returns:
            Path to the parquet file containing this episode's data.

        Raises:
            IndexError: If ``ep_index`` is out of range.
        """
        if self.episodes is None:
            self.episodes = load_episodes(self.root)
        if ep_index >= len(self.episodes):
            raise IndexError(
                f"Episode index {ep_index} out of range. Episodes: {len(self.episodes) if self.episodes else 0}"
            )
        ep = self.episodes[ep_index]
        chunk_idx = ep["data/chunk_index"]
        file_idx = ep["data/file_index"]
        fpath = self.data_path.format(chunk_index=chunk_idx, file_index=file_idx)
        return Path(fpath)

    def get_video_file_path(self, ep_index: int, vid_key: str) -> Path:
        """Return the relative video file path for the given episode and video key.

        Args:
            ep_index: Zero-based episode index.
            vid_key: Feature key identifying the video stream
                (e.g. ``'observation.images.laptop'``).

        Returns:
            Path to the video file containing this episode's frames.

        Raises:
            IndexError: If ``ep_index`` is out of range.
            ValueError: If the dataset stores no videos (no ``video_path`` template).
        """
        if self.episodes is None:
            self.episodes = load_episodes(self.root)
        if ep_index >= len(self.episodes):
            raise IndexError(
                f"Episode index {ep_index} out of range. Episodes: {len(self.episodes) if self.episodes else 0}"
            )
        ep = self.episodes[ep_index]
        if self.is_reference_video_mode:
            source_key = f"videos/{vid_key}/source_path"
            if source_key not in ep or ep[source_key] is None:
                raise ValueError(f"Episode {ep_index} is missing reference video path column {source_key!r}.")
            return Path(str(ep[source_key]))
        chunk_idx = ep[f"videos/{vid_key}/chunk_index"]
        file_idx = ep[f"videos/{vid_key}/file_index"]
        video_path_template = self.video_path
        if video_path_template is None:
            raise ValueError(f"Dataset '{self.repo_id}' has no video_path template: it stores no videos.")
        fpath = video_path_template.format(video_key=vid_key, chunk_index=chunk_idx, file_index=file_idx)
        return Path(fpath)

    @property
    def storage_format(self) -> str:
        """Format holding the underlying data files (``"lerobot"`` by default)."""
        return self.info.storage_format or DEFAULT_STORAGE_FORMAT

    @property
    def data_path(self) -> str:
        """Formattable string for the parquet files."""
        return self.info.data_path

    @property
    def video_path(self) -> str | None:
        """Formattable string for the video files."""
        return self.info.video_path

    @property
    def robot_type(self) -> str | None:
        """Robot type used in recording this dataset."""
        return self.info.robot_type

    @property
    def fps(self) -> int:
        """Frames per second used during data collection."""
        return self.info.fps

    @property
    def features(self) -> dict[str, dict]:
        """All features contained in the dataset."""
        return self.info.features

    @property
    def image_keys(self) -> list[str]:
        """Keys to access visual modalities stored as images."""
        return [key for key, ft in self.features.items() if ft["dtype"] == "image"]

    @property
    def video_keys(self) -> list[str]:
        """Keys to access visual modalities stored as videos."""
        return [key for key, ft in self.features.items() if ft["dtype"] == "video"]

    @property
    def depth_keys(self) -> list[str]:
        """Keys to access depth-map modalities stored as videos or images.

        A depth key is a feature whose ``info`` dict carries ``"is_depth_map": True``
        (or the legacy ``"video.is_depth_map"`` inside ``info`` or ``video_info``).
        """

        return [key for key, ft in self.features.items() if is_depth_map(ft)]

    def rescale_depth_stats(self, output_unit: str) -> None:
        """Rescale depth feature stats in place from their recorded unit to ``output_unit``.

        Depth stats are stored in the unit the frames were recorded in
        (``features[key]["info"]["depth_unit"]``), while frames are returned in
        ``output_unit`` on read. This converts the unit-bearing stat entries so
        stats match the frames consumers see.
        """
        missing_unit_keys = [
            key for key in self.depth_keys if (self.features[key].get("info") or {}).get("depth_unit") is None
        ]
        if missing_unit_keys:
            logger.warning(
                f"Depth feature(s) {missing_unit_keys} have no recorded 'depth_unit' in their info. "
                f"Depth maps and stats for these keys will be returned AS IS, with no unit conversion "
                f"to the requested output unit {output_unit!r}. Re-record the dataset or set 'depth_unit' "
                f"in the feature info (meta/info.json) to enable conversion."
            )
        if self.stats is None:
            return
        for key in self.depth_keys:
            stored_unit = (self.features[key].get("info") or {}).get("depth_unit")
            if stored_unit is None or stored_unit == output_unit or key not in self.stats:
                continue
            factor = MM_PER_METRE if stored_unit == DEPTH_METER_UNIT else 1.0 / MM_PER_METRE
            self.stats[key] = {
                stat: value if stat == "count" else value * factor for stat, value in self.stats[key].items()
            }

    @property
    def camera_keys(self) -> list[str]:
        """Keys to access visual modalities (regardless of their storage method)."""
        return [key for key, ft in self.features.items() if ft["dtype"] in ["video", "image"]]

    @property
    def has_language_columns(self) -> bool:
        """Return ``True`` if the dataset declares any language column.

        Used to gate language-aware code paths (collate, render step) so
        unannotated datasets keep PyTorch's default collate behavior.
        """
        return any(col in self.features for col in LANGUAGE_COLUMNS)

    @property
    def tools(self) -> list[dict]:
        """OpenAI-style tool schemas declared by this dataset.

        Read from ``meta/info.json["tools"]``. Returns a copy, so callers
        can mutate the result safely. Falls back to
        :data:`lerobot.datasets.language.DEFAULT_TOOLS` (the canonical
        ``say`` schema) when the dataset doesn't declare any — that way
        unannotated datasets and chat-template consumers
        (``apply_chat_template(messages, tools=meta.tools)``) keep
        working out of the box.

        Implementations live under :mod:`lerobot.tools` (one file per
        tool); see ``docs/source/tools.mdx`` for the authoring guide.
        """
        declared = self.info.tools
        if declared:
            return [dict(t) for t in declared]
        return [dict(t) for t in DEFAULT_TOOLS]

    @tools.setter
    def tools(self, value: list[dict] | None) -> None:
        """Persist a tool catalog to ``meta/info.json`` and reload metadata.

        Writes ``value`` into the on-disk ``info.json`` (or clears the
        ``tools`` key when ``value`` is ``None`` or empty), then reloads
        ``self.info`` so the in-memory metadata matches what's on disk.
        Saves callers from hand-editing ``info.json`` and re-instantiating
        the metadata object.
        """
        self.info.tools = [dict(t) for t in value] if value else None
        write_info(self.info, self.root)
        self.info = load_info(self.root)

    @property
    def names(self) -> dict[str, list | dict]:
        """Names of the various dimensions of vector modalities."""
        return {key: ft["names"] for key, ft in self.features.items()}

    @property
    def shapes(self) -> dict:
        """Shapes for the different features."""
        return {key: tuple(ft["shape"]) for key, ft in self.features.items()}

    @property
    def total_episodes(self) -> int:
        """Total number of episodes available."""
        return self.info.total_episodes

    @property
    def total_frames(self) -> int:
        """Total number of frames saved in this dataset."""
        return self.info.total_frames

    @property
    def total_tasks(self) -> int:
        """Total number of different tasks performed in this dataset."""
        return self.info.total_tasks

    @property
    def chunks_size(self) -> int:
        """Max number of files per chunk."""
        return self.info.chunks_size

    @property
    def data_files_size_in_mb(self) -> int:
        """Max size of data file in mega bytes."""
        return self.info.data_files_size_in_mb

    @property
    def video_files_size_in_mb(self) -> int:
        """Max size of video file in mega bytes."""
        return self.info.video_files_size_in_mb

    def get_task_index(self, task: str) -> int | None:
        """
        Given a task in natural language, returns its task_index if the task already exists in the dataset,
        otherwise return None.
        """
        if task in self.tasks.index:
            return int(self.tasks.loc[task].task_index)
        else:
            return None

    def save_episode_tasks(self, tasks: list[str]):
        """Register tasks for the current episode and persist to disk.

        New tasks that do not already exist in the dataset are assigned
        sequential task indices and appended to the tasks parquet file.

        Args:
            tasks: List of unique task descriptions in natural language.

        Raises:
            ValueError: If ``tasks`` contains duplicates.
        """
        if len(set(tasks)) != len(tasks):
            raise ValueError(f"Tasks are not unique: {tasks}")

        if self.tasks is None:
            new_tasks = tasks
            task_indices = range(len(tasks))
            self.tasks = pd.DataFrame({"task_index": task_indices}, index=pd.Index(tasks, name="task"))
        else:
            new_tasks = [task for task in tasks if task not in self.tasks.index]
            new_task_indices = range(len(self.tasks), len(self.tasks) + len(new_tasks))
            for task_idx, task in zip(new_task_indices, new_tasks, strict=False):
                self.tasks.loc[task] = task_idx

        if len(new_tasks) > 0:
            # Update on disk
            write_tasks(self.tasks, self.root)

    def _save_episode_metadata(self, episode_dict: dict) -> None:
        """Buffer episode metadata and write to parquet in batches for efficiency.

        This function accumulates episode metadata in a buffer and flushes it when the buffer
        reaches the configured size. This reduces I/O overhead by writing multiple episodes
        at once instead of one row at a time.

        Notes: We both need to update parquet files and HF dataset:
        - `pandas` loads parquet file in RAM
        - `datasets` relies on a memory mapping from pyarrow (no RAM). It either converts parquet files to a pyarrow cache on disk,
          or loads directly from pyarrow cache.
        """
        # Convert to list format for each value
        episode_dict = {key: [value] for key, value in episode_dict.items()}
        num_frames = episode_dict["length"][0]

        if self.latest_episode is None:
            # Initialize indices and frame count for a new dataset made of the first episode data
            chunk_idx, file_idx = 0, 0
            if self.episodes is not None and len(self.episodes) > 0:
                # It means we are resuming recording, so we need to load the latest episode
                # Update the indices to avoid overwriting the latest episode
                chunk_idx = self.episodes[-1]["meta/episodes/chunk_index"]
                file_idx = self.episodes[-1]["meta/episodes/file_index"]
                latest_num_frames = self.episodes[-1]["dataset_to_index"]
                episode_dict["dataset_from_index"] = [latest_num_frames]
                episode_dict["dataset_to_index"] = [latest_num_frames + num_frames]

                # When resuming, move to the next file
                chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, self.chunks_size)
            else:
                episode_dict["dataset_from_index"] = [0]
                episode_dict["dataset_to_index"] = [num_frames]

            episode_dict["meta/episodes/chunk_index"] = [chunk_idx]
            episode_dict["meta/episodes/file_index"] = [file_idx]
        else:
            chunk_idx = self.latest_episode["meta/episodes/chunk_index"][0]
            file_idx = self.latest_episode["meta/episodes/file_index"][0]

            latest_path = (
                self.root / DEFAULT_EPISODES_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
                if self._pq_writer is None
                else self._pq_writer.where
            )

            if Path(latest_path).exists():
                if self._pq_writer is None:
                    # Previous episode metadata file was already closed/sealed (e.g. after batch video
                    # backfill or a periodic remote checkpoint); roll to a new shard instead of overwriting.
                    chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, self.chunks_size)
                else:
                    latest_size_in_mb = get_file_size_in_mb(Path(latest_path))
                    latest_num_frames = self.latest_episode["episode_index"][0]

                    av_size_per_frame = (
                        latest_size_in_mb / latest_num_frames if latest_num_frames > 0 else 0.0
                    )

                    if latest_size_in_mb + av_size_per_frame * num_frames >= self.data_files_size_in_mb:
                        # Size limit is reached, flush buffer and prepare new parquet file
                        self._flush_metadata_buffer()
                        chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, self.chunks_size)
                        self._close_writer()

            # Update the existing pandas dataframe with new row
            episode_dict["meta/episodes/chunk_index"] = [chunk_idx]
            episode_dict["meta/episodes/file_index"] = [file_idx]
            episode_dict["dataset_from_index"] = [self.latest_episode["dataset_to_index"][0]]
            episode_dict["dataset_to_index"] = [self.latest_episode["dataset_to_index"][0] + num_frames]

        # Add to buffer
        self._metadata_buffer.append(episode_dict)
        self.latest_episode = episode_dict

        if len(self._metadata_buffer) >= self._metadata_buffer_size:
            self._flush_metadata_buffer()

    def save_episode(
        self,
        episode_index: int,
        episode_length: int,
        episode_tasks: list[str],
        episode_stats: dict[str, dict],
        episode_metadata: dict,
    ) -> None:
        """Persist episode metadata, update dataset info, and aggregate stats.

        Writes the episode's metadata to the buffered parquet writer, increments
        the total episode/frame counters in ``info.json``, and merges the
        episode's statistics into the running dataset statistics.

        Args:
            episode_index: Zero-based index of the episode being saved.
            episode_length: Number of frames in this episode.
            episode_tasks: List of task descriptions for this episode.
            episode_stats: Per-feature statistics for this episode.
            episode_metadata: Additional metadata (chunk/file indices, frame
                ranges, video timestamps, etc.).
        """
        episode_dict = {
            "episode_index": episode_index,
            "tasks": episode_tasks,
            "length": episode_length,
        }
        episode_dict.update(episode_metadata)
        episode_dict.update(flatten_dict({"stats": episode_stats}))
        self._save_episode_metadata(episode_dict)

        # Update info
        self.info.total_episodes += 1
        self.info.total_frames += episode_length
        self.info.total_tasks = len(self.tasks)
        self.info.splits = {"train": f"0:{self.info.total_episodes}"}

        write_info(self.info, self.root)

        self.stats = aggregate_stats([self.stats, episode_stats]) if self.stats is not None else episode_stats
        write_stats(self.stats, self.root)

    def update_video_info(
        self,
        video_key: str | None = None,
        video_encoder: VideoEncoderConfig | None = None,
        preserve_keys: Iterable[str] | None = None,
    ) -> None:
        """Populate or refresh per-feature video info in ``info.json``.

        Warning: this function writes info from first episode videos, implicitly assuming that all videos have
        been encoded the same way. Also, this means it assumes the first episode exists.

        Always re-probes the videos and overwrites existing info for every recomputed
        key. ``preserve_keys`` lists keys whose existing values must be kept (e.g.
        data-intrinsic entries like ``is_depth_map`` and depth quantization params)
        instead of being recomputed.

        Args:
            video_key: If provided, only update this video key. Otherwise update
                all video keys in the dataset.
            video_encoder: Encoder configuration used to produce the
                videos. When provided, its fields are recorded as
                ``video.<field>`` entries alongside the stream-derived
                ``video.*`` entries (see :func:`get_video_info`).
            preserve_keys: Keys whose existing values are kept instead of being
                recomputed. ``None`` (default) recomputes every key.
        """
        if video_key is not None and video_key not in self.video_keys:
            raise ValueError(f"Video key {video_key} not found in dataset")

        video_keys = [video_key] if video_key is not None else self.video_keys
        if not video_keys:
            return
        video_path_template = self.video_path
        if video_path_template is None:
            raise ValueError(f"Dataset '{self.repo_id}' has no video_path template: it stores no videos.")
        preserve_set = set(preserve_keys or ())
        for key in video_keys:
            feature = self.info.features[key]
            existing = feature.get("info") or {}
            video_path = self.root / video_path_template.format(video_key=key, chunk_index=0, file_index=0)
            new_info = get_video_info(video_path, video_encoder=video_encoder)
            # Drop preserved keys so the existing values win on merge.
            new_info = {k: v for k, v in new_info.items() if k not in preserve_set}
            feature["info"] = {**existing, **new_info}
            # Migrate any legacy depth marker (in ``info`` or a separate ``video_info`` dict)
            # to the canonical ``is_depth_map`` key.
            video_info = feature.get("video_info")
            had_legacy = "video.is_depth_map" in feature["info"] or (
                isinstance(video_info, dict) and "video.is_depth_map" in video_info
            )
            canonicalize_depth_marker(feature)
            if had_legacy:
                logger.warning(f"Migrated legacy depth marker to 'is_depth_map' for feature {key!r}.")

    def update_chunk_settings(
        self,
        chunks_size: int | None = None,
        data_files_size_in_mb: int | None = None,
        video_files_size_in_mb: int | None = None,
    ) -> None:
        """Update chunk and file size settings after dataset creation.

        This allows users to customize storage organization without modifying the constructor.
        These settings control how episodes are chunked and how large files can grow before
        creating new ones.

        Args:
            chunks_size: Maximum number of files per chunk directory. If None, keeps current value.
            data_files_size_in_mb: Maximum size for data parquet files in MB. If None, keeps current value.
            video_files_size_in_mb: Maximum size for video files in MB. If None, keeps current value.
        """
        if chunks_size is not None:
            if chunks_size <= 0:
                raise ValueError(f"chunks_size must be positive, got {chunks_size}")
            self.info.chunks_size = chunks_size

        if data_files_size_in_mb is not None:
            if data_files_size_in_mb <= 0:
                raise ValueError(f"data_files_size_in_mb must be positive, got {data_files_size_in_mb}")
            self.info.data_files_size_in_mb = data_files_size_in_mb

        if video_files_size_in_mb is not None:
            if video_files_size_in_mb <= 0:
                raise ValueError(f"video_files_size_in_mb must be positive, got {video_files_size_in_mb}")
            self.info.video_files_size_in_mb = video_files_size_in_mb

        # Update the info file on disk
        write_info(self.info, self.root)

    def get_chunk_settings(self) -> dict[str, int]:
        """Get current chunk and file size settings.

        Returns:
            Dict containing chunks_size, data_files_size_in_mb, and video_files_size_in_mb.
        """
        return {
            "chunks_size": self.chunks_size,
            "data_files_size_in_mb": self.data_files_size_in_mb,
            "video_files_size_in_mb": self.video_files_size_in_mb,
        }

    def __repr__(self):
        feature_keys = list(self.features)
        return (
            f"{self.__class__.__name__}({{\n"
            f"    Repository ID: '{self.repo_id}',\n"
            f"    Total episodes: '{self.total_episodes}',\n"
            f"    Total frames: '{self.total_frames}',\n"
            f"    Features: '{feature_keys}',\n"
            "})',\n"
        )

    @classmethod
    def create(
        cls,
        repo_id: str,
        fps: int,
        features: dict,
        robot_type: str | None = None,
        root: str | Path | None = None,
        use_videos: bool = True,
        metadata_buffer_size: int = 10,
        chunks_size: int | None = None,
        data_files_size_in_mb: int | None = None,
        video_files_size_in_mb: int | None = None,
        *,
        subfolder: str | None = None,
        storage_options: dict[str, str] | None = None,
        staging_dir: str | Path | None = None,
        video_mode: Literal["encode", "reference"] | None = None,
        video_root: str | None = None,
        _remote_store: RemoteDatasetStore | None = None,
    ) -> "LeRobotDatasetMetadata":
        """Create metadata for a new LeRobot dataset from scratch.

        Initializes ``meta/info.json`` locally (or in a local staging workspace backed
        by GooseFS when ``root`` is a ``gfs://`` / ``goosefs://`` URI).
        """
        validate_dataset_subfolder(subfolder)
        if video_mode not in (None, "encode", "reference"):
            raise ValueError(f"video_mode must be 'encode', 'reference', or None, got {video_mode!r}")

        obj = cls.__new__(cls)
        obj.repo_id = repo_id
        obj.repo_type = "dataset"
        obj.subfolder = subfolder
        obj._remote_store = None
        obj._dirty_episode_meta_files = set()
        obj._uploaded_episode_meta_files = set()
        obj._committed_meta_files = {}
        obj._commit_version = 0
        obj._keep_staging = True
        obj._staging_managed = False
        obj._writing_session_id = None

        features_copy = {**deepcopy(features), **DEFAULT_FEATURES}
        _validate_feature_names(features_copy)

        if video_mode == "reference":
            if not use_videos:
                raise ValueError("video_mode='reference' requires use_videos=True.")
            depth_vid_keys = [
                k for k, ft in features_copy.items() if ft["dtype"] == "video" and is_depth_map(ft)
            ]
            if depth_vid_keys:
                raise NotImplementedError(
                    f"video_mode='reference' does not support depth video keys yet: {depth_vid_keys}"
                )

        if root is not None and is_goosefs_uri(root):
            if subfolder is not None:
                raise ValueError(
                    f"subfolder={subfolder!r} cannot be combined with GooseFS root {str(root)!r}. "
                    "Include the subfolder directly in the GooseFS URI path."
                )
            store = (
                _remote_store
                if _remote_store is not None
                else create_remote_dataset_store(
                    root, storage_options=storage_options, staging_dir=staging_dir
                )
            )
            if (
                find_latest_commit(store) is not None
                or store.exists(INFO_REL_PATH)
                or store.exists(INFO_BAK_REL_PATH)
            ):
                raise FileExistsError(f"Dataset already exists at {store.root_uri}")
            store.mkdir("", recursive=True)
            obj._writing_session_id = uuid.uuid4().hex
            acquire_writer_lock(
                store,
                session_id=obj._writing_session_id,
                base_version=0,
                allow_takeover=False,
            )
            obj._requested_root = None
            obj.root = cls._prepare_staging_root(store, allow_existing=False)
            obj._remote_store = store
            obj._keep_staging = store.config.keep_staging
            obj._staging_managed = True
        else:
            obj._requested_root = Path(root) if root is not None else None
            repo_root = obj._requested_root if obj._requested_root is not None else HF_LEROBOT_HOME / repo_id
            obj.root = repo_root / (obj.subfolder or "")
            obj.root.mkdir(parents=True, exist_ok=False)

        obj.tasks = None
        obj.episodes = None
        obj.stats = None
        obj.info = create_empty_dataset_info(
            CODEBASE_VERSION,
            fps,
            features_copy,
            use_videos,
            robot_type,
            chunks_size,
            data_files_size_in_mb,
            video_files_size_in_mb,
            video_mode=video_mode,
            video_root=video_root,
        )
        if len(obj.video_keys) > 0 and not use_videos:
            raise ValueError(
                f"Features contain video keys {obj.video_keys}, but 'use_videos' is set to False. "
                "Either remove video features from the features dict, or set 'use_videos=True'."
            )
        write_info(obj.info, obj.root)
        obj._requested_revision = None
        obj.revision = None
        obj._pq_writer = None
        obj.latest_episode = None
        obj._metadata_buffer = []
        obj._metadata_buffer_size = metadata_buffer_size
        obj._finalized = False
        return obj
