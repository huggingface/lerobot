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
"""Lock-free distributed episode-parallel production protocol on GooseFS (Phase 4).

Implements the ``_staging/<job_id>/`` receipt protocol for Ray / multiprocessing
pipelines:

- **Preallocated mode (Zero-Rewrite, recommended)**: Driver writes ``job_spec.json``
  with preallocated contiguous ``episode_index``, ``dataset_from_index``, and a
  frozen ``tasks`` vocabulary. Workers write final ``data/`` and ``videos/`` shards
  independently with zero distributed locks, and Driver commit publishes ``meta/``
  without rewriting any Parquet file.
- **Dynamic mode (Remap-on-Commit)**: Workers write episode shards to
  ``_staging/<job_id>/shards/`` with worker-local task indices. Single Driver commit
  merges the global task vocabulary, assigns contiguous global ``episode_index`` and
  ``index``, remaps Parquet index columns into final ``data/``, and atomically
  publishes ``meta/info.json`` last.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import av
import datasets
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.configs import RGBEncoderConfig
from lerobot.streaming.mp4 import Mp4Index, fetch_mp4_index, synthesize_mp4
from lerobot.utils.constants import DEFAULT_FEATURES

from .compute_stats import aggregate_stats, compute_episode_stats, get_feature_stats, sample_indices
from .feature_utils import (
    create_empty_dataset_info,
    get_hf_features_from_features,
    validate_frame,
)
from .goosefs_storage import (
    INFO_REL_PATH,
    ExternalVideoReference,
    GoosefsCommitConflictError,
    GoosefsCommitManifest,
    RemoteDatasetStore,
    commit_rel_path,
    create_remote_dataset_store,
    find_latest_commit,
    generation_rel_dir,
    project_v3_metadata_view,
)
from .image_writer import write_image
from .io_utils import (
    cast_stats_to_numpy,
    embed_images,
    flatten_dict,
    serialize_dict,
)
from .storage import is_goosefs_uri
from .utils import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATA_PATH,
    DEFAULT_EPISODES_PATH,
    DEFAULT_IMAGE_PATH,
    DEFAULT_TASKS_PATH,
    DEFAULT_VIDEO_PATH,
    STATS_PATH,
    DatasetInfo,
)
from .video_utils import encode_video_frames, get_video_duration_in_s, get_video_info

logger = logging.getLogger(__name__)

DistributedMode = Literal["preallocated", "dynamic"]
VideoMode = Literal["encode", "reference"]


@dataclass(frozen=True)
class DistributedJobSpec:
    """Immutable job specification stored at ``_staging/<job_id>/job_spec.json``."""

    job_id: str
    repo_id: str
    fps: int
    features: dict[str, dict[str, Any]]
    mode: DistributedMode = "preallocated"
    video_mode: VideoMode = "encode"
    video_root: str | None = None
    robot_type: str | None = None
    chunks_size: int = DEFAULT_CHUNK_SIZE
    tasks: tuple[str, ...] = ()
    planned_episodes: dict[int, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "repo_id": self.repo_id,
            "fps": self.fps,
            "features": self.features,
            "mode": self.mode,
            "video_mode": self.video_mode,
            "video_root": self.video_root,
            "robot_type": self.robot_type,
            "chunks_size": self.chunks_size,
            "tasks": list(self.tasks),
            "planned_episodes": {str(k): dict(v) for k, v in self.planned_episodes.items()},
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DistributedJobSpec:
        mode_raw = str(raw.get("mode", "preallocated"))
        if mode_raw not in ("preallocated", "dynamic"):
            raise ValueError(f"Invalid distributed mode {mode_raw!r}")
        video_mode_raw = str(raw.get("video_mode", "encode"))
        if video_mode_raw not in ("encode", "reference"):
            raise ValueError(f"Invalid video_mode {video_mode_raw!r}")
        mode: DistributedMode = "preallocated" if mode_raw == "preallocated" else "dynamic"
        video_mode: VideoMode = "encode" if video_mode_raw == "encode" else "reference"
        planned = {
            int(k): {str(ik): int(iv) for ik, iv in v.items()}
            for k, v in dict(raw.get("planned_episodes", {})).items()
        }
        # Restore feature shapes to tuples (JSON serializes tuples as lists).
        features: dict[str, dict[str, Any]] = {}
        for fkey, fval in dict(raw["features"]).items():
            fcopy = dict(fval)
            if "shape" in fcopy and isinstance(fcopy["shape"], list):
                fcopy["shape"] = tuple(fcopy["shape"])
            features[fkey] = fcopy
        return cls(
            job_id=str(raw["job_id"]),
            repo_id=str(raw["repo_id"]),
            fps=int(raw["fps"]),
            features=features,
            mode=mode,
            video_mode=video_mode,
            video_root=raw.get("video_root"),
            robot_type=raw.get("robot_type"),
            chunks_size=int(raw.get("chunks_size", DEFAULT_CHUNK_SIZE)),
            tasks=tuple(str(t) for t in raw.get("tasks", ())),
            planned_episodes=planned,
        )


@dataclass
class EpisodeReceipt:
    """Atomic per-episode completion receipt stored at ``_staging/<job_id>/receipts/ep-XXXXXX.json``."""

    episode_index: int
    length: int
    tasks: list[str]
    data_rel_path: str
    data_chunk_index: int
    data_file_index: int
    dataset_from_index: int
    dataset_to_index: int
    video_metadata: dict[str, Any]
    stats: dict[str, Any]
    mode: DistributedMode = "preallocated"
    local_task_map: dict[int, str] = field(default_factory=dict)
    video_info: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_index": self.episode_index,
            "length": self.length,
            "tasks": list(self.tasks),
            "data_rel_path": self.data_rel_path,
            "data_chunk_index": self.data_chunk_index,
            "data_file_index": self.data_file_index,
            "dataset_from_index": self.dataset_from_index,
            "dataset_to_index": self.dataset_to_index,
            "video_metadata": dict(self.video_metadata),
            "stats": serialize_dict(self.stats),
            "mode": self.mode,
            "local_task_map": {str(k): v for k, v in self.local_task_map.items()},
            "video_info": {k: dict(v) for k, v in self.video_info.items()},
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EpisodeReceipt:
        mode_raw = str(raw.get("mode", "preallocated"))
        mode: DistributedMode = "preallocated" if mode_raw == "preallocated" else "dynamic"
        stats_np = cast_stats_to_numpy(dict(raw["stats"]))
        return cls(
            episode_index=int(raw["episode_index"]),
            length=int(raw["length"]),
            tasks=[str(t) for t in raw["tasks"]],
            data_rel_path=str(raw["data_rel_path"]),
            data_chunk_index=int(raw["data_chunk_index"]),
            data_file_index=int(raw["data_file_index"]),
            dataset_from_index=int(raw["dataset_from_index"]),
            dataset_to_index=int(raw["dataset_to_index"]),
            video_metadata=dict(raw.get("video_metadata", {})),
            stats=stats_np,
            mode=mode,
            local_task_map={int(k): str(v) for k, v in dict(raw.get("local_task_map", {})).items()},
            video_info={str(k): dict(v) for k, v in dict(raw.get("video_info", {})).items()},
        )


class GoosefsDistributedWriter:
    """Lock-free distributed episode-parallel writer backed by GooseFS.

    Safe to instantiate independently on a Driver and across N stateless Workers
    (e.g. Ray actors or ``multiprocessing`` ``spawn`` workers).
    """

    def __init__(
        self,
        root: str | Path,
        job_id: str,
        *,
        storage_options: Mapping[str, Any] | None = None,
        tolerance_s: float = 1e-4,
        _remote_store: RemoteDatasetStore | None = None,
    ) -> None:
        if not job_id or "/" in job_id or ".." in job_id:
            raise ValueError(f"Invalid job_id {job_id!r}; must be a single safe path segment.")
        self._root_uri = str(root)
        self._job_id = job_id
        self._storage_options = dict(storage_options) if storage_options else None
        self._tolerance_s = tolerance_s
        self._owns_store = _remote_store is None
        self._store: RemoteDatasetStore = (
            _remote_store
            if _remote_store is not None
            else create_remote_dataset_store(self._root_uri, storage_options=self._storage_options)
        )
        self._mp4_index_cache: dict[str, Mp4Index] = {}

    @property
    def job_id(self) -> str:
        return self._job_id

    @property
    def staging_prefix(self) -> str:
        return f"_staging/{self._job_id}"

    @property
    def spec_rel_path(self) -> str:
        return f"{self.staging_prefix}/job_spec.json"

    @property
    def receipts_prefix(self) -> str:
        return f"{self.staging_prefix}/receipts"

    def receipt_rel_path(self, episode_index: int) -> str:
        return f"{self.receipts_prefix}/ep-{episode_index:06d}.json"

    def close(self) -> None:
        if self._owns_store:
            self._store.close()

    def __enter__(self) -> GoosefsDistributedWriter:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    # ── Driver: Job Initialization & Resume Inspection ────────────────────────

    def init_job(
        self,
        *,
        repo_id: str,
        fps: int,
        features: dict[str, dict[str, Any]],
        mode: DistributedMode = "preallocated",
        video_mode: VideoMode = "encode",
        video_root: str | None = None,
        robot_type: str | None = None,
        chunks_size: int = DEFAULT_CHUNK_SIZE,
        tasks: Sequence[str] | None = None,
        episode_lengths: Mapping[int, int] | Sequence[int] | None = None,
        exist_ok: bool = True,
    ) -> DistributedJobSpec:
        """Create (or reload on restart) ``_staging/<job_id>/job_spec.json``."""
        if self._store.exists(self.spec_rel_path):
            if exist_ok:
                return self.load_job_spec()
            raise FileExistsError(f"Distributed job spec already exists: {self.spec_rel_path}")
        if find_latest_commit(self._store) is not None or self._store.exists(INFO_REL_PATH):
            raise FileExistsError(f"Dataset already committed at {self._store.root_uri}/{INFO_REL_PATH}.")

        use_videos = any(ft.get("dtype") == "video" for ft in features.values())
        if video_mode == "reference":
            for fkey, fval in features.items():
                if fval.get("dtype") == "video" and (fval.get("info") or {}).get("is_depth_map"):
                    raise NotImplementedError(
                        f"Reference video mode does not support depth video key {fkey!r}."
                    )

        full_features = {**features, **DEFAULT_FEATURES}
        empty_info = create_empty_dataset_info(
            codebase_version="v3.0",
            fps=fps,
            features=full_features,
            use_videos=use_videos,
            robot_type=robot_type,
            chunks_size=chunks_size,
            video_mode=video_mode if video_mode == "reference" else None,
            video_root=video_root,
        )

        planned: dict[int, dict[str, int]] = {}
        if episode_lengths is not None:
            if isinstance(episode_lengths, Mapping):
                ordered_items = sorted((int(k), int(v)) for k, v in episode_lengths.items())
            else:
                ordered_items = [(idx, int(length)) for idx, length in enumerate(episode_lengths)]
            cursor = 0
            for ep_idx, length in ordered_items:
                if length <= 0:
                    raise ValueError(f"Episode {ep_idx} length must be positive, got {length}.")
                planned[ep_idx] = {"length": length, "dataset_from_index": cursor}
                cursor += length

        frozen_tasks: tuple[str, ...] = ()
        if mode == "preallocated":
            if not planned:
                raise ValueError("Preallocated mode requires non-empty `episode_lengths`.")
            if not tasks:
                raise ValueError("Preallocated mode requires a non-empty frozen `tasks` vocabulary.")
            # Preserve caller order while deduplicating.
            frozen_tasks = tuple(dict.fromkeys(str(t) for t in tasks))
        elif tasks:
            frozen_tasks = tuple(dict.fromkeys(str(t) for t in tasks))

        spec = DistributedJobSpec(
            job_id=self._job_id,
            repo_id=repo_id,
            fps=fps,
            features=empty_info.features,
            mode=mode,
            video_mode=video_mode,
            video_root=video_root,
            robot_type=robot_type,
            chunks_size=chunks_size,
            tasks=frozen_tasks,
            planned_episodes=planned,
        )
        payload = json.dumps(spec.to_dict(), indent=2).encode("utf-8")
        self._store.put_bytes(payload, self.spec_rel_path, overwrite=True, atomic=True)
        return spec

    def load_job_spec(self) -> DistributedJobSpec:
        raw = json.loads(self._store.read_bytes(self.spec_rel_path).decode("utf-8"))
        return DistributedJobSpec.from_dict(raw)

    def completed_episodes(self) -> set[int]:
        """Return episode indices whose receipts exist under ``_staging/<job_id>/receipts/``."""
        done: set[int] = set()
        for rel in self._store.list_files(self.receipts_prefix, recursive=False):
            name = Path(rel).name
            if name.startswith("ep-") and name.endswith(".json"):
                try:
                    done.add(int(name[3:-5]))
                except ValueError:
                    continue
        return done

    def pending_episodes(self, all_episode_ids: Sequence[int] | None = None) -> list[int]:
        """Return sorted episode indices still needing worker execution."""
        if all_episode_ids is None:
            spec = self.load_job_spec()
            target_ids = sorted(spec.planned_episodes.keys())
        else:
            target_ids = sorted(int(i) for i in all_episode_ids)
        done = self.completed_episodes()
        return [ep_id for ep_id in target_ids if ep_id not in done]

    # ── Worker: Lock-Free Episode Production ──────────────────────────────────

    def write_episode(
        self,
        episode_index: int,
        frames: Sequence[Mapping[str, Any]],
        *,
        video_refs: Mapping[str, ExternalVideoReference] | None = None,
        vcodec: str = "libsvtav1",
        compute_video_stats: bool = True,
        skip_if_completed: bool = True,
    ) -> EpisodeReceipt:
        """Write one episode's shards and atomically publish its completion receipt."""
        receipt_path = self.receipt_rel_path(episode_index)
        if skip_if_completed and self._store.exists(receipt_path):
            raw = json.loads(self._store.read_bytes(receipt_path).decode("utf-8"))
            return EpisodeReceipt.from_dict(raw)

        spec = self.load_job_spec()
        ep_len = len(frames)
        if ep_len <= 0:
            raise ValueError(f"Episode {episode_index} must contain at least one frame.")

        is_ref_mode = spec.video_mode == "reference"
        video_keys = [k for k, v in spec.features.items() if v.get("dtype") == "video"]
        image_keys = [k for k, v in spec.features.items() if v.get("dtype") == "image"]

        # Resolve episode_index / global frame offset / task vocabulary per mode.
        if spec.mode == "preallocated":
            if episode_index not in spec.planned_episodes:
                raise ValueError(
                    f"Episode {episode_index} not found in preallocated job_spec.planned_episodes."
                )
            planned = spec.planned_episodes[episode_index]
            if ep_len != planned["length"]:
                raise ValueError(
                    f"Episode {episode_index} frame count {ep_len} != planned length {planned['length']}."
                )
            dataset_from_index = planned["dataset_from_index"]
            task_to_idx = {t: i for i, t in enumerate(spec.tasks)}
            local_task_map: dict[int, str] = {}
        else:
            dataset_from_index = 0
            task_to_idx = {}
            local_task_map = {}

        # Validate every frame and build columnar episode buffer.
        buf: dict[str, list[Any]] = {
            "timestamp": [],
            "frame_index": [],
            "episode_index": [],
            "index": [],
            "task_index": [],
        }
        for fkey, fval in spec.features.items():
            if fkey in buf:
                continue
            if fval.get("dtype") == "video" and is_ref_mode:
                continue
            buf[fkey] = []

        episode_tasks: list[str] = []
        seen_tasks: set[str] = set()

        with tempfile.TemporaryDirectory(prefix=f"lerobot-dist-{self._job_id}-ep{episode_index}-") as tmp_s:
            tmp_dir = Path(tmp_s)

            for step_i, raw_frame in enumerate(frames):
                frame = dict(raw_frame)
                ts = float(frame.pop("timestamp", step_i / float(spec.fps)))
                validate_frame(frame, spec.features, skip_video_keys=is_ref_mode)
                task_str = str(frame.pop("task"))

                if spec.mode == "preallocated":
                    if task_str not in task_to_idx:
                        raise ValueError(
                            f"Task {task_str!r} is not in preallocated frozen tasks vocabulary: {spec.tasks}"
                        )
                    t_idx = task_to_idx[task_str]
                else:
                    if task_str not in task_to_idx:
                        t_idx = len(task_to_idx)
                        task_to_idx[task_str] = t_idx
                        local_task_map[t_idx] = task_str
                    else:
                        t_idx = task_to_idx[task_str]

                if task_str not in seen_tasks:
                    seen_tasks.add(task_str)
                    episode_tasks.append(task_str)

                buf["timestamp"].append(ts)
                buf["frame_index"].append(step_i)
                buf["episode_index"].append(episode_index)
                buf["index"].append(dataset_from_index + step_i)
                buf["task_index"].append(t_idx)

                for fkey, fval in spec.features.items():
                    if fkey in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
                        continue
                    dtype = fval.get("dtype")
                    if dtype == "video":
                        if not is_ref_mode:
                            img_path = tmp_dir / DEFAULT_IMAGE_PATH.format(
                                image_key=fkey, episode_index=episode_index, frame_index=step_i
                            )
                            img_path.parent.mkdir(parents=True, exist_ok=True)
                            write_image(frame[fkey], img_path)
                            buf[fkey].append(str(img_path))
                    elif dtype == "image":
                        img_path = tmp_dir / DEFAULT_IMAGE_PATH.format(
                            image_key=fkey, episode_index=episode_index, frame_index=step_i
                        )
                        img_path.parent.mkdir(parents=True, exist_ok=True)
                        write_image(frame[fkey], img_path)
                        buf[fkey].append(str(img_path))
                    else:
                        buf[fkey].append(frame[fkey])

            # Convert non-media columns to numpy arrays for stats computation.
            ep_data_for_stats: dict[str, list[str] | np.ndarray] = {}
            for k, vals in buf.items():
                dtype = spec.features[k].get("dtype")
                if dtype in ("image", "video"):
                    ep_data_for_stats[k] = [str(p) for p in vals]
                elif dtype in ("string", "language"):
                    continue
                else:
                    arr = np.asarray(vals)
                    if arr.ndim == 1:
                        arr = arr[:, None]
                    ep_data_for_stats[k] = arr

            ep_stats = compute_episode_stats(ep_data_for_stats, spec.features)

            # Deterministic conflict-free chunk/file coordinates.
            chunk_idx = episode_index // spec.chunks_size
            file_idx = episode_index % spec.chunks_size

            # Build and upload Parquet shard.
            hf_features = get_hf_features_from_features(spec.features)
            ep_dict = {k: buf[k] for k in hf_features}
            ep_dataset = datasets.Dataset.from_dict(ep_dict, features=hf_features, split="train")
            if image_keys:
                ep_dataset = embed_images(ep_dataset)

            local_pq = tmp_dir / f"ep-{episode_index:06d}.parquet"
            pq.write_table(ep_dataset.data.table, local_pq)

            if spec.mode == "preallocated":
                data_rel_path = DEFAULT_DATA_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
            else:
                data_rel_path = f"{self.staging_prefix}/shards/ep-{episode_index:06d}.parquet"

            # Overwrite allowed on idempotent retry of a previously crashed worker (no receipt yet).
            self._store.put_file(local_pq, data_rel_path, overwrite=True, atomic=False)

            # Encode or register videos.
            video_metadata: dict[str, Any] = {}
            video_info: dict[str, dict[str, Any]] = {}
            if video_keys:
                if is_ref_mode:
                    if video_refs is None:
                        raise ValueError("Reference video mode requires `video_refs` in write_episode().")
                    ref_meta, ref_stats = self._validate_and_stat_reference_videos(
                        spec=spec,
                        video_refs=video_refs,
                        episode_length=ep_len,
                        compute_video_stats=compute_video_stats,
                    )
                    video_metadata.update(ref_meta)
                    ep_stats.update(ref_stats)
                else:
                    for vid_key in video_keys:
                        img_dir = (
                            tmp_dir
                            / DEFAULT_IMAGE_PATH.format(
                                image_key=vid_key, episode_index=episode_index, frame_index=0
                            )
                        ).parent
                        local_mp4 = tmp_dir / f"{vid_key}_{episode_index:06d}.mp4"
                        encode_video_frames(
                            img_dir,
                            local_mp4,
                            spec.fps,
                            video_encoder=RGBEncoderConfig(vcodec=vcodec),
                            overwrite=True,
                        )
                        duration_s = get_video_duration_in_s(local_mp4)
                        video_info[vid_key] = get_video_info(local_mp4)
                        vid_rel_path = DEFAULT_VIDEO_PATH.format(
                            video_key=vid_key, chunk_index=chunk_idx, file_index=file_idx
                        )
                        self._store.put_file(local_mp4, vid_rel_path, overwrite=True, atomic=False)
                        video_metadata[f"videos/{vid_key}/chunk_index"] = chunk_idx
                        video_metadata[f"videos/{vid_key}/file_index"] = file_idx
                        video_metadata[f"videos/{vid_key}/from_timestamp"] = 0.0
                        video_metadata[f"videos/{vid_key}/to_timestamp"] = float(duration_s)

        receipt = EpisodeReceipt(
            episode_index=episode_index,
            length=ep_len,
            tasks=episode_tasks,
            data_rel_path=data_rel_path,
            data_chunk_index=chunk_idx,
            data_file_index=file_idx,
            dataset_from_index=dataset_from_index,
            dataset_to_index=dataset_from_index + ep_len,
            video_metadata=video_metadata,
            stats=ep_stats,
            mode=spec.mode,
            local_task_map=local_task_map,
            video_info=video_info,
        )
        # Receipt is published LAST and atomically so crashed workers never leave partial receipts.
        self._store.put_bytes(
            json.dumps(receipt.to_dict(), indent=2).encode("utf-8"),
            receipt_path,
            overwrite=True,
            atomic=True,
        )
        return receipt

    def _validate_and_stat_reference_videos(
        self,
        *,
        spec: DistributedJobSpec,
        video_refs: Mapping[str, ExternalVideoReference],
        episode_length: int,
        compute_video_stats: bool,
    ) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
        video_keys = [k for k, v in spec.features.items() if v.get("dtype") == "video"]
        missing = [k for k in video_keys if k not in video_refs]
        extra = [k for k in video_refs if k not in video_keys]
        if missing or extra:
            raise ValueError(f"video_refs key mismatch: missing={missing}, unexpected={extra}")
        if not spec.video_root:
            raise ValueError("Reference video mode requires `video_root` in job_spec.")

        video_root = spec.video_root
        owns_vstore = False
        vstore: RemoteDatasetStore | None = None
        if is_goosefs_uri(video_root):
            if video_root.rstrip("/") == self._store.root_uri.rstrip("/"):
                vstore = self._store
            else:
                vstore = create_remote_dataset_store(video_root, storage_options=self._storage_options)
                owns_vstore = True

        def _read_range(rel_path: str, offset: int, length: int) -> bytes:
            if vstore is not None:
                return vstore.read_range(rel_path, offset, length)
            local_file = Path(video_root).expanduser() / rel_path
            with local_file.open("rb") as fh:
                fh.seek(offset)
                return fh.read(length)

        def _stat_size(rel_path: str) -> int:
            if vstore is not None:
                return vstore.stat_size(rel_path)
            local_file = Path(video_root).expanduser() / rel_path
            if not local_file.is_file():
                raise FileNotFoundError(f"Reference video not found: {local_file}")
            return local_file.stat().st_size

        fps = float(spec.fps)
        ep_metadata: dict[str, Any] = {}
        vid_stats: dict[str, dict[str, np.ndarray]] = {}
        try:
            for vid_key in video_keys:
                ref = video_refs[vid_key]
                file_size = _stat_size(ref.source_path)
                cache_key = f"{video_root}::{ref.source_path}"
                index = self._mp4_index_cache.get(cache_key)
                if index is None:
                    index = fetch_mp4_index(ref.source_path, _read_range, file_size=file_size)
                    self._mp4_index_cache[cache_key] = index

                pts = np.sort(index.sample_pts)
                expected_pts = np.arange(len(pts), dtype=np.float64) / fps
                if len(pts) == 0 or not np.allclose(pts, expected_pts, atol=self._tolerance_s, rtol=0.0):
                    raise ValueError(
                        f"Reference video {ref.source_path!r} violates zero-based constant FPS ({spec.fps} fps)."
                    )

                expected_shape = spec.features[vid_key]["shape"]
                if (index.height, index.width) != (expected_shape[0], expected_shape[1]):
                    raise ValueError(
                        f"Reference video {ref.source_path!r} resolution {(index.height, index.width)} "
                        f"does not match feature {vid_key!r} shape {expected_shape[:2]}."
                    )

                video_duration = float(len(pts)) / fps
                nearest_start_err = float(np.min(np.abs(pts - ref.from_timestamp)))
                if nearest_start_err > self._tolerance_s:
                    raise ValueError(
                        f"Reference video {ref.source_path!r} from_timestamp={ref.from_timestamp} is not aligned "
                        f"to a frame (nearest error={nearest_start_err:.6f}s > tolerance={self._tolerance_s}s)."
                    )
                if ref.to_timestamp > video_duration + self._tolerance_s:
                    raise ValueError(
                        f"Reference to_timestamp={ref.to_timestamp} exceeds video duration {video_duration:.4f}s."
                    )
                min_span = (episode_length - 1) / fps - self._tolerance_s if episode_length > 1 else 0.0
                if (ref.to_timestamp - ref.from_timestamp) < min_span:
                    raise ValueError(
                        f"Reference window [{ref.from_timestamp}, {ref.to_timestamp}) too short for "
                        f"{episode_length} frames at {spec.fps} fps."
                    )

                if compute_video_stats:
                    sampled = sample_indices(episode_length)
                    decoded: list[np.ndarray] = []
                    for frame_i in sampled:
                        ts = ref.from_timestamp + frame_i / fps
                        sl = index.sample_slice(ts, ts)
                        payload = _read_range(ref.source_path, sl.byte_offset, sl.byte_length)
                        mp4_bytes = synthesize_mp4(index, sl, payload)
                        with av.open(io.BytesIO(mp4_bytes), mode="r") as container:
                            best: np.ndarray | None = None
                            best_err = float("inf")
                            for frame in container.decode(video=0):
                                if frame.pts is None or frame.time_base is None:
                                    continue
                                err = abs(float(frame.pts * frame.time_base) - (ts - sl.source_start_pts))
                                if err < best_err:
                                    best_err = err
                                    best = frame.to_ndarray(format="rgb24")
                            if best is not None:
                                decoded.append(best)
                    if not decoded:
                        raise RuntimeError(f"Failed to decode reference frames from {ref.source_path!r}.")
                    arr = np.stack(decoded, axis=0).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
                    st = get_feature_stats(arr, axis=(0, 2, 3), keepdims=True)
                    st["count"] = np.array([episode_length])
                    vid_stats[vid_key] = {
                        k: v if k == "count" else np.squeeze(v, axis=0) for k, v in st.items()
                    }

                ep_metadata[f"videos/{vid_key}/source_path"] = ref.source_path
                ep_metadata[f"videos/{vid_key}/from_timestamp"] = float(ref.from_timestamp)
                ep_metadata[f"videos/{vid_key}/to_timestamp"] = float(ref.to_timestamp)
        finally:
            if owns_vstore and vstore is not None:
                vstore.close()
        return ep_metadata, vid_stats

    # ── Driver: Single Atomic Commit ──────────────────────────────────────────

    def commit(
        self,
        *,
        expected_episodes: Sequence[int] | None = None,
        cleanup_staging: bool = True,
    ) -> DatasetInfo:
        """Aggregate all episode receipts, optionally remap dynamic shards, and atomically publish ``meta/``."""
        t0 = time.monotonic()
        spec = self.load_job_spec()

        receipt_files = sorted(
            r
            for r in self._store.list_files(self.receipts_prefix, recursive=False)
            if Path(r).name.startswith("ep-") and Path(r).name.endswith(".json")
        )
        receipts = [
            EpisodeReceipt.from_dict(json.loads(self._store.read_bytes(r).decode("utf-8")))
            for r in receipt_files
        ]
        receipts.sort(key=lambda r: r.episode_index)

        if not receipts:
            raise ValueError(f"No episode receipts found under {self.receipts_prefix}.")

        expected_set = (
            {int(i) for i in expected_episodes}
            if expected_episodes is not None
            else (set(spec.planned_episodes.keys()) if spec.planned_episodes else None)
        )
        present_set = {r.episode_index for r in receipts}
        if expected_set is not None:
            missing = sorted(expected_set - present_set)
            if missing:
                raise ValueError(
                    f"Cannot commit job {self._job_id!r}: missing {len(missing)} episode receipt(s): {missing[:10]}"
                )

        # Build global tasks table.
        if spec.mode == "preallocated":
            global_tasks = list(spec.tasks)
        else:
            merged_tasks: list[str] = list(spec.tasks)
            seen = set(merged_tasks)
            for rec in receipts:
                for t in rec.tasks:
                    if t not in seen:
                        seen.add(t)
                        merged_tasks.append(t)
            global_tasks = merged_tasks
        global_task_to_idx = {t: i for i, t in enumerate(global_tasks)}

        # Finalize data shards (Zero-Rewrite in preallocated mode; Remap-on-Commit in dynamic mode).
        episode_rows: list[dict[str, Any]] = []
        corrected_stats: list[dict[str, Any]] = []
        total_frames = 0
        merged_video_info: dict[str, dict[str, Any]] = {}

        with tempfile.TemporaryDirectory(prefix=f"lerobot-dist-commit-{self._job_id}-") as tmp_s:
            tmp_dir = Path(tmp_s)
            for global_ep_idx, rec in enumerate(receipts):
                if not merged_video_info and rec.video_info:
                    merged_video_info = dict(rec.video_info)

                if spec.mode == "preallocated":
                    if rec.episode_index != global_ep_idx:
                        raise ValueError(
                            f"Preallocated episodes must be contiguous 0..N-1; expected {global_ep_idx}, "
                            f"got {rec.episode_index}."
                        )
                    if rec.dataset_from_index != total_frames:
                        raise ValueError(
                            f"Preallocated episode {rec.episode_index} dataset_from_index={rec.dataset_from_index} "
                            f"!= running total_frames={total_frames}."
                        )
                    data_chunk_idx = rec.data_chunk_index
                    data_file_idx = rec.data_file_index
                    ds_from = rec.dataset_from_index
                    ds_to = rec.dataset_to_index
                else:
                    # Remap-on-Commit: rewrite episode_index, index, and task_index columns into final data/ shard.
                    ds_from = total_frames
                    ds_to = total_frames + rec.length
                    data_chunk_idx = global_ep_idx // spec.chunks_size
                    data_file_idx = global_ep_idx % spec.chunks_size
                    final_data_rel = DEFAULT_DATA_PATH.format(
                        chunk_index=data_chunk_idx, file_index=data_file_idx
                    )
                    src_local = tmp_dir / f"src-{global_ep_idx:06d}.parquet"
                    dst_local = tmp_dir / f"dst-{global_ep_idx:06d}.parquet"
                    self._store.get_file(rec.data_rel_path, src_local)
                    table = pq.read_table(src_local)

                    n_rows = table.num_rows
                    ep_col = pa.array([global_ep_idx] * n_rows, type=table.schema.field("episode_index").type)
                    idx_col = pa.array(list(range(ds_from, ds_to)), type=table.schema.field("index").type)
                    old_task_ids = table.column("task_index").to_pylist()
                    new_task_ids = [global_task_to_idx[rec.local_task_map[int(tid)]] for tid in old_task_ids]
                    task_col = pa.array(new_task_ids, type=table.schema.field("task_index").type)

                    table = table.set_column(
                        table.schema.get_field_index("episode_index"), "episode_index", ep_col
                    )
                    table = table.set_column(table.schema.get_field_index("index"), "index", idx_col)
                    table = table.set_column(
                        table.schema.get_field_index("task_index"), "task_index", task_col
                    )
                    pq.write_table(table, dst_local)
                    self._store.put_file(dst_local, final_data_rel, overwrite=True, atomic=False)
                    src_local.unlink(missing_ok=True)
                    dst_local.unlink(missing_ok=True)

                # Update per-episode stats for remapped index columns in dynamic mode.
                row_stats = dict(rec.stats)
                if spec.mode == "dynamic":
                    ep_arr: np.ndarray = np.full((rec.length, 1), global_ep_idx, dtype=np.int64)
                    idx_arr: np.ndarray = np.arange(ds_from, ds_to, dtype=np.int64)[:, None]
                    task_arr: np.ndarray = np.asarray(new_task_ids, dtype=np.int64)[:, None]
                    row_stats["episode_index"] = get_feature_stats(ep_arr, axis=0, keepdims=False)
                    row_stats["index"] = get_feature_stats(idx_arr, axis=0, keepdims=False)
                    row_stats["task_index"] = get_feature_stats(task_arr, axis=0, keepdims=False)
                corrected_stats.append(row_stats)

                flat_stats = flatten_dict({"stats": serialize_dict(row_stats)})
                ep_row: dict[str, Any] = {
                    "episode_index": global_ep_idx,
                    "tasks": rec.tasks,
                    "length": rec.length,
                    "data/chunk_index": data_chunk_idx,
                    "data/file_index": data_file_idx,
                    "dataset_from_index": ds_from,
                    "dataset_to_index": ds_to,
                    "meta/episodes/chunk_index": 0,
                    "meta/episodes/file_index": 0,
                    **rec.video_metadata,
                    **flat_stats,
                }
                episode_rows.append(ep_row)
                total_frames = ds_to

            if find_latest_commit(self._store) is not None or self._store.exists(INFO_REL_PATH):
                raise GoosefsCommitConflictError(
                    f"Dataset already committed at {self._store.root_uri}; refusing duplicate distributed commit."
                )

            commit_version = 1
            gen_dir = generation_rel_dir(commit_version, self._job_id)
            manifest_files: dict[str, str] = {}

            # 1. Build and stage immutable generation copy of meta/stats.json
            global_stats = aggregate_stats(corrected_stats)
            if spec.mode == "dynamic":
                all_ep_ids: np.ndarray = np.concatenate(
                    [np.full((r.length, 1), i, dtype=np.int64) for i, r in enumerate(receipts)], axis=0
                )
                all_indices: np.ndarray = np.arange(total_frames, dtype=np.int64)[:, None]
                global_stats["episode_index"] = get_feature_stats(all_ep_ids, axis=0, keepdims=False)
                global_stats["index"] = get_feature_stats(all_indices, axis=0, keepdims=False)
            stats_local = tmp_dir / STATS_PATH
            stats_local.parent.mkdir(parents=True, exist_ok=True)
            stats_local.write_text(json.dumps(serialize_dict(global_stats), indent=4), encoding="utf-8")
            stats_remote = f"{gen_dir}/stats.json"
            self._store.put_file(stats_local, stats_remote, overwrite=False, atomic=False)
            manifest_files[STATS_PATH] = stats_remote

            # 2. Build and stage immutable generation copy of meta/tasks.parquet
            tasks_df = pd.DataFrame(
                {"task_index": list(range(len(global_tasks)))}, index=pd.Index(global_tasks)
            )
            tasks_local = tmp_dir / DEFAULT_TASKS_PATH
            tasks_local.parent.mkdir(parents=True, exist_ok=True)
            tasks_df.to_parquet(tasks_local)
            tasks_remote = f"{gen_dir}/tasks.parquet"
            self._store.put_file(tasks_local, tasks_remote, overwrite=False, atomic=False)
            manifest_files[DEFAULT_TASKS_PATH] = tasks_remote

            # 3. Build and upload meta/episodes/chunk-000/file-000.parquet (immutable)
            episodes_df = pd.DataFrame(episode_rows)
            ep_meta_rel = DEFAULT_EPISODES_PATH.format(chunk_index=0, file_index=0)
            episodes_local = tmp_dir / ep_meta_rel
            episodes_local.parent.mkdir(parents=True, exist_ok=True)
            episodes_df.to_parquet(episodes_local)
            if not self._store.exists(ep_meta_rel):
                self._store.put_file(episodes_local, ep_meta_rel, overwrite=False, atomic=False)
                manifest_files[ep_meta_rel] = ep_meta_rel
            else:
                ep_remote = f"{gen_dir}/{ep_meta_rel}"
                self._store.put_file(episodes_local, ep_remote, overwrite=False, atomic=False)
                manifest_files[ep_meta_rel] = ep_remote

            # 4. Build DatasetInfo, stage immutable copy, and atomically commit meta/commits/000000000001.json
            use_videos = any(ft.get("dtype") == "video" for ft in spec.features.values())
            info = create_empty_dataset_info(
                codebase_version="v3.0",
                fps=spec.fps,
                features=spec.features,
                use_videos=use_videos,
                robot_type=spec.robot_type,
                chunks_size=spec.chunks_size,
                video_mode=spec.video_mode if spec.video_mode == "reference" else None,
                video_root=spec.video_root,
            )
            for vk, vinfo in merged_video_info.items():
                if vk in info.features:
                    existing = info.features[vk].get("info") or {}
                    info.features[vk]["info"] = {**existing, **vinfo}
            info.total_episodes = len(receipts)
            info.total_frames = total_frames
            info.total_tasks = len(global_tasks)
            info.splits = {"train": f"0:{len(receipts)}"}

            info_local = tmp_dir / INFO_REL_PATH
            info_local.parent.mkdir(parents=True, exist_ok=True)
            info_local.write_text(json.dumps(info.to_dict(), indent=4), encoding="utf-8")
            info_remote = f"{gen_dir}/info.json"
            self._store.put_file(info_local, info_remote, overwrite=False, atomic=False)
            manifest_files[INFO_REL_PATH] = info_remote

            manifest = GoosefsCommitManifest(
                version=commit_version,
                parent_version=0,
                session_id=self._job_id,
                committed_at=time.time(),
                total_episodes=info.total_episodes,
                total_frames=info.total_frames,
                files=manifest_files,
            )
            commit_rel = commit_rel_path(commit_version)
            try:
                self._store.put_bytes_if_not_exists(manifest.to_bytes(), commit_rel)
            except FileExistsError as exc:
                with contextlib.suppress(Exception):
                    self._store.delete(gen_dir, recursive=True)
                raise GoosefsCommitConflictError(
                    f"Concurrent distributed commit conflict at {self._store.root_uri}: {commit_rel} already exists."
                ) from exc

            # 5. Project standard LeRobot v3 meta/* view (meta/info.json published last)
            project_v3_metadata_view(self._store, tmp_dir, manifest)

        if cleanup_staging:
            self._store.delete(self.staging_prefix, recursive=True)

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        logger.info(
            "Committed GooseFS distributed job=%s mode=%s episodes=%d frames=%d elapsed_ms=%.1f",
            self._job_id,
            spec.mode,
            info.total_episodes,
            info.total_frames,
            elapsed_ms,
        )
        return info
