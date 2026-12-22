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
"""Private writer component for LeRobotDataset. Handles sequential recording (episode buffer, ParquetWriter, image writer, video encoding)."""

from __future__ import annotations

import concurrent.futures
import contextlib
import io
import logging
import multiprocessing
import shutil
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import av
import datasets
import numpy as np
import pandas as pd
import PIL.Image
import pyarrow.parquet as pq
import torch

from lerobot.configs import (
    DepthEncoderConfig,
    RGBEncoderConfig,
    VideoEncoderConfig,
    depth_encoder_defaults,
    infer_depth_unit,
    rgb_encoder_defaults,
)
from lerobot.streaming.mp4 import Mp4Index, fetch_mp4_index, synthesize_mp4

from .compute_stats import compute_episode_stats, get_feature_stats, sample_indices
from .dataset_metadata import LeRobotDatasetMetadata
from .feature_utils import (
    get_hf_features_from_features,
    validate_episode_buffer,
    validate_frame,
)
from .goosefs_storage import (
    ExternalVideoReference,
    RemoteDatasetStore,
    RemoteShardUploader,
    create_remote_dataset_store,
)
from .image_writer import AsyncImageWriter, write_image
from .io_utils import (
    embed_images,
    get_file_size_in_mb,
    load_episodes,
    write_info,
)
from .storage import is_goosefs_uri
from .utils import (
    DEFAULT_DEPTH_PATH,
    DEFAULT_EPISODES_PATH,
    DEFAULT_IMAGE_PATH,
    update_chunk_file_indices,
)
from .video_utils import (
    StreamingVideoEncoder,
    concatenate_video_files,
    encode_video_frames,
    get_video_duration_in_s,
)

logger = logging.getLogger(__name__)


def _encode_video_worker(
    video_key: str,
    episode_index: int,
    root: Path,
    fps: int,
    video_encoder: VideoEncoderConfig | None = None,
    encoder_threads: int | None = None,
) -> Path:
    temp_path = Path(tempfile.mkdtemp(dir=root)) / f"{video_key}_{episode_index:03d}.mp4"
    path_template = (
        DEFAULT_DEPTH_PATH
        if video_encoder is not None and isinstance(video_encoder, DepthEncoderConfig)
        else DEFAULT_IMAGE_PATH
    )
    fpath = path_template.format(image_key=video_key, episode_index=episode_index, frame_index=0)
    img_dir = (root / fpath).parent
    encode_video_frames(
        img_dir,
        temp_path,
        fps,
        video_encoder=video_encoder,
        encoder_threads=encoder_threads,
        overwrite=True,
    )
    shutil.rmtree(img_dir)
    return temp_path


class DatasetWriter:
    """Encapsulates write-side state and methods for LeRobotDataset.

    Owns: episode_buffer, image_writer, _pq_writer (ParquetWriter), _latest_episode,
    _current_file_start_frame, _streaming_encoder, _episodes_since_last_encoding, _recorded_frames.
    """

    def __init__(
        self,
        meta: LeRobotDatasetMetadata,
        root: Path,
        rgb_encoder: RGBEncoderConfig | None,
        depth_encoder: DepthEncoderConfig | None,
        encoder_threads: int | None,
        batch_encoding_size: int,
        streaming_encoder: StreamingVideoEncoder | None = None,
        initial_frames: int = 0,
        *,
        tolerance_s: float = 1e-4,
        storage_options: dict[str, str] | None = None,
        _video_root_store: RemoteDatasetStore | None = None,
    ):
        """Initialize the writer with metadata, codec, and encoder config."""
        self._meta = meta
        self._root = root
        self._rgb_encoder = rgb_encoder or rgb_encoder_defaults()
        self._depth_encoder = depth_encoder or depth_encoder_defaults()
        self._encoder_threads = encoder_threads
        self._batch_encoding_size = batch_encoding_size
        self._streaming_encoder = streaming_encoder
        self._tolerance_s = tolerance_s
        self._storage_options = dict(storage_options) if storage_options else None

        # Writer state
        self.image_writer: AsyncImageWriter | None = None
        self.episode_buffer: dict = self._create_episode_buffer()
        self._pq_writer: pq.ParquetWriter | None = None
        self._latest_episode: dict | None = None
        self._current_file_start_frame: int | None = None
        self._episodes_since_last_encoding: int = 0
        self._recorded_frames: int = initial_frames
        self._finalized = False

        # Remote GooseFS shard upload state
        self._uploader: RemoteShardUploader | None = (
            RemoteShardUploader(meta._remote_store, delete_after_upload=not meta._keep_staging)
            if meta._remote_store is not None
            else None
        )
        self._active_data_file: tuple[Path, str] | None = None
        self._active_video_files: dict[str, tuple[Path, str]] = {}
        self._last_encoded_video: dict[str, tuple[int, int, float]] = {}
        self._force_new_video_keys: set[str] = set()
        self._episodes_since_meta_sync: int = 0
        # Uploaded GooseFS MP4s are immutable. Resume must open a new video shard
        # instead of concatenating onto a committed file that keep_staging restored.
        if (
            meta._remote_store is not None
            and meta.episodes is not None
            and len(meta.episodes) > 0
            and meta.video_keys
            and not meta.is_reference_video_mode
        ):
            self._force_new_video_keys.update(meta.video_keys)

        # Reference-mode MP4 index cache and optional remote video_root store
        self._mp4_index_cache: dict[str, Mp4Index] = {}
        self._video_root_store: RemoteDatasetStore | None = _video_root_store
        self._owns_video_root_store: bool = False

    def _create_episode_buffer(self, episode_index: int | None = None) -> dict:
        current_ep_idx = self._meta.total_episodes if episode_index is None else episode_index
        ep_buffer: dict = {}
        ep_buffer["size"] = 0
        ep_buffer["task"] = []
        for key in self._meta.features:
            ep_buffer[key] = current_ep_idx if key == "episode_index" else []
        return ep_buffer

    def _get_image_file_path(self, episode_index: int, image_key: str, frame_index: int) -> Path:
        path_template = DEFAULT_DEPTH_PATH if image_key in self._meta.depth_keys else DEFAULT_IMAGE_PATH
        fpath = path_template.format(
            image_key=image_key, episode_index=episode_index, frame_index=frame_index
        )
        return self._root / fpath

    def _get_image_file_dir(self, episode_index: int, image_key: str) -> Path:
        return self._get_image_file_path(episode_index, image_key, frame_index=0).parent

    def _get_episode_buffer_index(self) -> int:
        episode_index = self.episode_buffer["episode_index"]
        # episode_index is `int` when freshly created, but becomes `np.ndarray` after
        # save_episode() mutates the buffer. Handle both types here.
        if isinstance(episode_index, np.ndarray):
            episode_index = episode_index.item() if episode_index.size == 1 else episode_index[0]
        return int(episode_index)

    def _delete_camera_frame_dirs(self, camera_keys: list[str]) -> None:
        if self.image_writer is not None:
            self._wait_image_writer()
        episode_index = self._get_episode_buffer_index()
        for camera_key in camera_keys:
            img_dir = self._get_image_file_dir(episode_index, camera_key)
            if img_dir.is_dir():
                shutil.rmtree(img_dir)

    def _save_image(
        self, image: torch.Tensor | np.ndarray | PIL.Image.Image, fpath: Path, compress_level: int = 1
    ) -> None:
        if self.image_writer is None:
            if isinstance(image, torch.Tensor):
                image = image.cpu().numpy()
            write_image(image, fpath, compress_level=compress_level)
        else:
            self.image_writer.save_image(image=image, fpath=fpath, compress_level=compress_level)

    def add_frame(self, frame: dict) -> None:
        """
        Add a single frame to the current episode buffer.

        Apart from images written to a temporary directory, nothing is written to disk
        until ``save_episode()`` is called.

        The caller must provide all user-defined features plus ``"task"``, and must
        not provide ``"timestamp"`` or ``"frame_index"``; those are computed
        automatically.
        """
        # Convert torch to numpy if needed
        for name in frame:
            if isinstance(frame[name], torch.Tensor):
                frame[name] = frame[name].numpy()

        validate_frame(frame, self._meta.features, skip_video_keys=self._meta.is_reference_video_mode)

        if self.episode_buffer is None:
            self.episode_buffer = self._create_episode_buffer()

        # Automatically add frame_index and timestamp to episode buffer
        frame_index = self.episode_buffer["size"]
        timestamp = frame_index / self._meta.fps
        self.episode_buffer["frame_index"].append(frame_index)
        self.episode_buffer["timestamp"].append(timestamp)
        self.episode_buffer["task"].append(frame.pop("task"))

        # Record each depth feature's input unit once, inferred from the first frame's dtype.
        if frame_index == 0:
            for depth_key in self._meta.depth_keys:
                if depth_key not in frame:
                    continue
                info = self._meta.features[depth_key].setdefault("info", {})
                if info.get("depth_unit") is None:
                    info["depth_unit"] = infer_depth_unit(np.asarray(frame[depth_key]).dtype)

        # Start streaming encoder on first frame of episode
        if frame_index == 0 and self._streaming_encoder is not None:
            self._streaming_encoder.start_episode(
                video_keys=list(self._meta.video_keys),
                depth_video_keys=list(self._meta.depth_keys),
                temp_dir=self._root,
            )

        # Add frame features to episode_buffer
        for key in frame:
            if key not in self._meta.features:
                raise ValueError(
                    f"An element of the frame is not in the features. '{key}' not in '{self._meta.features.keys()}'."
                )

            if self._meta.features[key]["dtype"] == "video" and self._streaming_encoder is not None:
                self._streaming_encoder.feed_frame(key, frame[key])
                self.episode_buffer[key].append(None)
            elif self._meta.features[key]["dtype"] in ["image", "video"]:
                img_path = self._get_image_file_path(
                    episode_index=self.episode_buffer["episode_index"], image_key=key, frame_index=frame_index
                )
                if frame_index == 0:
                    img_path.parent.mkdir(parents=True, exist_ok=True)
                compress_level = 1 if self._meta.features[key]["dtype"] == "video" else 6
                self._save_image(frame[key], img_path, compress_level)
                self.episode_buffer[key].append(str(img_path))
            else:
                self.episode_buffer[key].append(frame[key])

        self.episode_buffer["size"] += 1

    def _on_shard_sealed(
        self,
        local_path: Path,
        rel_path: str,
        *,
        overwrite: bool = False,
        delete_local: bool | None = None,
    ) -> None:
        """Enqueue a sealed local shard for background upload when writing to GooseFS."""
        if self._uploader is None:
            return
        self._uploader.submit(
            local_path, rel_path, overwrite=overwrite, atomic=False, delete_local=delete_local
        )

    def _get_reference_video_reader(self) -> tuple[Any, Any]:
        """Return ``(stat_size_fn, read_range_fn)`` for the configured ``video_root``."""
        video_root = self._meta.video_root
        if not video_root:
            raise ValueError("video_mode='reference' requires a non-empty video_root.")
        if is_goosefs_uri(video_root):
            if self._video_root_store is None:
                self._video_root_store = create_remote_dataset_store(
                    video_root, storage_options=self._storage_options
                )
                self._owns_video_root_store = True
            store = self._video_root_store
            return store.stat_size, store.read_range

        local_root = Path(video_root).expanduser()

        def _local_stat_size(rel_path: str) -> int:
            full = local_root / rel_path
            if not full.is_file():
                raise FileNotFoundError(f"Reference video not found: {full}")
            return full.stat().st_size

        def _local_read_range(rel_path: str, offset: int, length: int) -> bytes:
            full = local_root / rel_path
            with full.open("rb") as fh:
                fh.seek(offset)
                return fh.read(length)

        return _local_stat_size, _local_read_range

    def _validate_and_index_reference_videos(
        self,
        video_refs: Mapping[str, ExternalVideoReference],
        episode_length: int,
        *,
        compute_video_stats: bool = True,
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """Validate all camera ``ExternalVideoReference`` entries via byte-range MP4 index probes."""
        expected_keys = set(self._meta.video_keys)
        provided_keys = set(video_refs.keys())
        if provided_keys != expected_keys:
            missing = sorted(expected_keys - provided_keys)
            extra = sorted(provided_keys - expected_keys)
            raise ValueError(
                f"video_refs keys must match dataset video_keys exactly. Missing={missing}, extra={extra}."
            )

        stat_size_fn, read_range_fn = self._get_reference_video_reader()
        fps = self._meta.fps
        tol = self._tolerance_s
        ep_metadata: dict[str, Any] = {}
        video_stats: dict[str, dict[str, Any]] = {}

        for video_key in self._meta.video_keys:
            ref = video_refs[video_key]
            if not isinstance(ref, ExternalVideoReference):
                raise TypeError(
                    f"video_refs[{video_key!r}] must be an ExternalVideoReference, got {type(ref).__name__}"
                )

            index = self._mp4_index_cache.get(ref.source_path)
            if index is None:
                file_size = stat_size_fn(ref.source_path)
                index = fetch_mp4_index(ref.source_path, read_range_fn, file_size=file_size)
                self._mp4_index_cache[ref.source_path] = index

            pts = np.sort(index.sample_pts)
            if len(pts) == 0:
                raise ValueError(f"Reference video {ref.source_path!r} contains no video samples.")

            # Zero-based constant-FPS timeline check
            expected_pts = np.arange(len(pts), dtype=np.float64) / float(fps)
            if not np.allclose(pts, expected_pts, atol=tol, rtol=0.0):
                raise ValueError(
                    f"Reference video {ref.source_path!r} violates zero-based constant FPS ({fps} fps) requirement."
                )

            # Resolution check (supports both (H, W, C) and (C, H, W) feature shapes)
            shape = tuple(self._meta.features[video_key]["shape"])
            names = self._meta.features[video_key].get("names") or []
            if len(shape) == 3:
                if names and "height" in names and "width" in names:
                    exp_h = int(shape[names.index("height")])
                    exp_w = int(shape[names.index("width")])
                elif shape[0] in (1, 3, 4) and shape[2] not in (1, 3, 4):
                    exp_h, exp_w = int(shape[1]), int(shape[2])
                else:
                    exp_h, exp_w = int(shape[0]), int(shape[1])
                if (index.height, index.width) != (exp_h, exp_w):
                    raise ValueError(
                        f"Reference video {ref.source_path!r} resolution ({index.height}x{index.width}) "
                        f"does not match feature {video_key!r} shape {shape}."
                    )

            # Timestamp alignment & interval coverage check for [from_timestamp, to_timestamp)
            video_duration = float(len(pts)) / float(fps)
            nearest_start_err = float(np.min(np.abs(pts - ref.from_timestamp)))
            if nearest_start_err > tol:
                raise ValueError(
                    f"Reference video {ref.source_path!r} from_timestamp={ref.from_timestamp} is not aligned "
                    f"to frame timeline (nearest frame error={nearest_start_err:.6f}s > tolerance={tol}s)."
                )
            if ref.to_timestamp > video_duration + tol:
                raise ValueError(
                    f"Reference video {ref.source_path!r} to_timestamp={ref.to_timestamp} exceeds "
                    f"video duration {video_duration:.6f}s."
                )
            min_span = (episode_length - 1) / float(fps) - tol if episode_length > 1 else 0.0
            if (ref.to_timestamp - ref.from_timestamp) < min_span:
                raise ValueError(
                    f"Reference video {ref.source_path!r} interval [{ref.from_timestamp}, {ref.to_timestamp}) "
                    f"is too short for episode_length={episode_length} at {fps} fps."
                )

            if compute_video_stats:
                video_stats[video_key] = self._compute_reference_video_stats(
                    index, ref, episode_length, read_range_fn
                )

            ep_metadata[f"videos/{video_key}/source_path"] = ref.source_path
            ep_metadata[f"videos/{video_key}/from_timestamp"] = float(ref.from_timestamp)
            ep_metadata[f"videos/{video_key}/to_timestamp"] = float(ref.to_timestamp)

        return ep_metadata, video_stats

    def _compute_reference_video_stats(
        self,
        index: Mp4Index,
        ref: ExternalVideoReference,
        episode_length: int,
        read_range_fn: Any,
    ) -> dict[str, Any]:
        """Sample representative frames via byte-range GOP synthesis and compute RGB image stats."""
        sampled_frame_indices = sample_indices(episode_length)
        fps = float(self._meta.fps)
        target_timestamps = [ref.from_timestamp + i / fps for i in sampled_frame_indices]

        decoded_frames: list[np.ndarray] = []
        for ts in target_timestamps:
            sample_slice = index.sample_slice(ts, ts)
            payload = read_range_fn(ref.source_path, sample_slice.byte_offset, sample_slice.byte_length)
            mp4_bytes = synthesize_mp4(index, sample_slice, payload)
            with av.open(io.BytesIO(mp4_bytes), mode="r") as container:
                best_frame: np.ndarray | None = None
                best_err = float("inf")
                for frame in container.decode(video=0):
                    if frame.pts is None or frame.time_base is None:
                        continue
                    frame_ts = float(frame.pts * frame.time_base)
                    err = abs(frame_ts - (ts - sample_slice.source_start_pts))
                    if err < best_err:
                        best_err = err
                        best_frame = frame.to_ndarray(format="rgb24")
                if best_frame is not None:
                    decoded_frames.append(best_frame)

        if not decoded_frames:
            raise RuntimeError(
                f"Failed to decode any sampled frame from reference video {ref.source_path!r} "
                f"in [{ref.from_timestamp}, {ref.to_timestamp})."
            )

        # Normalize to [0, 1] float32 in (N, C, H, W) layout and squeeze batch axis matching compute_episode_stats
        arr = np.stack(decoded_frames, axis=0).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        stats = get_feature_stats(arr, axis=(0, 2, 3), keepdims=True)
        stats["count"] = np.array([episode_length])
        return {k: v if k == "count" else np.squeeze(v, axis=0) for k, v in stats.items()}

    def _maybe_checkpoint_remote_metadata(self) -> None:
        """Optionally flush/roll active Parquet writers and publish a consistent remote metadata checkpoint."""
        store = self._meta._remote_store
        if store is None or self._uploader is None:
            return
        interval = store.config.meta_sync_interval
        if interval <= 0:
            return
        # Wait until pending batch video encoding finishes so metadata is consistent.
        if self._episodes_since_last_encoding > 0:
            return
        self._episodes_since_meta_sync += 1
        if self._episodes_since_meta_sync < interval:
            return

        # Seal current data Parquet file so remote never sees a half-open parquet without footer.
        if self._pq_writer is not None:
            self.close_writer()
            if self._active_data_file is not None:
                local_path, rel_path = self._active_data_file
                self._on_shard_sealed(local_path, rel_path)
                self._active_data_file = None
            # Force next episode to open a new data shard instead of overwriting this sealed shard.
            self._force_new_data_shard = True

        # Seal video shards once. Later episodes roll to a new file so a committed MP4 is never overwritten.
        for video_key, (local_vid, rel_vid) in list(self._active_video_files.items()):
            if local_vid.is_file():
                self._on_shard_sealed(
                    local_vid,
                    rel_vid,
                    overwrite=False,
                    delete_local=not self._meta._keep_staging,
                )
            self._force_new_video_keys.add(video_key)
        self._active_video_files.clear()

        # Close active meta/episodes writer so its Parquet footer is written cleanly before upload.
        self._meta._close_writer()
        self._uploader.wait_all(shutdown=False)
        self._meta.sync_to_remote(publish_info=True, clear_marker=False)
        self._episodes_since_meta_sync = 0

    def save_episode(
        self,
        episode_data: dict | None = None,
        parallel_encoding: bool = True,
        *,
        video_refs: Mapping[str, ExternalVideoReference] | None = None,
        compute_video_stats: bool = True,
    ) -> None:
        """Save the current episode in self.episode_buffer to disk (and GooseFS when configured)."""
        is_reference = self._meta.is_reference_video_mode
        if not is_reference and video_refs is not None:
            raise ValueError("video_refs can only be provided when video_mode='reference'.")
        if is_reference and video_refs is None and len(self._meta.video_keys) > 0:
            raise ValueError("video_mode='reference' requires passing video_refs to save_episode().")

        episode_buffer = episode_data if episode_data is not None else self.episode_buffer
        has_video_keys = len(self._meta.video_keys) > 0
        ref_meta: dict[str, Any] | None = None
        ref_stats: dict[str, dict[str, Any]] | None = None
        if is_reference and has_video_keys:
            assert video_refs is not None
            # Reject bad references before tasks, the episode buffer, or parquet rows are mutated.
            ref_meta, ref_stats = self._validate_and_index_reference_videos(
                video_refs, int(episode_buffer["size"]), compute_video_stats=compute_video_stats
            )

        validate_episode_buffer(
            episode_buffer,
            self._meta.total_episodes,
            self._meta.features,
            skip_video_keys=is_reference,
        )

        # size and task are special cases that won't be added to hf_dataset
        episode_length = episode_buffer.pop("size")
        tasks = episode_buffer.pop("task")
        episode_tasks = list(set(tasks))
        episode_index = episode_buffer["episode_index"]

        episode_buffer["index"] = np.arange(self._meta.total_frames, self._meta.total_frames + episode_length)
        episode_buffer["episode_index"] = np.full((episode_length,), episode_index)

        # Update tasks and task indices with new tasks if any
        self._meta.save_episode_tasks(episode_tasks)

        # Given tasks in natural language, find their corresponding task indices
        episode_buffer["task_index"] = np.array([self._meta.get_task_index(task) for task in tasks])

        for key, ft in self._meta.features.items():
            if key in ["index", "episode_index", "task_index"] or ft["dtype"] in ["image", "video"]:
                continue
            stacked_values = np.stack(episode_buffer[key])

            # `shape=(1,)` numeric features are serialized as `datasets.Value`, which expects scalars.
            # Normalizing to `(N,)` keeps save semantics stable across dependency versions.
            if tuple(ft["shape"]) == (1,) and ft["dtype"] != "string":
                stacked_values = stacked_values.reshape(episode_length)

            episode_buffer[key] = stacked_values

        # Wait for image writer to end, so that episode stats over images can be computed
        self._wait_image_writer()

        streaming_encoder = self._streaming_encoder if (has_video_keys and not is_reference) else None
        use_batched_encoding = self._batch_encoding_size > 1 and not is_reference

        if is_reference or streaming_encoder is not None:
            non_video_buffer = {
                k: v
                for k, v in episode_buffer.items()
                if self._meta.features.get(k, {}).get("dtype") not in ("video",)
            }
            non_video_features = {k: v for k, v in self._meta.features.items() if v["dtype"] != "video"}
            ep_stats = compute_episode_stats(non_video_buffer, non_video_features)
        else:
            ep_stats = compute_episode_stats(episode_buffer, self._meta.features)

        ep_metadata = self._save_episode_data(episode_buffer)

        if is_reference and has_video_keys:
            assert ref_meta is not None and ref_stats is not None
            ep_metadata.update(ref_meta)
            ep_stats.update(ref_stats)
        elif streaming_encoder is not None:
            streaming_results = streaming_encoder.finish_episode()
            for video_key in self._meta.video_keys:
                normalization_factor = 255.0 if video_key not in self._meta.depth_keys else 1.0
                temp_path, video_stats = streaming_results[video_key]
                if video_stats is not None:
                    ep_stats[video_key] = {
                        k: v
                        if k == "count"
                        else np.squeeze(v.reshape(1, -1, 1, 1) / normalization_factor, axis=0)
                        for k, v in video_stats.items()
                    }
                ep_metadata.update(self._save_episode_video(video_key, episode_index, temp_path=temp_path))
        elif has_video_keys and not use_batched_encoding:
            num_cameras = len(self._meta.video_keys)
            if parallel_encoding and num_cameras > 1:
                pool_kwargs: dict[str, Any] = {"max_workers": num_cameras}
                if self._uploader is not None:
                    pool_kwargs["mp_context"] = multiprocessing.get_context("spawn")
                with concurrent.futures.ProcessPoolExecutor(**pool_kwargs) as executor:
                    future_to_key = {
                        executor.submit(
                            _encode_video_worker,
                            video_key,
                            episode_index,
                            self._root,
                            self._meta.fps,
                            self._depth_encoder if video_key in self._meta.depth_keys else self._rgb_encoder,
                            self._encoder_threads,
                        ): video_key
                        for video_key in self._meta.video_keys
                    }

                    results = {}
                    for future in concurrent.futures.as_completed(future_to_key):
                        video_key = future_to_key[future]
                        try:
                            temp_path = future.result()
                            results[video_key] = temp_path
                        except Exception as exc:
                            logger.error(f"Video encoding failed for {video_key}: {exc}")
                            raise exc

                for video_key in self._meta.video_keys:
                    temp_path = results[video_key]
                    ep_metadata.update(
                        self._save_episode_video(video_key, episode_index, temp_path=temp_path)
                    )
            else:
                for video_key in self._meta.video_keys:
                    ep_metadata.update(self._save_episode_video(video_key, episode_index))

        # `meta.save_episode` need to be executed after encoding the videos
        self._meta.save_episode(episode_index, episode_length, episode_tasks, ep_stats, ep_metadata)

        if has_video_keys and use_batched_encoding:
            self._episodes_since_last_encoding += 1
            if self._episodes_since_last_encoding == self._batch_encoding_size:
                start_ep = self._meta.total_episodes - self._batch_encoding_size
                end_ep = self._meta.total_episodes
                self._batch_save_episode_video(start_ep, end_ep)
                self._episodes_since_last_encoding = 0

        self._maybe_checkpoint_remote_metadata()

        if episode_data is None:
            # Post-save cleanup deliberately does not go through clear_episode_buffer():
            # staging frames of video cameras must survive here — the (possibly batched)
            # encoder still needs them and deletes them once each video is written.
            if len(self._meta.image_keys) > 0:
                self._delete_camera_frame_dirs(self._meta.image_keys)
            self.episode_buffer = self._create_episode_buffer()

    def _batch_save_episode_video(self, start_episode: int, end_episode: int | None = None) -> None:
        """Batch save videos for multiple episodes."""
        if end_episode is None:
            end_episode = self._meta.total_episodes

        logger.info(
            f"Batch encoding {self._batch_encoding_size} videos for episodes {start_episode} to {end_episode - 1}"
        )

        # Ensure metadata buffer is flushed and loaded before patching episode parquet files.
        self._meta._close_writer()
        self._meta.episodes = load_episodes(self._root)

        chunk_idx = self._meta.episodes[start_episode]["meta/episodes/chunk_index"]
        file_idx = self._meta.episodes[start_episode]["meta/episodes/file_index"]
        rel_ep_path = DEFAULT_EPISODES_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
        episode_df_path = self._root / rel_ep_path
        episode_df = pd.read_parquet(episode_df_path)

        for ep_idx in range(start_episode, end_episode):
            logger.info(f"Encoding videos for episode {ep_idx}")

            if (
                self._meta.episodes[ep_idx]["meta/episodes/chunk_index"] != chunk_idx
                or self._meta.episodes[ep_idx]["meta/episodes/file_index"] != file_idx
            ):
                episode_df.to_parquet(episode_df_path)
                self._meta.mark_episode_meta_dirty(rel_ep_path)
                self._meta.episodes = load_episodes(self._root)

                chunk_idx = self._meta.episodes[ep_idx]["meta/episodes/chunk_index"]
                file_idx = self._meta.episodes[ep_idx]["meta/episodes/file_index"]
                rel_ep_path = DEFAULT_EPISODES_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
                episode_df_path = self._root / rel_ep_path
                episode_df = pd.read_parquet(episode_df_path)

            video_ep_metadata = {}
            for video_key in self._meta.video_keys:
                video_ep_metadata.update(self._save_episode_video(video_key, ep_idx))
            video_ep_metadata.pop("episode_index")
            row_matches = episode_df.index[episode_df["episode_index"] == ep_idx]
            row_idx = row_matches[0] if len(row_matches) > 0 else ep_idx
            video_ep_df = pd.DataFrame(video_ep_metadata, index=[row_idx]).convert_dtypes(
                dtype_backend="pyarrow"
            )

            episode_df = episode_df.combine_first(video_ep_df)
            episode_df.to_parquet(episode_df_path)
            self._meta.mark_episode_meta_dirty(rel_ep_path)
            self._meta.episodes = load_episodes(self._root)

    def _save_episode_data(self, episode_buffer: dict) -> dict:
        """Save episode data to a parquet file."""
        # Use metadata features as the authoritative schema
        hf_features = get_hf_features_from_features(self._meta.features)
        ep_dict = {key: episode_buffer[key] for key in hf_features}
        ep_dataset = datasets.Dataset.from_dict(ep_dict, features=hf_features, split="train")
        ep_dataset = embed_images(ep_dataset)
        ep_num_frames = len(ep_dataset)

        if self._latest_episode is None:
            chunk_idx, file_idx = 0, 0
            global_frame_index = 0
            self._current_file_start_frame = 0
            if self._meta.episodes is not None and len(self._meta.episodes) > 0:
                latest_ep = self._meta.episodes[-1]
                global_frame_index = latest_ep["dataset_to_index"]
                chunk_idx = latest_ep["data/chunk_index"]
                file_idx = latest_ep["data/file_index"]

                chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, self._meta.chunks_size)
                self._current_file_start_frame = global_frame_index
        else:
            latest_ep = self._latest_episode
            chunk_idx = latest_ep["data/chunk_index"]
            file_idx = latest_ep["data/file_index"]
            global_frame_index = latest_ep["index"][-1] + 1

            force_rollover = getattr(self, "_force_new_data_shard", False)
            if force_rollover:
                self._force_new_data_shard = False
                chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, self._meta.chunks_size)
                self._current_file_start_frame = global_frame_index
            else:
                latest_rel_path = self._meta.data_path.format(chunk_index=chunk_idx, file_index=file_idx)
                latest_path = self._root / latest_rel_path
                latest_size_in_mb = get_file_size_in_mb(latest_path)

                frames_in_current_file = global_frame_index - self._current_file_start_frame
                av_size_per_frame = (
                    latest_size_in_mb / frames_in_current_file if frames_in_current_file > 0 else 0
                )

                if latest_size_in_mb + av_size_per_frame * ep_num_frames >= self._meta.data_files_size_in_mb:
                    self.close_writer()
                    if self._active_data_file is not None:
                        sealed_local, sealed_rel = self._active_data_file
                        self._on_shard_sealed(sealed_local, sealed_rel)
                        self._active_data_file = None
                    chunk_idx, file_idx = update_chunk_file_indices(
                        chunk_idx, file_idx, self._meta.chunks_size
                    )
                    self._current_file_start_frame = global_frame_index

        ep_dict["data/chunk_index"] = chunk_idx
        ep_dict["data/file_index"] = file_idx

        rel_path = self._meta.data_path.format(chunk_index=chunk_idx, file_index=file_idx)
        path = self._root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._active_data_file = (path, rel_path)

        table = ep_dataset.with_format("arrow")[:]
        if not self._pq_writer:
            self._pq_writer = pq.ParquetWriter(
                path, schema=table.schema, compression="snappy", use_dictionary=True
            )
        # row_group_size >= episode length keeps one row group per episode (episode<->row-group
        # alignment) even for episodes exceeding PyArrow's default 1Mi-row split threshold.
        self._pq_writer.write_table(table, row_group_size=table.num_rows or None)

        metadata = {
            "data/chunk_index": chunk_idx,
            "data/file_index": file_idx,
            "dataset_from_index": global_frame_index,
            "dataset_to_index": global_frame_index + ep_num_frames,
        }

        self._latest_episode = {**ep_dict, **metadata}
        self._recorded_frames += ep_num_frames

        return metadata

    def _previous_encoded_video(self, video_key: str) -> tuple[int, int, float] | None:
        """Return the last encoded ``(chunk, file, to_timestamp)`` for one camera.

        In-session placements win. Committed episode rows are scanned from the end so a
        still-unencoded batch row cannot pin every camera back to file 0.
        """
        tracked = self._last_encoded_video.get(video_key)
        if tracked is not None:
            return tracked
        episodes = self._meta.episodes
        if episodes is None:
            return None
        chunk_key = f"videos/{video_key}/chunk_index"
        file_key = f"videos/{video_key}/file_index"
        to_key = f"videos/{video_key}/to_timestamp"
        for idx in range(len(episodes) - 1, -1, -1):
            ep = episodes[idx]
            if chunk_key in ep and ep[chunk_key] is not None and file_key in ep and ep[file_key] is not None:
                return (int(ep[chunk_key]), int(ep[file_key]), float(ep[to_key]))
        return None

    def _save_episode_video(
        self,
        video_key: str,
        episode_index: int,
        temp_path: Path | None = None,
    ) -> dict:
        if temp_path is None:
            ep_path = self._encode_temporary_episode_video(video_key, episode_index)
        else:
            ep_path = temp_path

        video_path_template = self._meta.video_path
        if video_path_template is None:
            raise ValueError(
                f"Dataset '{self._meta.repo_id}' has no video_path template: it stores no videos."
            )

        ep_size_in_mb = get_file_size_in_mb(ep_path)
        ep_duration_in_s = get_video_duration_in_s(ep_path)

        previous = self._previous_encoded_video(video_key)
        roll = previous is None or video_key in self._force_new_video_keys
        if previous is None:
            chunk_idx, file_idx, latest_duration_in_s = 0, 0, 0.0
        else:
            chunk_idx, file_idx, latest_duration_in_s = previous
            if roll:
                chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, self._meta.chunks_size)
                latest_duration_in_s = 0.0
            else:
                latest_rel_path = video_path_template.format(
                    video_key=video_key, chunk_index=chunk_idx, file_index=file_idx
                )
                latest_path = self._root / latest_rel_path
                needs_roll = not latest_path.is_file() or (
                    get_file_size_in_mb(latest_path) + ep_size_in_mb >= self._meta.video_files_size_in_mb
                )
                if needs_roll:
                    if latest_path.is_file():
                        prev_active = self._active_video_files.pop(video_key, None)
                        if prev_active is not None:
                            self._on_shard_sealed(prev_active[0], prev_active[1])
                        else:
                            self._on_shard_sealed(latest_path, latest_rel_path)
                    chunk_idx, file_idx = update_chunk_file_indices(
                        chunk_idx, file_idx, self._meta.chunks_size
                    )
                    latest_duration_in_s = 0.0
                    roll = True
                else:
                    concatenate_video_files([latest_path, ep_path], latest_path)
                    self._active_video_files[video_key] = (latest_path, latest_rel_path)
        if roll:
            rel_video_path = video_path_template.format(
                video_key=video_key, chunk_index=chunk_idx, file_index=file_idx
            )
            new_path = self._root / rel_video_path
            new_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(ep_path), str(new_path))
            self._active_video_files[video_key] = (new_path, rel_video_path)
            latest_duration_in_s = 0.0

        self._last_encoded_video[video_key] = (
            int(chunk_idx),
            int(file_idx),
            float(latest_duration_in_s + ep_duration_in_s),
        )
        self._force_new_video_keys.discard(video_key)

        # Remove temporary directory
        shutil.rmtree(str(ep_path.parent))

        # Update video info (only needed when first episode is encoded)
        if episode_index == 0:
            self._meta.update_video_info(
                video_key,
                video_encoder=self._depth_encoder
                if video_key in self._meta.depth_keys
                else self._rgb_encoder,
            )
            write_info(self._meta.info, self._meta.root)

        metadata = {
            "episode_index": episode_index,
            f"videos/{video_key}/chunk_index": chunk_idx,
            f"videos/{video_key}/file_index": file_idx,
            f"videos/{video_key}/from_timestamp": latest_duration_in_s,
            f"videos/{video_key}/to_timestamp": latest_duration_in_s + ep_duration_in_s,
        }
        return metadata

    def clear_episode_buffer(self, delete_images: bool = True) -> None:
        """Discard the current episode buffer and optionally delete temp camera frames.

        Args:
            delete_images: If ``True``, remove temporary camera frame directories
                written for the current episode.
        """
        # Cancel streaming encoder if active
        if self._streaming_encoder is not None:
            self._streaming_encoder.cancel_episode()

        if delete_images:
            self._delete_camera_frame_dirs(self._meta.camera_keys)

        self.episode_buffer = self._create_episode_buffer()

    def start_image_writer(self, num_processes: int = 0, num_threads: int = 4) -> None:
        """Start an :class:`AsyncImageWriter` for background image persistence.

        Args:
            num_processes: Number of subprocesses. ``0`` means threads only.
            num_threads: Number of threads per process.
        """
        if isinstance(self.image_writer, AsyncImageWriter):
            logger.warning(
                "You are starting a new AsyncImageWriter that is replacing an already existing one in the dataset."
            )

        self.image_writer = AsyncImageWriter(
            num_processes=num_processes,
            num_threads=num_threads,
        )

    def stop_image_writer(self) -> None:
        """Stop the image writer (needed before pickling the dataset for DataLoader)."""
        if self.image_writer is not None:
            self.image_writer.stop()
            self.image_writer = None

    def _wait_image_writer(self) -> None:
        """Wait for asynchronous image writer to finish."""
        if self.image_writer is not None:
            self.image_writer.wait_until_done()

    def _encode_temporary_episode_video(self, video_key: str, episode_index: int) -> Path:
        """Use ffmpeg to convert frames stored as png/tiff into mp4 videos."""
        is_depth = video_key in self._meta.depth_keys
        return _encode_video_worker(
            video_key,
            episode_index,
            self._root,
            self._meta.fps,
            self._depth_encoder if is_depth else self._rgb_encoder,
            self._encoder_threads,
        )

    def close_writer(self) -> None:
        """Close and cleanup the parquet writer if it exists."""
        if self._pq_writer is not None:
            self._pq_writer.close()
            self._pq_writer = None

    def flush_pending_videos(self) -> None:
        """Flush any pending video encoding (streaming or batch).

        For streaming encoding: closes the encoder.
        For batch encoding: encodes any remaining episodes that haven't been batch-encoded yet.
        """
        if self._streaming_encoder is not None:
            self._streaming_encoder.close()
        elif self._episodes_since_last_encoding > 0:
            start_ep = self._meta.total_episodes - self._episodes_since_last_encoding
            end_ep = self._meta.total_episodes
            logger.info(
                f"Encoding remaining {self._episodes_since_last_encoding} episodes, "
                f"from episode {start_ep} to {end_ep - 1}"
            )
            self._batch_save_episode_video(start_ep, end_ep)
            self._episodes_since_last_encoding = 0

    def cancel_pending_videos(self) -> None:
        """Cancel any in-progress streaming encoding without flushing."""
        if self._streaming_encoder is not None:
            self._streaming_encoder.cancel_episode()

    def cleanup_interrupted_episode(self, episode_index: int) -> None:
        """Remove temporary image directories for an interrupted episode."""
        for key in self._meta.camera_keys:
            img_dir = self._get_image_file_path(
                episode_index=episode_index, image_key=key, frame_index=0
            ).parent
            if img_dir.exists():
                logger.debug(
                    f"Cleaning up interrupted episode images for episode {episode_index}, camera {key}"
                )
                shutil.rmtree(img_dir)

    def finalize(self) -> None:
        """Flush all pending work, upload remaining GooseFS shards, publish metadata, and release resources.

        Idempotent — safe to call multiple times.
        """
        if getattr(self, "_finalized", False):
            return

        # If a background shard upload already failed, fail-fast without publishing meta/info.json.
        if self._uploader is not None and self._uploader.has_error:
            try:
                self._uploader.wait_all(shutdown=True)
            finally:
                if self.image_writer is not None:
                    self.image_writer.stop()
                    self.image_writer = None
                self.close_writer()
                self._meta._close_writer()

        # 1. Wait for async image writes to complete, then stop
        if self.image_writer is not None:
            self.image_writer.wait_until_done()
            self.image_writer.stop()
            self.image_writer = None
        # 2. Flush pending video encoding (streaming or batch)
        self.flush_pending_videos()
        # 3. Close own parquet writer
        self.close_writer()

        # 4. Seal and wait for all remaining data/ and videos/ shards before publishing metadata
        if self._uploader is not None:
            if self._active_data_file is not None:
                local_data, rel_data = self._active_data_file
                self._active_data_file = None
                if local_data.is_file():
                    self._on_shard_sealed(local_data, rel_data)
            for video_key in list(self._active_video_files.keys()):
                local_vid, rel_vid = self._active_video_files.pop(video_key)
                if local_vid.is_file():
                    # May have been uploaded during an earlier periodic checkpoint; allow overwrite if so.
                    allow_overwrite = (
                        self._meta._remote_store is not None
                        and self._meta._remote_store.config.meta_sync_interval > 0
                    )
                    self._on_shard_sealed(local_vid, rel_vid, overwrite=allow_overwrite)
            # Blocks until all data/video shards finish; raises immediately on failure so
            # meta/info.json is never published with missing shards.
            self._uploader.wait_all(shutdown=True)

        if self._owns_video_root_store and self._video_root_store is not None:
            self._video_root_store.close()
            self._video_root_store = None

        # 5. Finalize metadata (closes meta pq_writer, uploads meta/*, publishes meta/info.json last)
        meta_t0 = time.monotonic()
        self._meta.finalize()
        if self._uploader is not None and self._meta.remote_root is not None:
            meta_ms = (time.monotonic() - meta_t0) * 1000.0
            logger.info(
                "Finalized GooseFS dataset remote_root=%s uploaded_shards=%d uploaded_mb=%.2f meta_publish_ms=%.1f",
                self._meta.remote_root,
                self._uploader.total_uploaded_files,
                self._uploader.total_uploaded_bytes / (1024 * 1024),
                meta_ms,
            )
        self._finalized = True

    def __del__(self):
        """Safety net: release resources on garbage collection; never auto-publish remote GooseFS metadata."""
        # During interpreter shutdown, referenced objects may already be collected.
        with contextlib.suppress(Exception):
            if getattr(self, "_uploader", None) is not None:
                if self.image_writer is not None:
                    self.image_writer.stop()
                    self.image_writer = None
                self.close_writer()
                self._uploader.cancel_all()
                if getattr(self, "_owns_video_root_store", False) and self._video_root_store is not None:
                    self._video_root_store.close()
                if not getattr(self, "_finalized", False):
                    logger.warning(
                        "DatasetWriter for GooseFS target %s was garbage-collected without calling "
                        "finalize(); remote meta/info.json was NOT published.",
                        self._meta.remote_root,
                    )
            else:
                self.finalize()
