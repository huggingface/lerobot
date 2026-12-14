#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

"""
This script will help you convert any LeRobot dataset already pushed to the hub from codebase version 2.1 to
3.0. It will:

- Generate per-episodes stats and writes them in `episodes_stats.jsonl`
- Check consistency between these new stats and the old ones.
- Remove the deprecated `stats.json`.
- Update codebase_version in `info.json`.
- Push this new version to the hub on the 'main' branch and tags it with "v3.0".

Usage:

Convert a dataset from the hub:
```bash
python src/lerobot/scripts/convert_dataset_v21_to_v30.py \
    --repo-id=lerobot/pusht
```

Convert a local dataset (works in place):
```bash
python src/lerobot/scripts/convert_dataset_v21_to_v30.py \
    --repo-id=lerobot/pusht \
    --root=/path/to/local/dataset/directory \
    --push-to-hub=false

N.B. Path semantics (v2): --root is the exact dataset folder containing
meta/, data/, videos/. When omitted, defaults to $HF_LEROBOT_HOME/{repo_id}.
```

"""

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any

from lerobot.utils.import_utils import require_package

require_package("jsonlines", extra="dataset")

import jsonlines
import pandas as pd
import pyarrow as pa
import tqdm
from datasets import Dataset, Features, Image
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import RevisionNotFoundError
from requests import HTTPError

from lerobot.datasets import CODEBASE_VERSION, LeRobotDataset, aggregate_stats
from lerobot.datasets.io_utils import (
    cast_stats_to_numpy,
    get_file_size_in_mb,
    get_parquet_file_size_in_mb,
    get_parquet_num_frames,
    load_info,
    write_episodes,
    write_info,
    write_stats,
    write_tasks,
)
from lerobot.datasets.utils import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATA_FILE_SIZE_IN_MB,
    DEFAULT_DATA_PATH,
    DEFAULT_VIDEO_FILE_SIZE_IN_MB,
    DEFAULT_VIDEO_PATH,
    INFO_PATH,
    LEGACY_EPISODES_PATH,
    LEGACY_EPISODES_STATS_PATH,
    LEGACY_TASKS_PATH,
    DatasetInfo,
    update_chunk_file_indices,
)
from lerobot.datasets.video_utils import concatenate_video_files, get_video_duration_in_s
from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot.utils.io_utils import load_json
from lerobot.utils.utils import flatten_dict, init_logging

logger = logging.getLogger(__name__)

V21 = "v2.1"
V30 = "v3.0"

"""
-------------------------
OLD
data/chunk-000/episode_000000.parquet

NEW
data/chunk-000/file_000.parquet
-------------------------
OLD
videos/chunk-000/CAMERA/episode_000000.mp4

NEW
videos/CAMERA/chunk-000/file_000.mp4
-------------------------
OLD
episodes.jsonl
{"episode_index": 1, "tasks": ["Put the blue block in the green bowl"], "length": 266}

NEW
meta/episodes/chunk-000/file_000.parquet
episode_index | video_chunk_index | video_file_index | data_chunk_index | data_file_index | tasks | length
-------------------------
OLD
tasks.jsonl
{"task_index": 1, "task": "Put the blue block in the green bowl"}

NEW
meta/tasks.parquet
task_index | task
-------------------------
OLD
episodes_stats.jsonl
{"episode_index": 1, "stats": {"feature_name": {"min": ..., "max": ..., "mean": ..., "std": ..., "count": ...}}}

NEW
meta/episodes/chunk-000/file_000.parquet
episode_index | feature_name/min | feature_name/max | feature_name/mean | feature_name/std | feature_name/count
-------------------------
UPDATE
meta/info.json
-------------------------
"""


def load_jsonlines(fpath: Path) -> list[Any]:
    with jsonlines.open(fpath, "r") as reader:
        return list(reader)


def legacy_load_episodes(local_dir: Path) -> dict:
    episodes = load_jsonlines(local_dir / LEGACY_EPISODES_PATH)
    return {item["episode_index"]: item for item in sorted(episodes, key=lambda x: x["episode_index"])}


def legacy_load_episodes_stats(local_dir: Path) -> dict:
    episodes_stats = load_jsonlines(local_dir / LEGACY_EPISODES_STATS_PATH)
    return {
        item["episode_index"]: cast_stats_to_numpy(item["stats"])
        for item in sorted(episodes_stats, key=lambda x: x["episode_index"])
    }


def legacy_load_tasks(local_dir: Path) -> tuple[dict[int, str], dict[str, int]]:
    task_items = load_jsonlines(local_dir / LEGACY_TASKS_PATH)
    tasks = {item["task_index"]: item["task"] for item in sorted(task_items, key=lambda x: x["task_index"])}
    task_to_task_index = {task: task_index for task_index, task in tasks.items()}
    return tasks, task_to_task_index


def validate_local_dataset_version(local_path: Path) -> None:
    """Validate that the local dataset has the expected v2.1 version."""
    info = load_info(local_path)
    dataset_version = info.codebase_version or "unknown"
    if dataset_version != V21:
        raise ValueError(
            f"Local dataset has codebase version '{dataset_version}', expected '{V21}'. "
            f"This script is specifically for converting v2.1 datasets to v3.0."
        )


def convert_tasks(root, new_root):
    logging.info(f"Converting tasks from {root} to {new_root}")
    tasks, _ = legacy_load_tasks(root)
    task_indices = tasks.keys()
    task_strings = tasks.values()
    df_tasks = pd.DataFrame({"task_index": task_indices}, index=pd.Index(task_strings, name="task"))
    write_tasks(df_tasks, new_root)


def concat_data_files(paths_to_cat, new_root, chunk_idx, file_idx, image_keys):
    # TODO(rcadene): to save RAM use Dataset.from_parquet(file) and concatenate_datasets
    dataframes = [pd.read_parquet(file) for file in paths_to_cat]
    # Concatenate all DataFrames along rows
    concatenated_df = pd.concat(dataframes, ignore_index=True)

    path = new_root / DEFAULT_DATA_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
    path.parent.mkdir(parents=True, exist_ok=True)

    if len(image_keys) > 0:
        schema = pa.Schema.from_pandas(concatenated_df)
        features = Features.from_arrow_schema(schema)
        for key in image_keys:
            features[key] = Image()
        schema = features.arrow_schema
    else:
        schema = None

    concatenated_df.to_parquet(path, index=False, schema=schema)


def convert_data(
    root: Path, new_root: Path, data_file_size_in_mb: int, start: int = 0, end: int | None = None
) -> list[dict[str, Any]]:
    data_dir = root / "data"
    ep_paths = sorted(data_dir.glob("*/*.parquet"))[start:end]

    image_keys = get_image_keys(root)

    chunk_idx = 0
    file_idx = 0
    size_in_mb = 0.0
    num_frames = 0
    paths_to_cat: list[Path] = []
    episodes_metadata: list[dict[str, Any]] = []

    logging.info(f"Converting data files from {len(ep_paths)} episodes")

    for ep_idx, ep_path in enumerate(tqdm.tqdm(ep_paths, desc="convert data files")):
        ep_size_in_mb = get_parquet_file_size_in_mb(ep_path)
        ep_num_frames = get_parquet_num_frames(ep_path)

        # Check if we need to start a new file BEFORE creating metadata
        if size_in_mb + ep_size_in_mb >= data_file_size_in_mb and len(paths_to_cat) > 0:
            # Write the accumulated data files
            concat_data_files(paths_to_cat, new_root, chunk_idx, file_idx, image_keys)

            # Move to next file
            chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, DEFAULT_CHUNK_SIZE)

            # Reset for the next file
            size_in_mb = 0.0
            paths_to_cat = []

        # Now create metadata with correct chunk/file indices
        ep_metadata = {
            "episode_index": start + ep_idx,
            "data/chunk_index": chunk_idx,
            "data/file_index": file_idx,
            "dataset_from_index": num_frames,
            "dataset_to_index": num_frames + ep_num_frames,
        }
        size_in_mb += ep_size_in_mb
        num_frames += ep_num_frames
        episodes_metadata.append(ep_metadata)
        paths_to_cat.append(ep_path)

    # Write remaining data if any
    if paths_to_cat:
        concat_data_files(paths_to_cat, new_root, chunk_idx, file_idx, image_keys)

    return episodes_metadata


def get_video_keys(root):
    info = load_info(root)
    features = info.features
    video_keys = [key for key, ft in features.items() if ft["dtype"] == "video"]
    return video_keys


def get_image_keys(root):
    info = load_info(root)
    features = info.features
    image_keys = [key for key, ft in features.items() if ft["dtype"] == "image"]
    return image_keys


def convert_videos(
    root: Path, new_root: Path, video_file_size_in_mb: int, start: int = 0, end: int | None = None
):
    logging.info(f"Converting videos from {root} to {new_root}")

    video_keys = get_video_keys(root)
    if len(video_keys) == 0:
        return None

    video_keys = sorted(video_keys)

    eps_metadata_per_cam = []
    for camera in video_keys:
        eps_metadata = convert_videos_of_camera(
            root, new_root, camera, video_file_size_in_mb, start=start, end=end
        )
        eps_metadata_per_cam.append(eps_metadata)

    num_eps_per_cam = [len(eps_cam_map) for eps_cam_map in eps_metadata_per_cam]
    if len(set(num_eps_per_cam)) != 1:
        raise ValueError(f"All cams dont have same number of episodes ({num_eps_per_cam}).")

    episodes_metadata = []
    num_cameras = len(video_keys)
    num_episodes = num_eps_per_cam[0]
    for ep_idx in tqdm.tqdm(range(num_episodes), desc="convert videos"):
        # Sanity check
        ep_ids = [eps_metadata_per_cam[cam_idx][ep_idx]["episode_index"] for cam_idx in range(num_cameras)]
        ep_ids += [start + ep_idx]
        if len(set(ep_ids)) != 1:
            raise ValueError(f"All episode indices need to match ({ep_ids}).")

        ep_dict = {}
        for cam_idx in range(num_cameras):
            ep_dict.update(eps_metadata_per_cam[cam_idx][ep_idx])
        episodes_metadata.append(ep_dict)

    return episodes_metadata


def convert_videos_of_camera(
    root: Path,
    new_root: Path,
    video_key: str,
    video_file_size_in_mb: int,
    start: int = 0,
    end: int | None = None,
) -> list[dict[str, Any]]:
    # Access old paths to mp4
    videos_dir = root / "videos"
    ep_paths = sorted(videos_dir.glob(f"*/{video_key}/*.mp4"))[start:end]

    ep_idx = start
    chunk_idx = 0
    file_idx = 0
    size_in_mb = 0.0
    duration_in_s = 0.0
    paths_to_cat: list[Path] = []
    episodes_metadata: list[dict[str, Any]] = []

    for ep_path in tqdm.tqdm(ep_paths, desc=f"convert videos of {video_key}"):
        ep_size_in_mb = get_file_size_in_mb(ep_path)
        ep_duration_in_s = get_video_duration_in_s(ep_path)

        # Check if adding this episode would exceed the limit
        if size_in_mb + ep_size_in_mb >= video_file_size_in_mb and len(paths_to_cat) > 0:
            # Size limit would be exceeded, save current accumulation WITHOUT this episode
            concatenate_video_files(
                paths_to_cat,
                new_root
                / DEFAULT_VIDEO_PATH.format(video_key=video_key, chunk_index=chunk_idx, file_index=file_idx),
            )

            # Update episodes metadata for the file we just saved
            for i, _ in enumerate(paths_to_cat):
                past_ep_idx = ep_idx - start - len(paths_to_cat) + i
                episodes_metadata[past_ep_idx][f"videos/{video_key}/chunk_index"] = chunk_idx
                episodes_metadata[past_ep_idx][f"videos/{video_key}/file_index"] = file_idx

            # Move to next file and start fresh with current episode
            chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, DEFAULT_CHUNK_SIZE)
            size_in_mb = 0.0
            duration_in_s = 0.0
            paths_to_cat = []

        # Add current episode metadata
        ep_metadata = {
            "episode_index": ep_idx,
            f"videos/{video_key}/chunk_index": chunk_idx,  # Will be updated when file is saved
            f"videos/{video_key}/file_index": file_idx,  # Will be updated when file is saved
            f"videos/{video_key}/from_timestamp": duration_in_s,
            f"videos/{video_key}/to_timestamp": duration_in_s + ep_duration_in_s,
        }
        episodes_metadata.append(ep_metadata)

        # Add current episode to accumulation
        paths_to_cat.append(ep_path)
        size_in_mb += ep_size_in_mb
        duration_in_s += ep_duration_in_s
        ep_idx += 1

    # Write remaining videos if any
    if paths_to_cat:
        concatenate_video_files(
            paths_to_cat,
            new_root
            / DEFAULT_VIDEO_PATH.format(video_key=video_key, chunk_index=chunk_idx, file_index=file_idx),
        )

        # Update episodes metadata for the final file
        for i, _ in enumerate(paths_to_cat):
            past_ep_idx = ep_idx - start - len(paths_to_cat) + i
            episodes_metadata[past_ep_idx][f"videos/{video_key}/chunk_index"] = chunk_idx
            episodes_metadata[past_ep_idx][f"videos/{video_key}/file_index"] = file_idx

    return episodes_metadata


def generate_episode_metadata_dict(
    episodes_legacy_metadata, episodes_metadata, episodes_stats, episodes_videos=None
):
    num_episodes = len(episodes_metadata)
    episodes_legacy_metadata_vals = list(episodes_legacy_metadata.values())
    episodes_stats_vals = list(episodes_stats.values())
    episodes_stats_keys = list(episodes_stats.keys())

    for i in range(num_episodes):
        ep_legacy_metadata = episodes_legacy_metadata_vals[i]
        ep_metadata = episodes_metadata[i]
        ep_stats = episodes_stats_vals[i]

        ep_ids_set = {
            ep_legacy_metadata["episode_index"],
            ep_metadata["episode_index"],
            episodes_stats_keys[i],
        }

        if episodes_videos is None:
            ep_video = {}
        else:
            ep_video = episodes_videos[i]
            ep_ids_set.add(ep_video["episode_index"])

        if len(ep_ids_set) != 1:
            raise ValueError(f"Number of episodes is not the same ({ep_ids_set}).")

        ep_dict = {**ep_metadata, **ep_video, **ep_legacy_metadata, **flatten_dict({"stats": ep_stats})}
        ep_dict["meta/episodes/chunk_index"] = 0
        ep_dict["meta/episodes/file_index"] = 0
        yield ep_dict


def convert_episodes_metadata(
    root, new_root, episodes_metadata, episodes_video_metadata=None, start=0, end=None
):
    logging.info(f"Converting episodes metadata from {root} to {new_root}")

    episodes_legacy_metadata = legacy_load_episodes(root)
    episodes_stats = legacy_load_episodes_stats(root)
    if start or end is not None:
        end = len(episodes_legacy_metadata) if end is None else end
        episodes_legacy_metadata = {
            episode_index: item
            for episode_index, item in episodes_legacy_metadata.items()
            if start <= episode_index < end
        }
        episodes_stats = {
            episode_index: item
            for episode_index, item in episodes_stats.items()
            if start <= episode_index < end
        }

    num_eps_set = {len(episodes_legacy_metadata), len(episodes_metadata)}
    if episodes_video_metadata is not None:
        num_eps_set.add(len(episodes_video_metadata))

    if len(num_eps_set) != 1:
        raise ValueError(f"Number of episodes is not the same ({num_eps_set}).")

    ds_episodes = Dataset.from_generator(
        lambda: generate_episode_metadata_dict(
            episodes_legacy_metadata, episodes_metadata, episodes_stats, episodes_video_metadata
        )
    )
    write_episodes(ds_episodes, new_root)

    stats = aggregate_stats(list(episodes_stats.values()))
    write_stats(stats, new_root)


def convert_info(root, new_root, data_file_size_in_mb, video_file_size_in_mb):
    # Load as raw dict to remove legacy v2.1 fields before constructing DatasetInfo.
    info = load_json(root / INFO_PATH)
    info["codebase_version"] = V30
    del info["total_chunks"]
    del info["total_videos"]
    info["data_files_size_in_mb"] = data_file_size_in_mb
    info["video_files_size_in_mb"] = video_file_size_in_mb
    info["data_path"] = DEFAULT_DATA_PATH
    info["video_path"] = DEFAULT_VIDEO_PATH if info["video_path"] is not None else None
    info["fps"] = int(info["fps"])
    logging.info(f"Converting info from {root} to {new_root}")
    for key in info["features"]:
        if info["features"][key]["dtype"] == "video":
            # already has fps in video_info
            continue
        info["features"][key]["fps"] = info["fps"]
    # Convert raw dict to typed DatasetInfo before writing
    dataset_info = DatasetInfo.from_dict(info)
    write_info(dataset_info, new_root)


def convert_dataset(
    repo_id: str,
    branch: str | None = None,
    data_file_size_in_mb: int | None = None,
    video_file_size_in_mb: int | None = None,
    root: str | Path | None = None,
    push_to_hub: bool = True,
    force_conversion: bool = False,
):
    if data_file_size_in_mb is None:
        data_file_size_in_mb = DEFAULT_DATA_FILE_SIZE_IN_MB
    if video_file_size_in_mb is None:
        video_file_size_in_mb = DEFAULT_VIDEO_FILE_SIZE_IN_MB

    # First check if the dataset already has a v3.0 version
    if root is None and not force_conversion:
        try:
            logger.info("Trying to download v3.0 version of the dataset from the hub...")
            snapshot_download(repo_id, repo_type="dataset", revision=V30, local_dir=HF_LEROBOT_HOME / repo_id)
            return
        except Exception:
            logger.info("Dataset does not have an uploaded v3.0 version. Continuing with conversion.")

    # Set root based on whether local dataset path is provided
    use_local_dataset = False
    root = HF_LEROBOT_HOME / repo_id if root is None else Path(root)
    if root.exists():
        validate_local_dataset_version(root)
        use_local_dataset = True
        logger.info(f"Using local dataset at {root}")

    old_root = root.parent / f"{root.name}_old"
    new_root = root.parent / f"{root.name}_v30"

    # Handle old_root cleanup if both old_root and root exist
    if old_root.is_dir() and root.is_dir():
        shutil.rmtree(str(root))
        shutil.move(str(old_root), str(root))

    if new_root.is_dir():
        shutil.rmtree(new_root)

    if not use_local_dataset:
        snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=V21,
            local_dir=root,
        )

    convert_info(root, new_root, data_file_size_in_mb, video_file_size_in_mb)
    convert_tasks(root, new_root)
    episodes_metadata = convert_data(root, new_root, data_file_size_in_mb)
    episodes_videos_metadata = convert_videos(root, new_root, video_file_size_in_mb)
    convert_episodes_metadata(root, new_root, episodes_metadata, episodes_videos_metadata)

    shutil.move(str(root), str(old_root))
    shutil.move(str(new_root), str(root))

    if push_to_hub:
        hub_api = HfApi()
        try:
            hub_api.delete_tag(repo_id, tag=CODEBASE_VERSION, repo_type="dataset")
        except (HTTPError, RevisionNotFoundError) as e:
            logger.warning(f"tag={CODEBASE_VERSION} probably doesn't exist. Skipping exception ({e})")
            pass
        hub_api.delete_files(
            delete_patterns=["data/chunk*/episode_*", "meta/*.jsonl", "videos/chunk*"],
            repo_id=repo_id,
            revision=branch,
            repo_type="dataset",
        )
        hub_api.create_tag(repo_id, tag=CODEBASE_VERSION, revision=branch, repo_type="dataset")

        LeRobotDataset(repo_id).push_to_hub()


SHARD_MANIFEST = "shard_manifest.json"


def _shard_dir(root: Path, shard_id: int) -> Path:
    return root.parent / f"{root.name}_v30_shard{shard_id:03d}"


def convert_dataset_shard(
    root: Path,
    shard_id: int,
    num_shards: int,
    data_file_size_in_mb: int,
    video_file_size_in_mb: int,
) -> Path:
    """Convert one contiguous episode range into a per-shard v3.0 directory.

    Each worker writes its own directory plus a manifest so that the pooling
    step can renumber the files globally without touching the workers again.
    """
    ep_paths = sorted((root / "data").glob("*/*.parquet"))
    num_episodes = len(ep_paths)
    chunk_size = (num_episodes + num_shards - 1) // num_shards
    start = shard_id * chunk_size
    end = min(num_episodes, start + chunk_size)
    if start >= num_episodes:
        raise ValueError(f"Shard {shard_id} of {num_shards} has no episodes (dataset has {num_episodes}).")

    shard_dir = _shard_dir(root, shard_id)
    if shard_dir.is_dir():
        shutil.rmtree(shard_dir)

    logging.info(f"Converting episodes [{start}, {end}) into {shard_dir}")
    episodes_metadata = convert_data(root, shard_dir, data_file_size_in_mb, start=start, end=end)
    episodes_videos_metadata = convert_videos(root, shard_dir, video_file_size_in_mb, start=start, end=end)
    convert_episodes_metadata(
        root, shard_dir, episodes_metadata, episodes_videos_metadata, start=start, end=end
    )

    video_keys = get_video_keys(root)
    manifest = {
        "shard_id": shard_id,
        "num_shards": num_shards,
        "episode_start": start,
        "episode_end": end,
        "data_files": [
            str(p.relative_to(shard_dir)) for p in sorted((shard_dir / "data").glob("*/*.parquet"))
        ],
        "video_files": {
            video_key: [
                str(p.relative_to(shard_dir))
                for p in sorted((shard_dir / "videos" / video_key).glob("*/*.mp4"))
            ]
            for video_key in sorted(video_keys)
        },
        "episodes_metadata": episodes_metadata,
        "episodes_video_metadata": episodes_videos_metadata,
    }
    (shard_dir / SHARD_MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return shard_dir


def pool_shards(
    root: Path,
    new_root: Path,
    num_shards: int,
    data_file_size_in_mb: int,
    video_file_size_in_mb: int,
) -> None:
    """Merge the per-shard directories into the final v3.0 layout."""
    manifests = []
    for shard_id in range(num_shards):
        shard_dir = _shard_dir(root, shard_id)
        manifest_path = shard_dir / SHARD_MANIFEST
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing shard manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("shard_id") != shard_id:
            raise ValueError(
                f"Shard slot {shard_id} contains a manifest for shard {manifest.get('shard_id')}. "
                "Refusing to pool a misplaced shard directory."
            )
        if manifest.get("num_shards") != num_shards:
            raise ValueError(
                f"Shard slot {shard_id} was produced for {manifest.get('num_shards')} shards, "
                f"but pooling expects {num_shards}."
            )
        manifests.append((shard_dir, manifest))

    if new_root.is_dir():
        shutil.rmtree(new_root)

    # ---- data files ----
    global_chunk, global_file = 0, 0
    frames_offset = 0
    data_mapping: dict[int, tuple[dict[tuple[int, int], tuple[int, int]], int]] = {}
    for shard_dir, manifest in manifests:
        local_to_global: dict[tuple[int, int], tuple[int, int]] = {}
        # Episode row indices already span every data file within this shard.
        shard_frame_offset = frames_offset
        for rel in manifest["data_files"]:
            local_path = shard_dir / rel
            local_key = (int(local_path.parent.name.split("-")[1]), int(local_path.stem.split("-")[1]))
            local_to_global[local_key] = (global_chunk, global_file)
            target = new_root / DEFAULT_DATA_PATH.format(chunk_index=global_chunk, file_index=global_file)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local_path, target)
            frames_offset += get_parquet_num_frames(local_path)
            global_chunk, global_file = update_chunk_file_indices(
                global_chunk, global_file, DEFAULT_CHUNK_SIZE
            )
        data_mapping[manifest["shard_id"]] = (local_to_global, shard_frame_offset)

    # ---- video files ----
    video_keys = sorted(get_video_keys(root))
    video_mapping: dict[tuple[int, str], dict[tuple[int, int], tuple[int, int]]] = {}
    for video_key in video_keys:
        cam_chunk, cam_file = 0, 0
        for shard_dir, manifest in manifests:
            local_to_global = {}
            for rel in manifest["video_files"].get(video_key, []):
                local_path = shard_dir / rel
                local_key = (
                    int(local_path.parent.name.split("-")[1]),
                    int(local_path.stem.split("-")[1]),
                )
                local_to_global[local_key] = (cam_chunk, cam_file)
                target = new_root / DEFAULT_VIDEO_PATH.format(
                    video_key=video_key, chunk_index=cam_chunk, file_index=cam_file
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(local_path, target)
                cam_chunk, cam_file = update_chunk_file_indices(cam_chunk, cam_file, DEFAULT_CHUNK_SIZE)
            video_mapping[(manifest["shard_id"], video_key)] = local_to_global

    # ---- episodes metadata ----
    all_episodes_metadata: list[dict[str, Any]] = []
    all_video_metadata: list[dict[str, Any]] = []
    for _, manifest in manifests:
        shard_id = manifest["shard_id"]
        local_to_global, shard_frame_offset = data_mapping[shard_id]
        for entry in manifest["episodes_metadata"]:
            local_key = (entry["data/chunk_index"], entry["data/file_index"])
            new_chunk, new_file = local_to_global[local_key]
            all_episodes_metadata.append(
                {
                    **entry,
                    "data/chunk_index": new_chunk,
                    "data/file_index": new_file,
                    "dataset_from_index": entry["dataset_from_index"] + shard_frame_offset,
                    "dataset_to_index": entry["dataset_to_index"] + shard_frame_offset,
                }
            )
        if manifest.get("episodes_video_metadata"):
            for entry in manifest["episodes_video_metadata"]:
                new_entry = dict(entry)
                for video_key in video_keys:
                    local_key = (
                        entry[f"videos/{video_key}/chunk_index"],
                        entry[f"videos/{video_key}/file_index"],
                    )
                    local_to_global = video_mapping[(shard_id, video_key)]
                    new_chunk, new_file = local_to_global[local_key]
                    new_entry[f"videos/{video_key}/chunk_index"] = new_chunk
                    new_entry[f"videos/{video_key}/file_index"] = new_file
                    # Copied MP4 files retain their own timelines.
                all_video_metadata.append(new_entry)

    all_episodes_metadata.sort(key=lambda entry: entry["episode_index"])
    if all_video_metadata:
        all_video_metadata.sort(key=lambda entry: entry["episode_index"])

    convert_episodes_metadata(root, new_root, all_episodes_metadata, all_video_metadata or None)
    convert_tasks(root, new_root)
    convert_info(root, new_root, data_file_size_in_mb, video_file_size_in_mb)


def _resolve_dataset_root(repo_id: str, root: str | Path | None) -> Path:
    root = HF_LEROBOT_HOME / repo_id if root is None else Path(root)
    if root.exists():
        validate_local_dataset_version(root)
        logger.info(f"Using local dataset at {root}")
    else:
        snapshot_download(repo_id, repo_type="dataset", revision=V21, local_dir=root)
    return root


def _swap_and_push(repo_id: str, root: Path, new_root: Path, branch: str | None, push_to_hub: bool) -> None:
    old_root = root.parent / f"{root.name}_old"
    if old_root.is_dir() and root.is_dir():
        shutil.rmtree(str(root))
        shutil.move(str(old_root), str(root))

    shutil.move(str(root), str(old_root))
    shutil.move(str(new_root), str(root))

    if push_to_hub:
        hub_api = HfApi()
        try:
            hub_api.delete_tag(repo_id, tag=CODEBASE_VERSION, repo_type="dataset")
        except (HTTPError, RevisionNotFoundError) as e:
            logger.warning(f"tag={CODEBASE_VERSION} probably doesn't exist. Skipping exception ({e})")
            pass
        hub_api.delete_files(
            delete_patterns=["data/chunk*/episode_*", "meta/*.jsonl", "videos/chunk*"],
            repo_id=repo_id,
            revision=branch,
            repo_type="dataset",
        )
        hub_api.create_tag(repo_id, tag=CODEBASE_VERSION, revision=branch, repo_type="dataset")

        LeRobotDataset(repo_id).push_to_hub()


def convert_dataset_sharded(
    repo_id: str,
    num_shards: int = 2,
    shard_id: int | None = None,
    pool_only: bool = False,
    branch: str | None = None,
    data_file_size_in_mb: int | None = None,
    video_file_size_in_mb: int | None = None,
    root: str | Path | None = None,
    push_to_hub: bool = True,
    force_conversion: bool = False,
):
    """Run the v2.1 -> v3.0 conversion in sharded mode.

    - ``--shard-id K`` converts a single worker shard (no pooling, no push).
    - ``--pool-only`` merges the per-shard directories into the final v3.0 tree
      (and pushes when requested), assuming every worker shard already exists.
    - Neither flag runs every shard sequentially in-process and then pools.
    """
    if data_file_size_in_mb is None:
        data_file_size_in_mb = DEFAULT_DATA_FILE_SIZE_IN_MB
    if video_file_size_in_mb is None:
        video_file_size_in_mb = DEFAULT_VIDEO_FILE_SIZE_IN_MB

    root = _resolve_dataset_root(repo_id, root)
    new_root = root.parent / f"{root.name}_v30"

    if pool_only:
        pool_shards(root, new_root, num_shards, data_file_size_in_mb, video_file_size_in_mb)
    elif shard_id is not None:
        convert_dataset_shard(root, shard_id, num_shards, data_file_size_in_mb, video_file_size_in_mb)
        return  # A worker shard is self-contained: no pooling, no swap, no push.
    else:
        for worker_id in range(num_shards):
            convert_dataset_shard(root, worker_id, num_shards, data_file_size_in_mb, video_file_size_in_mb)
        pool_shards(root, new_root, num_shards, data_file_size_in_mb, video_file_size_in_mb)

    _swap_and_push(repo_id, root, new_root, branch, push_to_hub)


if __name__ == "__main__":
    init_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Repository identifier on Hugging Face: a community or a user name `/` the name of the dataset "
        "(e.g. `lerobot/pusht`, `<USER>/aloha_sim_insertion_human`).",
    )
    parser.add_argument(
        "--branch",
        type=str,
        default=None,
        help="Repo branch to push your dataset. Defaults to the main branch.",
    )
    parser.add_argument(
        "--data-file-size-in-mb",
        type=int,
        default=None,
        help="File size in MB. Defaults to 100 for data and 500 for videos.",
    )
    parser.add_argument(
        "--video-file-size-in-mb",
        type=int,
        default=None,
        help="File size in MB. Defaults to 100 for data and 500 for videos.",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="Local directory to use for downloading/writing the dataset. Defaults to $HF_LEROBOT_HOME/repo_id.",
    )
    parser.add_argument(
        "--push-to-hub",
        type=lambda input: input.lower() == "true",
        default=True,
        help="Push the converted dataset to the hub.",
    )
    parser.add_argument(
        "--force-conversion",
        action="store_true",
        help="Force conversion even if the dataset already has a v3.0 version.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Number of episode shards. When > 1, the conversion runs one worker per shard and then "
        "pools the shards into the final v3.0 layout.",
    )
    parser.add_argument(
        "--shard-id",
        type=int,
        default=None,
        help="Convert only this worker shard (0-indexed) and stop, without pooling or pushing. "
        "Use together with --num-shards to fan the shards out across machines.",
    )
    parser.add_argument(
        "--pool-only",
        action="store_true",
        help="Merge the per-shard directories (and push, when requested) without running the workers. "
        "Use after every --shard-id worker has finished.",
    )

    args = parser.parse_args()
    if args.shard_id is not None and args.pool_only:
        parser.error("--shard-id and --pool-only are mutually exclusive")
    if args.num_shards > 1 or args.shard_id is not None or args.pool_only:
        convert_dataset_sharded(**vars(args))
    else:
        kwargs = vars(args)
        kwargs.pop("num_shards")
        kwargs.pop("shard_id")
        kwargs.pop("pool_only")
        convert_dataset(**kwargs)
