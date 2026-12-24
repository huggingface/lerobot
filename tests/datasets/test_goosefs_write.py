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
"""Unit tests for GooseFS dataset write/resume/read-interop and reference video mode."""

from __future__ import annotations

import json
import os
import shutil
import sys
import types
import uuid
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest

from lerobot.configs import DatasetConfig, DatasetRecordConfig
from lerobot.datasets import (
    ExternalVideoReference,
    GoosefsCommitConflictError,
    GoosefsDistributedWriter,
    GoosefsFsspecFileSystem,
    GoosefsOpenDalAdapter,
    GoosefsSdkAdapter,
    GoosefsStorageConfig,
    LeRobotDataset,
    RemoteShardUploader,
)
from lerobot.datasets.goosefs_storage import (
    COMMITS_REL_DIR,
    GENERATIONS_REL_DIR,
    INFO_BAK_REL_PATH,
    INFO_REL_PATH,
    WRITING_MARKER_REL_PATH,
    find_latest_commit,
    normalize_rel_path,
    parse_space_size,
)
from lerobot.datasets.lance_utils import _METADATA_ROUTING_OPTIONS
from lerobot.datasets.storage import localize_goosefs_metadata
from lerobot.datasets.streaming_sidecar import streaming_data_root
from lerobot.streaming import LocationKind, StorageLocation, parse_goosefs_uri

pytestmark = pytest.mark.dataset


class FakeRemoteDatasetStore:
    """In-directory mock implementing ``RemoteDatasetStore`` with GooseFS no-overwrite semantics."""

    def __init__(
        self,
        backing_dir: Path,
        config: GoosefsStorageConfig,
        *,
        fail_on_rel_path: set[str] | None = None,
    ) -> None:
        self._dir = backing_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self._config = config
        self._fail_on = set(fail_on_rel_path or ())
        self.put_history: list[str] = []
        self.deleted_history: list[str] = []
        self.closed = False

    @property
    def root_uri(self) -> str:
        return self._config.root_uri

    @property
    def config(self) -> GoosefsStorageConfig:
        return self._config

    def _resolve(self, rel_path: str) -> Path:
        clean = normalize_rel_path(rel_path)
        return self._dir / clean if clean else self._dir

    def exists(self, rel_path: str) -> bool:
        return self._resolve(rel_path).exists()

    def stat_size(self, rel_path: str) -> int:
        p = self._resolve(rel_path)
        if not p.is_file():
            raise FileNotFoundError(rel_path)
        return p.stat().st_size

    def list_files(self, rel_prefix: str = "", *, recursive: bool = True) -> list[str]:
        base = self._resolve(rel_prefix)
        if not base.exists():
            return []
        if base.is_file():
            return [normalize_rel_path(rel_prefix)]
        it = base.rglob("*") if recursive else base.iterdir()
        return sorted(p.relative_to(self._dir).as_posix() for p in it if p.is_file())

    def mkdir(self, rel_path: str = "", *, recursive: bool = True) -> None:
        self._resolve(rel_path).mkdir(parents=recursive, exist_ok=True)

    def put_file(
        self,
        local_path: Path,
        rel_path: str,
        *,
        overwrite: bool = False,
        atomic: bool = False,
    ) -> int:
        del atomic
        clean = normalize_rel_path(rel_path)
        if clean in self._fail_on:
            raise OSError(f"Injected upload failure for {clean}")
        dst = self._resolve(clean)
        if dst.exists() and not overwrite:
            raise FileExistsError(f"AlreadyExists: {clean}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, dst)
        self.put_history.append(clean)
        return dst.stat().st_size

    def put_bytes(
        self,
        data: bytes,
        rel_path: str,
        *,
        overwrite: bool = True,
        atomic: bool = True,
    ) -> int:
        del atomic
        clean = normalize_rel_path(rel_path)
        if clean in self._fail_on:
            raise OSError(f"Injected upload failure for {clean}")
        dst = self._resolve(clean)
        if dst.exists() and not overwrite:
            raise FileExistsError(f"AlreadyExists: {clean}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        self.put_history.append(clean)
        return len(data)

    def put_bytes_if_not_exists(self, data: bytes, rel_path: str) -> int:
        clean = normalize_rel_path(rel_path)
        if clean in self._fail_on:
            raise OSError(f"Injected upload failure for {clean}")
        dst = self._resolve(clean)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".lerobot.tmp.{uuid.uuid4().hex}.{dst.name}"
        tmp.write_bytes(data)
        try:
            os.link(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)
        self.put_history.append(clean)
        return len(data)

    def get_file(self, rel_path: str, local_path: Path) -> Path:
        src = self._resolve(rel_path)
        if not src.is_file():
            raise FileNotFoundError(rel_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, local_path)
        return local_path

    def read_bytes(self, rel_path: str) -> bytes:
        src = self._resolve(rel_path)
        if not src.is_file():
            raise FileNotFoundError(rel_path)
        return src.read_bytes()

    def read_range(self, rel_path: str, offset: int, length: int) -> bytes:
        src = self._resolve(rel_path)
        if not src.is_file():
            raise FileNotFoundError(rel_path)
        with src.open("rb") as fh:
            fh.seek(offset)
            return fh.read(length)

    def delete(self, rel_path: str, *, recursive: bool = False) -> None:
        target = self._resolve(rel_path)
        if not target.exists():
            return
        if target.is_dir():
            if recursive:
                shutil.rmtree(target)
            else:
                target.rmdir()
        else:
            target.unlink()
        self.deleted_history.append(normalize_rel_path(rel_path))

    def batch_delete(self, rel_paths: list[str]) -> None:
        for p in rel_paths:
            self.delete(p)

    def pull_directory(self, rel_prefix: str, local_dir: Path) -> list[Path]:
        clean = normalize_rel_path(rel_prefix)
        strip_prefix = f"{clean}/" if clean else ""
        local_dir.mkdir(parents=True, exist_ok=True)
        out: list[Path] = []
        for rel in self.list_files(clean, recursive=True):
            name = Path(rel).name
            if name.startswith(".lerobot.tmp.") or name.endswith(".bak"):
                continue
            sub = rel[len(strip_prefix) :] if strip_prefix and rel.startswith(strip_prefix) else rel
            if clean == "meta" and (sub.startswith("commits/") or sub.startswith("generations/")):
                continue
            out.append(self.get_file(rel, local_dir / sub))
        return out

    def close(self) -> None:
        self.closed = True


def _make_synthetic_mp4(path: Path, *, num_frames: int, fps: int, width: int = 64, height: int = 48) -> None:
    """Write a faststart constant-FPS RGB MP4 with zero-based PTS."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w", options={"movflags": "faststart"}) as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(num_frames):
            img = np.full((height, width, 3), fill_value=(i * 17) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _tabular_features() -> dict[str, dict[str, Any]]:
    return {
        "observation.state": {"dtype": "float32", "shape": (4,), "names": ["j0", "j1", "j2", "j3"]},
        "action": {"dtype": "float32", "shape": (4,), "names": ["a0", "a1", "a2", "a3"]},
    }


def _video_features(height: int = 48, width: int = 64) -> dict[str, dict[str, Any]]:
    return {
        **_tabular_features(),
        "observation.images.cam_high": {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channel"],
        },
    }


# ── 1. URI & Config Parsing ───────────────────────────────────────────────────


def test_parse_goosefs_uri_variants() -> None:
    assert parse_goosefs_uri("gfs://10.0.0.1:9200/datasets/aloha") == (
        "gfs",
        "10.0.0.1:9200",
        "/datasets/aloha",
    )
    assert parse_goosefs_uri("goosefs://master-host/datasets/aloha/") == (
        "goosefs",
        "master-host:9200",
        "/datasets/aloha",
    )
    assert parse_goosefs_uri("gfs://m1:9200,m2:9200,m3/datasets/aloha") == (
        "gfs",
        "m1:9200,m2:9200,m3:9200",
        "/datasets/aloha",
    )
    assert parse_goosefs_uri("goosefs:///datasets/aloha") == ("goosefs", None, "/datasets/aloha")

    loc = StorageLocation.parse("gfs://m1:9200,m2:9200/datasets/aloha")
    assert loc.kind is LocationKind.GOOSEFS
    assert loc.is_goosefs
    assert loc.is_remote
    assert not loc.is_hf
    assert loc.range_backend == "fsspec"
    assert loc.goosefs_parts() == ("m1:9200,m2:9200", "/datasets/aloha")


def test_parse_goosefs_uri_rejects_traversal_and_bad_nodes() -> None:
    with pytest.raises(ValueError, match=r"\.\."):
        parse_goosefs_uri("gfs://10.0.0.1:9200/datasets/../secret")
    with pytest.raises(ValueError, match="Invalid master host:port"):
        parse_goosefs_uri("gfs://10.0.0.1:notaport/datasets/demo")
    with pytest.raises(ValueError, match="Invalid empty master node"):
        parse_goosefs_uri("gfs://m1:9200,,m2:9200/datasets/demo")


def test_parse_space_size_binary_suffixes() -> None:
    assert parse_space_size(1024) == 1024
    assert parse_space_size("4MB") == 4 * 1024 * 1024
    assert parse_space_size("64MiB") == 64 * 1024 * 1024
    assert parse_space_size("1KB") == 1024
    assert parse_space_size("134217728") == 134217728
    with pytest.raises(ValueError):
        parse_space_size("0MB")
    with pytest.raises(ValueError):
        parse_space_size("4XB")


def test_goosefs_storage_config_precedence_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "GOOSEFS_MASTER_ADDR",
        "GOOSEFS_WRITE_TYPE",
        "GOOSEFS_BLOCK_SIZE",
        "GOOSEFS_CHUNK_SIZE",
        "GOOSEFS_AUTH_TYPE",
        "GOOSEFS_AUTH_USERNAME",
        "GOOSEFS_ROOT",
        "GOOSEFS_CONFIG_FILE",
        "GOOSEFS_HOME",
    ):
        monkeypatch.delenv(var, raising=False)

    # Hostless URI without any master_addr must fail rather than fall back to 127.0.0.1:9200
    with pytest.raises(ValueError, match="master address could not be resolved"):
        GoosefsStorageConfig.from_uri("goosefs:///datasets/demo")

    # Uppercase storage_options key rejected
    with pytest.raises(ValueError, match="must be lowercase"):
        GoosefsStorageConfig.from_uri(
            "gfs://10.0.0.1:9200/datasets/demo",
            storage_options={"Goosefs_Write_Type": "THROUGH"},
        )

    # Unknown storage_options key rejected
    with pytest.raises(ValueError, match="Unknown GooseFS storage_options key"):
        GoosefsStorageConfig.from_uri(
            "gfs://10.0.0.1:9200/datasets/demo",
            storage_options={"goosefs_typo": "1"},
        )

    # Write a goosefs-site.properties file
    props_file = tmp_path / "goosefs-site.properties"
    props_file.write_text(
        "\n".join(
            [
                "goosefs.master.rpc.addresses=prop-m1:9200,prop-m2:9200",
                "goosefs.user.file.writetype.default=THROUGH",
                "goosefs.user.block.size.bytes.default=32MB",
                "goosefs.user.network.data.transfer.chunk.size=2MB",
                "goosefs.security.authentication.type=nosasl",
            ]
        ),
        encoding="utf-8",
    )

    # Connection params: env > properties > storage_options > URI authority
    # Write policy params: storage_options > env > properties > default
    monkeypatch.setenv("GOOSEFS_MASTER_ADDR", "env-master:9200")
    monkeypatch.setenv("GOOSEFS_WRITE_TYPE", "ASYNC_THROUGH")
    monkeypatch.setenv("GOOSEFS_BLOCK_SIZE", "128MB")

    cfg = GoosefsStorageConfig.from_uri(
        "goosefs://uri-master:9200/datasets/aloha",
        storage_options={
            "goosefs_config_file": str(props_file),
            "goosefs_master_addr": "opt-master:9200",
            "goosefs_root": "/tenant_a",
            "goosefs_write_type": "CACHE_THROUGH",
            "goosefs_block_size": "16MB",
            "goosefs_upload_workers": "2",
            "goosefs_upload_max_pending": "3",
        },
    )
    assert cfg.master_addr == "env-master:9200"
    assert cfg.auth_type == "nosasl"  # from properties
    assert cfg.chunk_size == 2 * 1024 * 1024  # from properties
    assert cfg.write_type == "CACHE_THROUGH"  # storage_options overrides env
    assert cfg.block_size == 16 * 1024 * 1024  # storage_options overrides env
    assert cfg.base_path == "/tenant_a/datasets/aloha"
    assert cfg.upload_workers == 2
    assert cfg.upload_max_pending == 3

    # SDK properties keep goosefs.root empty to prevent double-prefixing
    sdk_props = cfg.to_sdk_properties()
    assert sdk_props["goosefs.root"] == ""
    assert sdk_props["goosefs.user.file.writetype.default"] == "CACHE_THROUGH"
    assert sdk_props["goosefs.user.block.size.bytes.default"] == str(16 * 1024 * 1024)

    # OpenDAL options pass plain numeric byte strings
    od_opts = cfg.to_opendal_options()
    assert od_opts["root"] == "/tenant_a/datasets/aloha"
    assert od_opts["block_size"] == str(16 * 1024 * 1024)
    assert od_opts["chunk_size"] == str(2 * 1024 * 1024)


def test_lance_routing_options_include_goosefs() -> None:
    assert "goosefs_master_addr" in _METADATA_ROUTING_OPTIONS
    assert "goosefs_root" in _METADATA_ROUTING_OPTIONS


# ── 2. End-to-End Staging + Sealed-Shard Lifecycle ────────────────────────────


def test_goosefs_create_write_finalize_and_publish_order(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote_gfs"
    staging_dir = tmp_path / "staging"
    cfg = GoosefsStorageConfig.from_uri(
        "gfs://10.0.0.1:9200/datasets/demo_v3",
        storage_options={"goosefs_staging_dir": str(staging_dir), "goosefs_upload_workers": "2"},
    )
    store = FakeRemoteDatasetStore(remote_dir, cfg)

    ds = LeRobotDataset.create(
        repo_id="test/demo_v3",
        fps=10,
        features=_video_features(),
        root="gfs://10.0.0.1:9200/datasets/demo_v3",
        use_videos=True,
        _remote_store=store,
    )
    assert store.exists(WRITING_MARKER_REL_PATH)
    assert not store.exists(INFO_REL_PATH)

    for ep in range(3):
        for step in range(5):
            ds.add_frame(
                {
                    "observation.state": np.full((4,), ep + step * 0.1, dtype=np.float32),
                    "action": np.full((4,), ep * 0.5, dtype=np.float32),
                    "observation.images.cam_high": np.full(
                        (48, 64, 3), (ep * 50 + step) % 255, dtype=np.uint8
                    ),
                    "task": f"task_{ep % 2}",
                }
            )
        ds.save_episode()

    ds.finalize()

    # meta/info.json must be the VERY LAST published file
    assert store.put_history[-1] == INFO_REL_PATH
    assert not store.exists(WRITING_MARKER_REL_PATH)
    assert not staging_dir.exists()  # keep_staging=False cleans staging dir

    # Verify remote dataset is complete and readable as a standard LeRobotDataset
    info = json.loads(store.read_bytes(INFO_REL_PATH))
    assert info["total_episodes"] == 3
    assert info["total_frames"] == 15
    assert "video_mode" not in info
    assert "video_root" not in info
    assert store.exists("meta/stats.json")
    assert store.exists("meta/tasks.parquet")
    assert len(store.list_files("data")) >= 1
    assert len(store.list_files("videos")) >= 1

    # Read back from remote_dir directly as standard local LeRobotDataset to confirm 100% compatibility
    reloaded = LeRobotDataset("test/demo_v3", root=remote_dir)
    assert len(reloaded) == 15
    assert reloaded.num_episodes == 3
    sliced = reloaded[0:3]
    assert len(sliced) == 3

    # Post-finalize read-back and push_to_hub on write instance must give clear errors when staging cleaned
    with pytest.raises(RuntimeError, match="goosefs_keep_staging=false"):
        _ = ds[0]
    with pytest.raises(RuntimeError, match="goosefs_keep_staging=false"):
        ds.push_to_hub()


def test_goosefs_create_rejects_subfolder_and_existing_dataset(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote_gfs"
    cfg = GoosefsStorageConfig.from_uri("gfs://10.0.0.1:9200/datasets/sub_check")
    store = FakeRemoteDatasetStore(remote_dir, cfg)

    with pytest.raises(ValueError, match="subfolder"):
        LeRobotDataset.create(
            repo_id="test/sub",
            fps=10,
            features=_tabular_features(),
            root="gfs://10.0.0.1:9200/datasets/sub_check",
            use_videos=False,
            subfolder="nested",
            _remote_store=store,
        )

    store.put_bytes(b"{}", INFO_BAK_REL_PATH)
    with pytest.raises(FileExistsError, match="Dataset already exists"):
        LeRobotDataset.create(
            repo_id="test/sub",
            fps=10,
            features=_tabular_features(),
            root="gfs://10.0.0.1:9200/datasets/sub_check",
            use_videos=False,
            _remote_store=store,
        )


def test_goosefs_empty_dataset_finalize(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote_empty"
    staging_dir = tmp_path / "staging_empty"
    cfg = GoosefsStorageConfig.from_uri(
        "gfs://10.0.0.1:9200/datasets/empty",
        storage_options={"goosefs_staging_dir": str(staging_dir)},
    )
    store = FakeRemoteDatasetStore(remote_dir, cfg)

    ds = LeRobotDataset.create(
        repo_id="test/empty",
        fps=10,
        features=_tabular_features(),
        root="gfs://10.0.0.1:9200/datasets/empty",
        use_videos=False,
        _remote_store=store,
    )
    ds.finalize()
    assert store.exists(INFO_REL_PATH)
    assert not store.exists(WRITING_MARKER_REL_PATH)
    assert json.loads(store.read_bytes(INFO_REL_PATH))["total_episodes"] == 0


def test_goosefs_batch_encoding_preserves_meta_and_uploads_all_videos(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote_batch"
    staging_dir = tmp_path / "staging_batch"
    cfg = GoosefsStorageConfig.from_uri(
        "gfs://10.0.0.1:9200/datasets/batch_ds",
        storage_options={"goosefs_staging_dir": str(staging_dir)},
    )
    store = FakeRemoteDatasetStore(remote_dir, cfg)

    ds = LeRobotDataset.create(
        repo_id="test/batch_ds",
        fps=10,
        features=_video_features(),
        root="gfs://10.0.0.1:9200/datasets/batch_ds",
        use_videos=True,
        batch_encoding_size=2,
        _remote_store=store,
    )
    # 3 episodes => 1 full batch of 2 + 1 trailing episode flushed at finalize()
    for ep in range(3):
        for _step in range(4):
            ds.add_frame(
                {
                    "observation.state": np.zeros((4,), dtype=np.float32),
                    "action": np.ones((4,), dtype=np.float32),
                    "observation.images.cam_high": np.full((48, 64, 3), ep * 40, dtype=np.uint8),
                    "task": "batch_task",
                }
            )
        ds.save_episode()
    ds.finalize()

    reloaded = LeRobotDataset("test/batch_ds", root=remote_dir)
    assert reloaded.num_episodes == 3
    assert len(reloaded) == 12
    sample = reloaded[11]
    assert sample["observation.images.cam_high"].shape == (3, 48, 64)


# ── 3. Resume & Crash Orphan Cleanup ──────────────────────────────────────────


def test_goosefs_resume_and_crash_orphan_cleanup(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote_resume"
    staging1 = tmp_path / "staging_1"
    cfg1 = GoosefsStorageConfig.from_uri(
        "gfs://10.0.0.1:9200/datasets/resume_ds",
        storage_options={"goosefs_staging_dir": str(staging1)},
    )
    store1 = FakeRemoteDatasetStore(remote_dir, cfg1)

    ds1 = LeRobotDataset.create(
        repo_id="test/resume_ds",
        fps=10,
        features=_tabular_features(),
        root="gfs://10.0.0.1:9200/datasets/resume_ds",
        use_videos=False,
        _remote_store=store1,
    )
    for ep in range(2):
        for _ in range(3):
            ds1.add_frame(
                {
                    "observation.state": np.full((4,), float(ep), dtype=np.float32),
                    "action": np.full((4,), float(ep), dtype=np.float32),
                    "task": "t0",
                }
            )
        ds1.save_episode()
    ds1.finalize()
    assert not staging1.exists()

    # Record original shard bytes to prove historical shards are never modified
    orig_data_shard = "data/chunk-000/file-000.parquet"
    orig_bytes = store1.read_bytes(orig_data_shard)

    # Simulate an intervening crashed session leaving .lerobot_writing, temp meta, and orphan file-001
    store1.put_bytes(b'{"session_id":"crashed"}', WRITING_MARKER_REL_PATH, overwrite=True)
    store1.put_bytes(b"stale-tmp", "meta/.lerobot.tmp.999.1.info.json", overwrite=True)
    store1.put_bytes(b"corrupt-orphan-parquet", "data/chunk-000/file-001.parquet", overwrite=True)

    staging2 = tmp_path / "staging_2"
    cfg2 = GoosefsStorageConfig.from_uri(
        "gfs://10.0.0.1:9200/datasets/resume_ds",
        storage_options={"goosefs_staging_dir": str(staging2)},
    )
    store2 = FakeRemoteDatasetStore(remote_dir, cfg2)

    ds2 = LeRobotDataset.resume(
        repo_id="test/resume_ds",
        root="gfs://10.0.0.1:9200/datasets/resume_ds",
        _remote_store=store2,
    )
    # Orphan shard and stale temp file were cleaned before new writes started
    assert "data/chunk-000/file-001.parquet" in store2.deleted_history
    assert "meta/.lerobot.tmp.999.1.info.json" in store2.deleted_history
    # Historical data/ files were NOT downloaded into staging2
    assert not (staging2 / "data").exists()

    for ep in range(2, 4):
        for _ in range(3):
            ds2.add_frame(
                {
                    "observation.state": np.full((4,), float(ep), dtype=np.float32),
                    "action": np.full((4,), float(ep), dtype=np.float32),
                    "task": "t1",
                }
            )
        ds2.save_episode()
    ds2.finalize()

    # Historical shard completely untouched
    assert store2.read_bytes(orig_data_shard) == orig_bytes
    reloaded = LeRobotDataset("test/resume_ds", root=remote_dir)
    assert reloaded.num_episodes == 4
    assert len(reloaded) == 12


def _add_video_episode(ds: LeRobotDataset, episode_index: int, frames: int = 3) -> None:
    for step in range(frames):
        ds.add_frame(
            {
                "observation.state": np.full((4,), float(episode_index), dtype=np.float32),
                "action": np.full((4,), float(episode_index), dtype=np.float32),
                "observation.images.cam_high": np.full(
                    (48, 64, 3), (episode_index * 40 + step) % 255, dtype=np.uint8
                ),
                "task": f"task_{episode_index}",
            }
        )
    ds.save_episode()


def test_goosefs_resume_keep_staging_rolls_committed_videos(tmp_path: Path) -> None:
    """Resume with retained staging must not rewrite an already uploaded MP4."""
    video_rel = "videos/observation.images.cam_high/chunk-000/file-000.mp4"
    next_video_rel = "videos/observation.images.cam_high/chunk-000/file-001.mp4"

    def _resume_and_append(remote_dir: Path, uri: str, extra_options: dict[str, str]) -> None:
        orig_bytes = (remote_dir / video_rel).read_bytes()
        staging = tmp_path / f"staging_resume_{remote_dir.name}"
        cfg = GoosefsStorageConfig.from_uri(
            uri,
            storage_options={
                "goosefs_staging_dir": str(staging),
                "goosefs_keep_staging": "true",
                **extra_options,
            },
        )
        store = FakeRemoteDatasetStore(remote_dir, cfg)
        ds = LeRobotDataset.resume(repo_id="test/resume_vid", root=uri, _remote_store=store)
        assert (ds.root / video_rel).is_file()
        _add_video_episode(ds, 1)
        ds.finalize()
        assert store.read_bytes(video_rel) == orig_bytes
        assert store.exists(next_video_rel)
        reloaded = LeRobotDataset("test/resume_vid", root=remote_dir)
        assert reloaded.num_episodes == 2
        assert len(reloaded) == 6

    finalized_remote = tmp_path / "remote_resume_finalized"
    finalized_uri = "gfs://10.0.0.1:9200/datasets/resume_vid_final"
    finalized_cfg = GoosefsStorageConfig.from_uri(
        finalized_uri,
        storage_options={
            "goosefs_staging_dir": str(tmp_path / "staging_finalized"),
            "goosefs_keep_staging": "true",
        },
    )
    finalized_store = FakeRemoteDatasetStore(finalized_remote, finalized_cfg)
    finalized_ds = LeRobotDataset.create(
        repo_id="test/resume_vid",
        fps=10,
        features=_video_features(),
        root=finalized_uri,
        use_videos=True,
        _remote_store=finalized_store,
    )
    _add_video_episode(finalized_ds, 0)
    finalized_ds.finalize()
    _resume_and_append(finalized_remote, finalized_uri, {})

    ckpt_remote = tmp_path / "remote_resume_ckpt"
    ckpt_uri = "gfs://10.0.0.1:9200/datasets/resume_vid_ckpt"
    ckpt_cfg = GoosefsStorageConfig.from_uri(
        ckpt_uri,
        storage_options={
            "goosefs_staging_dir": str(tmp_path / "staging_ckpt_video"),
            "goosefs_keep_staging": "true",
            "goosefs_meta_sync_interval": "1",
        },
    )
    ckpt_store = FakeRemoteDatasetStore(ckpt_remote, ckpt_cfg)
    ckpt_ds = LeRobotDataset.create(
        repo_id="test/resume_vid",
        fps=10,
        features=_video_features(),
        root=ckpt_uri,
        use_videos=True,
        _remote_store=ckpt_store,
    )
    _add_video_episode(ckpt_ds, 0)
    assert ckpt_store.exists(INFO_REL_PATH)
    assert json.loads(ckpt_store.read_bytes(INFO_REL_PATH))["total_episodes"] == 1
    _resume_and_append(ckpt_remote, ckpt_uri, {"goosefs_meta_sync_interval": "1"})


# ── 4. Fault Injection, Periodic Checkpoint, __del__, Config Validation ───────


def test_goosefs_upload_failure_blocks_info_publish_and_keeps_staging(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote_fail"
    staging_dir = tmp_path / "staging_fail"
    cfg = GoosefsStorageConfig.from_uri(
        "gfs://10.0.0.1:9200/datasets/fail_ds",
        storage_options={"goosefs_staging_dir": str(staging_dir)},
    )
    store = FakeRemoteDatasetStore(remote_dir, cfg, fail_on_rel_path={"data/chunk-000/file-000.parquet"})

    ds = LeRobotDataset.create(
        repo_id="test/fail_ds",
        fps=10,
        features=_tabular_features(),
        root="gfs://10.0.0.1:9200/datasets/fail_ds",
        use_videos=False,
        _remote_store=store,
    )
    for _ in range(3):
        ds.add_frame(
            {
                "observation.state": np.zeros((4,), dtype=np.float32),
                "action": np.zeros((4,), dtype=np.float32),
                "task": "fail_task",
            }
        )
    ds.save_episode()

    with pytest.raises(RuntimeError, match="Injected upload failure"):
        ds.finalize()

    # Critical invariant: meta/info.json must NOT be published and local staging must be preserved
    assert not store.exists(INFO_REL_PATH)
    assert staging_dir.exists()


def test_goosefs_del_never_publishes_remote_info(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote_del"
    staging_dir = tmp_path / "staging_del"
    cfg = GoosefsStorageConfig.from_uri(
        "gfs://10.0.0.1:9200/datasets/del_ds",
        storage_options={"goosefs_staging_dir": str(staging_dir)},
    )
    store = FakeRemoteDatasetStore(remote_dir, cfg)

    ds = LeRobotDataset.create(
        repo_id="test/del_ds",
        fps=10,
        features=_tabular_features(),
        root="gfs://10.0.0.1:9200/datasets/del_ds",
        use_videos=False,
        _remote_store=store,
    )
    ds.add_frame(
        {
            "observation.state": np.zeros((4,), dtype=np.float32),
            "action": np.zeros((4,), dtype=np.float32),
            "task": "t",
        }
    )
    ds.save_episode()

    # Trigger __del__ directly without calling finalize()
    assert ds.writer is not None
    ds.writer.__del__()
    ds.meta.__del__()

    assert not store.exists(INFO_REL_PATH)


def test_goosefs_periodic_meta_sync_checkpoint(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote_ckpt"
    staging_dir = tmp_path / "staging_ckpt"
    cfg = GoosefsStorageConfig.from_uri(
        "gfs://10.0.0.1:9200/datasets/ckpt_ds",
        storage_options={
            "goosefs_staging_dir": str(staging_dir),
            "goosefs_meta_sync_interval": "2",
        },
    )
    store = FakeRemoteDatasetStore(remote_dir, cfg)

    ds = LeRobotDataset.create(
        repo_id="test/ckpt_ds",
        fps=10,
        features=_tabular_features(),
        root="gfs://10.0.0.1:9200/datasets/ckpt_ds",
        use_videos=False,
        _remote_store=store,
    )
    for ep in range(3):
        for _ in range(3):
            ds.add_frame(
                {
                    "observation.state": np.full((4,), float(ep), dtype=np.float32),
                    "action": np.full((4,), float(ep), dtype=np.float32),
                    "task": "ckpt_task",
                }
            )
        ds.save_episode()
        if ep == 1:
            # Checkpoint fired after episode 2: remote is already consistent & readable!
            assert store.exists(INFO_REL_PATH)
            assert json.loads(store.read_bytes(INFO_REL_PATH))["total_episodes"] == 2
            mid_ds = LeRobotDataset("test/ckpt_ds", root=remote_dir)
            assert len(mid_ds) == 6

    ds.finalize()
    final_ds = LeRobotDataset("test/ckpt_ds", root=remote_dir)
    assert final_ds.num_episodes == 3
    assert final_ds.meta.episodes is not None
    assert len(final_ds.meta.episodes) == 3
    assert len(final_ds) == 9


def test_config_validation_for_goosefs_record_and_streaming() -> None:
    with pytest.raises(ValueError, match="push_to_hub=True is incompatible with GooseFS root"):
        DatasetRecordConfig(repo_id="u/d", single_task="t", root="gfs://m:9200/ds", push_to_hub=True)

    rec_ok = DatasetRecordConfig(repo_id="u/d", single_task="t", root="gfs://m:9200/ds", push_to_hub=False)
    assert rec_ok.root == "gfs://m:9200/ds"

    rec_keep = DatasetRecordConfig(
        repo_id="u/d",
        single_task="t",
        root="gfs://m:9200/ds",
        push_to_hub=True,
        storage_options={"goosefs_keep_staging": "true"},
    )
    assert rec_keep.push_to_hub is True

    # Streaming + storage_options allowed for GooseFS roots, still rejected for non-GooseFS roots
    ds_cfg_ok = DatasetConfig(
        repo_id="u/d",
        root="gfs://m:9200/ds",
        streaming=True,
        storage_options={"goosefs_auth_type": "nosasl"},
    )
    assert ds_cfg_ok.storage_options == {"goosefs_auth_type": "nosasl"}

    with pytest.raises(ValueError, match="only supported with dataset.streaming=true for GooseFS"):
        DatasetConfig(repo_id="u/d", root="/tmp/local_ds", streaming=True, storage_options={"foo": "bar"})


# ── 5. Reference Video Mode ───────────────────────────────────────────────────


def test_reference_video_mode_end_to_end_and_strict_validation(tmp_path: Path) -> None:
    video_root = tmp_path / "raw_videos"
    mp4_rel = "cam_high/session_01.mp4"
    _make_synthetic_mp4(video_root / mp4_rel, num_frames=30, fps=10, width=64, height=48)

    # Also build a mismatched-FPS video (20 fps vs dataset 10 fps) and wrong-resolution video
    bad_fps_rel = "cam_high/bad_fps.mp4"
    _make_synthetic_mp4(video_root / bad_fps_rel, num_frames=20, fps=20, width=64, height=48)
    bad_res_rel = "cam_high/bad_res.mp4"
    _make_synthetic_mp4(video_root / bad_res_rel, num_frames=10, fps=10, width=32, height=32)

    remote_dir = tmp_path / "remote_ref"
    staging_dir = tmp_path / "staging_ref"
    cfg = GoosefsStorageConfig.from_uri(
        "gfs://10.0.0.1:9200/datasets/ref_ds",
        storage_options={"goosefs_staging_dir": str(staging_dir)},
    )
    store = FakeRemoteDatasetStore(remote_dir, cfg)

    ds = LeRobotDataset.create(
        repo_id="test/ref_ds",
        fps=10,
        features=_video_features(height=48, width=64),
        root="gfs://10.0.0.1:9200/datasets/ref_ds",
        use_videos=True,
        video_mode="reference",
        video_root=str(video_root),
        _remote_store=store,
    )

    # Passing video tensor to add_frame() in reference mode must be rejected
    with pytest.raises(ValueError, match="Reference video mode does not accept video frames"):
        ds.add_frame(
            {
                "observation.state": np.zeros((4,), dtype=np.float32),
                "action": np.zeros((4,), dtype=np.float32),
                "observation.images.cam_high": np.zeros((48, 64, 3), dtype=np.uint8),
                "task": "ref_task",
            }
        )

    # Episode 0: 10 frames covering [0.0, 1.0)
    for step in range(10):
        ds.add_frame(
            {
                "observation.state": np.full((4,), float(step), dtype=np.float32),
                "action": np.zeros((4,), dtype=np.float32),
                "task": "ref_task",
            }
        )
    ds.save_episode(
        video_refs={
            "observation.images.cam_high": ExternalVideoReference(
                source_path=mp4_rel,
                from_timestamp=0.0,
                to_timestamp=1.0,
            )
        }
    )

    # Episode 1: 1-frame episode covering [1.0, 1.1) in the SAME source MP4 (exercises Mp4Index cache)
    ds.add_frame(
        {
            "observation.state": np.ones((4,), dtype=np.float32),
            "action": np.ones((4,), dtype=np.float32),
            "task": "ref_task",
        }
    )
    ds.save_episode(
        video_refs={
            "observation.images.cam_high": ExternalVideoReference(
                source_path=mp4_rel,
                from_timestamp=1.0,
                to_timestamp=1.1,
            )
        }
    )

    # Invalid reference checks (FPS mismatch, resolution mismatch, duration overflow)
    for bad_ref, err_match in [
        (ExternalVideoReference(bad_fps_rel, 0.0, 0.5), "zero-based constant FPS"),
        (ExternalVideoReference(bad_res_rel, 0.0, 0.5), "resolution"),
        (ExternalVideoReference(mp4_rel, 0.0, 9.0), "exceeds video duration"),
    ]:
        ds.add_frame(
            {
                "observation.state": np.zeros((4,), dtype=np.float32),
                "action": np.zeros((4,), dtype=np.float32),
                "task": "bad",
            }
        )
        with pytest.raises(ValueError, match=err_match):
            ds.save_episode(video_refs={"observation.images.cam_high": bad_ref})
        ds.clear_episode_buffer()

    ds.finalize()

    # Remote dataset has NO videos/ copy, clean info.json, and computed RGB stats
    assert store.list_files("videos") == []
    info = json.loads(store.read_bytes(INFO_REL_PATH))
    assert info["video_mode"] == "reference"
    assert info["video_root"] == str(video_root)
    assert info["video_path"] is None
    stats = json.loads(store.read_bytes("meta/stats.json"))
    assert "observation.images.cam_high" in stats

    # Read back reference dataset via standard LeRobotDataset reader
    reloaded = LeRobotDataset("test/ref_ds", root=remote_dir, video_backend="pyav")
    assert len(reloaded) == 11
    item = reloaded[0]
    assert item["observation.images.cam_high"].shape == (3, 48, 64)


def test_external_video_reference_and_depth_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must not start with '/'"):
        ExternalVideoReference("/abs/video.mp4", 0.0, 1.0)
    with pytest.raises(ValueError, match=r"\.\."):
        ExternalVideoReference("../escape.mp4", 0.0, 1.0)
    with pytest.raises(ValueError, match="must not be a full URI"):
        ExternalVideoReference("gfs://m:9200/v.mp4", 0.0, 1.0)
    with pytest.raises(ValueError, match="strictly greater"):
        ExternalVideoReference("ok.mp4", 1.0, 1.0)

    depth_features = {
        **_tabular_features(),
        "observation.images.depth": {
            "dtype": "video",
            "shape": (48, 64, 1),
            "names": ["height", "width", "channel"],
            "info": {"is_depth_map": True},
        },
    }
    with pytest.raises(NotImplementedError, match="depth video keys"):
        LeRobotDataset.create(
            repo_id="test/ref_depth",
            fps=10,
            features=depth_features,
            root=tmp_path / "ref_depth",
            use_videos=True,
            video_mode="reference",
            video_root=str(tmp_path),
        )


# ── 6. GoosefsFsspecFileSystem & SDK Retry / Backup Safeguard ─────────────────


def test_goosefs_fsspec_fs_and_streaming_data_root(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote_fs"
    cfg = GoosefsStorageConfig.from_uri("gfs://10.0.0.1:9200/datasets/stream_ds")
    store = FakeRemoteDatasetStore(remote_dir, cfg)
    payload = b"0123456789abcdef" * 10
    store.put_bytes(payload, "data/chunk-000/file-000.parquet", overwrite=True)

    fs = GoosefsFsspecFileSystem(store=store)
    info = fs.info("gfs://10.0.0.1:9200/datasets/stream_ds/data/chunk-000/file-000.parquet")
    assert info["size"] == len(payload)
    assert (
        fs.cat_file("gfs://10.0.0.1:9200/datasets/stream_ds/data/chunk-000/file-000.parquet", 4, 12)
        == b"456789ab"
    )
    with fs.open("gfs://10.0.0.1:9200/datasets/stream_ds/data/chunk-000/file-000.parquet", "rb") as fh:
        fh.seek(6)
        assert fh.read(4) == b"6789"

    # streaming_data_root must preserve gfs:// double slashes
    class _DummyMeta:
        repo_type = "dataset"
        subfolder = None

    assert (
        streaming_data_root(
            _DummyMeta(),
            requested_root="gfs://10.0.0.1:9200/datasets/stream_ds",
            configured_data_root=None,
        )
        == "gfs://10.0.0.1:9200/datasets/stream_ds"
    )


@pytest.mark.parametrize("failure_mode", ["before_rename", "after_rename", "recovery_failure"])
@pytest.mark.parametrize("write_method", ["bytes", "file"])
@pytest.mark.parametrize("metadata_path", ["meta/tasks.parquet", "meta/stats.json", INFO_REL_PATH])
def test_goosefs_sdk_adapter_retry_and_info_bak_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
    write_method: str,
    metadata_path: str,
) -> None:
    """Verify GoosefsSdkAdapter retries real SDK transient exceptions and cleans .bak after rename."""

    class _RpcError(Exception):
        pass

    class _IoError(Exception):
        pass

    class _MasterUnavailable(Exception):  # noqa: N818
        pass

    class _NoWorkerAvailable(Exception):  # noqa: N818
        pass

    class _MockWriter:
        def __init__(self, target: Path, fail_once: bool) -> None:
            self._target = target
            self._fail_once = fail_once
            self._buf = bytearray()
            self.cancelled = False

        def __enter__(self) -> _MockWriter:
            return self

        def write(self, data: bytes) -> int:
            if self._fail_once:
                raise _MasterUnavailable("master failover")
            self._buf.extend(data)
            return len(data)

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
            if exc_type is not None:
                self.cancelled = True
                return False
            self._target.parent.mkdir(parents=True, exist_ok=True)
            self._target.write_bytes(bytes(self._buf))
            return False

    class _MockReader:
        def __init__(self, path: Path) -> None:
            self._data = path.read_bytes()

        def __enter__(self) -> _MockReader:
            return self

        def read(self, size: int = -1) -> bytes:
            return self._data if size < 0 else self._data[:size]

        def __exit__(self, *args: Any) -> bool:
            return False

    backing = tmp_path / "mock_gfs_cluster"
    attempts = {"create": 0}

    class _MockGoosefs:
        def __init__(self, config: Any) -> None:
            self.config = config

        def _p(self, full: str) -> Path:
            return backing / full.lstrip("/")

        def exists(self, full: str) -> bool:
            return self._p(full).exists()

        def mkdir(self, full: str, *, recursive: bool = False) -> None:
            self._p(full).mkdir(parents=recursive, exist_ok=True)

        def create_file(self, full: str, **kwargs: Any) -> _MockWriter:
            del kwargs
            attempts["create"] += 1
            return _MockWriter(self._p(full), fail_once=(attempts["create"] == 1))

        def open_file(self, full: str) -> _MockReader:
            return _MockReader(self._p(full))

        def get_status(self, full: str) -> Any:
            p = self._p(full)
            return types.SimpleNamespace(
                length=p.stat().st_size,
                is_folder=p.is_dir(),
                last_modification_time_ms=1700000000000,
                file_id=42,
                is_completed=True,
            )

        def delete(self, full: str, *, recursive: bool = False, unchecked: bool = False) -> None:
            del recursive, unchecked
            p = self._p(full)
            if p.is_file():
                p.unlink()

        def rename(self, src: str, dst: str) -> None:
            sp, dp = self._p(src), self._p(dst)
            if dp.exists():
                raise FileExistsError(dst)
            dp.parent.mkdir(parents=True, exist_ok=True)
            sp.rename(dp)

    fake_exc_mod = types.ModuleType("goosefs.exceptions")
    fake_exc_mod.RpcError = _RpcError  # type: ignore[attr-defined]
    fake_exc_mod.IoError = _IoError  # type: ignore[attr-defined]
    fake_exc_mod.MasterUnavailable = _MasterUnavailable  # type: ignore[attr-defined]
    fake_exc_mod.NoWorkerAvailable = _NoWorkerAvailable  # type: ignore[attr-defined]

    fake_gfs_mod = types.ModuleType("goosefs")
    fake_gfs_mod.Config = lambda master, properties=None: (master, properties)  # type: ignore[attr-defined]
    fake_gfs_mod.Goosefs = _MockGoosefs  # type: ignore[attr-defined]
    fake_gfs_mod.exceptions = fake_exc_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "goosefs", fake_gfs_mod)
    monkeypatch.setitem(sys.modules, "goosefs.exceptions", fake_exc_mod)
    monkeypatch.setattr("lerobot.datasets.goosefs_storage.require_package", lambda *a, **kw: None)

    cfg = GoosefsStorageConfig.from_uri("gfs://10.0.0.1:9200/datasets/retry_ds")
    adapter = GoosefsSdkAdapter(cfg, max_retries=2, retry_base_delay_s=0.01)

    local_file = tmp_path / "payload.bin"
    local_file.write_bytes(b"hello-goosefs")

    # First attempt fails with MasterUnavailable, second succeeds
    nbytes = adapter.put_file(local_file, "data/chunk-000/file-000.parquet")
    assert nbytes == len(b"hello-goosefs")
    assert attempts["create"] == 2
    assert adapter.stat_info("data/chunk-000/file-000.parquet")["etag"] == "42:1700000000000"

    # Atomic publish of meta/info.json overwrites old version and cleans .bak
    adapter.put_bytes(b'{"v": 1}', INFO_REL_PATH, overwrite=True, atomic=True)
    adapter.put_bytes(b'{"v": 2}', INFO_REL_PATH, overwrite=True, atomic=True)
    assert adapter.read_bytes(INFO_REL_PATH) == b'{"v": 2}'
    assert not adapter.exists(INFO_BAK_REL_PATH)

    adapter.put_bytes(b"previous committed metadata", metadata_path)
    original_rename = _MockGoosefs.rename

    def fail_publish(self: _MockGoosefs, src: str, dst: str) -> None:
        if ".tmp" in src:
            if failure_mode == "after_rename":
                original_rename(self, src, dst)
            raise OSError("injected metadata publication failure")
        if failure_mode == "recovery_failure":
            raise OSError("injected recovery failure")
        original_rename(self, src, dst)

    monkeypatch.setattr(_MockGoosefs, "rename", fail_publish)
    with pytest.raises(OSError, match="injected metadata publication failure"):
        if write_method == "bytes":
            adapter.put_bytes(b"replacement metadata", metadata_path)
        else:
            local_file.write_bytes(b"replacement metadata")
            adapter.put_file(local_file, metadata_path, overwrite=True, atomic=True)
    if failure_mode == "recovery_failure":
        assert not adapter.exists(metadata_path)
    else:
        expected = (
            b"replacement metadata" if failure_mode == "after_rename" else b"previous committed metadata"
        )
        assert adapter.read_bytes(metadata_path) == expected
    if failure_mode != "before_rename":
        assert adapter.read_bytes(metadata_path + ".bak") == b"previous committed metadata"
    else:
        assert not adapter.exists(metadata_path + ".bak")
    assert not list(backing.rglob(".lerobot.tmp.*"))


def test_remote_shard_uploader_releases_semaphore_on_error(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote_sem"
    cfg = GoosefsStorageConfig.from_uri(
        "gfs://10.0.0.1:9200/datasets/sem_ds",
        storage_options={"goosefs_upload_workers": "1", "goosefs_upload_max_pending": "1"},
    )
    store = FakeRemoteDatasetStore(remote_dir, cfg, fail_on_rel_path={"data/bad.parquet"})
    uploader = RemoteShardUploader(store, max_workers=1, max_pending=1)
    f = tmp_path / "bad.parquet"
    f.write_bytes(b"123")
    uploader.submit(f, "data/bad.parquet")
    with pytest.raises(RuntimeError, match="Injected upload failure"):
        uploader.wait_all(shutdown=True)
    # Local file must NOT be deleted when upload fails
    assert f.exists()


# ── 7. Phase 3: Batch Video Concurrency & Overlapping Timestamp Dedup ─────────


def test_dataset_reader_batch_deduplicates_overlapping_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify get_items() decodes overlapping timestamps in the same MP4 once per camera."""
    from lerobot.datasets import dataset_reader as dr_mod

    video_root = tmp_path / "raw_multi_cam"
    _make_synthetic_mp4(video_root / "cam_a.mp4", num_frames=15, fps=10, width=64, height=48)
    _make_synthetic_mp4(video_root / "cam_b.mp4", num_frames=15, fps=10, width=64, height=48)

    multi_cam_features = {
        **_tabular_features(),
        "observation.images.cam_a": {
            "dtype": "video",
            "shape": (48, 64, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.images.cam_b": {
            "dtype": "video",
            "shape": (48, 64, 3),
            "names": ["height", "width", "channel"],
        },
    }
    ds_root = tmp_path / "ref_multi_cam_ds"
    ds = LeRobotDataset.create(
        repo_id="test/ref_multi_cam",
        fps=10,
        features=multi_cam_features,
        root=ds_root,
        use_videos=True,
        video_mode="reference",
        video_root=str(video_root),
    )
    for step in range(10):
        ds.add_frame(
            {
                "observation.state": np.full((4,), float(step), dtype=np.float32),
                "action": np.zeros((4,), dtype=np.float32),
                "task": "multi_cam_task",
            }
        )
    ds.save_episode(
        video_refs={
            "observation.images.cam_a": ExternalVideoReference("cam_a.mp4", 0.0, 1.0),
            "observation.images.cam_b": ExternalVideoReference("cam_b.mp4", 0.0, 1.0),
        }
    )
    ds.finalize()

    # Load with overlapping 3-frame delta_timestamps windows across consecutive items [2, 3, 4]
    reloaded = LeRobotDataset(
        "test/ref_multi_cam",
        root=ds_root,
        delta_timestamps={
            "observation.images.cam_a": [-0.1, 0.0, 0.1],
            "observation.images.cam_b": [-0.1, 0.0, 0.1],
        },
        video_backend="pyav",
    )

    single_items = [reloaded[i] for i in (2, 3, 4)]

    decode_calls: list[tuple[str, int]] = []
    real_decode = dr_mod.decode_video_frames

    def _counting_decode(video_path: Path, timestamps: list[float], *args: Any, **kwargs: Any) -> Any:
        decode_calls.append((video_path.name, len(timestamps)))
        return real_decode(video_path, timestamps, *args, **kwargs)

    monkeypatch.setattr(dr_mod, "decode_video_frames", _counting_decode)
    batched_items = reloaded.__getitems__([2, 3, 4])

    # 3 items × 3 timestamps = 9 requests per camera, deduplicated to only 5 unique timestamps in 1 call per camera!
    assert len(decode_calls) == 2
    assert dict(decode_calls) == {"cam_a.mp4": 5, "cam_b.mp4": 5}

    for single, batched in zip(single_items, batched_items, strict=True):
        assert batched["observation.images.cam_a"].shape == (3, 3, 48, 64)
        assert batched["observation.images.cam_b"].shape == (3, 3, 48, 64)
        assert np.allclose(single["observation.images.cam_a"], batched["observation.images.cam_a"])
        assert np.allclose(single["observation.images.cam_b"], batched["observation.images.cam_b"])


# ── 8. Phase 4: Distributed Episode-Parallel Production Protocol ──────────────


def test_distributed_writer_preallocated_zero_rewrite_and_resume(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote_dist_prealloc"
    cfg = GoosefsStorageConfig.from_uri("gfs://10.0.0.1:9200/datasets/dist_prealloc")
    store = FakeRemoteDatasetStore(remote_dir, cfg)

    driver = GoosefsDistributedWriter(
        "gfs://10.0.0.1:9200/datasets/dist_prealloc", job_id="job_001", _remote_store=store
    )
    spec = driver.init_job(
        repo_id="test/dist_prealloc",
        fps=10,
        features=_tabular_features(),
        mode="preallocated",
        tasks=["pick", "place"],
        episode_lengths={0: 4, 1: 6, 2: 3},
    )
    assert spec.planned_episodes[1] == {"length": 6, "dataset_from_index": 4}
    assert driver.pending_episodes() == [0, 1, 2]

    # Worker A writes episode 0 and episode 2 out of order
    def _frames(ep: int, length: int, task: str) -> list[dict[str, Any]]:
        return [
            {
                "observation.state": np.full((4,), float(ep * 10 + i), dtype=np.float32),
                "action": np.full((4,), float(i), dtype=np.float32),
                "task": task,
            }
            for i in range(length)
        ]

    driver.write_episode(0, _frames(0, 4, "pick"))
    driver.write_episode(2, _frames(2, 3, "place"))

    # Simulate restart: Driver detects completed receipts and only schedules pending episode [1]
    assert driver.completed_episodes() == {0, 2}
    assert driver.pending_episodes() == [1]

    # Committing while episode 1 is still missing must raise
    with pytest.raises(ValueError, match="missing 1 episode receipt"):
        driver.commit()

    # Worker B writes pending episode 1; calling write_episode(0) again is an idempotent no-op
    puts_before_noop = len(store.put_history)
    driver.write_episode(0, _frames(0, 4, "pick"), skip_if_completed=True)
    assert len(store.put_history) == puts_before_noop

    driver.write_episode(1, _frames(1, 6, "place"))
    assert driver.pending_episodes() == []

    # Record put_history before commit to prove Zero-Rewrite (no data/ files uploaded during commit!)
    puts_before_commit = len(store.put_history)
    info = driver.commit(cleanup_staging=True)
    commit_puts = store.put_history[puts_before_commit:]

    assert not any(p.startswith("data/") for p in commit_puts)
    assert commit_puts[-1] == INFO_REL_PATH
    assert store.list_files("_staging") == []
    assert info.total_episodes == 3
    assert info.total_frames == 13
    assert info.total_tasks == 2

    reloaded = LeRobotDataset("test/dist_prealloc", root=remote_dir)
    assert reloaded.num_episodes == 3
    assert len(reloaded) == 13
    assert reloaded[0]["task"] == "pick"
    assert reloaded[4]["task"] == "place"
    assert int(reloaded[12]["episode_index"]) == 2
    assert int(reloaded[12]["index"]) == 12


def test_distributed_writer_dynamic_remap_on_commit(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote_dist_dyn"
    cfg = GoosefsStorageConfig.from_uri("gfs://10.0.0.1:9200/datasets/dist_dyn")
    store = FakeRemoteDatasetStore(remote_dir, cfg)

    dist = GoosefsDistributedWriter(
        "gfs://10.0.0.1:9200/datasets/dist_dyn", job_id="job_dyn", _remote_store=store
    )
    dist.init_job(
        repo_id="test/dist_dyn",
        fps=10,
        features=_tabular_features(),
        mode="dynamic",
    )

    # Workers write arbitrary slot IDs (10, 20) with independent local task vocabularies & frame counts
    dist.write_episode(
        10,
        [
            {
                "observation.state": np.full((4,), float(i), dtype=np.float32),
                "action": np.zeros((4,), dtype=np.float32),
                "task": "task_beta" if i == 0 else "task_alpha",
            }
            for i in range(3)
        ],
    )
    dist.write_episode(
        20,
        [
            {
                "observation.state": np.full((4,), float(100 + i), dtype=np.float32),
                "action": np.ones((4,), dtype=np.float32),
                "task": "task_alpha" if i % 2 == 0 else "task_gamma",
            }
            for i in range(5)
        ],
    )

    info = dist.commit(expected_episodes=[10, 20], cleanup_staging=True)
    assert info.total_episodes == 2
    assert info.total_frames == 8
    assert info.total_tasks == 3
    assert store.list_files("_staging") == []

    reloaded = LeRobotDataset("test/dist_dyn", root=remote_dir)
    assert reloaded.num_episodes == 2
    assert len(reloaded) == 8
    assert [reloaded[i]["task"] for i in range(8)] == [
        "task_beta",
        "task_alpha",
        "task_alpha",
        "task_alpha",
        "task_gamma",
        "task_alpha",
        "task_gamma",
        "task_alpha",
    ]
    assert [int(reloaded[i]["episode_index"]) for i in range(8)] == [0, 0, 0, 1, 1, 1, 1, 1]
    assert [int(reloaded[i]["index"]) for i in range(8)] == list(range(8))


def test_distributed_writer_reference_video_mode(tmp_path: Path) -> None:
    video_root = tmp_path / "dist_raw_videos"
    _make_synthetic_mp4(video_root / "cam/session.mp4", num_frames=20, fps=10, width=64, height=48)

    remote_dir = tmp_path / "remote_dist_ref"
    cfg = GoosefsStorageConfig.from_uri("gfs://10.0.0.1:9200/datasets/dist_ref")
    store = FakeRemoteDatasetStore(remote_dir, cfg)

    dist = GoosefsDistributedWriter(
        "gfs://10.0.0.1:9200/datasets/dist_ref", job_id="job_ref", _remote_store=store
    )
    dist.init_job(
        repo_id="test/dist_ref",
        fps=10,
        features=_video_features(height=48, width=64),
        mode="preallocated",
        video_mode="reference",
        video_root=str(video_root),
        tasks=["ref_task"],
        episode_lengths=[5, 5],
    )

    for ep in range(2):
        frames = [
            {
                "observation.state": np.full((4,), float(ep * 5 + i), dtype=np.float32),
                "action": np.zeros((4,), dtype=np.float32),
                "task": "ref_task",
            }
            for i in range(5)
        ]
        dist.write_episode(
            ep,
            frames,
            video_refs={
                "observation.images.cam_high": ExternalVideoReference(
                    "cam/session.mp4", from_timestamp=ep * 0.5, to_timestamp=(ep + 1) * 0.5
                )
            },
        )

    info = dist.commit(cleanup_staging=True)
    assert info.video_mode == "reference"
    assert store.list_files("videos") == []
    assert find_latest_commit(store) is not None

    reloaded = LeRobotDataset("test/dist_ref", root=remote_dir, video_backend="pyav")
    assert reloaded.num_episodes == 2
    assert len(reloaded) == 10
    assert reloaded[7]["observation.images.cam_high"].shape == (3, 48, 64)


# ── 8. Atomic Commit Protocol, Crash Self-Healing & Concurrent-Writer Fencing ─


def test_goosefs_commit_protocol_recovers_mid_v3_projection_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Crash after meta/commits/N.json while swapping meta/info.json must recover automatically."""
    remote_dir = tmp_path / "remote_heal"
    uri = "gfs://10.0.0.1:9200/datasets/heal_ds"
    cfg1 = GoosefsStorageConfig.from_uri(
        uri, storage_options={"goosefs_staging_dir": str(tmp_path / "staging_1")}
    )
    store1 = FakeRemoteDatasetStore(remote_dir, cfg1)

    ds1 = LeRobotDataset.create(
        repo_id="test/heal_ds",
        fps=10,
        features=_tabular_features(),
        root=uri,
        use_videos=False,
        _remote_store=store1,
    )
    for ep in range(2):
        for _ in range(3):
            ds1.add_frame(
                {
                    "observation.state": np.full((4,), float(ep), dtype=np.float32),
                    "action": np.full((4,), float(ep), dtype=np.float32),
                    "task": "t0",
                }
            )
        ds1.save_episode()
    ds1.finalize()

    latest = find_latest_commit(store1)
    assert latest is not None
    assert latest.version == 1
    assert latest.total_episodes == 2

    # Simulate hard crash right between delete(meta/info.json) and rename(tmp, meta/info.json),
    # plus a leftover .bak and an aborted future generation directory.
    store1.put_bytes(b'{"total_episodes": 0}', INFO_BAK_REL_PATH, overwrite=True)
    store1.delete(INFO_REL_PATH)
    store1.put_bytes(b'{"session_id": "dead"}', WRITING_MARKER_REL_PATH, overwrite=True)
    store1.put_bytes(b"{}", f"{GENERATIONS_REL_DIR}/000000000002-aborted/info.json", overwrite=True)

    # 1. Read-only localize_goosefs_metadata still succeeds cleanly via meta/commits/000000000001.json
    monkeypatch.setattr(
        "lerobot.datasets.goosefs_storage.create_remote_dataset_store",
        lambda *a, **kw: FakeRemoteDatasetStore(remote_dir, cfg1),
    )
    monkeypatch.setattr("lerobot.utils.constants.HF_LEROBOT_HOME", tmp_path / "cache_home")
    localized = localize_goosefs_metadata(uri)
    assert json.loads((localized / INFO_REL_PATH).read_text(encoding="utf-8"))["total_episodes"] == 2

    # 2. Resume automatically repairs standard meta/info.json, removes .bak, and prunes aborted generation
    cfg2 = GoosefsStorageConfig.from_uri(
        uri, storage_options={"goosefs_staging_dir": str(tmp_path / "staging_2")}
    )
    store2 = FakeRemoteDatasetStore(remote_dir, cfg2)
    ds2 = LeRobotDataset.resume(repo_id="test/heal_ds", root=uri, _remote_store=store2)
    assert store2.exists(INFO_REL_PATH)
    assert not store2.exists(INFO_BAK_REL_PATH)
    assert not store2.exists(f"{GENERATIONS_REL_DIR}/000000000002-aborted/info.json")

    for _ in range(3):
        ds2.add_frame(
            {
                "observation.state": np.full((4,), 2.0, dtype=np.float32),
                "action": np.full((4,), 2.0, dtype=np.float32),
                "task": "t1",
            }
        )
    ds2.save_episode()
    ds2.finalize()

    latest2 = find_latest_commit(store2)
    assert latest2 is not None
    assert latest2.version == 2
    assert latest2.total_episodes == 3

    # 3. localize_goosefs_metadata detects version 1 -> 2 automatically even with force_cache_sync=False
    localized2 = localize_goosefs_metadata(uri, force_cache_sync=False)
    assert json.loads((localized2 / INFO_REL_PATH).read_text(encoding="utf-8"))["total_episodes"] == 3


def test_goosefs_concurrent_create_and_stale_writer_fencing(tmp_path: Path) -> None:
    """Verify exclusive create lock, strict_lock on resume, and commit-version fencing for stale writers."""
    remote_dir = tmp_path / "remote_fence"
    uri = "gfs://10.0.0.1:9200/datasets/fence_ds"

    cfg_a = GoosefsStorageConfig.from_uri(
        uri,
        storage_options={
            "goosefs_staging_dir": str(tmp_path / "staging_a"),
            "goosefs_meta_sync_interval": "1",
        },
    )
    store_a = FakeRemoteDatasetStore(remote_dir, cfg_a)
    ds_a = LeRobotDataset.create(
        repo_id="test/fence_ds",
        fps=10,
        features=_tabular_features(),
        root=uri,
        use_videos=False,
        _remote_store=store_a,
    )

    # Second concurrent create() on the same empty URI must fail immediately on .lerobot_writing lock
    cfg_dup = GoosefsStorageConfig.from_uri(
        uri, storage_options={"goosefs_staging_dir": str(tmp_path / "staging_dup")}
    )
    with pytest.raises(FileExistsError, match="active writer lock"):
        LeRobotDataset.create(
            repo_id="test/fence_ds",
            fps=10,
            features=_tabular_features(),
            root=uri,
            use_videos=False,
            _remote_store=FakeRemoteDatasetStore(remote_dir, cfg_dup),
        )

    # Writer A checkpoints episode 0 (commits v1) and then stalls without finalizing
    for _ in range(3):
        ds_a.add_frame(
            {
                "observation.state": np.zeros((4,), dtype=np.float32),
                "action": np.zeros((4,), dtype=np.float32),
                "task": "from_a",
            }
        )
    ds_a.save_episode()
    assert find_latest_commit(store_a).version == 1  # type: ignore[union-attr]

    # With goosefs_strict_lock=true, resume() refuses to take over the existing lock
    cfg_strict = GoosefsStorageConfig.from_uri(
        uri,
        storage_options={
            "goosefs_staging_dir": str(tmp_path / "staging_strict"),
            "goosefs_strict_lock": "true",
        },
    )
    with pytest.raises(FileExistsError, match="active writer lock"):
        LeRobotDataset.resume(
            repo_id="test/fence_ds",
            root=uri,
            _remote_store=FakeRemoteDatasetStore(remote_dir, cfg_strict),
        )

    # Writer B resumes (taking over lock), appends episode 1, and commits v2
    cfg_b = GoosefsStorageConfig.from_uri(
        uri, storage_options={"goosefs_staging_dir": str(tmp_path / "staging_b")}
    )
    store_b = FakeRemoteDatasetStore(remote_dir, cfg_b)
    ds_b = LeRobotDataset.resume(repo_id="test/fence_ds", root=uri, _remote_store=store_b)
    for _ in range(3):
        ds_b.add_frame(
            {
                "observation.state": np.ones((4,), dtype=np.float32),
                "action": np.ones((4,), dtype=np.float32),
                "task": "from_b",
            }
        )
    ds_b.save_episode()

    # While Writer B still holds the lock, stale Writer A wakes up and tries to finalize -> fenced!
    b_lock_before = store_b.read_bytes(WRITING_MARKER_REL_PATH)
    with pytest.raises(GoosefsCommitConflictError):
        ds_a.finalize()
    # Writer B's lock must NOT have been deleted by stale Writer A
    assert store_b.read_bytes(WRITING_MARKER_REL_PATH) == b_lock_before

    # Writer B finalizes cleanly (commits v2)
    ds_b.finalize()
    assert not store_b.exists(WRITING_MARKER_REL_PATH)
    latest = find_latest_commit(store_b)
    assert latest is not None
    assert latest.version == 2
    assert latest.total_episodes == 2

    # Even if lock check were bypassed (e.g. Writer A raced directly on commit v2),
    # version-number CAS on meta/commits/000000000002.json still rejects Writer A cleanly.
    ds_a.meta._writing_session_id = None
    ds_a.meta._finalized = False
    with pytest.raises(GoosefsCommitConflictError, match="000000000002.json"):
        ds_a.meta.sync_to_remote(publish_info=True, clear_marker=False)

    reloaded = LeRobotDataset("test/fence_ds", root=remote_dir)
    assert reloaded.num_episodes == 2
    assert reloaded[3]["task"] == "from_b"


def test_goosefs_legacy_dataset_upgrade_and_generation_pruning(tmp_path: Path) -> None:
    """Legacy datasets without meta/commits/ read cleanly, upgrade on resume, and prune old generations."""
    remote_dir = tmp_path / "remote_legacy"
    uri = "gfs://10.0.0.1:9200/datasets/legacy_ds"
    cfg1 = GoosefsStorageConfig.from_uri(
        uri, storage_options={"goosefs_staging_dir": str(tmp_path / "staging_1")}
    )
    store1 = FakeRemoteDatasetStore(remote_dir, cfg1)
    ds1 = LeRobotDataset.create(
        repo_id="test/legacy_ds",
        fps=10,
        features=_tabular_features(),
        root=uri,
        use_videos=False,
        _remote_store=store1,
    )
    for _ in range(3):
        ds1.add_frame(
            {
                "observation.state": np.zeros((4,), dtype=np.float32),
                "action": np.zeros((4,), dtype=np.float32),
                "task": "legacy_task",
            }
        )
    ds1.save_episode()
    ds1.finalize()

    # Strip commits/ and generations/ to emulate a legacy pre-protocol GooseFS dataset
    store1.delete(COMMITS_REL_DIR, recursive=True)
    store1.delete(GENERATIONS_REL_DIR, recursive=True)
    assert find_latest_commit(store1) is None

    # Resume with meta_sync_interval=1 across 5 episodes -> creates commits v1..v6, prunes old generations
    cfg2 = GoosefsStorageConfig.from_uri(
        uri,
        storage_options={
            "goosefs_staging_dir": str(tmp_path / "staging_2"),
            "goosefs_meta_sync_interval": "1",
        },
    )
    store2 = FakeRemoteDatasetStore(remote_dir, cfg2)
    ds2 = LeRobotDataset.resume(repo_id="test/legacy_ds", root=uri, _remote_store=store2)
    for ep in range(1, 6):
        for _ in range(2):
            ds2.add_frame(
                {
                    "observation.state": np.full((4,), float(ep), dtype=np.float32),
                    "action": np.full((4,), float(ep), dtype=np.float32),
                    "task": f"task_{ep}",
                }
            )
        ds2.save_episode()
    ds2.finalize()

    # All commit manifests are retained permanently for monotonic fencing
    commit_files = store2.list_files(COMMITS_REL_DIR, recursive=False)
    assert len(commit_files) == 6
    # Old generation directories are pruned to the retention window (3)
    gen_dirs = {
        rel[len(f"{GENERATIONS_REL_DIR}/") :].split("/", 1)[0]
        for rel in store2.list_files(GENERATIONS_REL_DIR, recursive=True)
    }
    assert len(gen_dirs) <= 3

    reloaded = LeRobotDataset("test/legacy_ds", root=remote_dir)
    assert reloaded.num_episodes == 6
    assert len(reloaded) == 13


def test_goosefs_sdk_incomplete_listing_and_atomic_if_not_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GoosefsSdkAdapter must skip incomplete files in list_files and enforce no-replace put_bytes_if_not_exists."""

    class AlreadyExists(Exception):  # noqa: N818
        pass

    backing = tmp_path / "sdk_cluster"

    class _Writer:
        def __init__(self, target: Path) -> None:
            self._target = target
            self._buf = bytearray()

        def __enter__(self) -> _Writer:
            return self

        def write(self, data: bytes) -> int:
            self._buf.extend(data)
            return len(data)

        def __exit__(self, exc_type: Any, *args: Any) -> bool:
            if exc_type is None:
                self._target.parent.mkdir(parents=True, exist_ok=True)
                self._target.write_bytes(bytes(self._buf))
            return False

    incomplete_rel = "meta/commits/000000000002.json"

    class _MockFs:
        def __init__(self, config: Any) -> None:
            self.config = config

        def _p(self, full: str) -> Path:
            return backing / full.lstrip("/")

        def exists(self, full: str) -> bool:
            return self._p(full).exists()

        def mkdir(self, full: str, *, recursive: bool = False) -> None:
            self._p(full).mkdir(parents=recursive, exist_ok=True)

        def create_file(self, full: str, **kwargs: Any) -> _Writer:
            del kwargs
            return _Writer(self._p(full))

        def open_file(self, full: str) -> Any:
            p = self._p(full)
            return p.open("rb")

        def delete(self, full: str, *, recursive: bool = False, unchecked: bool = False) -> None:
            del recursive, unchecked
            p = self._p(full)
            if p.is_file():
                p.unlink()

        def rename(self, src: str, dst: str) -> None:
            sp, dp = self._p(src), self._p(dst)
            if dp.exists():
                raise AlreadyExists(dst)
            dp.parent.mkdir(parents=True, exist_ok=True)
            sp.rename(dp)

        def list_status(self, full: str) -> list[Any]:
            p = self._p(full)
            if not p.is_dir():
                return []
            out = []
            for child in sorted(p.iterdir()):
                child_full = "/" + child.relative_to(backing).as_posix()
                out.append(
                    types.SimpleNamespace(
                        path=child_full,
                        is_folder=child.is_dir(),
                        is_completed=not child_full.endswith(incomplete_rel),
                    )
                )
            return out

    fake_exc_mod = types.ModuleType("goosefs.exceptions")
    fake_exc_mod.RpcError = RuntimeError  # type: ignore[attr-defined]
    fake_exc_mod.IoError = OSError  # type: ignore[attr-defined]
    fake_exc_mod.MasterUnavailable = RuntimeError  # type: ignore[attr-defined]
    fake_exc_mod.NoWorkerAvailable = RuntimeError  # type: ignore[attr-defined]
    fake_exc_mod.AlreadyExists = AlreadyExists  # type: ignore[attr-defined]

    fake_gfs_mod = types.ModuleType("goosefs")
    fake_gfs_mod.Config = lambda master, properties=None: (master, properties)  # type: ignore[attr-defined]
    fake_gfs_mod.Goosefs = _MockFs  # type: ignore[attr-defined]
    fake_gfs_mod.exceptions = fake_exc_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "goosefs", fake_gfs_mod)
    monkeypatch.setitem(sys.modules, "goosefs.exceptions", fake_exc_mod)
    monkeypatch.setattr("lerobot.datasets.goosefs_storage._goosefs_available", True)
    monkeypatch.setattr("lerobot.datasets.goosefs_storage.require_package", lambda *a, **kw: None)

    cfg = GoosefsStorageConfig.from_uri("gfs://10.0.0.1:9200/datasets/sdk_proto")
    adapter = GoosefsSdkAdapter(cfg)

    adapter.put_bytes_if_not_exists(b'{"v": 1}', "meta/commits/000000000001.json")
    with pytest.raises(FileExistsError):
        adapter.put_bytes_if_not_exists(b'{"v": 2}', "meta/commits/000000000001.json")
    assert adapter.read_bytes("meta/commits/000000000001.json") == b'{"v": 1}'
    assert not list(backing.rglob(".lerobot.tmp.*"))

    # Create an incomplete 000000000002.json and verify list_files ignores it
    inc_path = backing / "datasets/sdk_proto" / incomplete_rel
    inc_path.write_bytes(b"")
    assert adapter.list_files(COMMITS_REL_DIR, recursive=False) == ["meta/commits/000000000001.json"]


def test_goosefs_opendal_if_not_exists_capability_and_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GoosefsOpenDalAdapter enforces write_with_if_not_exists and never falls back to TOCTOU."""

    class ConditionNotMatch(Exception):  # noqa: N818
        pass

    class _FakeOp:
        def __init__(self, *, supported: bool) -> None:
            self._supported = supported
            self._files: dict[str, bytes] = {}

        def capability(self) -> Any:
            return types.SimpleNamespace(write_with_if_not_exists=self._supported)

        def write(self, path: str, data: bytes, *, if_not_exists: bool = False) -> None:
            if if_not_exists and path in self._files:
                raise ConditionNotMatch(path)
            self._files[path] = data

    cfg = GoosefsStorageConfig.from_uri(
        "gfs://10.0.0.1:9200/datasets/od_proto", storage_options={"goosefs_backend": "opendal"}
    )
    adapter_ok = GoosefsOpenDalAdapter(cfg)
    fake_ok = _FakeOp(supported=True)
    monkeypatch.setattr(adapter_ok, "_get_op", lambda: fake_ok)
    adapter_ok.put_bytes_if_not_exists(b"first", "meta/commits/000000000001.json")
    with pytest.raises(FileExistsError):
        adapter_ok.put_bytes_if_not_exists(b"second", "meta/commits/000000000001.json")
    assert fake_ok._files["meta/commits/000000000001.json"] == b"first"

    adapter_no = GoosefsOpenDalAdapter(cfg)
    monkeypatch.setattr(adapter_no, "_get_op", lambda: _FakeOp(supported=False))
    with pytest.raises(NotImplementedError, match="write_with_if_not_exists"):
        adapter_no.put_bytes_if_not_exists(b"first", "meta/commits/000000000001.json")


def test_distributed_writer_duplicate_commit_fenced(tmp_path: Path) -> None:
    """A second driver commit on an already-committed GooseFS dataset raises GoosefsCommitConflictError."""
    remote_dir = tmp_path / "remote_dist_fence"
    cfg = GoosefsStorageConfig.from_uri("gfs://10.0.0.1:9200/datasets/dist_fence")
    store = FakeRemoteDatasetStore(remote_dir, cfg)
    dist = GoosefsDistributedWriter(
        "gfs://10.0.0.1:9200/datasets/dist_fence", job_id="job_fence", _remote_store=store
    )
    dist.init_job(
        repo_id="test/dist_fence",
        fps=10,
        features=_tabular_features(),
        mode="preallocated",
        tasks=["t0"],
        episode_lengths=[3],
    )
    dist.write_episode(
        0,
        [
            {
                "observation.state": np.zeros((4,), dtype=np.float32),
                "action": np.zeros((4,), dtype=np.float32),
                "task": "t0",
            }
            for _ in range(3)
        ],
    )
    dist.commit(cleanup_staging=False)
    with pytest.raises(GoosefsCommitConflictError):
        dist.commit(cleanup_staging=False)
