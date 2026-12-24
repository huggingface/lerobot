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
"""Live-cluster integration tests for GooseFS dataset write, resume, streaming read, and reference mode.

Skipped automatically unless ``GOOSEFS_IT_MASTER_ADDR`` is set (e.g. ``127.0.0.1:9200``)
and the ``goosefs`` Python SDK is installed.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("av")
pytest.importorskip("lerobot.datasets")

import av
import numpy as np

from lerobot.datasets import (  # noqa: E402
    ExternalVideoReference,
    GoosefsDistributedWriter,
    LeRobotDataset,
    StreamingLeRobotDataset,
)
from lerobot.datasets.goosefs_storage import create_remote_dataset_store
from lerobot.utils.import_utils import _goosefs_available, _opendal_available

pytestmark = [pytest.mark.dataset, pytest.mark.goosefs]

_IT_MASTER = os.environ.get("GOOSEFS_IT_MASTER_ADDR", "").strip()
_SKIP_REASON = "Set GOOSEFS_IT_MASTER_ADDR (e.g. 127.0.0.1:9200) with goosefs SDK installed to run."


def _features() -> dict[str, dict[str, Any]]:
    return {
        "observation.state": {"dtype": "float32", "shape": (4,), "names": ["j0", "j1", "j2", "j3"]},
        "action": {"dtype": "float32", "shape": (4,), "names": ["a0", "a1", "a2", "a3"]},
        "observation.images.cam_high": {
            "dtype": "video",
            "shape": (48, 64, 3),
            "names": ["height", "width", "channel"],
        },
    }


def _make_mp4(path: Path, *, num_frames: int = 20, fps: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w", options={"movflags": "faststart"}) as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = 64
        stream.height = 48
        stream.pix_fmt = "yuv420p"
        for i in range(num_frames):
            img = np.full((48, 64, 3), fill_value=(i * 19) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


@pytest.mark.skipif(not (_IT_MASTER and _goosefs_available), reason=_SKIP_REASON)
@pytest.mark.parametrize("write_type", ["CACHE_THROUGH", "MUST_CACHE", "THROUGH"])
def test_live_goosefs_write_resume_and_streaming_read(write_type: str) -> None:
    run_id = uuid.uuid4().hex[:8]
    uri = f"gfs://{_IT_MASTER}/lerobot_it/{run_id}_{write_type.lower()}"
    opts = {"goosefs_write_type": write_type}

    ds = LeRobotDataset.create(
        repo_id=f"it/live_{run_id}",
        fps=10,
        features=_features(),
        root=uri,
        use_videos=True,
        storage_options=opts,
    )
    for ep in range(2):
        for step in range(4):
            ds.add_frame(
                {
                    "observation.state": np.full((4,), float(ep + step), dtype=np.float32),
                    "action": np.ones((4,), dtype=np.float32),
                    "observation.images.cam_high": np.full(
                        (48, 64, 3), (ep * 60 + step) % 255, dtype=np.uint8
                    ),
                    "task": "live_task",
                }
            )
        ds.save_episode()
    ds.finalize()

    # Resume and append 1 more episode
    ds2 = LeRobotDataset.resume(repo_id=f"it/live_{run_id}", root=uri, storage_options=opts)
    for step in range(4):
        ds2.add_frame(
            {
                "observation.state": np.full((4,), float(10 + step), dtype=np.float32),
                "action": np.zeros((4,), dtype=np.float32),
                "observation.images.cam_high": np.full((48, 64, 3), 200, dtype=np.uint8),
                "task": "live_task",
            }
        )
    ds2.save_episode()
    ds2.finalize()

    # Stream back directly from GooseFS via StreamingLeRobotDataset
    stream_ds = StreamingLeRobotDataset(
        repo_id=f"it/live_{run_id}",
        root=uri,
        storage_options=opts,
        video_backend="pyav",
        repeat=False,
    )
    samples = [sample for _, sample in zip(range(4), stream_ds, strict=False)]
    assert len(samples) == 4
    assert samples[0]["observation.images.cam_high"].shape == (3, 48, 64)


@pytest.mark.skipif(
    not (_IT_MASTER and _goosefs_available and _opendal_available),
    reason="Requires GOOSEFS_IT_MASTER_ADDR, goosefs, and opendal.",
)
def test_live_goosefs_opendal_backend_parity() -> None:
    run_id = uuid.uuid4().hex[:8]
    uri = f"gfs://{_IT_MASTER}/lerobot_it/opendal_{run_id}"
    ds = LeRobotDataset.create(
        repo_id=f"it/opendal_{run_id}",
        fps=10,
        features={
            "observation.state": {"dtype": "float32", "shape": (4,), "names": ["j0", "j1", "j2", "j3"]},
            "action": {"dtype": "float32", "shape": (4,), "names": ["a0", "a1", "a2", "a3"]},
        },
        root=uri,
        use_videos=False,
        storage_options={"goosefs_backend": "opendal"},
    )
    for _ in range(3):
        ds.add_frame(
            {
                "observation.state": np.ones((4,), dtype=np.float32),
                "action": np.zeros((4,), dtype=np.float32),
                "task": "od_task",
            }
        )
    ds.save_episode()
    ds.finalize()


@pytest.mark.skipif(not (_IT_MASTER and _goosefs_available), reason=_SKIP_REASON)
def test_live_goosefs_reference_mode_and_distributed_commit(tmp_path: Path) -> None:
    run_id = uuid.uuid4().hex[:8]
    video_root = f"gfs://{_IT_MASTER}/lerobot_it/raw_videos_{run_id}"
    ds_root = f"gfs://{_IT_MASTER}/lerobot_it/dist_ref_{run_id}"

    local_mp4 = tmp_path / "ep0.mp4"
    _make_mp4(local_mp4, num_frames=20, fps=10)
    vstore = create_remote_dataset_store(video_root)
    try:
        vstore.put_file(local_mp4, "cam_high/ep0.mp4", overwrite=True)
    finally:
        vstore.close()

    with GoosefsDistributedWriter(ds_root, job_id=f"job_{run_id}") as dist:
        dist.init_job(
            repo_id=f"it/dist_ref_{run_id}",
            fps=10,
            features=_features(),
            mode="preallocated",
            video_mode="reference",
            video_root=video_root,
            tasks=["pick"],
            episode_lengths={0: 10},
        )
        frames = [
            {
                "observation.state": np.full((4,), float(i), dtype=np.float32),
                "action": np.zeros((4,), dtype=np.float32),
                "task": "pick",
            }
            for i in range(10)
        ]
        dist.write_episode(
            0,
            frames,
            video_refs={"observation.images.cam_high": ExternalVideoReference("cam_high/ep0.mp4", 0.0, 1.0)},
        )
        info = dist.commit()
        assert info.total_episodes == 1
        assert info.total_frames == 10
        assert info.video_mode == "reference"
