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
"""Benchmark GooseFS dataset write throughput (encode vs reference) and batched read throughput.

Example usage:
    # Local SSD baseline
    uv run python benchmarks/goosefs_dataset_benchmark.py --root /tmp/bench_local --episodes 20 --frames-per-episode 30

    # GooseFS SDK write + streaming read
    uv run python benchmarks/goosefs_dataset_benchmark.py \
        --root gfs://127.0.0.1:9200/bench/ds_sdk \
        --backend sdk --write-type CACHE_THROUGH --episodes 20 --frames-per-episode 30

    # GooseFS OpenDAL backend comparison
    uv run python benchmarks/goosefs_dataset_benchmark.py \
        --root gfs://127.0.0.1:9200/bench/ds_opendal \
        --backend opendal --episodes 20 --frames-per-episode 30
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import av
import numpy as np

from lerobot.datasets import ExternalVideoReference, LeRobotDataset, StreamingLeRobotDataset
from lerobot.datasets.storage import is_goosefs_uri


def _build_features(num_cameras: int, height: int, width: int) -> dict[str, dict[str, Any]]:
    features: dict[str, dict[str, Any]] = {
        "observation.state": {"dtype": "float32", "shape": (14,), "names": [f"s{i}" for i in range(14)]},
        "action": {"dtype": "float32", "shape": (14,), "names": [f"a{i}" for i in range(14)]},
    }
    for c in range(num_cameras):
        features[f"observation.images.cam_{c}"] = {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channel"],
        }
    return features


def _generate_reference_videos(
    video_dir: Path, *, num_cameras: int, num_frames: int, fps: int, height: int, width: int
) -> list[str]:
    rel_paths: list[str] = []
    for c in range(num_cameras):
        rel = f"cam_{c}/session.mp4"
        dst = video_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(dst), mode="w", options={"movflags": "faststart"}) as container:
            stream = container.add_stream("mpeg4", rate=fps)
            stream.width = width
            stream.height = height
            stream.pix_fmt = "yuv420p"
            for i in range(num_frames):
                img: np.ndarray = np.full(
                    (height, width, 3), fill_value=(i * 13 + c * 31) % 255, dtype=np.uint8
                )
                frame = av.VideoFrame.from_ndarray(img, format="rgb24")
                for pkt in stream.encode(frame):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)
        rel_paths.append(rel)
    return rel_paths


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    features = _build_features(args.cameras, args.height, args.width)
    storage_options: dict[str, str] | None = None
    if is_goosefs_uri(args.root):
        storage_options = {
            "goosefs_backend": args.backend,
            "goosefs_write_type": args.write_type,
            "goosefs_upload_workers": str(args.upload_workers),
        }

    total_frames = args.episodes * args.frames_per_episode
    t_start = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="lerobot-gfs-bench-ref-") as ref_tmp:
        video_root: str | None = None
        ref_rel_paths: list[str] = []
        if args.video_mode == "reference":
            video_root = args.video_root or ref_tmp
            if args.video_root is None:
                ref_rel_paths = _generate_reference_videos(
                    Path(video_root),
                    num_cameras=args.cameras,
                    num_frames=total_frames,
                    fps=args.fps,
                    height=args.height,
                    width=args.width,
                )
            else:
                ref_rel_paths = [f"cam_{c}/session.mp4" for c in range(args.cameras)]

        ds = LeRobotDataset.create(
            repo_id="bench/goosefs_perf",
            fps=args.fps,
            features=features,
            root=args.root,
            use_videos=args.cameras > 0,
            video_mode=args.video_mode if args.video_mode == "reference" else None,
            video_root=video_root,
            storage_options=storage_options,
        )

        state: np.ndarray = np.zeros((14,), dtype=np.float32)
        action: np.ndarray = np.ones((14,), dtype=np.float32)
        img: np.ndarray = np.zeros((args.height, args.width, 3), dtype=np.uint8)

        for ep in range(args.episodes):
            for _step in range(args.frames_per_episode):
                frame: dict[str, Any] = {
                    "observation.state": state,
                    "action": action,
                    "task": "benchmark_task",
                }
                if args.video_mode == "encode":
                    for c in range(args.cameras):
                        frame[f"observation.images.cam_{c}"] = img
                ds.add_frame(frame)

            if args.video_mode == "reference":
                from_ts = (ep * args.frames_per_episode) / float(args.fps)
                to_ts = ((ep + 1) * args.frames_per_episode) / float(args.fps)
                refs = {
                    f"observation.images.cam_{c}": ExternalVideoReference(
                        source_path=ref_rel_paths[c],
                        from_timestamp=from_ts,
                        to_timestamp=to_ts,
                    )
                    for c in range(args.cameras)
                }
                ds.save_episode(video_refs=refs, compute_video_stats=not args.skip_video_stats)
            else:
                ds.save_episode()

        t_finalize_start = time.monotonic()
        ds.finalize()
        t_end = time.monotonic()

        results: dict[str, Any] = {
            "root": args.root,
            "backend": args.backend if is_goosefs_uri(args.root) else "local",
            "video_mode": args.video_mode,
            "episodes": args.episodes,
            "frames_per_episode": args.frames_per_episode,
            "total_frames": total_frames,
            "cameras": args.cameras,
            "write_total_s": round(t_end - t_start, 3),
            "finalize_s": round(t_end - t_finalize_start, 3),
            "write_fps": round(total_frames / max(t_end - t_start, 1e-6), 2),
        }

        if args.bench_read:
            r0 = time.monotonic()
            if is_goosefs_uri(args.root):
                reader_ds = StreamingLeRobotDataset(
                    repo_id="bench/goosefs_perf",
                    root=args.root,
                    storage_options=storage_options,
                    video_backend="pyav",
                    repeat=False,
                )
                n_read = sum(
                    1 for _, _ in zip(range(min(total_frames, args.read_frames)), reader_ds, strict=False)
                )
            else:
                map_ds = LeRobotDataset("bench/goosefs_perf", root=args.root, video_backend="pyav")
                n_target = min(len(map_ds), args.read_frames)
                batch = map_ds[0:n_target]
                n_read = len(batch)
            r_elapsed = max(time.monotonic() - r0, 1e-6)
            results["read_frames"] = n_read
            results["read_s"] = round(r_elapsed, 3)
            results["read_fps"] = round(n_read / r_elapsed, 2)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark LeRobotDataset GooseFS write & read performance.")
    parser.add_argument("--root", type=str, required=True, help="Local path or gfs:///goosefs:// URI")
    parser.add_argument("--backend", choices=("sdk", "opendal"), default="sdk")
    parser.add_argument(
        "--write-type",
        choices=("MUST_CACHE", "TRY_CACHE", "CACHE_THROUGH", "THROUGH", "ASYNC_THROUGH"),
        default="CACHE_THROUGH",
    )
    parser.add_argument("--video-mode", choices=("encode", "reference"), default="encode")
    parser.add_argument("--video-root", type=str, default=None, help="Existing video_root for reference mode")
    parser.add_argument("--skip-video-stats", action="store_true")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--frames-per-episode", type=int, default=30)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--cameras", type=int, default=2)
    parser.add_argument("--height", type=int, default=120)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--upload-workers", type=int, default=4)
    parser.add_argument("--bench-read", action="store_true")
    parser.add_argument("--read-frames", type=int, default=34)
    args = parser.parse_args()

    metrics = run_benchmark(args)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
