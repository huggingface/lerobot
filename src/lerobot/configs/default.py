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

import logging
from dataclasses import dataclass, field
from typing import Literal

from lerobot.transforms import DatasetTransformStep, ImageTransformsConfig, UseImagenetStatsTransformStep
from lerobot.utils.hub import validate_dataset_subfolder
from lerobot.utils.import_utils import get_safe_default_video_backend

from .types import StreamingSamplingStrategy
from .video import DEFAULT_DEPTH_UNIT, DEPTH_METER_UNIT, DEPTH_MILLIMETER_UNIT

logger = logging.getLogger(__name__)


@dataclass
class DatasetConfig:
    repo_id: str
    # Hub repository type: "dataset" (default) or "bucket" for an HF Storage Bucket
    # (hf://buckets/). Whether a bucket needs streaming=true depends on the dataset's
    # storage format, so that is checked at load time in the dataset factory.
    repo_type: Literal["dataset", "bucket"] = "dataset"
    # Root directory for a concrete local dataset tree (e.g. 'dataset/path'). If None, local datasets are
    # looked up under $HF_LEROBOT_HOME/repo_id and Hub downloads use a revision-safe cache under $HF_LEROBOT_HOME/hub.
    # With streaming=true, an 'hf://buckets/OWNER/BUCKET' URI is also accepted and implies repo_type="bucket".
    # With a subfolder, this is the local copy of the repository or local metadata cache and the dataset lives in root/subfolder.
    root: str | None = None
    # Path of the dataset inside its Hub repository or Storage Bucket, for repositories or buckets that hold several datasets.
    # Only this folder is downloaded or synced.
    subfolder: str | None = None
    episodes: list[int] | None = None
    # Episode indices to drop (e.g. corrupt or heterogeneous ones). Applied on top of `episodes`.
    exclude_episodes: list[int] | None = None
    image_transforms: ImageTransformsConfig = field(default_factory=ImageTransformsConfig)
    # Deterministic per-sample transforms applied in order on CPU workers after decoding. A new list
    # replaces the default, which normalizes the RGB cameras with the ImageNet statistics.
    transforms: list[DatasetTransformStep] = field(default_factory=lambda: [UseImagenetStatsTransformStep()])
    revision: str | None = None
    video_backend: str = field(default_factory=get_safe_default_video_backend)
    # When True, RGB video frames are returned as uint8 tensors (0-255) instead of float32 (0.0-1.0).
    # This reduces memory and speeds up DataLoader IPC. The training pipeline handles the conversion.
    return_uint8: bool = False
    # Physical unit depth maps are dequantized to at load time: "mm" (millimeters) or "m" (metres).
    # Has no effect on datasets without depth cameras.
    depth_output_unit: str = DEFAULT_DEPTH_UNIT
    # Tolerance in seconds to check that timestamps, decoded video frames and `delta_timestamps`
    # are in sync with the fps of the dataset.
    tolerance_s: float = 1e-4
    streaming: bool = False
    # Complete episodes mixed by the exact-coverage sampler of each DataLoader worker. None mixes
    # 32 episodes for the rank and gives each of the N workers 32/N; a larger pool mixes more
    # episodes in each batch, but uses more memory and fetches more data before the first sample.
    streaming_episode_pool_size: int | None = None
    # Round-robin trades frame-weighted sampling for more even resident-episode mixing.
    streaming_sampling_strategy: StreamingSamplingStrategy = StreamingSamplingStrategy.REMAINING
    # Complete episodes fetched ahead of the current admission frontier.
    streaming_prefetch_episodes: int = 8
    # Hard per-rank cap for synthesized episode-video bytes.
    streaming_byte_budget_gb: float = 8.0
    # Parallel sample assembly/decode workers and their bounded in-order result queue.
    streaming_decode_threads: int = 2
    streaming_decoded_queue_size: int = 8
    # Per-rank native HTTP limits. None preserves the fetcher's worker-derived default.
    streaming_native_http_connections: int | None = None
    streaming_native_http_subranges: int = 1
    # Seconds to wait for another process that builds the same MP4 sidecar.
    streaming_sidecar_lock_timeout_s: float = 30 * 60
    # Maximum open video decoders. Streaming: per rank, None covers every camera in the episode pool.
    # Map-style: only for non-default storage formats (e.g. lance), per DataLoader worker.
    video_decoder_cache_size: int | None = None
    # Fraction of episodes held out per task for offline evaluation (0.0 = disabled).
    eval_split: float = 0.0
    # Storage connection options (string keys and values) for Lance dataset backends.
    # Configs are logged and saved; credential-like entries are removed in __post_init__.
    storage_options: dict[str, str] | None = None
    # Override frame offsets by feature key. Omitted keys keep their model defaults.
    # None reads only the current frame. [0] also returns a time mask.
    delta_indices: dict[str, list[int] | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.repo_type not in ("dataset", "bucket"):
            raise ValueError(f"repo_type must be 'dataset' or 'bucket', got {self.repo_type!r}")
        validate_dataset_subfolder(self.subfolder)
        if self.streaming and self.storage_options is not None:
            raise ValueError("dataset.storage_options is not supported with dataset.streaming=true.")
        if self.storage_options and any(key.lower() == "revision" for key in self.storage_options):
            raise ValueError(
                "dataset.storage_options must not contain 'revision'; use dataset.revision instead."
            )
        if self.storage_options:
            credential_keys = sorted(
                key for key in self.storage_options if "token" in key.lower() or "key" in key.lower()
            )
            if credential_keys:
                logger.warning(
                    "Removing credential-like entries from dataset.storage_options (%s) because training "
                    "configs are saved to disk. Provide these credentials through environment variables instead.",
                    ", ".join(credential_keys),
                )
                self.storage_options = {
                    key: value for key, value in self.storage_options.items() if key not in credential_keys
                }
        if self.eval_split != 0.0 and self.streaming:
            raise ValueError(
                "eval_split requires map-style datasets and is not supported with dataset.streaming=true."
            )
        if self.depth_output_unit not in (DEPTH_METER_UNIT, DEPTH_MILLIMETER_UNIT):
            raise ValueError(
                f"depth_output_unit must be '{DEPTH_METER_UNIT}' or '{DEPTH_MILLIMETER_UNIT}', got {self.depth_output_unit!r}"
            )
        if not (0.0 <= self.eval_split < 1.0):
            raise ValueError(f"eval_split must be in [0.0, 1.0), got {self.eval_split}")
        self.streaming_sampling_strategy = StreamingSamplingStrategy(self.streaming_sampling_strategy)
        if self.streaming_episode_pool_size is not None and self.streaming_episode_pool_size <= 0:
            raise ValueError("streaming_episode_pool_size must be positive")
        if self.streaming_prefetch_episodes < 0:
            raise ValueError("streaming_prefetch_episodes must be non-negative")
        if self.streaming_byte_budget_gb <= 0:
            raise ValueError("streaming_byte_budget_gb must be positive")
        if self.streaming_decode_threads <= 0:
            raise ValueError("streaming_decode_threads must be positive")
        if self.streaming_decoded_queue_size <= 0:
            raise ValueError("streaming_decoded_queue_size must be positive")
        if self.video_decoder_cache_size is not None and self.video_decoder_cache_size <= 0:
            raise ValueError("video_decoder_cache_size must be positive")
        if self.streaming_native_http_connections is not None and self.streaming_native_http_connections <= 0:
            raise ValueError("streaming_native_http_connections must be positive")
        if self.streaming_native_http_subranges <= 0:
            raise ValueError("streaming_native_http_subranges must be positive")
        if self.streaming_sidecar_lock_timeout_s <= 0:
            raise ValueError("streaming_sidecar_lock_timeout_s must be positive")
        if self.episodes is not None:
            if any(ep < 0 for ep in self.episodes):
                raise ValueError(
                    f"Episode indices must be non-negative, got: {[ep for ep in self.episodes if ep < 0]}"
                )
            if len(self.episodes) != len(set(self.episodes)):
                duplicates = sorted({ep for ep in self.episodes if self.episodes.count(ep) > 1})
                raise ValueError(f"Episode indices contain duplicates: {duplicates}")
        if self.exclude_episodes is not None:
            negative_episodes = [episode for episode in self.exclude_episodes if episode < 0]
            if negative_episodes:
                logger.warning(
                    "Ignoring negative exclude_episodes entries: %s",
                    negative_episodes,
                )
                self.exclude_episodes = [episode for episode in self.exclude_episodes if episode >= 0]


@dataclass
class MultiDatasetConfig:
    """Datasets that are loaded as one. Every entry is a complete ``DatasetConfig``."""

    datasets: list[DatasetConfig]

    def __post_init__(self) -> None:
        if self.streaming:
            raise NotImplementedError("Streaming multiple datasets is not supported yet.")
        if any(dataset.eval_split for dataset in self.datasets):
            raise NotImplementedError("`eval_split` is not supported with multiple datasets.")
        locations = [(dataset.repo_id, dataset.subfolder) for dataset in self.datasets]
        if len(set(locations)) != len(locations):
            raise ValueError("A dataset is listed more than once.")

    @property
    def streaming(self) -> bool:
        return any(dataset.streaming for dataset in self.datasets)


TRACKIO_RESUME_MODES = frozenset({"allow", "must", "never"})


@dataclass
class TrackioConfig:
    """Training run tracking with Trackio (https://huggingface.co/docs/trackio).

    On by default. Runs go to a Hugging Face Space (see `space_id`), or stay local (`trackio show`) with
    `push_to_hub=false` or when no Space can be used.
    """

    enable: bool = True
    # Opt in with False to duplicate checkpoint weights in Trackio; Hub uploads are configured separately.
    disable_artifact: bool = True
    project: str = "lerobot"
    # Hugging Face Space (`user/space`) to sync the run to, created if missing. Defaults to
    # `$TRACKIO_SPACE_ID`, else the private `<user>/lerobot-trackio` when logged in to the Hub.
    space_id: str | None = None
    # False keeps the run in the local database only, ignoring `$TRACKIO_SPACE_ID`. Remote jobs need True.
    push_to_hub: bool = True
    # Whether a newly created Space is private. Ignored if the Space already exists.
    # Defaults to True for the automatically selected <user>/lerobot-trackio Space.
    private: bool | None = None
    # Run name. Defaults to "<job_name>-<short id>", persisted in the checkpoint so resuming reattaches to it.
    run_name: str | None = None
    # Allowed values: 'allow', 'must', 'never'. Defaults to 'allow' when resuming a checkpoint that stored a
    # run_name (reattach if the run exists, else start a new run under that name) and to 'never' otherwise.
    resume: str | None = None
    # Store the run's console output (stdout and stderr, so prints, logs and tracebacks) with the run,
    # viewable and downloadable from its dashboard page. The launch command is recorded either way.
    capture_console: bool = True

    def __post_init__(self) -> None:
        if self.resume is not None and self.resume not in TRACKIO_RESUME_MODES:
            raise ValueError(
                f"trackio.resume must be one of {sorted(TRACKIO_RESUME_MODES)}, got {self.resume!r}."
            )


@dataclass
class EvalConfig:
    n_episodes: int = 50
    # `batch_size` specifies the number of environments to use in a gym.vector.VectorEnv.
    # Set to 0 for auto-tuning based on available CPU cores and n_episodes.
    batch_size: int = 0
    # `use_async_envs` specifies whether to use asynchronous environments (multiprocessing).
    # Defaults to True; automatically downgraded to SyncVectorEnv when batch_size=1.
    use_async_envs: bool = True
    # Whether to record eval rollouts as a LeRobot dataset on disk.
    recording: bool = False
    # If set, push recorded eval datasets to the Hub under this repo id (one repo per task,
    # suffixed by task and env index). Requires recording=true.
    recording_repo_id: str | None = None
    # Whether the pushed recording repositories should be private.
    recording_private: bool = False
    # Cap each episode at this many steps (the env's own limit still applies when lower).
    # For quick end-to-end checks such as CI; success rates from capped episodes are not meaningful.
    max_episode_steps: int | None = None

    def __post_init__(self) -> None:
        if self.recording_repo_id is not None and not self.recording:
            raise ValueError("eval.recording_repo_id requires eval.recording=true.")
        if self.max_episode_steps is not None and self.max_episode_steps < 1:
            raise ValueError(f"eval.max_episode_steps must be at least 1, got {self.max_episode_steps}.")
        if self.n_episodes < 1:
            raise ValueError(f"eval.n_episodes must be at least 1, got {self.n_episodes}.")
        if self.batch_size < 0:
            raise ValueError(f"eval.batch_size must be at least 0, got {self.batch_size}.")
        if self.batch_size == 0:
            self.batch_size = self._auto_batch_size()
        if self.batch_size > self.n_episodes:
            self.batch_size = self.n_episodes

    def _auto_batch_size(self) -> int:
        """Pick batch_size based on CPU cores, capped by n_episodes."""
        import math
        import os

        cpu_cores = os.cpu_count() or 4
        # Each async env worker needs ~1 core; leave headroom for main process + inference.
        by_cpu = max(1, math.floor(cpu_cores * 0.7))
        return min(by_cpu, self.n_episodes, 64)


@dataclass
class PeftConfig:
    # PEFT offers many fine-tuning methods, layer adapters being the most common and currently also the most
    # effective methods so we'll focus on those in this high-level config interface.

    # Either a string (module name suffix or 'all-linear'), a list of module name suffixes or a regular expression
    # describing module names to target with the configured PEFT method. Some policies have a default value for this
    # so that you don't *have* to choose which layers to adapt but it might still be worthwhile depending on your case.
    target_modules: list[str] | str | None = None

    # Names/suffixes of modules to fully fine-tune and store alongside adapter weights. Useful for layers that are
    # not part of a pre-trained model (e.g., action state projections). Depending on the policy this defaults to layers
    # that are newly created in pre-trained policies. If you're fine-tuning an already trained policy you might want
    # to set this to `[]`. Corresponds to PEFT's `modules_to_save`.
    full_training_modules: list[str] | None = None

    # The PEFT (adapter) method to apply to the policy. Needs to be a valid PEFT type.
    method_type: str = "LORA"

    # Adapter initialization method. Look at the specific PEFT adapter documentation for defaults.
    init_type: str | None = None

    # We expect that all PEFT adapters are in some way doing rank-decomposition therefore this parameter specifies
    # the rank used for the adapter. In general a higher rank means more trainable parameters and closer to full
    # fine-tuning.
    r: int = 16

    # Alpha parameter for LoRA scaling (scaling = lora_alpha / r).
    # In general, a higher alpha means stronger adaptation signal.
    # If None, the PEFT library defaults to alpha=8, which may dampen high-rank adapters.
    # Common values are r (alpha == rank) or 2*r.
    lora_alpha: int | None = None


@dataclass
class JobConfig:
    # Where training runs. None (omitted) or "local" runs on this machine.
    # Any other value is an HF Jobs flavor and submits the run to HF Jobs.
    # List available flavors + pricing with `hf jobs hardware` command.
    target: str | None = None
    # Runtime image for the remote job (ignored for local runs).
    image: str = "cr.hf.co/lerobot/lerobot-images:latest-gpu"
    # Max wall-clock for the remote job as an HF Jobs duration string (e.g. "2h").
    # Defaults to "2d": We pass an explicit, generous cap instead. Set a smaller
    # value to fail fast, or a larger one for long runs.
    timeout: str | None = "2d"
    # Submit and exit instead of streaming the job logs in the foreground.
    detach: bool = False
    # Extra tags attached to the HF job and to any dataset this run pushes to the
    # Hub. A "lerobot" tag is always added; e.g. --job.tags '["lelab"]' adds more.
    tags: list[str] = field(default_factory=list)

    # Two entry points to the same predicate: the staticmethod tests a raw target string
    # straight from argv (before any JobConfig exists, to decide dispatch early), while the
    # property is the ergonomic accessor for code that already holds a config instance.
    @staticmethod
    def is_remote_target(target: str | None) -> bool:
        """True when `target` names an HF Jobs flavor rather than a local run."""
        return target not in (None, "local")

    @property
    def is_remote(self) -> bool:
        """True when training should run on HF Jobs rather than this machine."""
        return self.is_remote_target(self.target)
