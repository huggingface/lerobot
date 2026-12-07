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
"""Training run tracking with Trackio (https://huggingface.co/docs/trackio).

Runs live in a local SQLite database under ``~/.cache/huggingface/trackio`` and are viewed with
``trackio show --project <project>``. With ``--trackio.push_to_hub`` (the default) they are also synced live
to a Hugging Face Space: ``--trackio.space_id``, else ``TRACKIO_SPACE_ID``, else the user's private
``<user>/lerobot-trackio`` Space. A Space is the only option that survives a remote job. A local run can
still be uploaded after training with ``trackio sync``.
"""

import logging
import os
import uuid
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from huggingface_hub import HfApi, SpaceInfo, get_token
from huggingface_hub.constants import SAFETENSORS_INDEX_FILE, SAFETENSORS_SINGLE_FILE
from huggingface_hub.errors import BucketNotFoundError, RepositoryNotFoundError
from huggingface_hub.utils import httpx
from termcolor import colored

from lerobot.configs.default import TrackioConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.checkpoint import safetensors_shard_names
from lerobot.utils.constants import PRETRAINED_MODEL_DIR
from lerobot.utils.import_utils import _trackio_available, require_package

if TYPE_CHECKING or _trackio_available:
    import trackio

TRACKIO_MODES = frozenset({"train", "eval"})

# Space, in the user's namespace, a run syncs to when neither --trackio.space_id nor TRACKIO_SPACE_ID is set.
DEFAULT_TRACKIO_SPACE = "lerobot-trackio"


def cfg_to_group(cfg: TrainPipelineConfig) -> str:
    """Return the Trackio group for a run, built from what the run trains on."""
    trainable_kind = "reward_model" if cfg.is_reward_model_training else "policy"
    parts = [f"{trainable_kind}:{cfg.trainable_config.type}", f"seed:{cfg.seed}"]
    if cfg.dataset is not None:
        parts.append(f"dataset:{cfg.dataset.repo_id}")
    if cfg.env is not None:
        parts.append(f"env:{cfg.env.type}")
    return "-".join(parts)


def get_safe_artifact_name(name: str) -> str:
    """Trackio addresses artifacts as ``project/name:alias``, so neither separator may appear in the name."""
    return name.replace(":", "_").replace("/", "_")


def resolve_default_space(api: HfApi, username: str, private: bool | None) -> tuple[str, bool]:
    """Return ``(space_id, private)`` for the user's default ``<username>/lerobot-trackio`` Space.

    The Space is private unless ``private`` is False. Trackio applies ``private`` only when it creates a
    Space and keeps logging to the bucket an existing Space mounts, so an existing default Space must be
    private and so must its bucket. A frozen (static) Space can't take new logs. Raises ValueError when the
    Space can't be used as is; nothing is stored on the config, so a caller can retry after fixing it.
    """
    space_id = f"{username}/{DEFAULT_TRACKIO_SPACE}"
    private = True if private is None else private
    try:
        space = api.space_info(space_id)
    except RepositoryNotFoundError:
        return space_id, private  # Trackio creates it with a new bucket of the same visibility.
    if space.sdk == "static":
        raise ValueError(
            f"The default Trackio Space {space_id} is frozen and can't take new logs. Choose another with "
            "`--trackio.space_id`."
        )
    if private:
        if not space.private:
            raise ValueError(
                f"The default Trackio Space {space_id} is public. Make it private, choose another with "
                "`--trackio.space_id`, or pass `--trackio.private=false` to use it publicly."
            )
        for bucket_id in _mounted_bucket_ids(api, space):
            try:
                bucket_private = api.bucket_info(bucket_id).private
            except BucketNotFoundError:
                continue
            if not bucket_private:
                raise ValueError(
                    f"The default Trackio Space {space_id} logs to the public bucket {bucket_id}. Make the "
                    "bucket private, choose another Space with `--trackio.space_id`, or pass "
                    "`--trackio.private=false` to use it publicly."
                )
    return space_id, private


def _mounted_bucket_ids(api: HfApi, space: SpaceInfo) -> set[str]:
    """Buckets mounted on a Space. Like Trackio, reads the runtime and falls back to the Space info."""
    volumes = api.get_space_runtime(space.id).volumes or (space.runtime.volumes if space.runtime else None)
    return {volume.source for volume in volumes or [] if volume.type == "bucket"}


def _resolve_space(cfg: TrackioConfig) -> None:
    """Point a run with no Space at the user's default one, so it is synced to the Hub by default.

    Left to Trackio when ``TRACKIO_SPACE_ID`` or ``TRACKIO_SERVER_URL`` is set. When the default Space can't
    be used (logged out, offline, a public or frozen Space) the run is tracked locally with a warning:
    an automatic choice must not stop training.
    """
    if cfg.space_id or os.environ.get("TRACKIO_SPACE_ID") or os.environ.get("TRACKIO_SERVER_URL"):
        return
    token = get_token()
    if token is None:
        logging.warning(
            "Not logged in to the Hugging Face Hub, so this run is tracked locally only. Run `hf auth login` "
            "to sync runs to a private Space, or pass `--trackio.push_to_hub=false` to silence this warning."
        )
        return
    api = HfApi(token=token)
    try:
        cfg.space_id, cfg.private = resolve_default_space(api, api.whoami()["name"], cfg.private)
    except (OSError, ValueError, httpx.HTTPError) as exc:
        logging.warning(f"Tracking this run locally only. {exc}")
        return
    logging.info(
        f"Syncing this run to the {cfg.space_id} Space. Pass `--trackio.push_to_hub=false` to keep it local."
    )


@contextmanager
def _without_env_vars(*names: str) -> Iterator[None]:
    """Hide environment variables for the duration of the block."""
    hidden = {name: os.environ.pop(name) for name in names if name in os.environ}
    try:
        yield
    finally:
        os.environ.update(hidden)


def make_trackio_logger(cfg: TrainPipelineConfig) -> "TrackioLogger | None":
    """Return a TrackioLogger, or None when tracking is disabled or Trackio is not installed."""
    if cfg.trackio.enable and cfg.trackio.project:
        if _trackio_available:
            return TrackioLogger(cfg)
        # Tracking is on by default, but some extras (e.g. `hilserl`) train without shipping Trackio.
        logging.warning(
            "Trackio is not installed, so this run is not tracked. Install it with "
            "`pip install 'lerobot[training]'`, or pass `--trackio.enable=false` to silence this warning."
        )
    logging.info(colored("Logs will be saved locally.", "yellow", attrs=["bold"]))
    return None


class TrackioLogger:
    """Logs training metrics, evaluation videos and checkpoints to Trackio."""

    def __init__(self, cfg: TrainPipelineConfig) -> None:
        require_package("trackio", "training")

        self.cfg = cfg.trackio
        self._group = cfg_to_group(cfg)

        # Trackio resumes by run name. The name is generated once, persisted with the checkpoint's
        # train_config.json, and reused when the checkpoint is resumed. "allow" reattaches to that run when
        # the target store has it and otherwise starts a new run under the same name (another machine, a
        # fresh Space, a wiped cache), where "must" would crash.
        generated = self.cfg.run_name is None
        if generated:
            if cfg.resume and self.cfg.resume != "must":
                logging.warning(
                    "The resumed checkpoint has no Trackio run name, starting a new run. Pass "
                    "`--trackio.run_name=<previous run>` to reattach to an existing one."
                )
            self.cfg.run_name = f"{cfg.job_name}-{uuid.uuid4().hex[:8]}"
        resume = self.cfg.resume or ("allow" if cfg.resume and not generated else "never")
        env_guard: AbstractContextManager[None]
        if self.cfg.push_to_hub:
            _resolve_space(self.cfg)
            env_guard = nullcontext()
        else:
            # Trackio falls back to these when space_id is None; opting out must keep the run local.
            env_guard = _without_env_vars("TRACKIO_SPACE_ID", "TRACKIO_SERVER_URL")
        with env_guard:
            self._run = trackio.init(
                project=self.cfg.project,
                name=self.cfg.run_name,
                group=self._group,
                space_id=self.cfg.space_id if self.cfg.push_to_hub else None,
                private=self.cfg.private,
                config=cfg.to_dict(),
                resume=resume,
                capture_console=self.cfg.capture_console,
            )

        # `run.url` is the resolved Space id (`user/space`, also for a bare name or TRACKIO_SPACE_ID),
        # a self-hosted server URL, or None for the local database.
        remote = self._run.url
        logging.info(colored("Logs will be synced with Trackio.", "blue", attrs=["bold"]))
        if remote and remote.startswith(("http://", "https://")):
            where = remote
        elif remote:
            self.cfg.space_id = remote
            where = f"https://huggingface.co/spaces/{remote}"
        else:
            where = f'trackio show --project "{self.cfg.project}"'
        logging.info(f"Track this run --> {colored(where, 'yellow', attrs=['bold'])}")

    def log_policy(self, checkpoint_dir: Path) -> None:
        """Uploads the policy weights of a checkpoint as a Trackio ``model`` artifact.

        The upload runs on the calling thread (a Space receives the file before this returns) and is
        best-effort: a failure is logged, never raised, so a flaky Space cannot kill a training run.
        """
        if self.cfg.disable_artifact:
            return
        try:
            self._upload_policy_artifact(checkpoint_dir)
        except Exception as exc:  # noqa: BLE001
            logging.warning(f"Skipping Trackio model artifact upload for {checkpoint_dir}: {exc}")

    def _upload_policy_artifact(self, checkpoint_dir: Path) -> None:
        step_id = checkpoint_dir.name
        artifact_name = get_safe_artifact_name(f"{self._group}-{step_id}")
        artifact = trackio.Artifact(artifact_name, type="model")
        pretrained_model_dir = checkpoint_dir / PRETRAINED_MODEL_DIR

        # A PEFT checkpoint stores adapter files instead of model.safetensors.
        adapter_model_file = pretrained_model_dir / "adapter_model.safetensors"
        standard_model_file = pretrained_model_dir / SAFETENSORS_SINGLE_FILE

        if adapter_model_file.exists():
            artifact.add_file(adapter_model_file)
            adapter_config_file = pretrained_model_dir / "adapter_config.json"
            if adapter_config_file.exists():
                artifact.add_file(adapter_config_file)
            # The policy config is needed to load the adapter back.
            config_file = pretrained_model_dir / "config.json"
            if config_file.exists():
                artifact.add_file(config_file)
        elif standard_model_file.exists():
            artifact.add_file(standard_model_file)
            config_file = pretrained_model_dir / "config.json"
            if config_file.exists():
                artifact.add_file(config_file)
        elif (pretrained_model_dir / SAFETENSORS_INDEX_FILE).is_file():
            artifact.add_file(pretrained_model_dir / SAFETENSORS_INDEX_FILE)
            for name in safetensors_shard_names(pretrained_model_dir / SAFETENSORS_INDEX_FILE):
                artifact.add_file(pretrained_model_dir / name)
            config_file = pretrained_model_dir / "config.json"
            if config_file.exists():
                artifact.add_file(config_file)
        else:
            logging.warning(
                f"No {SAFETENSORS_SINGLE_FILE}, sharded weights or adapter_model.safetensors "
                f"found in {pretrained_model_dir}. "
                "Skipping model artifact upload to Trackio."
            )
            return

        trackio.log_artifact(artifact)

    def log_dict(
        self, d: dict, step: int | None = None, mode: str = "train", custom_step_key: str | None = None
    ) -> None:
        """Logs scalar metrics under ``<mode>/<key>``.

        With ``step`` the metrics are placed on the run's step axis. With ``custom_step_key`` (asynchronous
        RL, where several clocks coexist) the metrics are logged on Trackio's auto-incremented step and the
        custom step is kept as a plain metric, to be selected as the x-axis in the dashboard.
        """
        if mode not in TRACKIO_MODES:
            raise ValueError(mode)
        if step is None and custom_step_key is None:
            raise ValueError("Either step or custom_step_key must be provided.")
        if custom_step_key is not None and custom_step_key not in d:
            raise ValueError(f"custom_step_key {custom_step_key!r} is missing from the logged metrics.")

        batch_data = {}
        for k, v in d.items():
            if not isinstance(v, (int | float | str)):
                logging.warning(
                    f'Trackio logging of key "{k}" was ignored as its type "{type(v)}" is not handled by this wrapper.'
                )
                continue
            batch_data[f"{mode}/{k}"] = v

        if not batch_data:
            return
        if custom_step_key is not None:
            trackio.log(batch_data)
        else:
            trackio.log(batch_data, step=step)

    def log_video(self, video_path: str, step: int, mode: str = "train") -> None:
        """Logs a video file under ``<mode>/video``."""
        if mode not in TRACKIO_MODES:
            raise ValueError(mode)
        video = trackio.Video(video_path, caption=f"{mode} step {step}")
        trackio.log({f"{mode}/video": video}, step=step)

    def finish(self) -> None:
        """Flushes pending logs and closes the run."""
        trackio.finish()
