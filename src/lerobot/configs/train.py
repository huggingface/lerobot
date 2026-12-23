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
import builtins
import datetime as dt
import json
import logging
import multiprocessing
import os
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import draccus
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

from lerobot import envs
from lerobot.optim import EMAConfig, LRSchedulerConfig, OptimizerConfig
from lerobot.utils.constants import PRETRAINED_MODEL_DIR, TRAIN_CONFIG_NAME as TRAIN_CONFIG_NAME
from lerobot.utils.hub import HubMixin, find_latest_hub_checkpoint, sanitize_checkpoint_consent
from lerobot.utils.sample_weighting import SampleWeightingConfig

from . import parser
from .accelerator import (
    AcceleratorConfig,
    ActivationCheckpointingMode,
)
from .default import (
    DatasetConfig,
    EvalConfig,
    JobConfig,
    PeftConfig,
    TrackioConfig,
)
from .parallelism import ParallelismConfig
from .policies import PreTrainedConfig
from .rewards import RewardModelConfig


class CheckpointFormat(str, Enum):
    """Model-artifact format inside training checkpoints.

    Selects only the *model* artifact; the training_state layout is format-independent (the
    optimizer channel is always DCP under sharded runs, safetensors+json otherwise).

    - SAFETENSORS (default): a full `model.safetensors` — maximum compatibility, one gather per
      save under sharding.
    - DCP: sharded `pytorch_model_fsdp_0/*.distcp` only — fastest save/resume; convert with
      `lerobot-convert-dcp` before distributing.
    - SAFETENSORS_DCP: both artifacts, written independently.
    """

    SAFETENSORS = "safetensors"
    DCP = "dcp"
    SAFETENSORS_DCP = "safetensors_dcp"


def _migrate_legacy_wandb_section(config: dict[str, Any]) -> dict[str, Any] | None:
    """Return the payload with a pre-Trackio ``wandb`` section mapped onto ``trackio``, or None if absent.

    Checkpoints and Hub repos saved before the switch to Trackio carry a top-level ``wandb`` block that
    draccus would reject as an unknown field. The options with a Trackio counterpart carry over, the
    wandb-only ones are dropped, and an explicit ``trackio`` section always wins.
    """
    if "wandb" not in config:
        return None

    migrated_config = dict(config)
    wandb = migrated_config.pop("wandb")
    carried: dict[str, Any] = {}
    if migrated_config.get("trackio") is None and isinstance(wandb, dict):
        carried = {key: wandb[key] for key in ("enable", "project", "disable_artifact") if key in wandb}
        if carried:
            migrated_config["trackio"] = carried
    logging.warning(
        f"Loaded a {TRAIN_CONFIG_NAME} with a legacy `wandb` section (LeRobot now tracks experiments with "
        f"Trackio); carried {sorted(carried)} over to `trackio` and dropped the rest."
    )
    return migrated_config


def _migrate_legacy_rabc_fields(config: dict[str, Any]) -> dict[str, Any] | None:
    """Return migrated payload for legacy RA-BC fields, or None when no migration is needed."""
    legacy_fields = (
        "use_rabc",
        "rabc_progress_path",
        "rabc_kappa",
        "rabc_epsilon",
        "rabc_head_mode",
    )
    # RA-BC now reads dataset scores, so a saved progress file and head can't be carried over.
    progress_file_fields = ("progress_path", "head_mode")
    saved_sample_weighting = config.get("sample_weighting") or {}
    has_progress_file_fields = any(key in saved_sample_weighting for key in progress_file_fields)
    if not any(key in config for key in legacy_fields) and not has_progress_file_fields:
        return None

    migrated_config = dict(config)
    use_rabc = bool(migrated_config.pop("use_rabc", False))
    migrated_config.pop("rabc_progress_path", None)
    rabc_kappa = migrated_config.pop("rabc_kappa", None)
    rabc_epsilon = migrated_config.pop("rabc_epsilon", None)
    migrated_config.pop("rabc_head_mode", None)

    # New configs may already define sample_weighting explicitly. In that case,
    # legacy fields are ignored after being stripped from the payload.
    if migrated_config.get("sample_weighting") is None and use_rabc:
        sample_weighting: dict[str, Any] = {"type": "rabc"}
        if rabc_kappa is not None:
            sample_weighting["kappa"] = rabc_kappa
        if rabc_epsilon is not None:
            sample_weighting["epsilon"] = rabc_epsilon
        migrated_config["sample_weighting"] = sample_weighting
    elif has_progress_file_fields:
        migrated_config["sample_weighting"] = {
            key: value for key, value in saved_sample_weighting.items() if key not in progress_file_fields
        }

    weighting = migrated_config.get("sample_weighting")
    if weighting and weighting.get("type", "rabc") == "rabc" and not weighting.get("score_name"):
        logging.warning(
            "Loaded a %s whose RA-BC read a progress file, which LeRobot no longer reads. "
            "Score the dataset with `lerobot-score`, then pass `--sample_weighting.score_name` and "
            "`--sample_weighting.signal_name`, e.g. `--sample_weighting.score_name=sarm "
            "--sample_weighting.signal_name=sarm.sparse_progress`.",
            TRAIN_CONFIG_NAME,
        )
    return migrated_config


def _migrate_legacy_tolerance_s(config: dict[str, Any]) -> dict[str, Any] | None:
    """Return the payload with a top-level ``tolerance_s`` moved into ``dataset``, or None if absent."""
    if "tolerance_s" not in config:
        return None
    migrated_config = dict(config)
    tolerance_s = migrated_config.pop("tolerance_s")
    if isinstance(migrated_config.get("dataset"), dict):
        migrated_config["dataset"] = {"tolerance_s": tolerance_s, **migrated_config["dataset"]}
    return migrated_config


def _migrate_legacy_imagenet_stats(config: dict[str, Any]) -> dict[str, Any] | None:
    """Return the payload with ``dataset.use_imagenet_stats`` as a dataset transform, or None if absent."""
    dataset = config.get("dataset")
    if not isinstance(dataset, dict) or "use_imagenet_stats" not in dataset:
        return None
    dataset = dict(dataset)
    imagenet = [{"type": "use_imagenet_stats"}] if dataset.pop("use_imagenet_stats") else []
    return {**config, "dataset": {**dataset, "transforms": [*dataset.get("transforms", []), *imagenet]}}


def _migrate_legacy_depth_output_unit(config: dict[str, Any]) -> dict[str, Any] | None:
    """Return the payload without ``dataset.depth_output_unit``, or None if absent.

    It cannot become a ``convert_depth_unit`` step, which only takes the depth cameras in the other unit, and
    only the dataset knows them.
    """
    dataset = config.get("dataset")
    if not isinstance(dataset, dict) or "depth_output_unit" not in dataset:
        return None
    dataset = dict(dataset)
    unit = dataset.pop("depth_output_unit")
    logging.warning(
        f"Dropped `dataset.depth_output_unit={unit}` of a legacy {TRAIN_CONFIG_NAME}. Depth cameras "
        "recorded in another unit need a `convert_depth_unit` step in `dataset.transforms`."
    )
    return {**config, "dataset": dataset}


@dataclass
class TrainPipelineConfig(HubMixin):
    dataset: DatasetConfig
    env: envs.EnvConfig | None = None
    policy: PreTrainedConfig | None = None
    reward_model: RewardModelConfig | None = None
    # Set `dir` to where you would like to save all of the run outputs. If you run another training session
    # with the same value for `dir` its contents will be overwritten unless you set `resume` to true.
    output_dir: Path | None = None
    job_name: str | None = None
    # Set `resume` to true to resume a previous run. Pass `--config_path` pointing at either a local
    # checkpoint's train_config.json or a Hub repo id holding `checkpoints/<step>/` subtrees (the
    # latest checkpoint is downloaded and resumed from). Note that when resuming, the default behavior
    # is to use the configuration from the checkpoint, regardless of what's provided with the training
    # command at the time of resumption (CLI `--*` flags still override).
    resume: bool = False
    # `seed` is used for training (eg: model initialization, dataset shuffling)
    # AND for the evaluation environments.
    seed: int | None = 1000
    # Set to True to use deterministic cuDNN algorithms for reproducibility.
    # This disables cudnn.benchmark and may reduce training speed by ~10-20 percent.
    cudnn_deterministic: bool = False
    # TF32 in float32 matmuls and cuDNN convolutions on Ampere and newer GPUs.
    tf32: bool | None = True
    # Number of workers for the dataloader.
    num_workers: int = 4
    batch_size: int = 8
    prefetch_factor: int = 4
    persistent_workers: bool = True
    # DataLoader worker start method. "spawn" is safer than "fork" with
    # non-fork-safe libs (PyAV / torchcodec / ffmpeg), but adds some
    # worker-startup time per run since workers re-import modules instead
    # of inheriting parent state. Override with `--dataloader_multiprocessing_context=fork`
    # when appropriate, or set it to `null` to use Python's platform default.
    dataloader_multiprocessing_context: str | None = "spawn"
    steps: int = 100_000
    # Run policy in the simulation environment every N steps to measure reward/success (0 = disabled).
    env_eval_freq: int = 20_000
    log_freq: int = 200  # 0 or negative disables periodic logging
    # Compute eval loss on held-out episodes every N steps (0 = disabled). Requires eval_split > 0.
    eval_steps: int = 0
    # Cap on total eval samples, split uniformly across tasks (0 = use all held-out data).
    max_eval_samples: int = 0
    save_checkpoint: bool = True
    # Checkpoint is saved every `save_freq` training iterations and after the last training step.
    # A non-positive value disables periodic saving, keeping only the final checkpoint.
    save_freq: int = 20_000
    # Model-artifact format inside checkpoints; non-default values require a sharded run.
    checkpoint_format: CheckpointFormat = CheckpointFormat.SAFETENSORS
    use_policy_training_preset: bool = True
    optimizer: OptimizerConfig | None = None
    scheduler: LRSchedulerConfig | None = None
    # Process topology: dp_replicate / dp_shard (HSDP) and context-parallel degree placeholders.
    parallelism: ParallelismConfig = field(default_factory=ParallelismConfig)
    # Execution runtime handed to the Accelerator: mixed precision, gradient accumulation,
    # FSDP/DDP tuning knobs, compile & activation-checkpointing placeholders.
    accelerator: AcceleratorConfig = field(default_factory=AcceleratorConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    # EMA of the trainable policy weights, enabled with --ema.type (see EMAConfig). In-training env eval and the
    # pushed main branch use the EMA weights.
    ema: EMAConfig | None = None
    trackio: TrackioConfig = field(default_factory=TrackioConfig)
    peft: PeftConfig | None = None

    # Where to run training (local default, or an HF Jobs flavor). See JobConfig.
    job: JobConfig = field(default_factory=JobConfig)
    # Push each saved checkpoint to the Hub (policy.repo_id) as it is written, not
    # just the final model (useful to monitor progress mid-run). Optional; the
    # final model is pushed regardless. Works the same locally and remotely.
    save_checkpoint_to_hub: bool = False

    # Sample weighting configuration (e.g., for RA-BC training)
    sample_weighting: SampleWeightingConfig | None = None

    # Rename map for the observation to override the image and state keys
    rename_map: dict[str, str] = field(default_factory=dict)
    checkpoint_path: Path | None = field(init=False, default=None)

    @property
    def is_reward_model_training(self) -> bool:
        """True when the config targets a reward model rather than a policy."""
        return self.reward_model is not None

    @property
    def trainable_config(self) -> PreTrainedConfig | RewardModelConfig:
        """Return whichever config (policy or reward_model) is active."""
        if self.is_reward_model_training:
            return self.reward_model  # type: ignore[return-value]
        return self.policy  # type: ignore[return-value]

    def _resolve_pretrained_from_cli(self) -> None:
        """Resolve the pretrained source passed on the CLI into a loaded config.

        The pretrained paths (`--policy.path`, `--reward_model.path`) and
        `--config_path` are only recoverable by re-reading the CLI args: draccus
        has already consumed them by the time `validate()` runs, so they are not
        reflected on `self`. Exactly one source applies, in priority order:
        reward-model path, policy path, then resume.
        """
        reward_model_path = parser.get_path_arg("reward_model")
        policy_path = parser.get_path_arg("policy")

        if reward_model_path:
            cli_overrides = parser.get_yaml_overrides("reward_model") + (
                parser.get_cli_overrides("reward_model") or []
            )
            self.reward_model = RewardModelConfig.from_pretrained(
                reward_model_path,
                revision=parser.get_pretrained_revision("reward_model"),
                cli_overrides=cli_overrides,
            )
            self.reward_model.pretrained_path = str(Path(reward_model_path))
        elif policy_path:
            overrides = parser.get_yaml_overrides("policy") + (parser.get_cli_overrides("policy") or [])
            self.policy = PreTrainedConfig.from_pretrained(
                policy_path, revision=parser.get_pretrained_revision("policy"), cli_overrides=overrides
            )
            self.policy.pretrained_path = Path(policy_path)
        elif self.resume:
            self._resolve_resume_checkpoint()

    def _resolve_resume_checkpoint(self) -> None:
        """Resolve the checkpoint named by `--config_path` into `checkpoint_path`.

        `config_path` is either a local path (to a checkpoint's train_config.json or its
        pretrained_model/ dir) or a Hub repo id. For a Hub repo, the latest checkpoint is downloaded
        into a fresh local run dir and resumed from there. The download is skipped when dispatching to
        an HF Job (`job.is_remote`): the pod performs it when it runs the resume locally, and
        `submit_to_hf` resolves the source repo for the remote command.
        """
        config_path = parser.parse_arg("config_path")
        if not config_path:
            raise ValueError(
                f"A config_path is expected when resuming a run. Please specify path to {TRAIN_CONFIG_NAME}"
            )

        if Path(config_path).resolve().exists():
            # `config_path` may point at the checkpoint's train_config.json or at its
            # pretrained_model/ directory (both documented above) — resolve either to
            # the pretrained_model/ directory.
            config_path_obj = Path(config_path)
            policy_dir = config_path_obj.parent if config_path_obj.is_file() else config_path_obj
            self.checkpoint_path = policy_dir.parent
        elif self.job.is_remote:
            return
        else:
            from lerobot.common.train_utils import resolve_resume_checkpoint

            # `self.output_dir` was loaded from the checkpoint's config and points at the original
            # run's (now-absent) local dir. Resume into a fresh local dir instead, unless the user
            # passed --output_dir explicitly.
            cli_output_dir = parser.parse_arg("output_dir")
            if cli_output_dir:
                self.output_dir = Path(cli_output_dir)
            else:
                now = dt.datetime.now()
                self.output_dir = Path("outputs/train") / f"{now:%Y-%m-%d}/{now:%H-%M-%S}_resume"
            self.checkpoint_path = resolve_resume_checkpoint(config_path, self.output_dir)
        # `pretrained_path` keeps naming the model the run started from (the model card's
        # `base_model`); the resumed weights and processors load from `checkpoint_path`.

    def validate(self) -> None:
        available_contexts = multiprocessing.get_all_start_methods()
        if (
            self.dataloader_multiprocessing_context is not None
            and self.dataloader_multiprocessing_context not in available_contexts
        ):
            raise ValueError(
                "`dataloader_multiprocessing_context` must be None or one of "
                f"{available_contexts} on this platform, got "
                f"{self.dataloader_multiprocessing_context!r}."
            )

        self._resolve_pretrained_from_cli()

        if self.policy is None and self.reward_model is None:
            raise ValueError(
                "Neither policy nor reward_model is configured. "
                "Please specify one with `--policy.path` or `--reward_model.path`."
            )

        active_cfg = self.trainable_config

        # `--peft.*` and `--policy.use_peft=true` both request PEFT training: normalize them so that
        # `make_policy` and the training loop see the same thing.
        if self.policy is not None and (self.peft is not None or self.policy.use_peft):
            if self.policy.pretrained_path is None and not self.resume:
                raise ValueError(
                    "Training from scratch using PEFT is unlikely to yield good results. "
                    "Supply a `--policy.path` to fine-tune an existing model."
                )
            self.policy.use_peft = True
            if self.peft is None:
                logging.info(
                    "`policy.use_peft=true` without `--peft.*` options: using the default PEFT config."
                )
                self.peft = PeftConfig()

        if self.rename_map and active_cfg.pretrained_path is None and not self.resume:
            raise ValueError(
                "`rename_map` requires a pretrained policy checkpoint. "
                "Fresh initialization derives feature names from the current dataset, so no rename is applied."
            )

        if not self.job_name:
            if self.env is None:
                self.job_name = f"{active_cfg.type}"
            else:
                self.job_name = f"{self.env.type}_{active_cfg.type}"

        if not self.resume and isinstance(self.output_dir, Path) and self.output_dir.is_dir():
            raise FileExistsError(
                f"Output directory {self.output_dir} already exists and resume is {self.resume}. "
                f"Please change your output directory so that {self.output_dir} is not overwritten."
            )
        elif not self.output_dir:
            now = dt.datetime.now()
            train_dir = f"{now:%Y-%m-%d}/{now:%H-%M-%S}_{self.job_name}"
            self.output_dir = Path("outputs/train") / train_dir

        if isinstance(self.dataset.repo_id, list):
            raise NotImplementedError("LeRobotMultiDataset is not currently implemented.")

        if not self.use_policy_training_preset and (self.optimizer is None or self.scheduler is None):
            raise ValueError("Optimizer and Scheduler must be set when the policy presets are not used.")
        elif self.use_policy_training_preset and not self.resume:
            self.optimizer = active_cfg.get_optimizer_preset()
            self.scheduler = active_cfg.get_scheduler_preset()

        image_transforms = self.dataset.image_transforms
        if image_transforms.enable and image_transforms.backend == "gpu" and active_cfg.device == "cpu":
            raise ValueError(
                "dataset.image_transforms.backend='gpu' needs an accelerator device, but policy.device is 'cpu'. "
                "Use image_transforms.backend='dataloader' to augment in the DataLoader workers."
            )

        if self.eval_steps > 0 and self.dataset.eval_split == 0.0:
            raise ValueError("eval_steps > 0 requires dataset.eval_split > 0.0 to hold out eval data.")

        # Remote runs auto-generate the repo_id in submit_to_hf (the policy may only be
        # resolved here, from --policy.path), so don't demand it up front for them.
        if (
            hasattr(active_cfg, "push_to_hub")
            and active_cfg.push_to_hub
            and not active_cfg.repo_id
            and not self.job.is_remote
        ):
            raise ValueError("'repo_id' argument missing. Please specify it to push the model to the hub.")

        if self.save_checkpoint_to_hub and (self.is_reward_model_training or not active_cfg.repo_id):
            raise ValueError("save_checkpoint_to_hub requires --policy.repo_id on a policy training run.")

        self._validate_distributed()

    def _validate_distributed(self) -> None:
        """Fail-fasts for the distributed-training scope.

        Raises:
            ValueError: If the config requests anything outside the verified scope: context
                parallelism or CFG parallelism (reserved placeholders), the compile or
                activation-checkpointing placeholders, a DCP checkpoint format on a
                non-sharded run, fp16 on a CPU device, or — under sharded training — PEFT,
                reward-model training, in-training environment evaluation, or multi-optimizer
                configs.
        """
        if self.parallelism.cp_size > 1:
            raise ValueError(
                "Context parallelism is not implemented yet: --parallelism.context_parallel.* "
                "degrees must be 1 (reserved for the CP engine round)."
            )
        if self.parallelism.cfg_parallel != 1:
            raise ValueError(
                "CFG parallelism is inference-only and must be 1 for training "
                "(cfg_parallel is reserved for the serving round)."
            )
        if self.accelerator.compile.enabled:
            raise ValueError("--accelerator.compile is a placeholder and not wired yet.")
        if self.accelerator.activation_checkpointing.mode is not ActivationCheckpointingMode.NONE:
            raise ValueError("--accelerator.activation_checkpointing is a placeholder and not wired yet.")
        if (
            self.checkpoint_format in (CheckpointFormat.DCP, CheckpointFormat.SAFETENSORS_DCP)
            and not self.parallelism.is_sharded
        ):
            raise ValueError(
                f"checkpoint_format={self.checkpoint_format.value} requires a sharded run "
                "(--parallelism.dp_shard != 1); non-sharded checkpoints are always safetensors."
            )
        # `getattr`, not attribute access: `validate()` guarantees a trainable config before
        # calling this, but the fail-fasts are also exercised on bare configs in isolation.
        if self.accelerator.mixed_precision == "fp16" and (
            getattr(self.trainable_config, "device", None) == "cpu"
        ):
            # accelerate skips the whole fp16 branch on CPU (no autocast, no GradScaler), so
            # the run would silently execute in fp32. Say so instead of quietly downgrading.
            raise ValueError(
                "mixed_precision=fp16 requires an accelerator device; on CPU accelerate "
                "builds no GradScaler and the run silently falls back to full precision. "
                "Use --policy.device=cuda, or --accelerator.mixed_precision=bf16 "
                "(which does autocast on CPU) or =no."
            )
        if self.parallelism.is_sharded:
            if self.is_reward_model_training:
                raise ValueError(
                    "Reward-model training is not supported under sharded training yet "
                    "(reward models declare no FSDP wrap units and have no sharded save path)."
                )
            if self.env is not None and self.env_eval_freq > 0:
                raise ValueError(
                    "In-training environment evaluation is not supported under sharded training "
                    "(a rank-0-only rollout of a sharded model deadlocks on collectives); set "
                    "--env_eval_freq=0 and evaluate with lerobot-eval on saved checkpoints."
                )
            if self.optimizer is not None and self.optimizer.builds_multiple_optimizers:
                raise ValueError("Multi-optimizer configs are not supported under sharded training.")

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        """Keys for draccus pretrained-path loading."""
        return ["policy", "reward_model"]

    def to_dict(self) -> dict[str, Any]:
        return draccus.encode(self)

    def _save_pretrained(self, save_directory: Path) -> None:
        config = self.to_dict()
        sanitize_checkpoint_consent(config, remove=True)
        with open(save_directory / TRAIN_CONFIG_NAME, "w") as f:
            json.dump(config, f, indent=4)

    @classmethod
    def from_pretrained(
        cls: builtins.type["TrainPipelineConfig"],
        pretrained_name_or_path: str | Path,
        *,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict[Any, Any] | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        **kwargs: Any,
    ) -> "TrainPipelineConfig":
        model_id = str(pretrained_name_or_path)
        # Explicit recipe files may contain caller consent. Hub/directory loads and
        # the canonical checkpoint filename must require fresh consent on reload.
        is_checkpoint = not Path(model_id).is_file() or Path(model_id).name == TRAIN_CONFIG_NAME
        config_file: str | None = None
        if Path(model_id).is_dir():
            if TRAIN_CONFIG_NAME in os.listdir(model_id):
                config_file = os.path.join(model_id, TRAIN_CONFIG_NAME)
            else:
                raise FileNotFoundError(f"{TRAIN_CONFIG_NAME} not found in {Path(model_id).resolve()}")
        elif Path(model_id).is_file():
            config_file = model_id
        else:
            dl_kwargs = {
                "repo_id": model_id,
                "revision": revision,
                "cache_dir": cache_dir,
                "force_download": force_download,
                "token": token,
                "local_files_only": local_files_only,
            }
            try:
                config_file = hf_hub_download(filename=TRAIN_CONFIG_NAME, **dl_kwargs)
            except HfHubHTTPError as e:
                # No root train_config.json: this is a repo of periodic checkpoints from an
                # interrupted run. Fall back to the latest checkpoint's config so the run can be
                # resumed straight from the repo with `--config_path=<repo>`.
                latest = find_latest_hub_checkpoint(model_id, token=token, revision=revision)
                if latest is None:
                    raise FileNotFoundError(
                        f"{TRAIN_CONFIG_NAME} not found on the HuggingFace Hub in {model_id}"
                    ) from e
                config_file = hf_hub_download(
                    filename=f"{latest}/{PRETRAINED_MODEL_DIR}/{TRAIN_CONFIG_NAME}", **dl_kwargs
                )

        cli_args = kwargs.pop("cli_args", [])
        # Legacy migrations (RA-BC fields, pre-Trackio `wandb` section, dataset options) only apply
        # to framework-saved checkpoints (always JSON). Hand-written YAML/TOML configs are expected to use
        # the current schema.
        if config_file is not None and config_file.endswith(".json"):
            with open(config_file) as f:
                config = json.load(f)
            updated = False
            if is_checkpoint:
                # Reset before draccus constructs nested configs: their __post_init__
                # may load custom tokenizer code. Explicit CLI overrides apply below.
                updated = sanitize_checkpoint_consent(config)
            for migrate in (
                _migrate_legacy_rabc_fields,
                _migrate_legacy_wandb_section,
                _migrate_legacy_tolerance_s,
                _migrate_legacy_imagenet_stats,
                _migrate_legacy_depth_output_unit,
            ):
                migrated_config = migrate(config)
                if migrated_config is not None:
                    config, updated = migrated_config, True
            if updated:
                with tempfile.NamedTemporaryFile("w+", delete=False, suffix=".json") as f:
                    json.dump(config, f)
                    config_file = f.name

        with draccus.config_type("json"):
            return draccus.parse(cls, config_file, args=cli_args)
