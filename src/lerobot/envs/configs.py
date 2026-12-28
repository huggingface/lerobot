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

from __future__ import annotations

import abc
from dataclasses import dataclass, field, fields
from enum import StrEnum
from typing import Any, Literal, NoReturn

import draccus

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.env_server import DEFAULT_MAX_PAYLOAD_BYTES
from lerobot.processor import IsaaclabArenaProcessorStep, PolicyProcessorPipeline
from lerobot.robots import RobotConfig
from lerobot.teleoperators import TeleoperatorConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE


@dataclass
class EnvClientConfig:
    """How the client reaches the `lerobot-env-server` that runs the env."""

    endpoint: str
    # Deployment name on the server. Defaults to the env type, which is how server configs name it.
    deployment: str | None = None
    # Seconds to wait for the server to connect and reply before reporting that no server answered.
    handshake_timeout_s: float = 10.0
    # Zenoh JSON5 file with TLS and access-control settings, as for remote inference.
    zenoh_config_path: str | None = None
    # JPEG (at jpeg_quality) sends camera frames with less bandwidth but lower quality.
    encoding: Literal["raw", "jpeg"] = "raw"
    jpeg_quality: int = 90
    # Largest reply in bytes, which carries every env's camera frames. Raise it with the server's
    # zenoh.max_payload_bytes for large batches or high resolution cameras.
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES

    def __post_init__(self):
        if self.encoding not in {"raw", "jpeg"} or not 1 <= self.jpeg_quality <= 100:
            raise ValueError("Env server encoding must be raw or jpeg, with jpeg_quality in [1, 100]")


@dataclass
class EnvConfig(draccus.ChoiceRegistry, abc.ABC):
    """An environment's options. `make_env` builds the environment from its `sim_settings()`."""

    task: str | None = None
    fps: int = 30
    # The policy-side features. `lerobot-eval` fills them from the env's descriptor; envs without one declare them.
    features: dict[str, PolicyFeature] = field(default_factory=dict)
    features_map: dict[str, str] = field(default_factory=dict)
    max_parallel_tasks: int = 1
    disable_env_checker: bool = True
    # Env server that runs this env, and how to reach it. When unset, the env runs locally.
    server: EnvClientConfig | None = None

    @property
    def type(self) -> str:
        return self.get_choice_name(self.__class__)

    @property
    def package_name(self) -> str:
        """Package name to import if environment not found in gym registry"""
        return f"gym_{self.type}"

    @property
    def gym_id(self) -> str:
        """ID string used in gym.make() to instantiate the environment"""
        return f"{self.package_name}/{self.task}"

    @property
    def gym_kwargs(self) -> dict:
        """Keyword arguments for ``gym.make``; empty by default."""
        return {}

    def sim_settings(self) -> dict[str, Any]:
        """Return the sim settings, as in a server YAML's ``sim`` section; missing ones use sim defaults.

        The default is the Gymnasium env ``gym_id`` with ``gym_kwargs`` and delta actions; override otherwise.
        """
        return _gym_settings(self, "delta")

    def create_envs(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Removed: build the envs with ``lerobot.envs.make_env(config, n_envs, use_async_envs)``."""
        raise RuntimeError(
            "EnvConfig.create_envs() was removed: build the envs with "
            "lerobot.envs.make_env(config, n_envs=..., use_async_envs=...)"
        )

    def create_env(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Removed: build one task's env with ``lerobot.envs.make_task_env(config, task_group, task_id, ...)``."""
        raise RuntimeError(
            "EnvConfig.create_env() was removed: build one task's env with "
            "lerobot.envs.make_task_env(config, task_group=..., task_id=..., n_envs=...)"
        )

    def get_env_processors(self):
        """Return (preprocessor, postprocessor) for this env. Default: identity."""
        return PolicyProcessorPipeline(steps=[]), PolicyProcessorPipeline(steps=[])


@EnvConfig.register_subclass("envhub")
@dataclass
class HubEnvConfig(EnvConfig):
    """An env from an EnvHub repo's ``env.py``; running it needs ``trust_remote_code``."""

    hub_path: str | None = None  # required: a Space, e.g., "username/repo" or "username/repo@branch:file.py"
    trust_remote_code: bool = False
    # Keyword arguments for the repo's make_env, e.g. '{"episode_length": 9000}'.
    make_env_kwargs: dict[str, Any] = field(default_factory=dict)
    # Return the repo's own vector envs (e.g. GPU batches) unchanged, in this process.
    use_native_batch: bool = False

    def sim_settings(self) -> dict[str, Any]:
        if self.use_native_batch:
            raise ValueError("use_native_batch is for batched evaluation, not SimRobot or the env server")
        # A served env is loaded by the server, from its own copy of the repository.
        if not self.hub_path and self.server is None:
            raise ValueError("--env.hub_path is required for an EnvHub environment that is not served")
        # The repo receives --env.task, as a server's --sim.task.
        return {
            "type": "envhub",
            "task": self.task or "",
            "kwargs": {
                "hub_path": self.hub_path,
                "trust_remote_code": self.trust_remote_code,
                "make_env_kwargs": self.make_env_kwargs,
            },
        }


def _gym_settings(
    config: EnvConfig,
    control_mode: str,
    state_names: tuple[str, ...] = (),
    action_names: tuple[str, ...] = (),
    instruction: str | None = None,
) -> dict[str, Any]:
    """Return sim settings for an env that ``gym.make`` builds from ``config.gym_id``.

    ``instruction``, when given, becomes the env's ``task_description``: the language prompt a
    language-conditioned policy receives. Without it, the env reports its gym id.
    """
    kwargs: dict[str, Any] = {
        "gym_id": config.gym_id,
        "gym_kwargs": config.gym_kwargs,
        "disable_env_checker": config.disable_env_checker,
    }
    if instruction is not None:
        kwargs["instruction"] = instruction
    return {
        "type": "gym",
        "task": config.task,
        "fps": config.fps,
        "control_mode": control_mode,
        "semantics": f"{config.type}-{control_mode.replace('_', '-')}-v1",
        "state_names": state_names,
        "action_names": action_names,
        "kwargs": kwargs,
    }


# The instruction each task's reference dataset was recorded with (its `meta/tasks.parquet`), so a
# language-conditioned policy trained on that dataset is evaluated on the prompt it was trained on.
_REFERENCE_INSTRUCTIONS = {
    # lerobot/aloha_sim_transfer_cube_human
    "AlohaTransferCube-v0": "Pick up the cube with the right arm and transfer it to the left arm.",
    # lerobot/aloha_sim_insertion_human
    "AlohaInsertion-v0": "Insert the peg into the socket.",
    # lerobot/pusht
    "PushT-v0": "Push the T-shaped block onto the T-shaped target.",
}


@EnvConfig.register_subclass("aloha")
@dataclass
class AlohaEnvConfig(EnvConfig):
    task: str | None = "AlohaInsertion-v0"
    fps: int = 50
    episode_length: int = 400
    obs_type: str = "pixels_agent_pos"
    render_mode: str = "rgb_array"
    # Language prompt for language-conditioned policies; None uses the task's reference dataset's.
    instruction: str | None = None

    @property
    def gym_kwargs(self) -> dict:
        return {
            "obs_type": self.obs_type,
            "render_mode": self.render_mode,
            "max_episode_steps": self.episode_length,
        }

    def sim_settings(self) -> dict[str, Any]:
        joints = tuple(f"joint_{i}.pos" for i in range(14))
        instruction = self.instruction or (_REFERENCE_INSTRUCTIONS.get(self.task) if self.task else None)
        return {**_gym_settings(self, "position", joints, joints, instruction), "robot_type": "aloha"}


@EnvConfig.register_subclass("pusht")
@dataclass
class PushtEnvConfig(EnvConfig):
    task: str | None = "PushT-v0"
    fps: int = 10
    episode_length: int = 300
    obs_type: str = "pixels_agent_pos"
    render_mode: str = "rgb_array"
    visualization_width: int = 384
    visualization_height: int = 384
    # Language prompt for language-conditioned policies; None uses the task's reference dataset's.
    instruction: str | None = None

    @property
    def gym_kwargs(self) -> dict:
        return {
            "obs_type": self.obs_type,
            "render_mode": self.render_mode,
            "visualization_width": self.visualization_width,
            "visualization_height": self.visualization_height,
            "max_episode_steps": self.episode_length,
        }

    def sim_settings(self) -> dict[str, Any]:
        instruction = self.instruction or (_REFERENCE_INSTRUCTIONS.get(self.task) if self.task else None)
        return _gym_settings(self, "position", ("agent.x", "agent.y"), ("agent.x", "agent.y"), instruction)


@dataclass
class ImagePreprocessingConfig:
    crop_params_dict: dict[str, tuple[int, int, int, int]] | None = None
    resize_size: tuple[int, int] | None = None


@dataclass
class RewardClassifierConfig:
    """Configuration for reward classification."""

    pretrained_path: str | None = None
    success_threshold: float = 0.5
    success_reward: float = 1.0
    trust_remote_code: bool = False


@dataclass
class InverseKinematicsConfig:
    """Configuration for inverse kinematics processing."""

    urdf_path: str | None = None
    target_frame_name: str | None = None
    end_effector_bounds: dict[str, list[float]] | None = None
    end_effector_step_sizes: dict[str, float] | None = None


@dataclass
class ObservationConfig:
    """Configuration for observation processing."""

    add_joint_velocity_to_observation: bool = False
    add_current_to_observation: bool = False
    add_ee_pose_to_observation: bool = False
    display_cameras: bool = False


@dataclass
class GripperConfig:
    """Configuration for gripper control and penalties."""

    use_gripper: bool = True
    gripper_penalty: float = 0.0


@dataclass
class ResetConfig:
    """Configuration for environment reset behavior."""

    fixed_reset_joint_positions: list[float] | None = None
    reset_time_s: float = 5.0
    control_time_s: float = 20.0
    terminate_on_success: bool = True


@dataclass
class HILSerlProcessorConfig:
    """Configuration for environment processing pipeline."""

    control_mode: str = "gamepad"
    observation: ObservationConfig | None = None
    image_preprocessing: ImagePreprocessingConfig | None = None
    gripper: GripperConfig | None = None
    reset: ResetConfig | None = None
    inverse_kinematics: InverseKinematicsConfig | None = None
    reward_classifier: RewardClassifierConfig | None = None
    max_gripper_pos: float | None = 100.0


@EnvConfig.register_subclass(name="gym_manipulator")
@dataclass
class HILSerlRobotEnvConfig(EnvConfig):
    """Configuration for the HILSerlRobotEnv environment."""

    robot: RobotConfig | None = None
    teleop: TeleoperatorConfig | None = None
    processor: HILSerlProcessorConfig = field(default_factory=HILSerlProcessorConfig)

    name: str = "real_robot"

    def sim_settings(self) -> dict[str, Any]:
        """Raise: this config drives a real robot, which `make_env` and `lerobot-eval` cannot build."""
        raise NotImplementedError(
            "'gym_manipulator' is a real-robot environment: make_env and lerobot-eval cannot build it. "
            "Run it with `python -m lerobot.rl.gym_manipulator --config_path <config.json>`, and evaluate a "
            "policy on the robot with `python -m lerobot.rl.eval_policy --config_path <config.json>`. "
            "See https://huggingface.co/docs/lerobot/hilserl"
        )


@EnvConfig.register_subclass("libero")
@dataclass
class LiberoEnvConfig(EnvConfig):
    task: str = "libero_10"  # can also choose libero_spatial, libero_object, etc.
    task_ids: list[int] | None = None
    fps: int = 20  # Must match robosuite's default control_freq (20 Hz)
    episode_length: int | None = None
    obs_type: str = "pixels_agent_pos"
    render_mode: str = "rgb_array"
    camera_name: str = "agentview_image,robot0_eye_in_hand_image"
    init_states: bool = True
    hard_reset: bool = True
    # Raw camera name -> observation name. Default: agentview_image -> image,
    # robot0_eye_in_hand_image -> image2.
    camera_name_mapping: dict[str, str] | None = None
    observation_height: int = 360
    observation_width: int = 360
    is_libero_plus: bool = False
    control_mode: str = "relative"  # or "absolute"

    def __post_init__(self):
        if self.fps <= 0:
            raise ValueError(f"fps must be positive, got {self.fps}")
        if not self.hard_reset and not self.init_states:
            raise ValueError("hard_reset=False requires init_states=True")
        if self.obs_type not in ("pixels", "pixels_agent_pos"):
            raise ValueError(f"Unsupported obs_type: {self.obs_type}")

    @property
    def gym_kwargs(self) -> dict:
        kwargs: dict[str, Any] = {
            "obs_type": self.obs_type,
            "render_mode": self.render_mode,
            "observation_height": self.observation_height,
            "observation_width": self.observation_width,
            "control_freq": self.fps,
            "hard_reset": self.hard_reset,
        }
        if self.task_ids is not None:
            kwargs["task_ids"] = self.task_ids
        return kwargs

    def sim_settings(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "task": self.task,
            "fps": self.fps,
            "kwargs": {
                "gym_kwargs": self.gym_kwargs,
                "camera_name": self.camera_name,
                "init_states": self.init_states,
                "control_mode": self.control_mode,
                "episode_length": self.episode_length,
                "camera_name_mapping": self.camera_name_mapping,
                "is_libero_plus": self.is_libero_plus,
            },
        }


@EnvConfig.register_subclass("simpler")
@dataclass
class SimplerEnvConfig(EnvConfig):
    """SIMPLER: real-to-sim evaluation environments for Google Robot and WidowX (ManiSkill2/SAPIEN).

    Tasks are the environment names from ``simpler_env.ENVIRONMENTS`` (e.g. ``widowx_stack_cube`` or
    ``google_robot_pick_coke_can``), or a comma-separated list. Actions are 7-D end-effector delta
    poses at the environment's native control rate (3 Hz, 5 Hz for put-on-table tasks), not the
    policy's action rate.
    """

    task: str = "google_robot_pick_coke_can"
    fps: int = 3
    episode_length: int | None = None
    observation_height: int = 256
    observation_width: int = 256
    # Raw SIMPLER camera name -> LeRobot image name. Defaults by robot: overhead_camera for Google
    # Robot, 3rd_view_camera for WidowX.
    camera_name: str | None = None
    camera_name_mapping: dict[str, str] | None = None
    # SIMPLER's "Visual Matching" setup: overlay a real-world background image onto the render.
    rgb_overlay_path: str | None = None

    def __post_init__(self):
        if self.fps <= 0:
            raise ValueError(f"fps must be positive, got {self.fps}")
        if self.episode_length is not None and self.episode_length <= 0:
            raise ValueError(f"episode_length must be positive, got {self.episode_length}")

    def sim_settings(self) -> dict[str, Any]:
        return {
            "type": "simpler",
            "task": self.task,
            "fps": self.fps,
            "kwargs": {
                "episode_length": self.episode_length,
                "observation_height": self.observation_height,
                "observation_width": self.observation_width,
                "camera_name": self.camera_name,
                "camera_name_mapping": self.camera_name_mapping,
                "rgb_overlay_path": self.rgb_overlay_path,
            },
        }


@EnvConfig.register_subclass("metaworld")
@dataclass
class MetaworldEnvConfig(EnvConfig):
    task: str = "metaworld-push-v3"  # add all tasks
    fps: int = 80
    obs_type: str = "pixels_agent_pos"
    render_mode: str = "rgb_array"

    def __post_init__(self):
        if self.obs_type not in ("pixels", "pixels_agent_pos"):
            raise ValueError(f"Unsupported obs_type: {self.obs_type}")

    @property
    def gym_kwargs(self) -> dict:
        return {
            "obs_type": self.obs_type,
            "render_mode": self.render_mode,
        }

    def sim_settings(self) -> dict[str, Any]:
        return {"type": "metaworld", "task": self.task, "kwargs": {"gym_kwargs": self.gym_kwargs}}


@EnvConfig.register_subclass("robocasa")
@dataclass
class RoboCasaEnvConfig(EnvConfig):
    task: str = "CloseFridge"
    fps: int = 20
    episode_length: int | None = None
    obs_type: str = "pixels_agent_pos"
    render_mode: str = "rgb_array"
    # Observation names use the raw RoboCasa camera names (`observation.images.robot0_agentview_left`), as
    # the RoboCasa datasets on the Hub do, so policies trained on them need no `--rename_map`.
    camera_name: str = "robot0_agentview_left,robot0_eye_in_hand,robot0_agentview_right"
    observation_height: int = 256
    observation_width: int = 256
    visualization_height: int = 512
    visualization_width: int = 512
    split: str | None = None
    # Object-mesh registries to sample from. Upstream default is
    # ("objaverse", "lightwheel"), but objaverse is ~30GB and the CI image
    # only ships the lightwheel pack. Override to include objaverse once
    # you've run `python -m robocasa.scripts.download_kitchen_assets
    # --type objaverse` locally.
    obj_registries: list[str] = field(default_factory=lambda: ["lightwheel"])

    def __post_init__(self):
        if self.obs_type not in ("pixels", "pixels_agent_pos"):
            raise ValueError(f"Unsupported obs_type: {self.obs_type}")

    @property
    def gym_kwargs(self) -> dict:
        kwargs: dict[str, Any] = {
            "obs_type": self.obs_type,
            "render_mode": self.render_mode,
            "observation_height": self.observation_height,
            "observation_width": self.observation_width,
            "visualization_height": self.visualization_height,
            "visualization_width": self.visualization_width,
        }
        if self.split is not None:
            kwargs["split"] = self.split
        return kwargs

    def sim_settings(self) -> dict[str, Any]:
        return {
            "type": "robocasa",
            "task": self.task,
            "kwargs": {
                "gym_kwargs": self.gym_kwargs,
                "camera_name": self.camera_name,
                "episode_length": self.episode_length,
                "obj_registries": list(self.obj_registries),
            },
        }


@EnvConfig.register_subclass("vlabench")
@dataclass
class VLABenchEnvConfig(EnvConfig):
    task: str = "select_fruit"
    fps: int = 10
    episode_length: int = 500
    obs_type: str = "pixels_agent_pos"
    render_mode: str = "rgb_array"
    render_resolution: tuple[int, int] = (480, 480)
    robot: str = "franka"
    action_mode: str = "eef"

    def __post_init__(self):
        if self.obs_type not in ("pixels", "pixels_agent_pos"):
            raise ValueError(f"Unsupported obs_type: {self.obs_type}")

    @property
    def gym_kwargs(self) -> dict:
        return {
            "obs_type": self.obs_type,
            "render_mode": self.render_mode,
            "render_resolution": list(self.render_resolution),
            "robot": self.robot,
            "max_episode_steps": self.episode_length,
            "action_mode": self.action_mode,
        }

    def sim_settings(self) -> dict[str, Any]:
        return {"type": "vlabench", "task": self.task, "kwargs": {"gym_kwargs": self.gym_kwargs}}


@EnvConfig.register_subclass("isaaclab_arena")
@dataclass
class IsaaclabArenaEnvConfig(HubEnvConfig):
    hub_path: str = "nvidia/isaaclab-arena-envs"
    # Run the repo's own vector env locally, as an EnvHub native batch.
    use_native_batch: bool = True
    episode_length: int = 300
    num_envs: int = 1
    embodiment: str | None = "gr1_pink"
    object: str | None = "power_drill"
    mimic: bool = False
    teleop_device: str | None = None
    seed: int | None = 42
    device: str | None = "cuda:0"
    disable_fabric: bool = False
    enable_cameras: bool = False
    headless: bool = False
    enable_pinocchio: bool = True
    environment: str | None = "gr1_microwave"
    task: str | None = "Reach out to the microwave and open it."
    state_dim: int = 54
    action_dim: int = 36
    camera_height: int = 512
    camera_width: int = 512
    video: bool = False
    video_length: int = 100
    video_interval: int = 200
    # Comma-separated keys, e.g., "robot_joint_pos,left_eef_pos"
    state_keys: str = "robot_joint_pos"
    # Comma-separated keys, e.g., "robot_pov_cam_rgb,front_cam_rgb"
    # Set to None or "" for environments without cameras
    camera_keys: str | None = None
    features: dict[str, PolicyFeature] = field(default_factory=dict)
    features_map: dict[str, str] = field(default_factory=dict)
    kwargs: dict | None = None

    def __post_init__(self):
        if self.make_env_kwargs:
            raise ValueError(f"--env.type={self.type} is configured by its own options, not make_env_kwargs")
        if self.kwargs:
            # dynamically convert kwargs to fields in the dataclass
            # NOTE! the new fields will not bee seen by the dataclass repr
            field_names = {f.name for f in fields(self)}
            for key, value in self.kwargs.items():
                if key not in field_names and key != "kwargs":
                    setattr(self, key, value)
            self.kwargs = None

        # Set action feature
        self.features[ACTION] = PolicyFeature(type=FeatureType.ACTION, shape=(self.action_dim,))
        self.features_map[ACTION] = ACTION

        # Set state feature
        self.features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(self.state_dim,))
        self.features_map[OBS_STATE] = OBS_STATE

        # Add camera features for each camera key
        if self.enable_cameras and self.camera_keys:
            for cam_key in self.camera_keys.split(","):
                cam_key = cam_key.strip()
                if cam_key:
                    self.features[cam_key] = PolicyFeature(
                        type=FeatureType.VISUAL,
                        shape=(self.camera_height, self.camera_width, 3),
                    )
                    self.features_map[cam_key] = f"{OBS_IMAGES}.{cam_key}"

    def get_env_processors(self):
        state_keys = tuple(k.strip() for k in (self.state_keys or "").split(",") if k.strip())
        camera_keys = tuple(k.strip() for k in (self.camera_keys or "").split(",") if k.strip())
        if not state_keys and not camera_keys:
            raise ValueError("At least one of state_keys or camera_keys must be specified.")
        return (
            PolicyProcessorPipeline(
                steps=[IsaaclabArenaProcessorStep(state_keys=state_keys, camera_keys=camera_keys)]
            ),
            PolicyProcessorPipeline(steps=[]),
        )


class G1EndEffector(StrEnum):
    """What the G1's arms carry, by hardware name.

    Shared with UnitreeG1Config, which owns the robot-level flag.
    """

    DUMMY = "dummy"  # bare wrists
    DEX1 = "dex1"  # parallel grippers
    DEX3 = "dex3"  # three-finger hands

    @classmethod
    def _missing_(cls, value: object) -> None:
        raise ValueError(f"`end_effector` is expected to be in {list(cls)}, but {value} is provided.")


@EnvConfig.register_subclass("unitree_g1_mujoco")
@dataclass
class UnitreeG1MujocoEnvConfig(HubEnvConfig):
    """Config for the MuJoCo simulation of the Unitree G1.

    The end effector selects the MuJoCo model, and with it the finger actuators and the
    wrist cameras that exist: "dummy" for bare wrists, "dex1" for the parallel grippers,
    "dex3" for the three-finger hands.

    The sim renders either its cameras or its window, never both: the offscreen contexts
    are bound to the thread that creates them, which is not the one driving the viewer.
    `onscreen` is therefore resolved from `publish_images` unless it is set explicitly.
    """

    hub_path: str = "lerobot/unitree-g1-mujoco"
    # Run the repo's own vector env locally, as an EnvHub native batch.
    use_native_batch: bool = True
    end_effector: G1EndEffector = G1EndEffector.DEX1
    publish_images: bool = True
    camera_port: int = 5555
    onscreen: bool | None = None

    def __post_init__(self) -> None:
        if self.make_env_kwargs:
            raise ValueError(f"--env.type={self.type} is configured by its own options, not make_env_kwargs")
        self.end_effector = G1EndEffector(self.end_effector)
        if self.onscreen is None:
            self.onscreen = not self.publish_images
        elif self.onscreen and self.publish_images:
            raise ValueError(
                "The G1 sim cannot publish camera images and open its viewer in the same "
                "process. Set publish_images=False to watch the window, or onscreen=False "
                "to take the image stream."
            )


@EnvConfig.register_subclass("libero_plus")
@dataclass
class LiberoPlusEnvConfig(LiberoEnvConfig):
    """Config for LIBERO-plus robustness benchmark evaluation.

    LIBERO-plus extends LIBERO with 7 perturbation dimensions (camera viewpoints,
    object layouts, robot initial states, language instructions, lighting, background
    textures, sensor noise) producing ~10k task variants.

    The gym interface is identical to LIBERO so this class reuses ``LiberoEnvConfig``
    entirely — only the registered name and default task suite differ.

    Install: see the libero_plus_native stage of docker/Dockerfile.sim — LIBERO-plus ships
    as a namespace package from a git fork and must be cloned + PYTHONPATH'd
    rather than installed as a pyproject extra.

    See Also:
        https://github.com/sylvestf/LIBERO-plus
    """

    task: str = "libero_spatial"
    is_libero_plus: bool = True


@EnvConfig.register_subclass("robocerebra")
@dataclass
class RoboCerebraEnvConfig(LiberoEnvConfig):
    """RoboCerebra long-horizon tasks on LIBERO scenes, using its datasets' camera names and image size."""

    task: str = "libero_10"
    observation_height: int = 256
    observation_width: int = 256
    camera_name_mapping: dict[str, str] | None = field(
        default_factory=lambda: {"agentview_image": "image", "robot0_eye_in_hand_image": "wrist_image"}
    )


@EnvConfig.register_subclass("robotwin")
@dataclass
class RoboTwinEnvConfig(EnvConfig):
    """Configuration for RoboTwin 2.0 benchmark environments.

    RoboTwin 2.0 is a dual-arm manipulation benchmark with 50 tasks built on the
    SAPIEN simulator. The robot is an Aloha-AgileX bimanual platform with 14 DOF
    (7 per arm). All three cameras are enabled by default.

    See: https://robotwin-platform.github.io
    Dataset: https://huggingface.co/datasets/lerobot/robotwin_unified
    """

    task: str = "beat_block_hammer"  # single task or comma-separated list
    fps: int = 25
    episode_length: int = 1200
    # Available cameras from RoboTwin's aloha-agilex embodiment: head_camera
    # (torso-mounted) + left_camera / right_camera (wrists).
    camera_names: str = "head_camera,left_camera,right_camera"
    # Match the D435 size in task_config/demo_clean.yml (_camera_config.yml). It must equal what SAPIEN
    # renders, since observations are checked against the declared shape.
    observation_height: int = 240
    observation_width: int = 320
    # "joint": 14-d joint-space control. "ee": 16-d end-effector-pose deltas executed via CuRobo IK
    # (for world-model policies like LingBot-VA that predict per-arm xyz+quaternion+gripper poses).
    action_mode: str = "joint"

    def sim_settings(self) -> dict[str, Any]:
        return {
            "type": "robotwin",
            "task": self.task,
            "kwargs": {
                "camera_names": [c.strip() for c in self.camera_names.split(",") if c.strip()],
                "observation_height": self.observation_height,
                "observation_width": self.observation_width,
                "episode_length": self.episode_length,
                "action_mode": self.action_mode,
            },
        }


@EnvConfig.register_subclass("robomme")
@dataclass
class RoboMMEEnvConfig(EnvConfig):
    """RoboMME memory-augmented manipulation benchmark (ManiSkill/SAPIEN).

    16 tasks across 4 suites: Counting, Permanence, Reference, Imitation.
    Dataset: lerobot/robomme (LeRobot v3.0, 1,600 episodes).
    Benchmark: https://github.com/RoboMME/robomme_benchmark

    Requires the `robomme` git package installed separately (Linux only);
    see the robomme_native stage of docker/Dockerfile.sim for how to install it.
    """

    task: str = "PickXtimes"
    fps: int = 10
    episode_length: int = 300
    action_space: str = "joint_angle"  # or "ee_pose" (7-D)
    dataset_split: str = "test"  # "train" | "val" | "test"
    task_ids: list[int] | None = None
    front_camera_name: str = "camera1"
    wrist_camera_name: str = "camera2"

    def __post_init__(self):
        if self.front_camera_name == self.wrist_camera_name:
            raise ValueError("RoboMME front and wrist camera names must be distinct.")

    def sim_settings(self) -> dict[str, Any]:
        return {
            "type": "robomme",
            "task": self.task,
            "kwargs": {
                "action_space_type": self.action_space,
                "dataset": self.dataset_split,
                "episode_length": self.episode_length,
                "task_ids": self.task_ids,
                "front_camera_name": self.front_camera_name,
                "wrist_camera_name": self.wrist_camera_name,
            },
        }


@EnvConfig.register_subclass("robolab")
@dataclass
class RoboLabEnvConfig(EnvConfig):
    """NVIDIA RoboLab: 120 tabletop tasks for a DROID robot (Franka + Robotiq 2F-85), on Isaac Lab.

    Each task is its own suite; `task` is a comma-separated list of task names, or empty for all 120. The envs of a
    task share one Isaac Lab world on the GPU. Actions are 7 absolute joint positions and a gripper command (closed
    above 0.5), at 15 Hz.

    Requires Isaac Sim and RoboLab, best run from the robolab_native stage of docker/Dockerfile.sim.
    Benchmark: https://github.com/NVlabs/RoboLab
    """

    task: str | None = None
    fps: int = 15
    # A camera preset of robolab.registrations.droid.camera_presets, e.g. WRIST_LEFT or WRIST_LEFT_RIGHT.
    cameras: str = "WRIST_LEFT"
    # Which of each task's instructions the policy gets: default, vague or specific.
    instruction_type: str = "default"
    # Resize camera frames on the GPU before sending them; RoboLab renders 1280x720.
    observation_height: int | None = None
    observation_width: int | None = None

    def sim_settings(self) -> dict[str, Any]:
        return {
            "type": "robolab",
            "task": self.task or "",
            "kwargs": {
                "cameras": self.cameras,
                "instruction_type": self.instruction_type,
                "observation_height": self.observation_height,
                "observation_width": self.observation_width,
            },
        }


@EnvConfig.register_subclass("robowild")
@dataclass
class RoboWildEnvConfig(EnvConfig):
    """RoboWild: 239 household manipulation tasks in 38 scenes, for mobile manipulators on Isaac Lab.

    Each task is its own suite; `task` is a comma-separated list of task ids (e.g. `01-01`), or empty for all 239.
    The envs of a task share one Isaac Lab world on the GPU. Actions are absolute joint-position targets, plus the
    mobile base's planar pose. The control rate comes from the task (5 Hz, 2.5 Hz in tasks 03-01 to 03-11).

    Requires Isaac Sim and RoboWild, best run from the robowild_native stage of docker/Dockerfile.sim.
    Benchmark: https://github.com/xlang-ai/RoboWild
    """

    task: str | None = None
    # Dexmate, Aloha or franka_mobile.
    robot: str = "Dexmate"
    # Comma-separated camera names of the robot, or empty for all of them.
    cameras: str = ""
    # Resize camera frames on the GPU before sending them; Dexmate renders 640x400.
    observation_height: int | None = None
    observation_width: int | None = None
    episode_length: int = 600

    def sim_settings(self) -> dict[str, Any]:
        return {
            "type": "robowild",
            "task": self.task or "",
            "kwargs": {
                "robot": self.robot,
                "cameras": self.cameras,
                "observation_height": self.observation_height,
                "observation_width": self.observation_width,
                "episode_length": self.episode_length,
            },
        }
