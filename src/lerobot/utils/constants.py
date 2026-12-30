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
# keys
import os
from pathlib import Path
from typing import Final

from huggingface_hub.constants import HF_HOME

TRAIN_CONFIG_NAME = "train_config.json"

OBS_STR = "observation"
OBS_PREFIX = OBS_STR + "."
OBS_ENV_STATE = OBS_STR + ".environment_state"
OBS_STATE = OBS_STR + ".state"
OBS_IMAGE = OBS_STR + ".image"
OBS_IMAGES = OBS_IMAGE + "s"
OBS_LANGUAGE = OBS_STR + ".language"
OBS_ACTION = OBS_STR + ".action"  # the commands executed at past frames, as a policy input
OBS_LANGUAGE_TOKENS = OBS_LANGUAGE + ".tokens"
OBS_LANGUAGE_ATTENTION_MASK = OBS_LANGUAGE + ".attention_mask"
OBS_LANGUAGE_CAUSAL_MARKS = OBS_LANGUAGE + ".causal_marks"
OBS_LANGUAGE_SUBTASK = OBS_STR + ".subtask"
OBS_LANGUAGE_SUBTASK_TOKENS = OBS_LANGUAGE_SUBTASK + ".tokens"
OBS_LANGUAGE_SUBTASK_ATTENTION_MASK = OBS_LANGUAGE_SUBTASK + ".attention_mask"

PAD_TIME = "pad.time"

ACTION = "action"
# What predicted actions are expressed against, written by a preprocessor step for its postprocessor counterpart.
ACTION_ANCHOR = "action_anchor"
# Sampling inputs a runner hands predict_action_chunk in the batch: the starting noise, and the
# Real-Time Chunking continuation (the previous chunk's unexecuted tail, in model coordinates).
NOISE = "noise"
VIDEO_NOISE = "video_noise"  # the starting video latent of world models
RTC_INFERENCE_DELAY = "rtc.inference_delay"
RTC_PREV_CHUNK_LEFT_OVER = "rtc.prev_chunk_left_over"
RTC_EXECUTION_HORIZON = "rtc.execution_horizon"
ACTION_PREFIX = ACTION + "."
# What a policy predicts besides its action (see ``PolicyPrediction``): the batch key holding it and
# the prefix of its keys. ``observation.images.top`` predicted is ``prediction.images.top``.
PREDICTION = "prediction"
PREDICTION_PREFIX = PREDICTION + "."
PREDICTED_ACTION = PREDICTION_PREFIX + ACTION  # the chunk as the policy returned it, model coordinates
PREDICTION_IMAGES = PREDICTION_PREFIX + "images"
PREDICTED_CANVAS = PREDICTION_IMAGES + ".canvas"
PREDICTION_BOXES = PREDICTION_PREFIX + "boxes"
# Companion of a value predicted at several actions of a chunk: the chunk index of each.
STEPS_SUFFIX = "_steps"
ACTION_TOKENS = ACTION + ".tokens"
ACTION_TOKEN_MASK = ACTION + ".token_mask"
ACTION_CODE_TOKEN_MASK = ACTION + ".code_token_mask"
REWARD = "next.reward"
TRUNCATED = "next.truncated"
DONE = "next.done"
SUCCESS = "next.success"
INFO = "info"
TASK = "task"

# Complementary-data keys describing a text-generation request, set by the rollout
# inference engines before the preprocessor runs so a processor step can format the
# prompt: QUERY_KIND is what is being asked for ("vqa", "next_subtask", ...) and
# QUERY_TEXT the request itself.  Absent on ordinary action inference.
QUERY_KIND = "query_kind"
QUERY_TEXT = "query_text"

# Raw semantic-language dataset columns. These live here so lightweight policy
# processors do not need to import the optional datasets/pyarrow stack.
LANGUAGE_PERSISTENT: Final = "language_persistent"
LANGUAGE_EVENTS: Final = "language_events"
LANGUAGE_COLUMNS: Final = (LANGUAGE_PERSISTENT, LANGUAGE_EVENTS)
MESSAGES_RENDERED = "messages_rendered"

ROBOTS = "robots"
TELEOPERATORS = "teleoperators"

# files & directories
CHECKPOINTS_DIR = "checkpoints"
LAST_CHECKPOINT_LINK = "last"
PRETRAINED_MODEL_DIR = "pretrained_model"
PRETRAINED_MODEL_EMA_DIR = "pretrained_model_ema"
TRAINING_STATE_DIR = "training_state"
ALGORITHM_DIR = "algorithm"
RNG_STATE = "rng_state.safetensors"
TRAINING_STEP = "training_step.json"
OPTIMIZER_STATE = "optimizer_state.safetensors"
OPTIMIZER_PARAM_GROUPS = "optimizer_param_groups.json"
SCHEDULER_STATE = "scheduler_state.json"
SCALER_STATE = "scaler_state.json"
EMA_STATE = "ema_state.safetensors"
EMA_SHARDED_STATE = "ema_state"

POLICY_PREPROCESSOR_DEFAULT_NAME = "policy_preprocessor"
POLICY_POSTPROCESSOR_DEFAULT_NAME = "policy_postprocessor"

if "LEROBOT_HOME" in os.environ:
    raise ValueError(
        f"You have a 'LEROBOT_HOME' environment variable set to '{os.getenv('LEROBOT_HOME')}'.\n"
        "'LEROBOT_HOME' is deprecated, please use 'HF_LEROBOT_HOME' instead."
    )

# cache dir
default_cache_path = Path(HF_HOME) / "lerobot"
HF_LEROBOT_HOME = Path(os.getenv("HF_LEROBOT_HOME", default_cache_path)).expanduser()
# LeRobot's own revision-safe Hub cache (NOT the system-wide ~/.cache/huggingface/hub/).
# Used as the ``cache_dir`` argument to ``snapshot_download`` so that different
# dataset revisions are stored in isolated snapshot directories.
HF_LEROBOT_HUB_CACHE = HF_LEROBOT_HOME / "hub"

# calibration dir
default_calibration_path = HF_LEROBOT_HOME / "calibration"
HF_LEROBOT_CALIBRATION = Path(os.getenv("HF_LEROBOT_CALIBRATION", default_calibration_path)).expanduser()

# Hub dataset holding the robot URDF models
ROBOT_URDFS_REPO_ID = "lerobot/robot-urdfs"


# Dataset meta-features (auto-populated by the recording pipeline)
DEFAULT_FEATURES = {
    "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
    "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
    "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
    "index": {"dtype": "int64", "shape": (1,), "names": None},
    "task_index": {"dtype": "int64", "shape": (1,), "names": None},
}

# ImageNet normalization constants
IMAGENET_STATS = {
    "mean": [[[0.485]], [[0.456]], [[0.406]]],  # (c,1,1)
    "std": [[[0.229]], [[0.224]], [[0.225]]],  # (c,1,1)
}

# openpi
OPENPI_ATTENTION_MASK_VALUE = -2.3819763e38  # TODO(pepijn): Modify this when extending support to fp8 models

# Constants for LIBERO observation keys
LIBERO_KEY_EEF_POS = "robot_state/eef/pos"
LIBERO_KEY_EEF_QUAT = "robot_state/eef/quat"
LIBERO_KEY_EEF_MAT = "robot_state/eef/mat"
LIBERO_KEY_EEF_AXISANGLE = "robot_state/eef/axisangle"
LIBERO_KEY_GRIPPER_QPOS = "robot_state/gripper/qpos"
LIBERO_KEY_GRIPPER_QVEL = "robot_state/gripper/qvel"
LIBERO_KEY_JOINTS_POS = "robot_state/joints/pos"
LIBERO_KEY_JOINTS_VEL = "robot_state/joints/vel"
LIBERO_KEY_PIXELS_AGENTVIEW = "pixels/agentview_image"
LIBERO_KEY_PIXELS_EYE_IN_HAND = "pixels/robot0_eye_in_hand_image"
