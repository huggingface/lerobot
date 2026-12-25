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

# NOTE: gymnasium is currently a core dependency but is a candidate for moving to an
# optional extra in the future. When that transition happens, uncomment the guard below
# and update the extra name to the one that will contain gymnasium.
# from lerobot.utils.import_utils import require_package
# require_package("gymnasium", extra="<update_extra>", import_name="gymnasium")

from .configs import (
    AlohaEnvConfig,
    EnvClientConfig,
    EnvConfig,
    G1EndEffector,
    HILSerlRobotEnvConfig,
    HubEnvConfig,
    PushtEnvConfig,
    UnitreeG1MujocoEnvConfig,
)
from .factory import (
    descriptor_features,
    make_env,
    make_env_config,
    make_env_pre_post_processors,
    make_task_env,
)
from .utils import (
    check_env_attributes_and_types,
    close_envs,
    env_to_policy_features,
    prepare_canonical_observation,
    preprocess_observation,
    validate_checkpoint,
)

# TODO: rename configs.RewardClassifierConfig so it is not homonymic with
# rewards.classifier.configuration_classifier.RewardClassifierConfig.

__all__ = [
    "AlohaEnvConfig",
    "EnvClientConfig",
    "EnvConfig",
    "G1EndEffector",
    "HILSerlRobotEnvConfig",
    "HubEnvConfig",
    "PushtEnvConfig",
    "UnitreeG1MujocoEnvConfig",
    "check_env_attributes_and_types",
    "close_envs",
    "descriptor_features",
    "env_to_policy_features",
    "make_env",
    "make_env_config",
    "make_env_pre_post_processors",
    "make_task_env",
    "prepare_canonical_observation",
    "preprocess_observation",
    "validate_checkpoint",
]
