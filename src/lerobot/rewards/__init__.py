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

from .classifier.configuration_classifier import RewardClassifierConfig as RewardClassifierConfig
from .classifier.modeling_classifier import Classifier
from .factory import (
    get_reward_model_class as get_reward_model_class,
    make_frame_scorer as make_frame_scorer,
    make_reward_model as make_reward_model,
    make_reward_model_config as make_reward_model_config,
    make_reward_pre_post_processors as make_reward_pre_post_processors,
)
from .prediction import ProgressOutput as ProgressOutput
from .pretrained import PreTrainedRewardModel as PreTrainedRewardModel
from .robometer.configuration_robometer import RobometerConfig as RobometerConfig
from .roboprogress.configuration_roboprogress import RoboProgressConfig as RoboProgressConfig
from .sarm.configuration_sarm import SARMConfig as SARMConfig
from .sarm.rabc import RABCWeights
from .scoring import (
    FrameScorer as FrameScorer,
    FrameSignals as FrameSignals,
    SignalDescriptor as SignalDescriptor,
    load_signal_descriptors as load_signal_descriptors,
    score_dataset as score_dataset,
)
from .topreward.configuration_topreward import TOPRewardConfig as TOPRewardConfig

# NOTE: Reward model classes and reward-specific helpers not used by other lerobot packages are intentionally
# NOT re-exported here to avoid pulling heavy optional dependencies. get_reward_model_class() loads the model
# classes lazily.
# Import from submodules: ``from lerobot.rewards.robometer import RobometerRewardModel``

__all__ = [
    # Configuration classes
    "RewardClassifierConfig",
    "RobometerConfig",
    "RoboProgressConfig",
    "SARMConfig",
    "TOPRewardConfig",
    # Base class
    "PreTrainedRewardModel",
    # Outputs
    "ProgressOutput",
    # Dataset scoring
    "FrameScorer",
    "FrameSignals",
    "SignalDescriptor",
    "load_signal_descriptors",
    "score_dataset",
    # Model classes
    "Classifier",
    "RABCWeights",
    # Factory functions
    "get_reward_model_class",
    "make_frame_scorer",
    "make_reward_model",
    "make_reward_model_config",
    "make_reward_pre_post_processors",
]
