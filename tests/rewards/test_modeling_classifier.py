# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

import json
from types import SimpleNamespace

import pytest
import torch

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.rewards.classifier.configuration_classifier import RewardClassifierConfig
from lerobot.rewards.classifier.modeling_classifier import ClassifierOutput
from lerobot.utils.constants import OBS_IMAGE, OBS_IMAGES, REWARD
from tests.utils import skip_if_package_missing


@skip_if_package_missing("transformers")
def test_reward_classifier_tutorial_trains_on_camera_batch(monkeypatch, capsys):
    from transformers import AutoModel

    from examples.tutorial.rl import reward_classifier_example as tutorial
    from lerobot.rewards.classifier.modeling_classifier import Classifier

    camera = f"{OBS_IMAGES}.top"
    samples = [{camera: torch.ones(3, 32, 32), REWARD: torch.tensor(float(label))} for label in (0, 1)]

    class TutorialDataset(list):
        meta = SimpleNamespace(
            camera_keys=[camera],
            features={
                camera: {"dtype": "video", "shape": (32, 32, 3), "names": ["height", "width", "channels"]}
            },
            stats={camera: {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)}},
        )

    class FakeEncoder(torch.nn.Module):
        config = SimpleNamespace(hidden_sizes=[3])

        def forward(self, images: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(last_hidden_state=torch.nn.functional.adaptive_avg_pool2d(images, (4, 4)))

    def cpu_config(**kwargs) -> RewardClassifierConfig:
        return RewardClassifierConfig(**(kwargs | {"device": "cpu"}))

    monkeypatch.setattr(tutorial, "RewardClassifierConfig", cpu_config)
    monkeypatch.setattr(tutorial, "LeRobotDataset", lambda _: TutorialDataset(samples))
    monkeypatch.setattr(AutoModel, "from_pretrained", lambda *args, **kwargs: FakeEncoder())
    monkeypatch.setattr(Classifier, "push_to_hub", lambda *args, **kwargs: None)

    tutorial.main()

    assert "Training finished!" in capsys.readouterr().out


@pytest.fixture
def local_encoder(monkeypatch):
    """Exercise a real ResNet without downloading weights or running Hub code."""
    transformers = pytest.importorskip("transformers")
    encoder = transformers.ResNetModel(
        transformers.ResNetConfig(
            embedding_size=8,
            hidden_sizes=[8, 16, 32, 64],
            depths=[1, 1, 1, 1],
            layer_type="basic",
        )
    )

    def from_pretrained(model_name, *, trust_remote_code, revision=None, code_revision=None):
        assert model_name == "lerobot/resnet10"
        assert trust_remote_code is False
        return encoder

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", from_pretrained)


def test_classifier_output():
    output = ClassifierOutput(
        logits=torch.tensor([1, 2, 3]),
        probabilities=torch.tensor([0.1, 0.2, 0.3]),
        hidden_states=None,
    )

    assert (
        f"{output}"
        == "ClassifierOutput(logits=tensor([1, 2, 3]), probabilities=tensor([0.1000, 0.2000, 0.3000]), hidden_states=None)"
    )


@skip_if_package_missing("transformers")
@pytest.mark.parametrize("caller_trust", [None, False, True])
def test_environment_checkpoint_cannot_authorize_encoder_code(monkeypatch, tmp_path, caller_trust):
    from transformers import AutoModel

    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.processor.hil_processor import RewardClassifierProcessorStep

    classifier_path = tmp_path / "classifier"
    classifier_path.mkdir()
    (classifier_path / "config.json").write_text(
        json.dumps(
            {"type": "reward_classifier", "model_name": "user/custom-encoder", "trust_remote_code": True}
        )
    )
    (tmp_path / "train_config.json").write_text(
        json.dumps(
            {
                "dataset": {"repo_id": "user/data"},
                "env": {
                    "type": "gym_manipulator",
                    "processor": {
                        "reward_classifier": {
                            "pretrained_path": str(classifier_path),
                            "trust_remote_code": True,
                        }
                    },
                },
            }
        )
    )
    args = (
        []
        if caller_trust is None
        else [f"--env.processor.reward_classifier.trust_remote_code={str(caller_trust).lower()}"]
    )
    config = TrainPipelineConfig.from_pretrained(tmp_path, cli_args=args)
    observed = []

    def load_encoder(name, *, trust_remote_code, **kwargs):
        assert name == "user/custom-encoder"
        observed.append(trust_remote_code)
        raise RuntimeError("Stopped before loading encoder code")

    monkeypatch.setattr(AutoModel, "from_pretrained", load_encoder)
    classifier = config.env.processor.reward_classifier
    with pytest.raises(RuntimeError, match="Stopped before loading encoder code"):
        RewardClassifierProcessorStep(
            pretrained_path=classifier.pretrained_path, trust_remote_code=classifier.trust_remote_code
        )
    assert observed == [caller_trust is True]


@skip_if_package_missing("transformers")
def test_binary_classifier_with_default_params(local_encoder):
    from lerobot.rewards.classifier.modeling_classifier import Classifier

    config = RewardClassifierConfig()
    config.input_features = {
        OBS_IMAGE: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
    }
    config.output_features = {
        REWARD: PolicyFeature(type=FeatureType.REWARD, shape=(1,)),
    }
    config.normalization_mapping = {
        "VISUAL": NormalizationMode.IDENTITY,
        "REWARD": NormalizationMode.IDENTITY,
    }
    config.num_cameras = 1
    classifier = Classifier(config)

    batch_size = 10

    input = {
        OBS_IMAGE: torch.rand((batch_size, 3, 128, 128)),
        REWARD: torch.randint(low=0, high=2, size=(batch_size,)).float(),
    }

    images, labels = classifier.extract_images_and_labels(input)
    assert len(images) == 1
    assert images[0].shape == torch.Size([batch_size, 3, 128, 128])
    assert labels.shape == torch.Size([batch_size])

    output = classifier.predict(images)

    assert output is not None
    assert output.logits.size() == torch.Size([batch_size])
    assert not torch.isnan(output.logits).any(), "Tensor contains NaN values"
    assert output.probabilities.shape == torch.Size([batch_size])
    assert not torch.isnan(output.probabilities).any(), "Tensor contains NaN values"
    assert output.hidden_states.shape == torch.Size([batch_size, 256])
    assert not torch.isnan(output.hidden_states).any(), "Tensor contains NaN values"

    rewards = classifier.predict_reward(input, threshold=0.5)
    assert rewards.shape == torch.Size([batch_size])
    assert set(rewards.tolist()).issubset({0.0, 1.0})
    with pytest.raises(NotImplementedError, match="predict_reward"):
        classifier.compute_reward(input)


@skip_if_package_missing("transformers")
def test_multiclass_classifier(local_encoder):
    from lerobot.rewards.classifier.modeling_classifier import Classifier

    num_classes = 5
    config = RewardClassifierConfig()
    config.input_features = {
        OBS_IMAGE: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
    }
    config.output_features = {
        REWARD: PolicyFeature(type=FeatureType.REWARD, shape=(num_classes,)),
    }
    config.num_cameras = 1
    config.num_classes = num_classes
    classifier = Classifier(config)

    batch_size = 10

    input = {
        OBS_IMAGE: torch.rand((batch_size, 3, 128, 128)),
        REWARD: torch.rand((batch_size, num_classes)),
    }

    images, labels = classifier.extract_images_and_labels(input)
    assert len(images) == 1
    assert images[0].shape == torch.Size([batch_size, 3, 128, 128])
    assert labels.shape == torch.Size([batch_size, num_classes])

    output = classifier.predict(images)

    assert output is not None
    assert output.logits.shape == torch.Size([batch_size, num_classes])
    assert not torch.isnan(output.logits).any(), "Tensor contains NaN values"
    assert output.probabilities.shape == torch.Size([batch_size, num_classes])
    assert not torch.isnan(output.probabilities).any(), "Tensor contains NaN values"
    assert output.hidden_states.shape == torch.Size([batch_size, 256])
    assert not torch.isnan(output.hidden_states).any(), "Tensor contains NaN values"

    rewards = classifier.predict_reward(input)
    assert rewards.shape == torch.Size([batch_size])
    assert rewards.dtype == torch.int64


@skip_if_package_missing("transformers")
def test_default_device(local_encoder):
    from lerobot.rewards.classifier.modeling_classifier import Classifier

    config = RewardClassifierConfig()
    assert config.device is None or config.device == "cpu"

    config.input_features = {
        OBS_IMAGE: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
    }
    config.num_cameras = 1
    classifier = Classifier(config)
    for p in classifier.parameters():
        assert p.device == torch.device("cpu")


@skip_if_package_missing("transformers")
def test_explicit_device_setup(local_encoder):
    from lerobot.rewards.classifier.modeling_classifier import Classifier

    config = RewardClassifierConfig(device="cpu")
    assert config.device == "cpu"

    config.input_features = {
        OBS_IMAGE: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
    }
    config.num_cameras = 1
    classifier = Classifier(config)
    for p in classifier.parameters():
        assert p.device == torch.device("cpu")
