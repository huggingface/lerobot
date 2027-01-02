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

import numpy as np
import pytest
import torch

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
from lerobot.lerobot_types import TransitionKey
from lerobot.processor import NormalizerProcessorStep, create_transition
from lerobot.transforms import (
    AddPadMarkersTransformStep,
    ConcatVectorsTransformStep,
    DatasetTransformPipeline,
    FillMissingFeatureLikeTransformStep,
    FillMissingFeatureWithShapeTransformStep,
    PadImagesTransformStep,
    PadVectorsTransformStep,
    RemoveFeaturesTransformStep,
    RenameFeaturesTransformStep,
    RescaleVectorsTransformStep,
    ResizeImagesTransformStep,
    SelectFeaturesTransformStep,
    SelectVectorDimsTransformStep,
)
from lerobot.utils.collate import lerobot_collate_fn
from lerobot.utils.constants import ACTION, OBS_STATE, PAD_DIM, PAD_KEY, PAD_SIZE, PAD_TIME


def _measure_stats(values: torch.Tensor) -> dict[str, np.ndarray]:
    x = values.double().numpy().reshape(len(values), -1)
    quantiles = {f"q{q:02d}": np.quantile(x, q / 100, axis=0) for q in (1, 10, 50, 90, 99)}
    return {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0), **quantiles}


def test_transform_schema_describes_the_transformed_samples() -> None:
    features = {
        "arm": {"dtype": "float32", "shape": (4,), "names": {"motors": ["j0", "j1", "j2", "j3"]}},
        "gripper": {"dtype": "bool", "shape": (1,), "names": ["closed"]},
        ACTION: {"dtype": "float32", "shape": (3,), "names": None},
        "force": {"dtype": "float32", "shape": (2,), "names": None},
        "torque": {"dtype": "float32", "shape": (2,), "names": None},
    }
    # One sample with a time window of 1000 steps, so that its statistics can be measured.
    steps = 1000
    generator = torch.Generator().manual_seed(0)
    item = {key: 1 + torch.randn(steps, *ft["shape"], generator=generator) for key, ft in features.items()}
    item["gripper"] = item["gripper"][:, 0] > 1  # features of shape (1,) are read without that dimension
    stats = {key: {**_measure_stats(value), "count": np.array([steps])} for key, value in item.items()}
    item |= {f"{PAD_TIME}.{key}": torch.arange(steps) >= steps - 1 for key in features}
    arm, gripper, action = item["arm"].clone(), item["gripper"].clone(), item[ACTION].clone()

    pipeline = DatasetTransformPipeline(
        [
            SelectFeaturesTransformStep(keys=["arm", "gripper", ACTION, "force"]),
            SelectVectorDimsTransformStep(keys=["arm"], indices=[2, 0, -1]),
            ConcatVectorsTransformStep(keys=["arm", "gripper"], output_key="state"),
            RescaleVectorsTransformStep(keys=["state"], scale=-1.0, offset=1.0, indices=[3]),
            RescaleVectorsTransformStep(keys=[ACTION], scale=0.5),
            RenameFeaturesTransformStep(rename_map={"state": OBS_STATE}),
            RemoveFeaturesTransformStep(keys=["force"]),
        ]
    )
    indicators = {
        f"{PAD_TIME}.{key}": {"dtype": "bool", "shape": (steps,), "names": None} for key in features
    }
    new_features, new_stats, new_indicators = pipeline.transform_schema(features, stats, indicators)
    # The second call fails if the first one changes the sample.
    for _ in range(2):
        out = pipeline(item)
        torch.testing.assert_close(out[OBS_STATE], torch.cat([arm[:, [2, 0, 3]], ~gripper[:, None]], dim=-1))
        torch.testing.assert_close(out[ACTION], action * 0.5)

    assert out.keys() == {OBS_STATE, ACTION, f"{PAD_TIME}.{OBS_STATE}", f"{PAD_TIME}.{ACTION}"}
    assert out.keys() == new_features.keys() | new_indicators.keys()
    assert out[f"{PAD_TIME}.{OBS_STATE}"].equal(item[f"{PAD_TIME}.arm"])
    assert new_features == {
        OBS_STATE: {"dtype": "float32", "shape": (4,), "names": ["j2", "j0", "j3", "closed"]},
        ACTION: features[ACTION],
    }
    assert new_stats.keys() == new_features.keys()
    for key, expected in new_stats.items():
        assert expected["count"] == [steps]
        for name, value in _measure_stats(out[key]).items():
            np.testing.assert_allclose(expected[name], value, atol=1e-6, err_msg=f"{name} of {key}")


def test_padding_of_vectors_stays_marked_and_zero() -> None:
    features = {
        "arm": {"dtype": "float32", "shape": (2,), "names": ["j0", "j1"]},
        "hand": {"dtype": "float32", "shape": (1,), "names": ["open"]},
    }
    values = torch.linspace(0, 1, 100)[:, None]
    stats = {key: _measure_stats(values.expand(-1, *ft["shape"])) for key, ft in features.items()}
    window = {"dtype": "bool", "shape": (2,), "names": None}
    # Two time steps in which no value is 0, so that every 0 is padding.
    item = {"arm": torch.tensor([[3.0, 4.0], [3.0, 4.0]]), "hand": torch.tensor([5.0, 5.0])}
    item |= {f"{PAD_TIME}.{key}": torch.tensor([True, False]) for key in features}

    pipeline = DatasetTransformPipeline(
        [
            FillMissingFeatureLikeTransformStep(key="base", like="arm"),
            FillMissingFeatureLikeTransformStep(key=OBS_STATE, like="arm"),
            PadVectorsTransformStep(keys=["arm"], size=3),
            ConcatVectorsTransformStep(keys=["arm", "hand", "base"], output_key=ACTION),
            SelectVectorDimsTransformStep(keys=[ACTION], indices=[5, 3, 0, 1]),
            PadVectorsTransformStep(keys=[ACTION], size=6),
        ]
    )
    new_features, new_stats, new_indicators = pipeline.transform_schema(
        features, stats, {f"{PAD_TIME}.{key}": window for key in features}
    )
    out = pipeline(item)

    is_pad = torch.tensor([True, False, False, False, True, True])
    assert out.keys() == new_features.keys() | new_indicators.keys()
    assert out[ACTION].tolist() == [[0, 5, 3, 4, 0, 0]] * 2
    assert out[f"{PAD_DIM}.{ACTION}"].equal(is_pad)
    assert out[f"{PAD_TIME}.{ACTION}"].tolist() == [True, False]
    assert out[OBS_STATE].tolist() == [[0, 0]] * 2
    assert out[f"{PAD_TIME}.{OBS_STATE}"].tolist() == [False, False]
    assert new_features == {
        ACTION: {"dtype": "float32", "shape": (6,), "names": [None, "open", "j0", "j1", None, None]},
        OBS_STATE: {"dtype": "float32", "shape": (2,), "names": None},
    }
    assert new_indicators == {
        f"{PAD_TIME}.{ACTION}": window,
        f"{PAD_DIM}.{ACTION}": {"dtype": "bool", "shape": (6,), "names": None},
        f"{PAD_TIME}.{OBS_STATE}": window,
        f"{PAD_KEY}.{OBS_STATE}": {"dtype": "bool", "shape": (), "names": None},
    }
    for mode in NormalizationMode:
        normalizer = NormalizerProcessorStep(
            features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
            norm_map={FeatureType.ACTION: mode},
            stats=new_stats,
        )
        normalized = normalizer(create_transition(action=out[ACTION]))[TransitionKey.ACTION]
        assert is_pad.equal((normalized == 0).all(dim=0)), mode


def test_padding_makes_two_datasets_fit_in_one_batch() -> None:
    # `large` only lacks the language column. Every value is 1, so that a 0 is padding.
    camera_names = ["height", "width", "channels"]
    large_features = {
        OBS_STATE: {"dtype": "float64", "shape": (3,), "names": None},
        "gripper": {"dtype": "float64", "shape": (1,), "names": None},
        "front": {"dtype": "video", "shape": (3, 4, 3), "names": camera_names},
    }
    large = {
        OBS_STATE: torch.ones(3),
        "gripper": torch.ones(2),
        f"{PAD_TIME}.gripper": torch.tensor([True, False]),
        "front": torch.ones(3, 3, 4),
    }
    small_features = {
        OBS_STATE: {"dtype": "float64", "shape": (2,), "names": None},
        "front": {"dtype": "video", "shape": (2, 3, 3), "names": camera_names},
        "language_events": {"dtype": "language", "shape": (1,), "names": None},
    }
    small = {
        OBS_STATE: torch.ones(2),
        "front": torch.ones(3, 2, 3),
        "language_events": [{"role": "user", "content": "wave"}],
    }

    # A step without an effect, such as `fill_language` for `small`, marks the same as `add_pad_markers`.
    fill_language = FillMissingFeatureWithShapeTransformStep("language_events", shape=(1,), dtype="language")
    markers = [f"{PAD_KEY}.gripper", f"{PAD_DIM}.{OBS_STATE}", f"{PAD_SIZE}.front"]
    complete_large = DatasetTransformPipeline([fill_language, AddPadMarkersTransformStep(markers)])
    complete_small = DatasetTransformPipeline(
        [
            fill_language,
            FillMissingFeatureWithShapeTransformStep("gripper", shape=(1,), dtype="float64", time_steps=2),
            PadVectorsTransformStep(keys=[OBS_STATE], size=3),
            PadImagesTransformStep(keys=["front"], size=(3, 4)),
        ]
    )
    window = {f"{PAD_TIME}.gripper": {"dtype": "bool", "shape": (2,), "names": None}}
    features, _, indicators = complete_large.transform_schema(large_features, {}, window)
    small_schema = complete_small.transform_schema(small_features, {}, {})
    assert (features, indicators) == (small_schema[0], small_schema[2])

    batch = lerobot_collate_fn([complete_large(large), complete_small(small)])
    assert batch.keys() == features.keys() | indicators.keys()
    assert batch[OBS_STATE].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert batch[f"{PAD_DIM}.{OBS_STATE}"].tolist() == [[False, False, False], [False, False, True]]
    assert batch["gripper"].tolist() == [[1, 1], [0, 0]]
    assert batch["gripper"].dtype == torch.float32
    assert batch[f"{PAD_TIME}.gripper"].tolist() == [[True, False], [False, False]]
    assert batch[f"{PAD_KEY}.gripper"].tolist() == [False, True]
    assert batch["front"][:, 0].tolist() == [[[1, 1, 1, 1]] * 3, [[1, 1, 1, 0]] * 2 + [[0, 0, 0, 0]]]
    assert batch[f"{PAD_SIZE}.front"].tolist() == [[3, 4], [2, 3]]
    assert batch["language_events"] == [[], small["language_events"]]
    assert batch[f"{PAD_KEY}.language_events"].tolist() == [True, False]

    resize = ResizeImagesTransformStep(keys=["front"], size=(6, 8))
    with pytest.raises(ValueError, match="before `pad_images`"):
        resize.transform_schema(features, {}, indicators)
