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

import copy
import pickle
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import draccus
import numpy as np
import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.configs.default import DatasetConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.datasets import LeRobotDatasetSchema
from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep
from lerobot.processor.converters import batch_to_transition, transition_to_batch
from lerobot.transforms import (
    ConcatVectorsTransform,
    ConvertDepthUnitTransform,
    DatasetTransform,
    DatasetTransformPipeline,
    RemoveFeaturesTransform,
    RenameFeaturesTransform,
    RescaleVectorsTransform,
    ResizeImagesTransform,
    SelectFeaturesTransform,
    SelectVectorDimsTransform,
    UseImagenetStatsTransform,
    map_stats,
)
from lerobot.utils.constants import (
    ACTION,
    DEFAULT_FEATURES,
    LANGUAGE_PERSISTENT,
    OBS_STATE,
    PAD_TIME,
)

pytestmark = pytest.mark.dataset


def _bind(
    transforms: list[DatasetTransform],
    features: dict[str, dict[str, Any]],
    stats: dict[str, dict[str, Any]] | None = None,
) -> tuple[LeRobotDatasetSchema, DatasetTransformPipeline]:
    """Schema and pipeline of a dataset with these stored features and stats."""
    pipeline = DatasetTransformPipeline(transforms)
    schema = LeRobotDatasetSchema(SimpleNamespace(features=features, stats=stats, depth_keys=[]), pipeline)
    return schema, pipeline


def _sample_features(*, chw_camera: bool = False) -> dict[str, dict[str, Any]]:
    cam_shape = (3, 16, 20) if chw_camera else (16, 20, 3)
    cam_names = ["channels", "height", "width"] if chw_camera else ["height", "width", "channels"]
    return {
        **copy.deepcopy(DEFAULT_FEATURES),
        OBS_STATE: {
            "dtype": "float32",
            "shape": (4,),
            "names": {"arm": ["j0", "j1", "j2"], "gripper": ["g0"]},
        },
        "observation.gripper": {"dtype": "float32", "shape": (1,), "names": ["g"]},
        ACTION: {"dtype": "float32", "shape": (3,), "names": ["a0", "a1", "a2"]},
        "observation.images.top": {"dtype": "video", "shape": cam_shape, "names": cam_names},
        "observation.images.depth": {
            "dtype": "video",
            "shape": (1, 16, 20) if chw_camera else (16, 20, 1),
            "names": cam_names,
            "info": {"is_depth_map": True},
        },
        LANGUAGE_PERSISTENT: {"dtype": "string", "shape": (1,), "names": None},
    }


def _sample_item(*, time_steps: int | None = None, uint8_images: bool = True) -> dict[str, Any]:
    img_dtype = torch.uint8 if uint8_images else torch.float32
    top = torch.arange(3 * 16 * 20, dtype=torch.int64).reshape(3, 16, 20)
    top = (top % 256).to(img_dtype)
    if time_steps is not None:
        top = top.unsqueeze(0).expand(time_steps, -1, -1, -1).clone()
    depth = torch.linspace(0.5, 2.0, 16 * 20, dtype=torch.float32).reshape(1, 16, 20)
    if time_steps is not None:
        depth = depth.unsqueeze(0).expand(time_steps, -1, -1, -1).clone()
    state = torch.tensor([1.0, -2.0, 3.0, 4.0], dtype=torch.float32)
    action = torch.tensor([0.5, -1.5, 2.5], dtype=torch.float32)
    gripper = torch.tensor(0.75, dtype=torch.float32)
    if time_steps is not None:
        state = state.unsqueeze(0).expand(time_steps, -1).clone()
        action = action.unsqueeze(0).expand(time_steps, -1).clone()
        gripper = gripper.unsqueeze(0).expand(time_steps).clone()
    item: dict[str, Any] = {
        "timestamp": torch.tensor(0.0, dtype=torch.float32),
        "frame_index": torch.tensor(0, dtype=torch.int64),
        "episode_index": torch.tensor(0, dtype=torch.int64),
        "index": torch.tensor(0, dtype=torch.int64),
        "task_index": torch.tensor(0, dtype=torch.int64),
        "task": "pick cube",
        OBS_STATE: state,
        "observation.gripper": gripper,
        ACTION: action,
        "observation.images.top": top,
        "observation.images.depth": depth,
        LANGUAGE_PERSISTENT: [],
    }
    if time_steps is not None:
        item[f"{PAD_TIME}.{OBS_STATE}"] = torch.tensor([False] * (time_steps - 1) + [True])
        item[f"{PAD_TIME}.observation.gripper"] = torch.tensor([True] + [False] * (time_steps - 1))
        item[f"{PAD_TIME}.{ACTION}"] = torch.zeros(time_steps, dtype=torch.bool)
        item[f"{PAD_TIME}.observation.images.top"] = torch.zeros(time_steps, dtype=torch.bool)
    return item


def _sample_stats() -> dict[str, dict[str, np.ndarray]]:
    return {
        OBS_STATE: {
            "mean": np.array([1.0, -2.0, 3.0, 4.0], dtype=np.float64),
            "std": np.array([0.5, 1.5, 2.0, 0.25], dtype=np.float64),
            "min": np.array([-1.0, -5.0, 0.0, 2.0], dtype=np.float64),
            "max": np.array([3.0, 1.0, 6.0, 6.0], dtype=np.float64),
            "q01": np.array([-0.8, -4.5, 0.2, 2.2], dtype=np.float64),
            "q10": np.array([-0.2, -3.5, 1.0, 3.0], dtype=np.float64),
            "q50": np.array([1.0, -2.0, 3.0, 4.0], dtype=np.float64),
            "q90": np.array([2.2, -0.5, 5.0, 5.0], dtype=np.float64),
            "q99": np.array([2.8, 0.5, 5.8, 5.8], dtype=np.float64),
            "count": np.array([100]),
        },
        "observation.gripper": {
            "mean": np.array([0.5], dtype=np.float64),
            "std": np.array([0.2], dtype=np.float64),
            "min": np.array([0.0], dtype=np.float64),
            "max": np.array([1.0], dtype=np.float64),
            "q01": np.array([0.02], dtype=np.float64),
            "q10": np.array([0.1], dtype=np.float64),
            "q50": np.array([0.5], dtype=np.float64),
            "q90": np.array([0.9], dtype=np.float64),
            "q99": np.array([0.98], dtype=np.float64),
            "count": np.array([100]),
        },
        ACTION: {
            "mean": np.array([0.5, -1.5, 2.5], dtype=np.float64),
            "std": np.array([0.4, 0.8, 1.2], dtype=np.float64),
            "min": np.array([-1.0, -3.0, 0.0], dtype=np.float64),
            "max": np.array([2.0, 0.0, 5.0], dtype=np.float64),
            "q01": np.array([-0.9, -2.8, 0.1], dtype=np.float64),
            "q10": np.array([-0.4, -2.2, 0.8], dtype=np.float64),
            "q50": np.array([0.5, -1.5, 2.5], dtype=np.float64),
            "q90": np.array([1.4, -0.8, 4.2], dtype=np.float64),
            "q99": np.array([1.9, -0.2, 4.9], dtype=np.float64),
            "count": np.array([100]),
        },
        "observation.images.top": {
            "mean": np.array([[[0.4]], [[0.5]], [[0.6]]], dtype=np.float64),
            "std": np.array([[[0.2]], [[0.2]], [[0.2]]], dtype=np.float64),
            "count": np.array([100]),
        },
    }


def _expected_trailing_shape(feature: dict[str, Any]) -> tuple[int, ...]:
    shape = tuple(feature["shape"])
    if feature["dtype"] in ("video", "image"):
        names = feature.get("names")
        if isinstance(names, (list, tuple)) and len(names) == 3 and names[0] in ("channel", "channels"):
            return shape
        h, w, c = shape
        return (c, h, w)
    if shape == (1,):
        return ()
    return shape


def check_transform(
    transform: DatasetTransform,
    sample: dict[str, Any],
    features: dict[str, dict[str, Any]],
    stats: dict[str, dict[str, Any]] | None = None,
) -> tuple[LeRobotDatasetSchema, dict[str, Any]]:
    """Verify the full DatasetTransform contract on one built-in or custom transform."""
    features_before = copy.deepcopy(features)
    sample_before = copy.deepcopy(sample)
    stats_before = copy.deepcopy(stats)

    schema, pipeline = _bind([transform], features, stats)
    out = pipeline(sample)
    out_again = pipeline(sample)

    # Non-mutating contract on features, sample, and stats.
    assert features == features_before
    for key, orig_val in sample_before.items():
        if isinstance(orig_val, torch.Tensor):
            assert torch.equal(sample[key], orig_val)
        else:
            assert sample[key] == orig_val
    if stats_before is not None and stats is not None:
        assert stats.keys() == stats_before.keys()
        for key, entry in stats_before.items():
            for stat_name, arr in entry.items():
                np.testing.assert_array_equal(stats[key][stat_name], arr)

    # Determinism.
    assert out.keys() == out_again.keys()
    for key in out:
        if isinstance(out[key], torch.Tensor):
            assert torch.equal(out[key], out_again[key])
        else:
            assert out[key] == out_again[key]

    # Output sample matches declared post-transform feature shapes.
    for key, ft in schema.features.items():
        assert key in out, f"Missing declared output feature {key!r}"
        if ft["dtype"] in ("string", "language"):
            continue
        trailing = _expected_trailing_shape(ft)
        val = out[key]
        assert isinstance(val, torch.Tensor)
        if trailing:
            assert tuple(val.shape[-len(trailing) :]) == trailing, (key, val.shape, trailing)
        else:
            assert val.ndim in (0, 1), (key, val.shape)

    # Pickle round-trip (required for spawn DataLoader workers).
    restored_pipeline = pickle.loads(pickle.dumps(pipeline))
    out_pickled = restored_pipeline(sample)
    assert out_pickled.keys() == out.keys()
    for key in out:
        if isinstance(out[key], torch.Tensor):
            assert torch.equal(out_pickled[key], out[key])

    # draccus JSON round-trip inside DatasetConfig.
    cfg = DatasetConfig(repo_id="user/repo", transforms=[transform])
    decoded_cfg = draccus.decode(DatasetConfig, draccus.encode(cfg))
    assert decoded_cfg.transforms == [transform]

    return schema, out


@pytest.mark.parametrize(
    "transform",
    [
        RenameFeaturesTransform(
            rename_map={"observation.images.top": "observation.images.main", OBS_STATE: "observation.proprio"}
        ),
        SelectFeaturesTransform(keys=[OBS_STATE, ACTION]),
        SelectVectorDimsTransform(keys=[OBS_STATE], indices=[3, 0, -2]),
        ConcatVectorsTransform(keys=[OBS_STATE, "observation.gripper"], output_key="observation.full_state"),
        RescaleVectorsTransform(keys=[OBS_STATE, ACTION], scale=10.0, offset=-2.0, indices=[0, 2]),
        ResizeImagesTransform(keys=["observation.images.top"], size=(12, 10), interpolation="bilinear"),
        ResizeImagesTransform(keys=["observation.images.top"], size=(12, 10), interpolation="nearest"),
        ResizeImagesTransform(keys=["observation.images.top"], size=(12, 10), interpolation="bicubic"),
        ConvertDepthUnitTransform(keys=["observation.images.depth"], to_unit="m"),
        UseImagenetStatsTransform(),
    ],
)
@pytest.mark.parametrize("chw_camera", [False, True])
@pytest.mark.parametrize("uint8_images", [True, False])
def test_builtin_transforms_contract(
    transform: DatasetTransform, chw_camera: bool, uint8_images: bool
) -> None:
    features = _sample_features(chw_camera=chw_camera)
    sample = _sample_item(uint8_images=uint8_images)
    stats = _sample_stats()
    _, out = check_transform(transform, sample, features, stats)

    # Image transforms preserve input dtype.
    if isinstance(transform, ResizeImagesTransform):
        expected_dtype = torch.uint8 if uint8_images else torch.float32
        assert out["observation.images.top"].dtype == expected_dtype


def test_rename_features_propagates_pad_markers_and_rejects_collisions() -> None:
    features = _sample_features()
    sample = _sample_item(time_steps=3)
    sample["pad.dim.observation.gripper"] = torch.tensor([False])  # a marker of another kind
    stats = _sample_stats()
    tf = RenameFeaturesTransform(
        rename_map={
            OBS_STATE: "observation.proprio",
            ACTION: "action.arm",
            "observation.gripper": "observation.grip",
        }
    )
    schema, out = check_transform(tf, sample, features, stats)

    assert "observation.proprio" in schema.features and OBS_STATE not in schema.features
    assert "observation.proprio" in out and OBS_STATE not in out
    assert f"{PAD_TIME}.observation.proprio" in out and f"{PAD_TIME}.{OBS_STATE}" not in out
    assert "observation.proprio" in schema.stats and OBS_STATE not in schema.stats
    # Markers of every kind follow their feature, and the pipeline does not treat them as scalars.
    assert out["pad.dim.observation.grip"].shape == (1,) and "pad.dim.observation.gripper" not in out

    # Swapping two keys works without collision.
    swap = RenameFeaturesTransform(rename_map={OBS_STATE: ACTION, ACTION: OBS_STATE})
    swapped, _ = _bind([swap], features)
    assert swapped.features[OBS_STATE]["shape"] == (3,)
    assert swapped.features[ACTION]["shape"] == (4,)

    # Colliding onto an existing unrenamed key raises ValueError.
    with pytest.raises(ValueError, match="same key"):
        _bind([RenameFeaturesTransform(rename_map={OBS_STATE: ACTION})], features)


@pytest.mark.parametrize("keep_default_features", [True, False])
def test_select_features_keeps_the_listed_and_the_default_features(keep_default_features: bool) -> None:
    features = _sample_features()
    sample = _sample_item(time_steps=3)
    sample |= {
        f"pad.dim.{key}": torch.zeros(sample[key].shape[-1], dtype=torch.bool) for key in (OBS_STATE, ACTION)
    }
    stats = _sample_stats()
    tf = SelectFeaturesTransform(keys=[ACTION, "task"], keep_default_features=keep_default_features)
    schema, out = check_transform(tf, sample, features, stats)

    assert ACTION in out and f"{PAD_TIME}.{ACTION}" in out and f"pad.dim.{ACTION}" in out
    assert OBS_STATE not in out and f"{PAD_TIME}.{OBS_STATE}" not in out and f"pad.dim.{OBS_STATE}" not in out
    assert "observation.images.top" not in out
    # The task is listed, the language columns are not.
    assert "task" in out and LANGUAGE_PERSISTENT not in out and LANGUAGE_PERSISTENT not in schema.features
    for key in DEFAULT_FEATURES:
        assert (key in out) == (key in schema.features) == keep_default_features
    assert list(schema.stats) == [ACTION]


def test_remove_features_drops_the_listed_features_with_their_pad_markers() -> None:
    features = _sample_features()
    sample = _sample_item(time_steps=3)
    stats = _sample_stats()
    tf = RemoveFeaturesTransform(keys=[OBS_STATE, "task"])
    schema, out = check_transform(tf, sample, features, stats)

    assert out.keys() == sample.keys() - {OBS_STATE, f"{PAD_TIME}.{OBS_STATE}", "task"}
    assert schema.features.keys() == features.keys() - {OBS_STATE}
    assert schema.stats.keys() == stats.keys() - {OBS_STATE}


@pytest.mark.parametrize(
    "transform",
    [
        RenameFeaturesTransform(rename_map={"task": "instruction", "statee": "observation.proprio"}),
        SelectFeaturesTransform(keys=["task", ACTION, "statee"]),
        RemoveFeaturesTransform(keys=["task", "statee"]),
    ],
)
def test_steps_on_whole_features_reject_unknown_keys(transform: DatasetTransform) -> None:
    # The task is only in the samples, so it is not unknown.
    with pytest.raises(ValueError, match=r"Unknown features \['statee'\]"):
        _bind([transform], _sample_features())


def test_select_vector_dims_flattens_grouped_names_and_updates_stats() -> None:
    features = _sample_features()
    sample = _sample_item()
    stats = _sample_stats()
    tf = SelectVectorDimsTransform(keys=[OBS_STATE], indices=[3, 1])
    schema, out = check_transform(tf, sample, features, stats)

    assert schema.features[OBS_STATE]["names"] == ["g0", "j1"]
    torch.testing.assert_close(out[OBS_STATE], torch.tensor([4.0, -2.0]))
    np.testing.assert_allclose(schema.stats[OBS_STATE]["mean"], [4.0, -2.0])
    np.testing.assert_allclose(schema.stats[OBS_STATE]["std"], [0.25, 1.5])
    np.testing.assert_array_equal(schema.stats[OBS_STATE]["count"], [100])


def test_concat_vectors_handles_time_windowed_scalars_and_stats() -> None:
    features = _sample_features()
    sample = _sample_item(time_steps=3)
    stats = _sample_stats()
    tf = ConcatVectorsTransform(keys=[OBS_STATE, "observation.gripper"], output_key=OBS_STATE)
    schema, out = check_transform(tf, sample, features, stats)

    assert out[OBS_STATE].shape == (3, 5)
    assert "observation.gripper" not in out
    assert f"{PAD_TIME}.observation.gripper" not in out
    # Temporal pad is the logical OR of the two input pads: [False, False, True] | [True, False, False].
    torch.testing.assert_close(out[f"{PAD_TIME}.{OBS_STATE}"], torch.tensor([True, False, True]))
    assert schema.features[OBS_STATE]["names"] == ["j0", "j1", "j2", "g0", "g"]
    np.testing.assert_allclose(schema.stats[OBS_STATE]["mean"], [1.0, -2.0, 3.0, 4.0, 0.5])
    assert "observation.gripper" not in schema.stats

    with pytest.raises(ValueError, match="already has a feature"):
        _bind([ConcatVectorsTransform(keys=[OBS_STATE], output_key=ACTION)], features)


@pytest.mark.parametrize("dtype", ["int64", "bool"])
def test_concat_vectors_declares_floats_when_any_input_is_a_float(dtype: str) -> None:
    features = {
        "gripper": {"dtype": dtype, "shape": (1,), "names": None},
        "joints": {"dtype": "float32", "shape": (2,), "names": None},
    }
    schema, apply = _bind([ConcatVectorsTransform(keys=["gripper", "joints"], output_key=ACTION)], features)
    out = apply({"gripper": torch.tensor(1, dtype=getattr(torch, dtype)), "joints": torch.tensor([0.5, 1.5])})
    torch.testing.assert_close(out[ACTION], torch.tensor([1.0, 0.5, 1.5]))
    assert schema.features[ACTION]["dtype"] == "float32"


@pytest.mark.parametrize("window", [(), (1,), (4,)])
def test_pipeline_restores_the_dimension_of_scalars_for_the_steps(window: tuple[int, ...]) -> None:
    item = {"j0": torch.rand(window), "j1": torch.rand(window)}
    if window:
        item |= {f"{PAD_TIME}.{key}": torch.zeros(window, dtype=torch.bool) for key in ("j0", "j1")}
    concat = ConcatVectorsTransform(keys=["j0", "j1"], output_key="pair")
    select = SelectVectorDimsTransform(keys=["pair"], indices=[1])

    torch.testing.assert_close(
        DatasetTransformPipeline([concat])(item)["pair"], torch.stack([item["j0"], item["j1"]], dim=-1)
    )
    # A single dimension is returned like a stored scalar, and the mask keeps its shape.
    out = DatasetTransformPipeline([concat, select])(item)
    torch.testing.assert_close(out["pair"], item["j1"])
    assert not window or out[f"{PAD_TIME}.pair"].shape == window


@pytest.mark.parametrize(
    ("recorded_unit", "to_unit", "expected"), [("m", "mm", 1500.0), ("mm", "m", 0.0015), (None, "m", 0.0015)]
)
def test_convert_depth_unit_covers_frames_features_and_stats(recorded_unit, to_unit, expected) -> None:
    key = "observation.images.depth"
    features = {key: {"dtype": "image", "shape": (1, 1, 1), "names": None}}
    features[key]["info"] = {"is_depth_map": True, "depth_unit": recorded_unit}
    stats = {key: {"mean": np.array([1.5]), "count": np.array([4])}}
    transform = ConvertDepthUnitTransform(keys=[key], to_unit=to_unit)

    schema, pipeline = _bind([transform], features, stats)

    assert pipeline({key: torch.full((1, 1, 1), 1.5)})[key].item() == pytest.approx(expected)
    assert schema.features[key]["info"] == {"is_depth_map": True, "depth_unit": to_unit}
    assert schema.stats[key]["mean"].item() == pytest.approx(expected)
    assert schema.stats[key]["count"].item() == 4
    with pytest.raises(ValueError, match="already in"):
        _bind([transform, transform], features)
    with pytest.raises(ValueError, match="to_unit must be"):
        ConvertDepthUnitTransform(keys=[key], to_unit="cm")


@pytest.mark.parametrize("chw_camera", [False, True])
def test_use_imagenet_stats_covers_rgb_cameras_only(chw_camera: bool) -> None:
    top, wrist, depth = (f"observation.images.{name}" for name in ("top", "wrist", "depth"))
    stats = {**_sample_stats(), depth: {"mean": np.array([[[1.2]]]), "std": np.array([[[0.3]]])}}
    features = _sample_features(chw_camera=chw_camera)
    features[wrist] = features[top]  # a camera without statistics

    schema, _ = _bind([UseImagenetStatsTransform()], features, stats)

    for key in (top, wrist):
        assert schema.stats[key]["mean"].flatten().tolist() == pytest.approx([0.485, 0.456, 0.406])
    assert schema.stats[top]["count"].item() == 100
    assert schema.stats[depth] == stats[depth]
    assert schema.stats[ACTION] == stats[ACTION]


@pytest.mark.parametrize(
    "mode",
    [
        NormalizationMode.MEAN_STD,
        NormalizationMode.MIN_MAX,
        NormalizationMode.QUANTILES,
        NormalizationMode.QUANTILE10,
    ],
)
def test_transformed_stats_with_normalizer_processor_step(mode: NormalizationMode) -> None:
    features = _sample_features()
    sample = _sample_item()
    stats = _sample_stats()

    schema, pipeline = _bind(
        [
            SelectVectorDimsTransform(keys=[OBS_STATE], indices=[0, 2]),
            RescaleVectorsTransform(keys=[OBS_STATE], scale=-2.0, offset=1.0, indices=[0]),
            RescaleVectorsTransform(keys=[OBS_STATE], scale=0.5, indices=[1]),
        ],
        features,
        stats,
    )
    out = pipeline(sample)

    policy_features = {OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,))}
    norm_map = {FeatureType.STATE: mode}
    normalizer = NormalizerProcessorStep(features=policy_features, norm_map=norm_map, stats=schema.stats)
    unnormalizer = UnnormalizerProcessorStep(features=policy_features, norm_map=norm_map, stats=schema.stats)

    batch = {OBS_STATE: out[OBS_STATE].unsqueeze(0)}
    norm_batch = transition_to_batch(normalizer(batch_to_transition(batch)))
    unnorm_batch = transition_to_batch(unnormalizer(batch_to_transition(norm_batch)))

    # Transforming the samples and their statistics leaves the size of the normalized values unchanged.
    raw_normalizer = NormalizerProcessorStep(
        features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,))},
        norm_map=norm_map,
        stats=stats,
    )
    raw = transition_to_batch(raw_normalizer(batch_to_transition({OBS_STATE: sample[OBS_STATE][None]})))
    torch.testing.assert_close(norm_batch[OBS_STATE], raw[OBS_STATE][:, [0, 2]] * torch.tensor([-1.0, 1.0]))
    torch.testing.assert_close(unnorm_batch[OBS_STATE], batch[OBS_STATE], atol=1e-5, rtol=1e-5)


def test_transforms_compose_and_leave_stored_stats_unchanged() -> None:
    features = _sample_features()
    sample = _sample_item()
    stats = _sample_stats()
    orig_mean = stats[ACTION]["mean"].copy()

    schema, pipeline = _bind(
        [
            SelectVectorDimsTransform(keys=[ACTION], indices=[0, 1]),
            RenameFeaturesTransform(rename_map={ACTION: "action.arm"}),
        ],
        features,
        stats,
    )
    out = pipeline(sample)
    assert ACTION not in out
    torch.testing.assert_close(out["action.arm"], sample[ACTION][:2])

    # Mutating transformed stats never mutates raw stats.
    schema.stats["action.arm"]["mean"][0] = 999.0
    np.testing.assert_array_equal(stats[ACTION]["mean"], orig_mean)


def test_concat_vectors_warns_when_only_some_inputs_have_stats(caplog: pytest.LogCaptureFixture) -> None:
    features, stats = _sample_features(), _sample_stats()
    tf = ConcatVectorsTransform(keys=[OBS_STATE, "observation.gripper"], output_key="observation.full_state")

    _bind([tf], features, stats)
    _bind([tf], features)  # no statistics at all, as for a dataset without `meta/stats.json`
    assert not caplog.records

    del stats["observation.gripper"]
    schema, _ = _bind([tf], features, stats)
    assert schema.stats.keys() == {ACTION, "observation.images.top"}
    assert "['observation.gripper'] have no statistics" in caplog.text


def test_rescale_vectors_flips_a_gripper_and_updates_stats() -> None:
    key = "observation.gripper"
    stats = _sample_stats()
    tf = RescaleVectorsTransform(keys=[key], scale=-1.0, offset=1.0)
    schema, out = check_transform(tf, _sample_item(time_steps=2), _sample_features(), stats)

    torch.testing.assert_close(out[key], torch.tensor([0.25, 0.25]))
    expected = {
        "mean": 0.5,
        "std": 0.2,
        "min": 0.0,
        "q01": 0.02,
        "q10": 0.1,
        "q50": 0.5,
        "q90": 0.9,
        "q99": 0.98,
    }
    for name, value in expected.items():
        np.testing.assert_allclose(schema.stats[key][name], [value], err_msg=name)
    assert schema.stats[key]["count"] == stats[key]["count"]


@pytest.mark.parametrize("dtype", ["uint8", "bool"])
def test_rescale_vectors_returns_floats_for_integers(dtype: str) -> None:
    features = {ACTION: {"dtype": dtype, "shape": (2,), "names": None}}
    schema, apply = _bind([RescaleVectorsTransform(keys=[ACTION], scale=0.5, indices=[1])], features)
    out = apply({ACTION: torch.tensor([1, 1], dtype=getattr(torch, dtype))})
    torch.testing.assert_close(out[ACTION], torch.tensor([1.0, 0.5]))
    assert schema.features[ACTION]["dtype"] == "float32"


def _measure_stats(values: torch.Tensor) -> dict[str, np.ndarray]:
    x = values.numpy()
    quantiles = {f"q{q:02d}": np.quantile(x, q / 100, axis=0) for q in (1, 10, 50, 90, 99)}
    return {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0), **quantiles}


@pytest.mark.parametrize(
    "transform",
    [
        RenameFeaturesTransform(rename_map={OBS_STATE: "observation.proprio"}),
        SelectFeaturesTransform(keys=[OBS_STATE]),
        SelectVectorDimsTransform(keys=[OBS_STATE], indices=[3, 0, -2]),
        ConcatVectorsTransform(keys=[ACTION, OBS_STATE], output_key="observation.all"),
        RescaleVectorsTransform(keys=[OBS_STATE], scale=-2.0, indices=[0, 2]),
        RescaleVectorsTransform(keys=[OBS_STATE, ACTION], scale=-1.0, offset=1.0),
    ],
)
def test_transform_schema_agrees_with_the_transformed_samples(transform: DatasetTransform) -> None:
    features: dict[str, dict[str, Any]] = {
        OBS_STATE: {"dtype": "float64", "shape": (4,), "names": None},
        ACTION: {"dtype": "float64", "shape": (3,), "names": None},
    }
    rng = torch.Generator().manual_seed(0)
    samples = {
        key: 1.0 + torch.randn(1000, *feature["shape"], dtype=torch.float64, generator=rng)
        for key, feature in features.items()
    }

    schema, stats = transform.transform_schema(features, {k: _measure_stats(v) for k, v in samples.items()})
    outputs = transform(samples)

    assert outputs.keys() == schema.keys() == stats.keys()
    for key, output in outputs.items():
        assert tuple(output.shape[1:]) == schema[key]["shape"]
        for name, value in _measure_stats(output).items():
            np.testing.assert_allclose(stats[key][name], value, atol=1e-9, err_msg=f"{name} of {key}")


def test_map_stats_does_not_mix_up_estimated_quantiles() -> None:
    # Quantiles are estimated from a histogram, so the stored q01 can be slightly below min.
    stats = {ACTION: {"min": [0.0], "q01": [-1e-10], "q50": [0.5], "q99": [1.0 + 1e-10], "max": [1.0]}}
    mapped = map_stats(stats, [ACTION], lambda value: value * 2.0)[ACTION]
    assert {name: value.item() for name, value in mapped.items()} == {
        n: v[0] * 2 for n, v in stats[ACTION].items()
    }


def test_third_party_register_subclass_and_draccus_round_trip() -> None:
    @DatasetTransform.register_subclass("test_add_constant_vector")
    @dataclass
    class AddConstantVectorTransform(DatasetTransform):
        key: str
        offset: float = 1.0

        def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
            return {**item, self.key: item[self.key] + self.offset}

        def transform_schema(self, features: dict[str, dict], stats: dict[str, dict]) -> tuple[dict, dict]:
            return features, map_stats(stats, [self.key], lambda value: value + self.offset)

    try:
        features = _sample_features()
        sample = _sample_item()
        tf = AddConstantVectorTransform(key=ACTION, offset=2.5)
        schema, pipeline = _bind([tf], features, _sample_stats())
        torch.testing.assert_close(pipeline(sample)[ACTION], sample[ACTION] + 2.5)
        np.testing.assert_allclose(schema.stats[ACTION]["mean"], [3.0, 1.0, 5.0])
        np.testing.assert_allclose(schema.stats[ACTION]["std"], [0.4, 0.8, 1.2])

        cfg = DatasetConfig(repo_id="user/repo", transforms=[tf])
        restored = draccus.decode(DatasetConfig, draccus.encode(cfg))
        assert restored.transforms == [tf]
    finally:
        DatasetTransform._choice_registry.pop("test_add_constant_vector", None)
    assert "test_add_constant_vector" not in DatasetTransform.get_known_choices()
