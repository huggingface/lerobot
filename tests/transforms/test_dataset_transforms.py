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
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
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
from lerobot.datasets.io_utils import apply_transforms
from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep
from lerobot.processor.converters import batch_to_transition, transition_to_batch
from lerobot.transforms import (
    ConcatVectorsTransform,
    ConvertDepthUnitTransform,
    CropImageTransform,
    DatasetTransform,
    DatasetTransformPipeline,
    FillMissingFeatureLikeTransform,
    FillMissingFeatureWithShapeTransform,
    PadImageTransform,
    PadVectorTransform,
    RenameFeaturesTransform,
    ResizeImageTransform,
    ScaleVectorTransform,
    SelectFeaturesTransform,
    SliceVectorTransform,
    UseImagenetStatsTransform,
)
from lerobot.utils.constants import (
    ACTION,
    DEFAULT_FEATURES,
    LANGUAGE_PERSISTENT,
    OBS_STATE,
    PAD_DIM,
    PAD_KEY,
    PAD_SIZE,
    PAD_TIME,
)

pytestmark = pytest.mark.dataset


def _bind(
    transforms: list[DatasetTransform],
    features: dict[str, dict[str, Any]],
    stats: dict[str, dict[str, Any]] | None = None,
) -> tuple[LeRobotDatasetSchema, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Schema and sample function of a dataset with these stored features and stats."""
    pipeline = DatasetTransformPipeline(transforms)
    schema = LeRobotDatasetSchema(SimpleNamespace(features=features, stats=stats, depth_keys=[]), pipeline)
    apply = partial(
        apply_transforms,
        transforms=pipeline,
        stored_features=features,
        returned_features=schema.features,
    )
    return schema, apply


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
        SliceVectorTransform(key=OBS_STATE, indices=[3, 0, -2]),
        ConcatVectorsTransform(keys=[OBS_STATE, "observation.gripper"], output_key="observation.full_state"),
        PadVectorTransform(key=ACTION, size=6),
        ScaleVectorTransform(key=OBS_STATE, scale=[10.0, -2.0], indices=[0, 2]),
        PadImageTransform(keys=["observation.images.top"], size=(24, 32)),
        ResizeImageTransform(keys=["observation.images.top"], size=(12, 10), interpolation="bilinear"),
        ResizeImageTransform(keys=["observation.images.top"], size=(12, 10), interpolation="nearest"),
        ResizeImageTransform(keys=["observation.images.top"], size=(12, 10), interpolation="bicubic"),
        CropImageTransform(keys=["observation.images.top"], top=2, left=4, height=10, width=12),
        ConvertDepthUnitTransform(keys=["observation.images.depth"], from_unit="m", to_unit="mm"),
        UseImagenetStatsTransform(),
        FillMissingFeatureLikeTransform(key="observation.images.wrist", like="observation.images.top"),
        FillMissingFeatureWithShapeTransform(key="observation.extra", shape=[5], dtype="float32"),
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
    if isinstance(transform, (PadImageTransform, ResizeImageTransform, CropImageTransform)):
        expected_dtype = torch.uint8 if uint8_images else torch.float32
        assert out["observation.images.top"].dtype == expected_dtype


def test_rename_features_propagates_time_pad_and_rejects_collisions() -> None:
    features = _sample_features()
    sample = _sample_item(time_steps=3)
    stats = _sample_stats()
    tf = RenameFeaturesTransform(rename_map={OBS_STATE: "observation.proprio", ACTION: "action.arm"})
    schema, out = check_transform(tf, sample, features, stats)

    assert "observation.proprio" in schema.features and OBS_STATE not in schema.features
    assert "observation.proprio" in out and OBS_STATE not in out
    assert f"{PAD_TIME}.observation.proprio" in out and f"{PAD_TIME}.{OBS_STATE}" not in out
    assert (
        schema.stats is not None and "observation.proprio" in schema.stats and OBS_STATE not in schema.stats
    )

    # Swapping two keys works without collision.
    swap = RenameFeaturesTransform(rename_map={OBS_STATE: ACTION, ACTION: OBS_STATE})
    swapped, _ = _bind([swap], features)
    assert swapped.features[OBS_STATE]["shape"] == (3,)
    assert swapped.features[ACTION]["shape"] == (4,)

    # Colliding onto an existing unrenamed key raises ValueError.
    with pytest.raises(ValueError, match="map to 'action'"):
        _bind([RenameFeaturesTransform(rename_map={OBS_STATE: ACTION})], features)


def test_select_features_keeps_reserved_keys_and_drops_others() -> None:
    features = _sample_features()
    sample = _sample_item(time_steps=3)
    stats = _sample_stats()
    tf = SelectFeaturesTransform(keys=[ACTION])
    schema, out = check_transform(tf, sample, features, stats)

    assert ACTION in out and f"{PAD_TIME}.{ACTION}" in out
    assert OBS_STATE not in out and f"{PAD_TIME}.{OBS_STATE}" not in out
    assert "observation.images.top" not in out
    assert "task" in out and LANGUAGE_PERSISTENT in out
    for reserved in DEFAULT_FEATURES:
        assert reserved in out and reserved in schema.features
    assert schema.stats is not None and list(schema.stats) == [ACTION]


def test_slice_vector_flattens_grouped_names_and_updates_stats() -> None:
    features = _sample_features()
    sample = _sample_item()
    stats = _sample_stats()
    tf = SliceVectorTransform(key=OBS_STATE, indices=[3, 1])
    schema, out = check_transform(tf, sample, features, stats)

    assert schema.features[OBS_STATE]["names"] == ["g0", "j1"]
    torch.testing.assert_close(out[OBS_STATE], torch.tensor([4.0, -2.0]))
    assert schema.stats is not None
    np.testing.assert_allclose(schema.stats[OBS_STATE]["mean"], [4.0, -2.0])
    np.testing.assert_allclose(schema.stats[OBS_STATE]["std"], [0.25, 1.5])
    np.testing.assert_array_equal(schema.stats[OBS_STATE]["count"], [100])

    with pytest.raises(IndexError, match="out of bounds"):
        _bind([SliceVectorTransform(key=OBS_STATE, indices=[4])], features)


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
    assert schema.stats is not None
    np.testing.assert_allclose(schema.stats[OBS_STATE]["mean"], [1.0, -2.0, 3.0, 4.0, 0.5])
    assert "observation.gripper" not in schema.stats

    # Concatenating a filled feature marks its dims in pad.dim and drops incomplete stats.
    filled, filled_pipe = _bind(
        [
            FillMissingFeatureWithShapeTransform(key="observation.extra", shape=[2], time_steps=3),
            ConcatVectorsTransform(keys=[OBS_STATE, "observation.extra"], output_key=OBS_STATE),
        ],
        features,
        stats,
    )
    filled_out = filled_pipe(sample)
    assert filled_out[OBS_STATE].shape == (3, 6)
    torch.testing.assert_close(
        filled_out[f"{PAD_DIM}.{OBS_STATE}"], torch.tensor([False, False, False, False, True, True])
    )
    assert filled.stats is not None and OBS_STATE not in filled.stats


def test_scale_vector_negative_scales_swap_bounds_and_scale_std_by_abs() -> None:
    features = _sample_features()
    sample = _sample_item(time_steps=2)
    stats = _sample_stats()
    tf = ScaleVectorTransform(key=OBS_STATE, scale=[-2.0, 0.5], indices=[0, 3])
    schema, out = check_transform(tf, sample, features, stats)

    expected_state = torch.tensor([-2.0, -2.0, 3.0, 2.0]).unsqueeze(0).expand(2, -1)
    torch.testing.assert_close(out[OBS_STATE], expected_state)
    assert schema.stats is not None
    np.testing.assert_allclose(schema.stats[OBS_STATE]["mean"], [-2.0, -2.0, 3.0, 2.0])
    np.testing.assert_allclose(schema.stats[OBS_STATE]["std"], [1.0, 1.5, 2.0, 0.125])
    # Dim 0 flipped sign (-2.0 * [-1, 3] -> [-6, 2]), dim 3 stayed ordered (0.5 * [2, 6] -> [1, 3]).
    np.testing.assert_allclose(schema.stats[OBS_STATE]["min"], [-6.0, -5.0, 0.0, 1.0])
    np.testing.assert_allclose(schema.stats[OBS_STATE]["max"], [2.0, 1.0, 6.0, 3.0])
    np.testing.assert_allclose(schema.stats[OBS_STATE]["q01"], [-5.6, -4.5, 0.2, 1.1])
    np.testing.assert_allclose(schema.stats[OBS_STATE]["q99"], [1.6, 0.5, 5.8, 2.9])
    np.testing.assert_allclose(schema.stats[OBS_STATE]["q10"], [-4.4, -3.5, 1.0, 1.5])
    np.testing.assert_allclose(schema.stats[OBS_STATE]["q90"], [0.4, -0.5, 5.0, 2.5])

    with pytest.raises(ValueError, match="duplicate indices"):
        _bind([ScaleVectorTransform(key=OBS_STATE, scale=2.0, indices=[1, -3])], features)
    with pytest.raises(ValueError, match="scales"):
        ScaleVectorTransform(key=OBS_STATE, scale=[1.0, 2.0], indices=[0])


def test_image_transforms_pad_resize_crop_and_ordering_guards() -> None:
    features = _sample_features(chw_camera=True)
    sample = _sample_item(time_steps=2, uint8_images=True)

    # Crop extracts exact pixels and clones storage.
    crop = CropImageTransform(keys=["observation.images.top"], top=3, left=5, height=8, width=10)
    cropped, crop_out = check_transform(crop, sample, features)
    assert cropped.features["observation.images.top"]["shape"] == (3, 8, 10)
    torch.testing.assert_close(
        crop_out["observation.images.top"], sample["observation.images.top"][..., 3:11, 5:15]
    )
    assert crop_out["observation.images.top"].untyped_storage().size() < (
        sample["observation.images.top"].untyped_storage().size()
    )

    # Pad records original (H, W) in pad.size even on CHW camera features.
    pad = PadImageTransform(keys=["observation.images.top"], size=(24, 32))
    padded, pad_out = check_transform(pad, sample, features)
    assert padded.features["observation.images.top"]["shape"] == (3, 24, 32)
    torch.testing.assert_close(pad_out[f"{PAD_SIZE}.observation.images.top"], torch.tensor([16, 20]))
    assert (pad_out["observation.images.top"][..., 16:, :] == 0).all()
    assert (pad_out["observation.images.top"][..., :, 20:] == 0).all()

    # Resize and crop are rejected after pad_image so pad.size stays valid.
    with pytest.raises(ValueError, match="before `pad_image`"):
        _bind([pad, ResizeImageTransform(keys=["observation.images.top"], size=(12, 12))], features)
    with pytest.raises(ValueError, match="before `pad_image`"):
        _bind(
            [pad, CropImageTransform(keys=["observation.images.top"], top=0, left=0, height=8, width=8)],
            features,
        )


@pytest.mark.parametrize(("from_unit", "to_unit", "expected"), [("m", "mm", 1500.0), ("mm", "m", 0.0015)])
def test_convert_depth_unit_covers_frames_features_and_stats(from_unit, to_unit, expected) -> None:
    key = "observation.images.depth"
    features = {key: {"dtype": "image", "shape": (1, 1, 1), "names": None}}
    features[key]["info"] = {"is_depth_map": True, "depth_unit": from_unit}
    stats = {key: {"mean": np.array([1.5]), "count": np.array([4])}}
    transform = ConvertDepthUnitTransform(keys=[key], from_unit=from_unit, to_unit=to_unit)

    schema, apply = _bind([transform], features, stats)

    assert apply({key: torch.full((1, 1, 1), 1.5)})[key].item() == pytest.approx(expected)
    assert schema.features[key]["info"] == {"is_depth_map": True, "depth_unit": to_unit}
    assert schema.stats is not None
    assert schema.stats[key]["mean"].item() == pytest.approx(expected)
    assert schema.stats[key]["count"].item() == 4
    with pytest.raises(ValueError, match="not in"):
        _bind([transform, transform], features)


@pytest.mark.parametrize("chw_camera", [False, True])
def test_use_imagenet_stats_covers_rgb_cameras_only(chw_camera: bool) -> None:
    top, wrist, depth = (f"observation.images.{name}" for name in ("top", "wrist", "depth"))
    stats = {**_sample_stats(), depth: {"mean": np.array([[[1.2]]]), "std": np.array([[[0.3]]])}}
    steps = [FillMissingFeatureLikeTransform(key=wrist, like=top), UseImagenetStatsTransform()]

    schema, _ = _bind(steps, _sample_features(chw_camera=chw_camera), stats)

    assert schema.stats is not None
    for key in (top, wrist):
        assert schema.stats[key]["mean"].flatten().tolist() == pytest.approx([0.485, 0.456, 0.406])
    assert schema.stats[top]["count"].item() == 100
    assert schema.stats[depth] == stats[depth]
    assert schema.stats[ACTION] == stats[ACTION]


def test_fill_missing_transforms_and_pad_key_markers() -> None:
    features = _sample_features()
    sample = _sample_item(time_steps=3)

    # Fill like a depth camera preserves depth info and emits pad.key + pad.time.
    like_tf = FillMissingFeatureLikeTransform(
        key="observation.images.depth_wrist", like="observation.images.depth"
    )
    filled, like_out = check_transform(like_tf, sample, features)
    assert filled.features["observation.images.depth_wrist"]["info"] == {"is_depth_map": True}
    assert like_out[f"{PAD_KEY}.observation.images.depth_wrist"].item() is True
    assert (like_out["observation.images.depth_wrist"] == 0).all()

    # Fill with shape on a (1,) scalar squeezes on exit and emits pad.time when time_steps is set.
    shape_tf = FillMissingFeatureWithShapeTransform(
        key="next.reward", shape=[1], dtype="float32", time_steps=3
    )
    _, shape_out = check_transform(shape_tf, sample, features)
    assert shape_out["next.reward"].shape == (3,)
    assert shape_out[f"{PAD_TIME}.next.reward"].shape == (3,)
    assert shape_out[f"{PAD_KEY}.next.reward"].item() is True

    # Existing key is left unchanged and gets no pad.key marker.
    unchanged, noop_pipe = _bind([FillMissingFeatureWithShapeTransform(key=ACTION, shape=[9])], features)
    assert unchanged.features[ACTION]["shape"] == (3,)
    assert f"{PAD_KEY}.{ACTION}" not in noop_pipe(sample)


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
            SliceVectorTransform(key=OBS_STATE, indices=[0, 2]),
            ScaleVectorTransform(key=OBS_STATE, scale=[-2.0, 0.5]),
            PadVectorTransform(key=OBS_STATE, size=4),
        ],
        features,
        stats,
    )
    out = pipeline(sample)

    policy_features = {OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,))}
    norm_map = {FeatureType.STATE: mode}
    normalizer = NormalizerProcessorStep(features=policy_features, norm_map=norm_map, stats=schema.stats)
    unnormalizer = UnnormalizerProcessorStep(features=policy_features, norm_map=norm_map, stats=schema.stats)

    batch = {OBS_STATE: out[OBS_STATE].unsqueeze(0)}
    norm_batch = transition_to_batch(normalizer(batch_to_transition(batch)))
    unnorm_batch = transition_to_batch(unnormalizer(batch_to_transition(norm_batch)))

    # Padded dimensions 2 and 3 must map 0.0 -> 0.0 in every normalization mode.
    torch.testing.assert_close(norm_batch[OBS_STATE][0, 2:], torch.zeros(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(unnorm_batch[OBS_STATE], batch[OBS_STATE], atol=1e-5, rtol=1e-5)


def test_transforms_compose_and_leave_stored_stats_unchanged() -> None:
    features = _sample_features()
    sample = _sample_item()
    stats = _sample_stats()
    orig_mean = stats[ACTION]["mean"].copy()

    schema, pipeline = _bind(
        [
            PadVectorTransform(key=ACTION, size=5),
            RenameFeaturesTransform(rename_map={ACTION: "action.padded"}),
        ],
        features,
        stats,
    )
    out = pipeline(sample)
    assert f"{PAD_DIM}.action.padded" in out
    assert f"{PAD_DIM}.{ACTION}" not in out
    torch.testing.assert_close(
        out[f"{PAD_DIM}.action.padded"], torch.tensor([False, False, False, True, True])
    )

    # Mutating transformed stats never mutates raw stats.
    assert schema.stats is not None
    schema.stats["action.padded"]["mean"][0] = 999.0
    np.testing.assert_array_equal(stats[ACTION]["mean"], orig_mean)


def test_noop_and_sliced_away_padding_suppresses_spurious_pad_markers() -> None:
    features = _sample_features()
    sample = _sample_item()

    # No-op pad_vector emits no pad.dim marker.
    _, noop_vec = _bind([PadVectorTransform(key=ACTION, size=3)], features)
    assert f"{PAD_DIM}.{ACTION}" not in noop_vec(sample)

    # Slicing away all padded dims suppresses pad.dim.
    _, pad_then_slice = _bind(
        [
            PadVectorTransform(key=ACTION, size=5),
            SliceVectorTransform(key=ACTION, indices=[0, 1, 2]),
        ],
        features,
    )
    assert f"{PAD_DIM}.{ACTION}" not in pad_then_slice(sample)

    # No-op pad_image emits no pad.size marker and does not block a later crop or resize.
    _, noop_img_then_crop = _bind(
        [
            PadImageTransform(keys=["observation.images.top"], size=(16, 20)),
            CropImageTransform(keys=["observation.images.top"], top=0, left=0, height=8, width=10),
        ],
        features,
    )
    cropped = noop_img_then_crop(sample)
    assert f"{PAD_SIZE}.observation.images.top" not in cropped
    assert cropped["observation.images.top"].shape == (3, 8, 10)


def test_third_party_register_subclass_and_draccus_round_trip() -> None:
    @DatasetTransform.register_subclass("test_add_constant_vector")
    @dataclass
    class AddConstantVectorTransform(DatasetTransform):
        key: str
        offset: float = 1.0

        def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
            return {**item, self.key: item[self.key] + self.offset}

    try:
        features = _sample_features()
        sample = _sample_item()
        tf = AddConstantVectorTransform(key=ACTION, offset=2.5)
        _, pipeline = _bind([tf], features)
        torch.testing.assert_close(pipeline(sample)[ACTION], sample[ACTION] + 2.5)

        cfg = DatasetConfig(repo_id="user/repo", transforms=[tf])
        restored = draccus.decode(DatasetConfig, draccus.encode(cfg))
        assert restored.transforms == [tf]
    finally:
        DatasetTransform._choice_registry.pop("test_add_constant_vector", None)
    assert "test_add_constant_vector" not in DatasetTransform.get_known_choices()
