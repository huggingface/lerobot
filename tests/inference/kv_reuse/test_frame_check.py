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

import pytest
import torch

from lerobot.inference.kv_reuse.frame_check import (
    UINT8_LEVEL_SCALE,
    CameraDecision,
    check_camera,
    patch_delta,
)


def test_patch_delta_is_in_uint8_levels_for_a_uint8_image():
    previous = torch.zeros(3, 8, 8, dtype=torch.uint8)
    current = torch.full((3, 8, 8), 7, dtype=torch.uint8)

    assert patch_delta(previous, current, patch=8).item() == pytest.approx(7.0)


def test_patch_delta_widens_uint8_before_subtracting():
    # |0 - 255| wraps to 1 in uint8 arithmetic, which would read a full-scale change as a
    # one-level one and reuse the cached features of a completely different image.
    previous = torch.zeros(3, 8, 8, dtype=torch.uint8)
    current = torch.full((3, 8, 8), 255, dtype=torch.uint8)

    assert patch_delta(previous, current, patch=8).item() == pytest.approx(255.0)


@pytest.mark.parametrize(
    ("level_scale", "step"),
    [
        (UINT8_LEVEL_SCALE, 1 / 255),  # images in [0, 1]
        (127.5, 2 / 255),  # images in [-1, 1], as pi0.5 normalises them
    ],
)
def test_patch_delta_converts_each_float_encoding_to_the_same_levels(level_scale, step):
    # tau is a property of the camera, so one uint8 level of change has to measure as 1.0
    # whatever the policy's normalisation is.
    previous = torch.zeros(3, 8, 8)
    current = torch.full((3, 8, 8), step)

    delta = patch_delta(previous, current, patch=8, level_scale=level_scale)

    assert delta.item() == pytest.approx(1.0, abs=1e-5)


def test_patch_delta_keeps_a_ragged_edge_in_its_own_patch():
    # 18 = 2 * 8 + 2: the two-pixel strip gets a partial patch rather than being dropped, so a
    # change confined to it is still seen.
    previous = torch.zeros(3, 18, 18)
    current = previous.clone()
    current[:, 17, 17] = 1.0

    delta = patch_delta(current, previous, patch=8, level_scale=1.0)

    assert delta.shape == (3, 3)
    # count_include_pad=False, so the corner patch averages over its 2x2 real pixels only.
    assert delta[2, 2].item() == pytest.approx(1 / 4)
    assert delta[0, 0].item() == 0.0


def test_patch_delta_shrinks_with_patch_area():
    # Why a tau is only meaningful next to the patch_size it was measured at.
    previous = torch.zeros(3, 16, 16)
    current = previous.clone()
    current[:, 0, 0] = 255.0

    fine = patch_delta(previous, current, patch=4, level_scale=1.0).max()
    coarse = patch_delta(previous, current, patch=16, level_scale=1.0).max()

    assert fine.item() == pytest.approx(coarse.item() * 16)


def test_identical_images_are_an_exact_hit_without_computing_a_delta():
    image = torch.rand(3, 16, 16)

    decision, delta = check_camera(image, image.clone(), "strict", tau=0.0, patch=8)

    assert decision is CameraDecision.EXACT
    assert delta is None


def test_exact_mode_never_returns_a_strict_hit():
    previous = torch.zeros(3, 16, 16)
    current = torch.full((3, 16, 16), 1e-9)

    decision, _ = check_camera(previous, current, "exact", tau=10.0, patch=8)

    assert decision is CameraDecision.CHANGED


def test_strict_mode_reuses_within_tau_and_recomputes_beyond_it():
    previous = torch.zeros(3, 16, 16)
    within = torch.full((3, 16, 16), 0.4 / UINT8_LEVEL_SCALE)
    beyond = torch.full((3, 16, 16), 0.6 / UINT8_LEVEL_SCALE)

    assert check_camera(previous, within, "strict", tau=0.5, patch=8)[0] is CameraDecision.STRICT
    assert check_camera(previous, beyond, "strict", tau=0.5, patch=8)[0] is CameraDecision.CHANGED


def test_a_single_moved_patch_changes_the_camera():
    # The gate is a max over patches, not a mean over the image: an object moving in one corner
    # must not be averaged away by the untouched rest of the frame.
    previous = torch.zeros(3, 16, 16)
    current = previous.clone()
    current[:, :8, :8] = 10 / UINT8_LEVEL_SCALE

    decision, delta = check_camera(previous, current, "strict", tau=0.5, patch=8)

    assert decision is CameraDecision.CHANGED
    assert float(delta.max()) == pytest.approx(10.0, abs=1e-4)


def test_a_tau_of_zero_still_only_reuses_identical_images():
    # The shipped default. It must not be reachable by anything that is not byte-identical.
    previous = torch.zeros(3, 16, 16)
    current = previous.clone()
    current[:, 0, 0] = 1e-7

    assert check_camera(previous, current, "strict", tau=0.0, patch=8)[0] is CameraDecision.CHANGED


def test_a_cold_camera_is_a_change():
    decision, delta = check_camera(None, torch.zeros(3, 16, 16), "strict", tau=10.0, patch=8)

    assert decision is CameraDecision.CHANGED
    assert delta is None


def test_off_mode_never_reuses_even_an_identical_image():
    image = torch.zeros(3, 16, 16)

    assert check_camera(image, image, "off", tau=10.0, patch=8)[0] is CameraDecision.CHANGED


def test_a_resolution_change_is_a_change_not_a_crash():
    decision, delta = check_camera(torch.zeros(3, 16, 16), torch.zeros(3, 8, 8), "strict", 10.0, 8)

    assert decision is CameraDecision.CHANGED
    assert delta is None
