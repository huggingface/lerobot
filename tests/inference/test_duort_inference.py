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

"""Unit tests for the optional DuoRT inference backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import draccus
import numpy as np
import pytest
import torch

import lerobot.inference.duort as duort_mod
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.inference import (
    DuoRTInferenceConfig,
    DuoRTInferenceEngine,
    InferenceEngineConfig,
    SyncInferenceConfig,
    create_inference_engine,
)
from lerobot.policies.groot.configuration_groot import GrootConfig
from lerobot.policies.lingbot_vla_v2.configuration_lingbot_vla_v2 import (
    LingbotVLAV2Config,
    SlotMapping,
)
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from tests.inference.policy_helpers import tiny_config

ACTION_KEYS = ["shoulder.pos", "elbow.pos", "gripper.pos"]


@dataclass
class _WrapperConfig:
    inference: InferenceEngineConfig = field(default_factory=SyncInferenceConfig)


def _install_fake_duort(
    monkeypatch: pytest.MonkeyPatch,
    *,
    slow_state_input: bool = False,
    accepts_slow_state: bool = True,
    fast_obs_is_noise: bool = True,
    horizon_steps: int = 4,
    default_action_horizon: int | None = None,
    out_action_dim: int = 3,
    camera_keys: tuple[str, ...] = (),
    action_gripper_range: tuple[float, float] | None = None,
    prompt_capacity: int = 96,
    resolved_embodiment: str | None = None,
    uses_canonical_action_space: bool = False,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "checkpoint": None,
        "embodiment_tag": None,
        "engine_kwargs": None,
        "preprocess_inputs": [],
        "set_prompt_calls": [],
        "infer_chunk_calls": [],
        "stopped": 0,
        "refresh_slow": True,
    }

    class _FakeProcessor:
        def __init__(self) -> None:
            self.slow_state_input = slow_state_input
            self.max_action_horizon = None
            self.default_action_horizon = (
                horizon_steps if default_action_horizon is None else default_action_horizon
            )
            self.out_action_dim = out_action_dim
            self.camera_keys = camera_keys
            self.action_gripper_range = action_gripper_range
            self.embodiment_tag = resolved_embodiment or state["embodiment_tag"]
            self.uses_canonical_action_space = uses_canonical_action_space

        def model_init_kwargs(self) -> dict[str, Any]:
            return {"embodiment_tag": self.embodiment_tag} if self.embodiment_tag else {}

        def prompt_capacity_for(self, instruction: str) -> int:
            del instruction
            return prompt_capacity

        def preprocess_observation(
            self,
            obs: dict[str, Any],
            *,
            slow_obs_shape: tuple[int, ...],
            fast_obs_shape: tuple[int, ...],
            fast_obs_is_noise: bool,
        ) -> Any:
            del fast_obs_shape
            state["preprocess_inputs"].append(dict(obs))
            has_cam = any(k.startswith("observation.images.") for k in obs)
            use_cam = len(slow_obs_shape) == 4 and has_cam
            slow_obs = torch.ones((1,), dtype=torch.float32) if use_cam else None
            raw_state = obs.get("state")
            norm_state = None if raw_state is None else torch.as_tensor(raw_state, dtype=torch.float32)
            fast_obs = None if fast_obs_is_noise else norm_state
            return SimpleNamespace(
                slow_obs=slow_obs,
                fast_obs=fast_obs,
                norm_state=norm_state,
                prompt=obs.get("prompt"),
                context={},
            )

        def postprocess_actions(
            self,
            chunk: torch.Tensor,
            *,
            horizon: int,
            context: dict[str, Any],
        ) -> torch.Tensor:
            del context
            return chunk[:horizon]

    class _FakeEngine:
        def __init__(self, checkpoint: str, **kwargs: Any) -> None:
            state["checkpoint"] = checkpoint
            state["engine_kwargs"] = kwargs
            self.slow_obs_shape = (1, 3, 16, 16)
            self.fast_obs_shape = (horizon_steps, out_action_dim)
            self.horizon_steps = horizon_steps
            self.action_dim = out_action_dim
            self.deployment = SimpleNamespace(
                fast_obs_is_noise=fast_obs_is_noise,
                slow_replicas=[[SimpleNamespace(accepts_slow_state=accepts_slow_state)]],
            )
            self._call_idx = 0

        def should_refresh_slow(self, stream_id: int) -> bool:
            assert stream_id == 0
            return bool(state["refresh_slow"])

        def set_prompt(self, prompt: str, **kwargs: Any) -> None:
            state["set_prompt_calls"].append({"prompt": prompt, **kwargs})

        def infer_chunk(
            self,
            slow_obs: Any,
            fast_obs: Any,
            *,
            stream_id: int,
            wait_slow: bool,
            cpu: bool,
        ) -> torch.Tensor:
            self._call_idx += 1
            on_infer = state.get("on_infer")
            if callable(on_infer):
                on_infer()
            state["infer_chunk_calls"].append(
                {
                    "has_slow": slow_obs is not None,
                    "has_fast": fast_obs is not None,
                    "stream_id": stream_id,
                    "wait_slow": wait_slow,
                    "cpu": cpu,
                }
            )
            base = float(self._call_idx * 10)
            rows = [
                ([base + float(step_i)] + [1.0] * max(0, out_action_dim - 2) + [1.0])[:out_action_dim]
                for step_i in range(horizon_steps)
            ]
            return torch.tensor(rows, dtype=torch.float32)

        def stop(self) -> None:
            state["stopped"] += 1

    def _build_processor(checkpoint: str, embodiment_tag: str | None = None) -> _FakeProcessor:
        state["checkpoint"] = checkpoint
        state["embodiment_tag"] = embodiment_tag
        return _FakeProcessor()

    def _resolve_ckpt(checkpoint: str) -> tuple[dict[str, Any], Path]:
        return {}, Path(str(state.get("resolved_ckpt_dir") or checkpoint))

    fake_registry = SimpleNamespace(build_processor=_build_processor)
    monkeypatch.setattr(
        duort_mod,
        "_load_duort_runtime",
        lambda: (_FakeEngine, fake_registry, _resolve_ckpt),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx: (8, 9))
    return state


def test_duort_config_registry_and_validation() -> None:
    assert InferenceEngineConfig.get_choice_class("duort") is DuoRTInferenceConfig
    parsed = draccus.parse(
        config_class=_WrapperConfig,
        args=[
            "--inference.type=duort",
            "--inference.async_slow=true",
            "--inference.fast_precision=auto",
            "--inference.replan_steps=2",
        ],
    )
    assert isinstance(parsed.inference, DuoRTInferenceConfig)
    assert parsed.inference.async_slow is True
    assert parsed.inference.fast_precision == "auto"
    assert parsed.inference.replan_steps == 2

    with pytest.raises(TypeError, match="replan_steps"):
        DuoRTInferenceConfig(replan_steps=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="replan_steps"):
        DuoRTInferenceConfig(replan_steps=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="action_horizon"):
        DuoRTInferenceConfig(action_horizon=0)
    with pytest.raises(ValueError, match="fast_precision"):
        DuoRTInferenceConfig(fast_precision="int4")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="slow_rate_hz"):
        DuoRTInferenceConfig(slow_rate_hz=0.0)

    with pytest.raises(ValueError, match="build_rollout_context"):
        create_inference_engine(
            DuoRTInferenceConfig(),
            policy=MagicMock(),
            preprocessor=MagicMock(),
            postprocessor=MagicMock(),
            robot_wrapper=MagicMock(),
            dataset_features={},
            ordered_action_keys=ACTION_KEYS,
            task="pick",
            fps=30.0,
            device="cuda",
        )


def test_duort_engine_rejects_invalid_device_missing_pkg_and_unsupported_modifiers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    policy_cfg = tiny_config()
    policy_cfg.pretrained_path = tmp_path

    with pytest.raises(ValueError, match="CUDA device"):
        DuoRTInferenceEngine(
            config=DuoRTInferenceConfig(),
            policy_config=policy_cfg,
            ordered_action_keys=ACTION_KEYS,
            task="pick cube",
            fps=30.0,
            device="cpu",
        )

    monkeypatch.setattr(duort_mod, "_duort_available", False)
    with pytest.raises(ImportError, match="duort"):
        DuoRTInferenceEngine(
            config=DuoRTInferenceConfig(),
            policy_config=policy_cfg,
            ordered_action_keys=ACTION_KEYS,
            task="pick cube",
            fps=30.0,
            device="cuda",
        )
    monkeypatch.setattr(duort_mod, "_duort_available", True)

    rel_cfg = tiny_config()
    rel_cfg.pretrained_path = tmp_path
    rel_cfg.use_relative_actions = True  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="use_relative_actions"):
        DuoRTInferenceEngine(
            config=DuoRTInferenceConfig(),
            policy_config=rel_cfg,
            ordered_action_keys=ACTION_KEYS,
            task="pick cube",
            fps=30.0,
            device="cuda",
        )

    wrapped_groot_cfg = SimpleNamespace(
        type="groot",
        pretrained_path=tmp_path,
        pretrained_revision=None,
        use_peft=False,
    )
    with pytest.raises(ValueError, match="base_model_path"):
        DuoRTInferenceEngine(
            config=DuoRTInferenceConfig(),
            policy_config=wrapped_groot_cfg,  # type: ignore[arg-type]
            ordered_action_keys=ACTION_KEYS,
            task="pick cube",
            fps=20.0,
            device="cuda",
        )

    peft_dir = tmp_path / "peft_ckpt"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    peft_cfg = tiny_config()
    peft_cfg.pretrained_path = peft_dir
    peft_cfg.use_peft = True
    with pytest.raises(ValueError, match="PEFT"):
        DuoRTInferenceEngine(
            config=DuoRTInferenceConfig(),
            policy_config=peft_cfg,
            ordered_action_keys=ACTION_KEYS,
            task="pick cube",
            fps=30.0,
            device="cuda",
        )

    _install_fake_duort(monkeypatch, uses_canonical_action_space=True)
    lingbot_slot_cfg = LingbotVLAV2Config(
        state_slots={"arm.position": SlotMapping([{"observation.state": {"start": 0, "end": 6}}])}
    )
    lingbot_slot_cfg.pretrained_path = tmp_path
    with pytest.raises(ValueError, match="state_slots/action_slots"):
        DuoRTInferenceEngine(
            config=DuoRTInferenceConfig(),
            policy_config=lingbot_slot_cfg,
            ordered_action_keys=ACTION_KEYS,
            task="pick cube",
            fps=30.0,
            device="cuda",
        )

    for bad_smol_kwargs, match_text in (
        ({"empty_cameras": 2, "add_image_special_tokens": True}, "empty_cameras > 0"),
        ({"attention_mode": "self_attn"}, "attention_mode='cross_attn'"),
    ):
        bad_smol_cfg = SmolVLAConfig(**bad_smol_kwargs)  # type: ignore[arg-type]
        bad_smol_cfg.pretrained_path = tmp_path
        with pytest.raises(ValueError, match=match_text):
            DuoRTInferenceEngine(
                config=DuoRTInferenceConfig(),
                policy_config=bad_smol_cfg,
                ordered_action_keys=ACTION_KEYS,
                task="pick cube",
                fps=30.0,
                device="cuda",
            )


def test_duort_engine_cleans_up_on_geometry_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state = _install_fake_duort(monkeypatch, horizon_steps=4, out_action_dim=2)
    policy_cfg = tiny_config()
    policy_cfg.pretrained_path = tmp_path

    with pytest.raises(ValueError, match="exceeding checkpoint output dimension 2"):
        DuoRTInferenceEngine(
            config=DuoRTInferenceConfig(),
            policy_config=policy_cfg,
            ordered_action_keys=ACTION_KEYS,
            task="pick cube",
            fps=30.0,
            device="cuda",
        )
    assert state["stopped"] == 1


def test_duort_engine_chunk_buffering_pause_smolvla_newline_and_groot_libero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state = _install_fake_duort(
        monkeypatch,
        slow_state_input=True,
        accepts_slow_state=False,
        horizon_steps=4,
        out_action_dim=3,
        prompt_capacity=96,
    )
    policy_cfg = tiny_config()
    policy_cfg.pretrained_path = tmp_path
    policy_cfg.tokenizer_max_length = 200  # type: ignore[attr-defined]

    engine = DuoRTInferenceEngine(
        config=DuoRTInferenceConfig(replan_steps=2, fast_precision="auto", embodiment_tag="so100"),
        policy_config=policy_cfg,
        ordered_action_keys=ACTION_KEYS,
        task="pick cube",
        fps=10.0,
        device="cuda:0",
        rename_map={"observation.images.front": "observation.images.camera1"},
    )
    engine.start()
    obs_frame = {
        "observation.images.front": np.zeros((16, 16, 3), dtype=np.uint8),
        "observation.state": np.array([0.1, 0.2, 0.3], dtype=np.float32),
    }

    first = engine.get_action(obs_frame)
    second = engine.get_action(obs_frame)
    assert isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor)
    torch.testing.assert_close(first, torch.tensor([10.0, 1.0, 1.0]))
    torch.testing.assert_close(second, torch.tensor([11.0, 1.0, 1.0]))
    assert len(state["infer_chunk_calls"]) == 1
    assert state["engine_kwargs"]["fast_precision"] == "fp8"
    assert state["engine_kwargs"]["step_dt_ms"] == 100.0
    assert state["engine_kwargs"]["model_kwargs"]["prompt_len"] == 200
    assert "observation.images.camera1" in state["preprocess_inputs"][0]
    assert state["set_prompt_calls"][0]["prompt"] == "pick cube"
    assert state["set_prompt_calls"][0]["state"] is not None

    # pause() clears buffered chunk actions so next get_action() forces a fresh inference.
    third = engine.get_action(obs_frame)
    torch.testing.assert_close(third, torch.tensor([20.0, 1.0, 1.0]))
    engine.pause()
    fourth = engine.get_action(obs_frame)
    torch.testing.assert_close(fourth, torch.tensor([30.0, 1.0, 1.0]))

    # Task update mid-chunk also flushes buffered actions.
    assert engine.set_task("place cube") is True
    fifth = engine.get_action(obs_frame)
    torch.testing.assert_close(fifth, torch.tensor([40.0, 1.0, 1.0]))
    assert engine.dispatched_task == "place cube"
    sixth = engine.get_action(obs_frame)
    torch.testing.assert_close(sixth, torch.tensor([41.0, 1.0, 1.0]))

    # Mid-infer_chunk pause() discards the pre-pause chunk and keeps Slow refresh armed on resume.
    paused_once = False

    def _pause_mid_infer() -> None:
        nonlocal paused_once
        if not paused_once:
            paused_once = True
            engine.pause()

    state["on_infer"] = _pause_mid_infer
    assert engine.get_action(obs_frame) is None
    state["on_infer"] = None
    resumed = engine.get_action(obs_frame)
    assert isinstance(resumed, torch.Tensor)
    torch.testing.assert_close(resumed, torch.tensor([60.0, 1.0, 1.0]))
    assert state["infer_chunk_calls"][-1]["wait_slow"] is True
    engine.stop()
    assert state["stopped"] == 1

    # Real SmolVLAConfig (default add_image_special_tokens=False) appends trailing newline,
    # supports 1-camera physical subset, and forwards add_image_special_tokens + num_steps + revision.
    pinned_dir = tmp_path / "pinned_rev"
    pinned_dir.mkdir()
    monkeypatch.setattr(duort_mod, "snapshot_download", lambda repo_id, revision: str(pinned_dir))
    smol_state = _install_fake_duort(
        monkeypatch,
        accepts_slow_state=False,
        horizon_steps=4,
        out_action_dim=3,
        camera_keys=(
            "observation.images.camera1",
            "observation.images.camera2",
            "observation.images.camera3",
        ),
    )
    smol_state["refresh_slow"] = False
    smol_cfg = SmolVLAConfig(num_steps=6, n_action_steps=10)
    smol_cfg.pretrained_path = Path("lerobot/smolvla_base")
    smol_cfg.pretrained_revision = "deadbeef"
    smol_engine = DuoRTInferenceEngine(
        config=DuoRTInferenceConfig(async_slow=True, embodiment_tag="so100"),
        policy_config=smol_cfg,
        ordered_action_keys=ACTION_KEYS,
        task="stack block",
        fps=20.0,
        device="cuda",
        rename_map={"observation.images.front": "observation.images.camera1"},
        visual_observation_keys=["observation.images.front", "observation.images.extra_rec"],
    )
    smol_engine.start()
    obs_with_extra = {
        **obs_frame,
        "observation.images.extra_rec": np.zeros((16, 16, 3), dtype=np.uint8),
    }
    smol_engine.get_action(obs_with_extra)
    smol_engine.get_action(obs_with_extra)
    assert smol_state["checkpoint"] == str(pinned_dir)
    assert smol_state["engine_kwargs"]["model_kwargs"]["num_cameras"] == 1
    assert smol_state["engine_kwargs"]["model_kwargs"]["add_image_special_tokens"] is False
    assert smol_state["engine_kwargs"]["model_kwargs"]["num_inference_steps"] == 6
    assert smol_state["engine_kwargs"]["prompt"] == "stack block\n"
    assert smol_engine.dispatched_task == "stack block"
    assert [c["wait_slow"] for c in smol_state["infer_chunk_calls"]] == [True, False]
    assert [c["has_slow"] for c in smol_state["infer_chunk_calls"]] == [True, False]
    assert "observation.images.extra_rec" not in smol_state["preprocess_inputs"][0]
    assert "observation.images.front" not in smol_state["preprocess_inputs"][1]
    smol_engine.stop()

    # Real PI05Config with D=8 state feature forwards max_state_dim=8 so prompt bins are not padded.
    pi05_state = _install_fake_duort(
        monkeypatch,
        slow_state_input=True,
        horizon_steps=4,
        out_action_dim=7,
    )
    pi05_cfg = PI05Config(
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
    )
    pi05_cfg.pretrained_path = tmp_path
    pi05_engine = DuoRTInferenceEngine(
        config=DuoRTInferenceConfig(),
        policy_config=pi05_cfg,
        ordered_action_keys=[f"dim_{idx}" for idx in range(7)],
        task="pick bowl",
        fps=20.0,
        device="cuda",
    )
    assert pi05_state["engine_kwargs"]["model_kwargs"]["max_state_dim"] == 8
    pi05_engine.stop()

    # Non-subset-capable policies fail fast before CUDA-Graph compilation when a camera view is missing.
    _install_fake_duort(
        monkeypatch,
        accepts_slow_state=False,
        horizon_steps=16,
        out_action_dim=7,
        camera_keys=("image", "wrist_image"),
    )
    with pytest.raises(ValueError, match="Checkpoint expects 2 cameras"):
        DuoRTInferenceEngine(
            config=DuoRTInferenceConfig(embodiment_tag="libero_sim"),
            policy_config=GrootConfig(base_model_path="nvidia/GR00T-N1.7-LIBERO:libero_object"),
            ordered_action_keys=[f"dim_{idx}" for idx in range(7)],
            task="pick",
            fps=20.0,
            device="cuda",
            visual_observation_keys=["observation.images.image"],
        )

    # Real GrootConfig defaults skip "new_embodiment", infer "libero_sim" from processor_config.json,
    # cap chunk_horizon=16 and replan_steps=8, alias image2 -> wrist_image, and binarize the LIBERO gripper.
    groot_ckpt_dir = tmp_path / "groot_libero"
    groot_ckpt_dir.mkdir()
    (groot_ckpt_dir / "processor_config.json").write_text(
        '{"processor_kwargs": {"modality_configs": {"libero_sim": {"action": {"delta_indices": [0, 1]}}}}}',
        encoding="utf-8",
    )
    libero_state = _install_fake_duort(
        monkeypatch,
        accepts_slow_state=False,
        horizon_steps=40,
        default_action_horizon=16,
        out_action_dim=7,
        camera_keys=("image", "wrist_image"),
        action_gripper_range=(0.0, 1.0),
    )
    libero_state["resolved_ckpt_dir"] = groot_ckpt_dir
    groot_cfg = GrootConfig(base_model_path="nvidia/GR00T-N1.7-LIBERO:libero_object")
    libero_engine = DuoRTInferenceEngine(
        config=DuoRTInferenceConfig(),
        policy_config=groot_cfg,
        ordered_action_keys=[f"dim_{idx}" for idx in range(7)],
        task="",
        fps=20.0,
        device="cuda",
    )
    libero_engine.start()
    libero_obs = {
        "observation.images.image": np.zeros((16, 16, 3), dtype=np.uint8),
        "observation.images.image2": np.zeros((16, 16, 3), dtype=np.uint8),
        "observation.state": np.zeros((8,), dtype=np.float32),
    }
    for _ in range(9):
        libero_act = libero_engine.get_action(libero_obs)
    assert isinstance(libero_act, torch.Tensor)
    assert libero_state["embodiment_tag"] == "libero_sim"
    assert len(libero_state["infer_chunk_calls"]) == 2
    assert float(libero_act[6]) == -1.0
    assert "observation.images.wrist_image" in libero_state["preprocess_inputs"][0]
    assert "observation.images.image2" not in libero_state["preprocess_inputs"][0]
    libero_engine.stop()
