"""Offline checks for the bounded J1 test. No physical port or camera is opened."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.DualArmLab import vision_jog as jog


def test_scene_and_drift():
    point = {"estimated_base_mm": [10, 20, 30]}
    row = {
        "diagnostic_sha256": "test",
        "status": "diagnostic_only",
        "allowed_for_motion": False,
        "unit": "mm",
        "base_frame": "base_link",
        "cube": point,
        "rim": point,
    }
    p = jog.scene([row] * 8)
    raw = dict.fromkeys(jog.JOINTS, 2000)
    jog.compare(p, p, raw, raw)
    for changes in (
        {"cube": None},
        {"rim": None},
        {"base_frame": "board"},
        {"unit": "m"},
        {"cube": {"estimated_base_mm": [14, 20, 30]}},
        {"diagnostic_sha256": "changed"},
        {"allowed_for_motion": True},
        {"rim": {"estimated_base_mm": [10, 20, float("nan")]}},
    ):
        with pytest.raises(ValueError):
            jog.scene([row] * 7 + [dict(row, **changes)])
    with pytest.raises(ValueError):
        jog.compare(p, p + 4, raw, raw)
    with pytest.raises(ValueError):
        jog.compare(p, p, raw, {**raw, "shoulder_pan": 2004})


@pytest.mark.parametrize("key", ["J1+", "J1-"])
def test_jog_on_simulated_bus(key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("rustypot")
    pytest.importorskip("placo")
    from lerobot.motors import MotorCalibration
    from scripts.DualArmLab import devices, executor, pose

    cfg = devices.load_config()
    follower = devices.SO101Follower(replace(cfg.robot, port="fake", calibration_dir=tmp_path, cameras={}))
    bus = follower.bus
    bus.calibration = {n: MotorCalibration(m.id, 0, 0, 1000, 3000) for n, m in bus.motors.items()}
    regs = {
        k: dict.fromkeys(bus.motors, 0)
        for k in ["Status", "Torque_Enable", "Operating_Mode", "Present_Load", "Present_Current"]
    }
    raw = dict.fromkeys(bus.motors, 2000)
    regs["Present_Position"] = raw.copy()
    bus.read_calibration = Mock(return_value=bus.calibration.copy())
    bus.sync_read = Mock(side_effect=lambda k, **kw: regs[k].copy())
    bus.enable_torque = Mock(side_effect=lambda: regs["Torque_Enable"].update(dict.fromkeys(raw, 1)))
    bus.disable_torque = Mock(side_effect=lambda **kw: regs["Torque_Enable"].update(dict.fromkeys(raw, 0)))

    def write(k, data, **kw):
        assert k == "Goal_Position"
        regs[k] = data.copy()
        regs["Present_Position"] = data.copy()

    bus.sync_write = Mock(side_effect=write)
    monkeypatch.setattr(executor.time, "sleep", lambda s: None)
    fk = pose.FollowerFK()
    actions, start, end = jog.plan(bus, fk, jog.sample(bus), key)
    assert not bus.sync_write.called
    assert np.linalg.norm(end - start) > 0
    assert actions[0] == actions[-1]
    assert all(0 <= jog.SIGNS[key] * a[jog.PAN] <= 1 for a in actions)
    assert all(a[n] == actions[0][n] for a in actions for n in raw if n != jog.PAN)
    with jog.JogLog(tmp_path / "logs").session() as log:
        executor.run_automatic(follower, log, actions=actions)
    assert not any(regs["Torque_Enable"].values())
    assert regs["Present_Position"] == raw
    assert max(np.abs(log.angles)) == pytest.approx(11 * 360 / 4095)
    lines = next((tmp_path / "logs").glob("*.jsonl")).read_text().splitlines()
    assert json.loads(lines[-1])["dropped"] == 0
    with pytest.raises(ValueError):
        jog.plan(bus, fk, {**raw, "wrist_flex": 3000 + 1}, key)
