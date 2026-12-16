"""Stationary eye-in-hand pairs. T_A_B maps B into A. All transform translations are metres."""

import argparse
import hashlib
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

from ..geometry import BASE, TOOL, VERSION, numbers, transform
from ..joints import joint_label
from . import board, capture, core, visual
from .visual import need

FIT = 20
TOTAL = 25


def difference(a, b):
    rotation = a[:3, :3].T @ b[:3, :3]
    angle = np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000), float(angle)


def fk_row(row, *, synthetic=False):
    need(
        type(row["version"]) is int
        and row["version"] == VERSION
        and row["source"] == ("synthetic" if synthetic else "follower")
        and row["base_frame"] == BASE
        and row["tool_frame"] == TOOL
        and row["length_unit"] == "m",
        "需要团队从臂 base_link 到 gripper_frame_link 的米制 FK",
    )
    need(row["outside_model"] == [], "关节超出 FK 模型范围，请重新选取姿态")
    need(type(row["t_state_ns"]) is int and row["t_state_ns"] > 0, "缺少实测时间")
    identity = tuple(row[k] for k in ("arm_id", "model_sha256", "servo_calibration_sha256"))
    need(all(isinstance(v, str) and v for v in identity), "缺少从臂或校准标识")
    tool = transform(row["T_base_tool"], "T_base_tool")
    need(np.linalg.norm(tool[:3, 3]) < 1, "从臂位置超出 SO-101 工作尺度，请检查米与毫米")
    return tool, identity


def stationary(before, after, t_image, *, synthetic=False):
    a, ida = fk_row(before, synthetic=synthetic)
    b, idb = fk_row(after, synthetic=synthetic)
    need(ida == idb, "采集期间从臂或零位标识发生变化")
    t0, t1 = before["t_state_ns"], after["t_state_ns"]
    need(
        type(t_image) is int and t0 <= t_image <= t1 and 0 < t1 - t0 <= 1_000_000_000,
        "图像不在有效的两次 FK 读数之间",
    )
    distance, angle = difference(a, b)
    need(distance <= 1.0 and angle <= 0.5, f"姿态未停稳，变化 {distance:.2f} mm / {angle:.2f}°")
    return a, ida


def estimate(tool, wrist):
    """Fit only pairs 1–20. Check 21–25 against the training-only mean board pose."""
    need(len(tool) == len(wrist) == TOTAL, "需 20 组求解和另 5 组留出验证")
    g = np.stack([transform(x, "T_base_tool") for x in tool])
    c = np.stack([transform(x, "T_wrist_board") for x in wrist])
    need(np.all(c[:, 2, 3] > 0), "标定板必须在腕摄前方")
    for i, a in enumerate(g):
        for j, b in enumerate(g[:i]):
            distance, angle = difference(a, b)
            need(distance > 1 or angle > 0.5, f"第 {i + 1} 组与第 {j + 1} 组姿态重复")
    train = g[:FIT]
    rotvecs = np.array([cv2.Rodrigues(train[0, :3, :3].T @ row[:3, :3])[0].ravel() for row in train])
    axes = np.linalg.svd(rotvecs, compute_uv=False)
    need(axes[1] > np.deg2rad(10), "转动方向不足，请包含至少两个不平行转轴")
    rot, trans = cv2.calibrateHandEye(
        train[:, :3, :3].copy(),
        train[:, :3, 3].copy(),
        c[:FIT, :3, :3].copy(),
        c[:FIT, :3, 3].copy(),
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    x = np.eye(4)
    x[:3, :3] = rot
    x[:3, 3] = trans.ravel()
    x = transform(x, "T_tool_wrist")
    poses = g @ x @ c
    mean = np.eye(4)
    u, _, vt = np.linalg.svd(poses[:FIT, :3, :3].sum(axis=0))
    mean[:3, :3] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    mean[:3, 3] = poses[:FIT, :3, 3].mean(axis=0)

    def metrics(items, first):
        errors = np.array([difference(mean, t) for t in items])
        return {
            "count": len(items),
            "translation_rms_mm": float(np.sqrt(np.mean(errors[:, 0] ** 2))),
            "translation_max_mm": float(errors[:, 0].max()),
            "rotation_rms_deg": float(np.sqrt(np.mean(errors[:, 1] ** 2))),
            "rotation_max_deg": float(errors[:, 1].max()),
            "rows": [
                {"id": i, "translation_mm": float(d), "rotation_deg": float(a)}
                for i, (d, a) in enumerate(errors, first)
            ],
        }

    report = {
        "method": "CALIB_HAND_EYE_PARK",
        "T_base_board_reference": mean.tolist(),
        "fit": metrics(poses[:FIT], 1),
        "held_out": metrics(poses[FIT:], FIT + 1),
        "physical_accuracy_verified": False,
        "status": "diagnostic_only",
    }
    return x, report


def observe(image, intr):
    detection = visual.detect(image, intr)
    pose = visual.solve(detection, intr)
    t = np.array(pose["T_camera_from_board"])
    t[:3, 3] /= 1000
    return t, pose["rms_px"]


def pair(read, sample, intr):
    before = sample()
    # Flush the V4L2 queue after the first FK sample. Use the second of two stationary views.
    read()
    first = read()
    image = read()
    stamp = time.perf_counter_ns()
    after = sample()
    tool, _ = stationary(before, after, stamp)
    first_points = visual.detect(first, intr)["points"]
    points = visual.detect(image, intr)["points"]
    need(np.linalg.norm(first_points - points, axis=1).max() <= 2, "五圆位置不稳定")
    t, rms = observe(image, intr)
    return (
        image,
        tool,
        {
            "before": before,
            "after": after,
            "t_image_available_ns": stamp,
            "T_wrist_board": t.tolist(),
            "length_unit": "m",
            "rms_px": rms,
        },
    )


def read_pairs(folder, intr, digest):
    tool, wrist, inputs = [], [], []
    seen = set()
    identity = None
    for i in range(1, TOTAL + 1):
        path = folder / f"P{i:02d}"
        if not path.exists():
            need(not any((folder / f"P{j:02d}").exists() for j in range(i + 1, TOTAL + 1)), "组次不连续")
            break
        row = core.read_yaml(path / "pair.yaml")
        need(
            row["id"] == i
            and row["split"] == ("fit" if i <= FIT else "held_out")
            and row["K_sha256"] == digest
            and row["length_unit"] == "m",
            "组次、内参或单位不一致",
        )
        image_path = path / "raw.png"
        sha = core.digest(image_path)
        need(sha == row["image_sha256"] and sha not in seen, "原图已变化或重复使用")
        seen.add(sha)
        image = cv2.imread(str(image_path))
        need(image is not None and image.shape[:2] == (480, 640), "须使用 640×480 原图")
        a, who = stationary(
            row["before"], row["after"], row["t_image_available_ns"], synthetic=intr["synthetic"]
        )
        if identity is None:
            identity = who
        need(who == identity, "从臂、模型或舵机校准发生变化")
        b, rms = observe(image, intr)
        need(
            np.allclose(b, transform(row["T_wrist_board"], "T_wrist_board"), atol=1e-5, rtol=0),
            "板位姿复算不一致",
        )
        tool.append(a)
        wrist.append(b)
        inputs.append(
            {"id": i, "image_sha256": sha, "fk_pair_sha256": core.digest(path / "pair.yaml"), "rms_px": rms}
        )
    return tool, wrist, inputs


def joint_status(row: dict, limits: dict, *, outside_only: bool = False) -> str:
    """Use the same ordered J1–J5 limits as the live FK instance, in degrees."""
    parts = []
    for (name, (low, high)), value in zip(limits.items(), row["state"][:5], strict=True):
        label = joint_label(name)
        outside = label in row["outside_model"]
        if outside_only and not outside:
            continue
        flag = " 超限" if outside else ""
        parts.append(f"{label} {value:+.2f}° [{low:.2f}°, {high:.2f}°]{flag}")
    return "  |  ".join(parts)


def save_pair(folder, tools, read, checked_sample, intr, digest) -> str:
    """Both interfaces acquire fresh frames between FK samples. Preview pixels never enter the dataset."""
    i = len(tools) + 1
    need(i <= TOTAL, "已采满 25 组")
    split = "fit" if i <= FIT else "held_out"
    image, tool, row = pair(read, checked_sample, intr)
    if tools:
        previous = core.read_yaml(folder / "P01" / "pair.yaml")
        need(fk_row(previous["before"])[1] == fk_row(row["before"])[1], "从臂或校准已更换")
    for old in tools:
        d, angle = difference(old, tool)
        need(d > 1 or angle > 0.5, "姿态与已采样本重复")
    sha = hashlib.sha256(cv2.imencode(".png", image)[1].tobytes()).hexdigest()
    need(not any(core.digest(p) == sha for p in folder.glob("P*/raw.png")), "采集帧重复")
    with TemporaryDirectory(dir=folder) as tmp:
        staging = Path(tmp) / "pair"
        staging.mkdir()
        capture.save_png(staging / "raw.png", image)
        row.update(id=i, split=split, K_sha256=digest, image_sha256=core.digest(staging / "raw.png"))
        core.write_yaml(staging / "pair.yaml", row)
        staging.rename(folder / f"P{i:02d}")
    tools.append(tool)
    return f"已保存 {i}/25，板重投影 RMS {row['rms_px']:.3f} px"


def collect(folder, setup, intr, digest, *, gui: bool = False):
    from ..pose import FollowerFK, read_follower

    need(intr.get("synthetic") is False and core.camera_role(intr) == "wrist", "只接受本机腕摄实测内参")

    tools, _, _ = read_pairs(folder, intr, digest)
    need(len(tools) < TOTAL, "已采满 25 组，请运行 solve")
    if gui:
        from .handeye_gui import run

        run(folder, setup, intr, digest, tools, FollowerFK(), read_follower, save_pair)
        return
    print("先固定五圆板。腕摄须刚性安装在 gripper_frame_link 上，与工具同转。全程托稳已卸力从臂。")
    if input("确认安装、板位、底座均未变化，允许手动示教，输入 y 开始只读采样 > ").strip().lower() != "y":
        return
    folder.mkdir(parents=True, exist_ok=True)
    fk = FollowerFK()
    with read_follower(fk, manual=True) as sample, visual.stream(setup, intr) as (read, _):

        def checked_sample() -> dict:
            row = sample()
            if row["outside_model"]:
                detail = joint_status(row, fk.limits, outside_only=True)
                raise ValueError(f"关节超出 FK 模型范围，{detail}。换姿态后可按 p 查看。")
            return row

        while len(tools) < TOTAL:
            i = len(tools) + 1
            split = "fit" if i <= FIT else "held_out"
            command = input(
                f"[{i}/25 {split}] 停稳，五圆和 ID7 入镜。回车采样，p 看关节，q 退出 > "
            ).strip().lower()
            if command == "q":
                return
            try:
                if command == "p":
                    print("只读预览，未采样。当前角度与 FK 模型范围")
                    print(joint_status(sample(), fk.limits))
                    continue
                if command:
                    print("请输入 p 或 q，直接回车才采样。")
                    continue
                print(save_pair(folder, tools, read, checked_sample, intr, digest))
            except ValueError as exc:
                print("未保存。", exc)
                continue



def deliver(folder, intr, digest, batch):
    need(isinstance(batch, str) and bool(batch.strip()), "填写与主摄相同的 calibration_id")
    need(core.camera_role(intr) == "wrist" and type(intr["synthetic"]) is bool, "腕摄角色或来源不明确")
    capture.require_live_size(intr["image_size"])
    tool, wrist, inputs = read_pairs(folder, intr, digest)
    x, report = estimate(tool, wrist)
    from .handoff import camera_id

    common = {
        "version": VERSION,
        "camera": "wrist",
        "camera_id": camera_id(intr),
        "source": "synthetic" if intr["synthetic"] else "real",
        "calibration_id": batch.strip(),
        "image_wh": [640, 480],
        "fourcc": intr["fourcc"],
    }
    camera = {
        **common,
        "model": "opencv_pinhole",
        "pixel_space": "raw",
        "K": numbers(intr["camera_matrix"], (3, 3), "K").tolist(),
        "D": numbers(intr["distortion_coefficients"], (5,), "D").tolist(),
        "source_sha256": digest,
    }
    extr = {
        **common,
        "tool_frame": TOOL,
        "length_unit": "m",
        "T_tool_wrist": x.tolist(),
        "physical_accuracy_verified": False,
        "status": "calibrated_unvalidated",
    }
    first = core.read_yaml(folder / "P01" / "pair.yaml")["before"]
    report.update(
        common,
        base_frame=BASE,
        tool_frame=TOOL,
        length_unit="m",
        inputs=inputs,
        arm_id=first["arm_id"],
        model_sha256=first["model_sha256"],
        servo_calibration_sha256=first["servo_calibration_sha256"],
        board_sha256=intr["board_sha256"],
        printed_center_distance_mm=board.printed_center_distance(intr),
    )
    dest = folder / ("result-" + core.stamp())
    with TemporaryDirectory(dir=folder) as tmp:
        staging = Path(tmp) / "result"
        core.write_yaml(staging / "wrist_intrinsics.yaml", camera)
        core.write_yaml(staging / "wrist_to_tool.yaml", extr)
        core.write_yaml(staging / "handeye_errors.yaml", report)
        staging.rename(dest)
    print(dest)
    print("独立验证（固定板一致性，未验收实际定位精度）", report["held_out"])
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["collect", "solve"])
    parser.add_argument("--gui", action="store_true", help="采集时显示腕摄画面、关节角度和进度")
    parser.add_argument("--round", type=int, required=True, help="腕摄内参轮次")
    parser.add_argument("--session", required=True, help="固定板会话编号，换板位必须新建")
    parser.add_argument("--calibration-id", help="求解时使用同批主摄导出的 calibration_id")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.session):
        parser.error("会话名只能含字母、数字、下划线和短横线")
    if args.action == "solve" and not args.calibration_id:
        parser.error("求解需 --calibration-id")
    try:
        root, setup, intr, digest = visual.calibration("wrist", args.round)
        capture.require_live_size(setup["image_size"])
        need(intr.get("distortion_order") == ["k1", "k2", "p1", "p2", "k3"], "请检查畸变参数顺序")
        folder = root / "手眼标定" / args.session
        if args.action == "collect":
            collect(folder, setup, intr, digest, gui=args.gui)
        else:
            deliver(folder, intr, digest, args.calibration_id)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        cv2.error,
        yaml.YAMLError,
        np.linalg.LinAlgError,
    ) as exc:
        parser.exit(2, f"未完成。{exc}\n")


if __name__ == "__main__":
    main()
