"""Replay a C01 frame and export review files for the team geometry interface. No hardware access."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np
import yaml

from ..calibration_check import REFERENCE, validate_points
from ..geometry import BASE, VERSION, base_from_camera, fit_board, numbers, transform
from ..vision_calibration import IMAGE_WH, TopCalibration, image_size
from . import board, core, workflow
from .capture import check_profile, image_record

Record = dict[str, Any]


def _metres(value: object) -> np.ndarray:
    pose = transform(value, "C01 pose in mm").copy()
    pose[:3, 3] *= 0.001
    return pose


def camera_id(intr: Record) -> str:
    role = core.camera_role(intr)
    ident = intr["camera_identity"]
    if intr["synthetic"]:
        return f"synthetic-{role}"
    vendor, product = ident.get("idVendor"), ident.get("idProduct")
    if not vendor or not product or not (ident.get("serial") or ident.get("usb_port")):
        raise ValueError("相机身份信息不完整，需核对序列号或 USB 端口")
    suffix = "serial-" + ident["serial"] if ident.get("serial") else "port-" + ident["usb_port"]
    return f"{role}-{vendor}-{product}-{suffix}"


def _base(root: Path, pose: Record, common: Record) -> Record:
    if core.read_yaml(root / "top_to_base.yaml").get("status") == "not_calibrated":
        raise ValueError("尚未求出主摄到底座外参，需先测量基座点和台面，再运行 extrinsics")
    setup, _, ext = workflow.models(root)
    if not str(setup.get("base_xyz_source") or "").strip():
        raise ValueError("缺少可信的基座 XYZ 来源")
    if ext["image_sha256"] != pose["image_sha256"] or ext["image"] != pose["image"]:
        raise ValueError("外参计算与本次交接使用了不同照片")
    # C01 maps planes of constant base Z. Do not infer table height from the printed surface.
    if setup.get("table_parallel_base_xy_confirmed") is not True:
        raise ValueError("须实测确认桌面平行于底座 XY，倾斜台面请另用实测平面")
    z = float(numbers(setup.get("table_z_base_mm"), (), "table_z_base_mm"))
    with (root / "base_points.csv").open(encoding="utf-8", newline="") as stream:
        measured = workflow.read_base_points(list(csv.DictReader(stream)))
    points = pose["board_points_mm"]
    t_base_board, stats = fit_board(
        np.array([points[name] for name in measured]) / 1000,
        np.array(list(measured.values())) / 1000,
    )
    t_base_camera = base_from_camera(t_base_board, pose["T_camera_board"])
    if (
        stats["max_mm"] > 5
        or not np.allclose(t_base_board, _metres(ext["T_base_from_board"]), atol=1e-6, rtol=0)
        or not np.allclose(t_base_camera, core.transform_in_meters(ext), atol=1e-5, rtol=0)
    ):
        raise ValueError("团队接口与 C01 复算结果不一致，检查点号、实测数据及矩阵方向")
    return {
        **common,
        "status": "calibrated_unvalidated",
        "physical_accuracy_verified": False,
        "base_frame": BASE,
        "length_unit": "m",
        "table_normal_base": [0.0, 0.0, 1.0],
        "table_d_m": z / 1000,
        "T_base_board": t_base_board.tolist(),
        "T_camera_board": pose["T_camera_board"],
        "T_base_camera": t_base_camera.tolist(),
        "base_fit": stats,
        "base_points_sha256": ext["base_points_sha256"],
        "image_sha256": pose["image_sha256"],
    }


def replay(root: Path, image_path: Path, *, with_base: bool = False) -> tuple[Record, Record, Record | None]:
    """Recompute from raw pixels, never reuse a partial pose as camera-to-base."""
    setup = core.read_yaml(root / "setup.yaml")
    intr = core.read_yaml(root / "top_intrinsics.yaml")
    core.require_top(setup)
    if intr.get("status") != "calibrated_unvalidated" or type(setup["synthetic"]) is not bool:
        raise ValueError("须有本轮已求解的主摄内参及明确的数据来源")
    if (
        setup["units"] != "mm"
        or setup["board_id"] != board.GEOMETRY["board_id"]
        or setup["board_sha256"] != core.digest(board.BOARD_PATH)
    ):
        raise ValueError("标定板或单位不符")
    image, meta = image_record(root, image_path)
    check_profile(meta, intr)
    check_profile(dict(setup, camera_identity=meta["camera_identity"]), intr)
    if meta["purpose"] != "extrinsics":
        raise ValueError("请选择本轮固定板位的外参原图")
    if intr.get("distortion_order") != ["k1", "k2", "p1", "p2", "k3"]:
        raise ValueError("畸变系数顺序与 C01 不一致")
    wh = image_size(intr["image_size"])
    k = numbers(intr["camera_matrix"], (3, 3), "K")
    d = numbers(intr["distortion_coefficients"], (5,), "D")
    if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1]) or k[0, 1] or k[1, 0]:
        raise ValueError("主摄 K 不符合 OpenCV 针孔模型")
    detected = board.detect_board(image, k, d)
    if not detected["found"]:
        raise ValueError(detected["reason"])
    points = detected["points"]
    pose_mm, rms = core.board_pose(points, intr)
    distance = board.printed_center_distance(intr)
    ids = detected["point_ids"]
    common = {
        "version": VERSION,
        "source": "synthetic" if setup["synthetic"] else "real",
        "calibration_id": setup["setup_id"],
        "camera": "top",
        "camera_id": camera_id(intr),
        "image_wh": list(wh),
        "fourcc": intr["fourcc"],
    }
    source_hash = core.digest(root / "top_intrinsics.yaml")
    camera = {
        **common,
        "model": "opencv_pinhole",
        "pixel_space": "raw",
        "K": k.tolist(),
        "D": d.tolist(),
        "source_sha256": source_hash,
    }
    pose = {
        **common,
        "board_id": setup["board_id"],
        "board_sha256": setup["board_sha256"],
        "origin": board.GEOMETRY["origin"],
        "axes": board.GEOMETRY["axes"],
        "printed_center_distance_mm": distance,
        "length_unit": "m",
        "T_camera_board": _metres(pose_mm).tolist(),
        "rms_px": rms,
        "image": str(image_path.resolve().relative_to(root.resolve())),
        "image_sha256": meta["image_sha256"],
        "intrinsics_sha256": source_hash,
        "observed_uv_px": dict(zip(ids, points.tolist(), strict=True)),
        "board_points_mm": dict(zip(ids, board.board_points(distance).tolist(), strict=True)),
        "physical_accuracy_verified": False,
        "status": "board_pose_only_not_robot_base",
    }
    return camera, pose, _base(root, pose, common) if with_base else None


def _validation(root: Path, out: Path, camera: TopCalibration) -> None:
    """Recompute physical checks without writing to the source round, then compare team projections."""
    setup = core.read_yaml(root / "setup.yaml")
    rows, summary = workflow.evaluate_validation(root)
    if not summary["passed"]:
        raise ValueError("独立点误差加测量不确定度超过 5 mm，不能导出验收包")
    if (
        summary["synthetic"] != (camera.intrinsics.source == "synthetic")
        or setup["setup_id"] != camera.intrinsics.calibration_id
    ):
        raise ValueError("验收轮次或数据来源不一致")
    path = out / "validation.csv"
    repeats: dict[tuple[str, str], int] = {}
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "calibration_id",
                "height_group",
                "point_id",
                "repeat",
                "plane_height_above_table_mm",
                "reference_method",
                "reference_x_mm",
                "reference_y_mm",
                "reference_z_mm",
                "u_px",
                "v_px",
                "vision_x_mm",
                "vision_y_mm",
                "vision_z_from_plane_mm",
                "probe_x_mm",
                "probe_y_mm",
                "probe_z_mm",
                "tool_offset_id",
                "approach_direction",
                "t_image_available_ns",
                "t_state_ns",
                "notes",
                "image_width",
                "image_height",
                "reference_uncertainty_mm",
                "error_bound_mm",
                "region",
                "image",
                "source",
            ]
        )
        for row in rows:
            group = {"block_top": "cube_top", "box_rim": "box_opening"}[row["surface"]]
            key = (group, row["point_id"])
            repeats[key] = repeats.get(key, 0) + 1
            writer.writerow(
                [
                    setup["setup_id"],
                    *key,
                    repeats[key],
                    setup[row["surface"] + "_height_mm"],
                    row["measurement_source"],
                    row["true_x_mm"],
                    row["true_y_mm"],
                    row["true_z_mm"],
                    row["u_px"],
                    row["v_px"],
                    row["pred_x_mm"],
                    row["pred_y_mm"],
                    row["pred_z_mm"],
                    # Probe and timing fields stay empty until independently measured.
                    *([""] * 8),
                    *camera.intrinsics.image_wh,
                    row["reference_uncertainty_mm"],
                    row["error_bound_mm"],
                    row["region"],
                    row["image"],
                    camera.intrinsics.source,
                ]
            )
    report = validate_points(camera, path, image_wh=camera.intrinsics.image_wh)
    for expected, actual in zip(rows, report["rows"], strict=True):
        bound = actual["errors"][REFERENCE]["xy_mm"] + float(expected["reference_uncertainty_mm"])
        xyz = [expected[f"pred_{axis}_mm"] for axis in "xyz"]
        if bound > 5 or not np.allclose(actual["vision_base_mm"], xyz, atol=0.01, rtol=0):
            raise ValueError("团队接口复验未通过或定位结果与 C01 不一致")
    summary["physical_accuracy_verified"] = not summary["synthetic"]
    summary["team_projection_checked"] = True
    core.write_yaml(out / "validation_summary.yaml", summary)


def export(
    directory: Path,
    camera: Record,
    pose: Record,
    base: Record | None,
    *,
    validation_root: Path | None = None,
    native_size: bool = False,
) -> None:
    """Publish only a complete, checked snapshot to a new directory outside Git."""
    if validation_root is not None and base is None:
        raise ValueError("验收交接必须包含主摄到底座外参")
    wh = image_size(camera["image_wh"])
    if wh != IMAGE_WH and not native_size:
        raise ValueError(
            "团队 main V1 只读取 640×480。高清原图须由支持 --native-size 的版本交接，不可缩放或改写尺寸"
        )
    for part in (pose, base):
        if part is None:
            continue
        if any(
            part.get(key) != camera[key]
            for key in ("version", "source", "calibration_id", "camera", "camera_id", "image_wh", "fourcc")
        ):
            raise ValueError("导出文件机位、批次、来源或原始模式不一致")
    if camera["source_sha256"] != pose["intrinsics_sha256"] or (
        base is not None and base["image_sha256"] != pose["image_sha256"]
    ):
        raise ValueError("板位姿和导出模型来自不同原图或内参")
    directory = directory.resolve()
    if directory.exists() or any((parent / ".git").exists() for parent in directory.parents):
        raise ValueError("交接目录须为 Git 以外的全新目录，禁止覆盖")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        out = Path(tmp) / "handoff"
        core.write_yaml(out / "top_intrinsics.yaml", camera)
        core.write_yaml(out / "T_camera_board.yaml", pose)
        if base is not None:
            core.write_yaml(out / "top_to_base.yaml", base)
            model = TopCalibration.load(out)
            if validation_root is not None:
                if (
                    core.digest(validation_root / "top_intrinsics.yaml") != camera["source_sha256"]
                    or core.digest(validation_root / "base_points.csv") != base["base_points_sha256"]
                ):
                    raise ValueError("交接源已变化，请重新复核")
                _validation(validation_root, out, model)
        else:
            with (out / "board_pairs_template.csv").open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    [
                        "source",
                        "calibration_id",
                        "board_id",
                        "point_id",
                        "board_x_mm",
                        "board_y_mm",
                        "board_z_mm",
                        "base_x_mm",
                        "base_y_mm",
                        "base_z_mm",
                        "u_px",
                        "v_px",
                    ]
                )
                for name, xyz in pose["board_points_mm"].items():
                    writer.writerow(
                        [
                            pose["source"],
                            pose["calibration_id"],
                            pose["board_id"],
                            name,
                            *xyz,
                            "",
                            "",
                            "",
                            *pose["observed_uv_px"][name],
                        ]
                    )
        out.rename(directory)


def main() -> None:
    parser = argparse.ArgumentParser(description="离线复核 C01 原图并交接，默认只查看，不采图或控制机械臂")
    parser.add_argument("--root", type=Path, required=True, help="单次标定目录")
    parser.add_argument("--image", type=Path, required=True, help="本轮外参原图，路径相对于本轮目录")
    parser.add_argument(
        "--with-base", action="store_true", help="复核已求解的基座外参，须有可信的基座点和独立桌面实测"
    )
    parser.add_argument(
        "--with-validation", action="store_true", help="包含底座外参并复算两个高度的独立点，须指定 --out"
    )
    parser.add_argument("--out", type=Path, help="可选，写入 Git 之外的全新交接目录")
    parser.add_argument(
        "--native-size", action="store_true", help="明确使用本分支原图尺寸扩展，原版 main V1 只支持 640×480"
    )
    args = parser.parse_args()
    if args.with_validation and not args.out:
        parser.error("--with-validation 必须指定 --out")
    try:
        root = args.root.expanduser().resolve()
        camera, pose, base = replay(root, root / args.image, with_base=args.with_base or args.with_validation)
        if args.out:
            export(
                args.out.expanduser(),
                camera,
                pose,
                base,
                validation_root=root if args.with_validation else None,
                native_size=args.native_size,
            )
        w, h = camera["image_wh"]
        print(f"{camera['source']}  {camera['camera_id']}  {w}×{h}  {camera['fourcc']}  ID7  五圆 5/5")
        print(f"圆心距 {pose['printed_center_distance_mm']:g} mm   重投影 RMS {pose['rms_px']:.3f} px")
        for name, (u, v) in pose["observed_uv_px"].items():
            x, y, _ = pose["board_points_mm"][name]
            print(f"{name}  原图 ({u:8.3f}, {v:8.3f}) px   板面 ({x:7.3f}, {y:7.3f}) mm")
        if base is None:
            print("仅复核板到主摄。尚未核验基座 XYZ 和台面，不能用于抓取。")
        elif args.with_validation:
            print(
                "合成数据复核通过，不能作为实测。"
                if camera["source"] == "synthetic"
                else "本轮独立点在两套程序中均通过 5 mm 检查，请核对实测来源和适用范围。"
            )
        else:
            print("团队与 C01 的主摄到底座矩阵一致，仍需独立实测验收。")
        if args.out:
            if (w, h) != IMAGE_WH:
                print("原图尺寸扩展交接。接收端须支持 --image-wh，不能用于仅支持 640×480 的原版读取器。")
            print("已保存", args.out)
    except (OSError, ValueError, KeyError, TypeError, cv2.error, yaml.YAMLError) as exc:
        parser.exit(2, f"未完成：{exc}\n")


if __name__ == "__main__":
    main()
