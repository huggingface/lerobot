"""C01 optical calibration, no robot bus or robot coordinates. All lengths in mm."""

import argparse
import sys
from contextlib import contextmanager

import cv2
import numpy as np

from . import board, cameras, capture, core, rounds

ROOT = core.DEFAULT_ROOT.parents[2]


def need(cond, msg):
    if not cond:
        raise ValueError(msg)


def calibration(role, number):
    parent = ROOT / "图片"
    folder = rounds.select_round(parent if role == "top" else parent / "腕摄", number)
    setup = core.read_yaml(folder / "setup.yaml")
    path = folder / f"{role}_intrinsics.yaml"
    intr = core.read_yaml(path)
    need(not setup["synthetic"] and core.camera_role(setup) == role, "请使用对应机位的真实采集轮")
    need(intr.get("status") == "calibrated_unvalidated", f"本轮还没有有效内参。先执行 {role} fit")
    need(core.digest(board.BOARD_PATH) == setup["board_sha256"], "标定板版本有变化")
    capture.check_profile(dict(setup, camera_identity=intr["camera_identity"]), intr)
    return folder, setup, intr, core.digest(path)


@contextmanager
def stream(setup, intr):
    capture.require_live_size(setup["image_size"])
    device = setup["camera_device"]
    role = setup["camera_role"]
    need(
        cameras.local_camera_paths(ROOT / "data/calibration/camera_ports.yaml").get(role) == device,
        "端口映射有变化，请先核实实物相机和本轮配置",
    )
    ident = cameras.identity(device)
    cameras.require_unambiguous_path(device, ident)
    capture.check_profile(dict(setup, camera_identity=ident), intr)
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    try:
        need(cap.isOpened(), "相机未打开，先关闭其他预览")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*setup["fourcc"]))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, setup["image_size"][0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, setup["image_size"][1])
        cap.set(cv2.CAP_PROP_FPS, setup["fps"])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fmt = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode()
        need(fmt == setup["fourcc"], "图像格式与内参不符")

        def read():
            ok, im = cap.read()
            need(ok and im is not None and list(im.shape[1::-1]) == setup["image_size"], "断流或图像尺寸改变")
            return im

        for _ in range(14):
            read()
        yield read, ident
    finally:
        cap.release()


def detect(im, intr):
    d = board.detect_board(im, np.array(intr["camera_matrix"]), np.array(intr["distortion_coefficients"]))
    need(d["found"], d.get("reason", "请露出完整五圆与 ID7"))
    need(list(d["point_ids"]) == board.GEOMETRY["point_ids"], "点序不一致")
    return d


def solve(d, intr):
    t, rms = core.board_pose(d["points"], intr)
    back = np.linalg.inv(t)
    need(back[2, 3] > 0, "板正面朝向异常，检查打印朝向及 ID7")
    return {
        "T_camera_from_board": t.tolist(),
        "T_board_from_camera": back.tolist(),
        "rms_px": float(rms),
        "observed_uv_px": dict(zip(d["point_ids"], np.asarray(d["points"]).tolist(), strict=True)),
        "board_points_mm": dict(
            zip(d["point_ids"], board.board_points(board.printed_center_distance(intr)).tolist(), strict=True)
        ),
    }


def ray(uv, intr, pose, h):
    uv = core.numeric(uv, (2,))
    need(np.all(uv >= 0) and np.all(uv < np.array(intr["image_size"])), "像素超出图像")
    k, dist = np.array(intr["camera_matrix"]), np.array(intr["distortion_coefficients"])
    xy = cv2.undistortPoints(uv.reshape(1, 1, 2), k, dist).reshape(2)
    t = core.numeric(pose["T_board_from_camera"], (4, 4))
    axis = t[:3, :3] @ np.r_[xy, 1.0]
    need(np.isfinite(h) and abs(axis[2]) > 1e-7, "高度无效或视线平行于平面")
    lam = (h - t[2, 3]) / axis[2]
    need(lam > 0, "求交点在相机后方")
    return t[:3, 3] + lam * axis


def choose(frames):
    need(len(frames) >= 8, f"仅 {len(frames)}/12 帧检测完整，检查五圆、方向码、清晰度和遮挡")
    uv = np.stack([r[2]["points"] for r in frames])
    diff = np.linalg.norm(uv - np.median(uv, axis=0), axis=2).max(axis=1)
    need(diff.max() <= 2, f"板或相机未停稳，最大波动 {diff.max():.3f} px，重新拍摄")
    return frames[int(np.argmin(diff))], float(diff.max())


def pose_capture(role, number):
    root, setup, intr, digest = calibration(role, number)
    hits = []
    with stream(setup, intr) as (read, ident):
        for _ in range(12):
            im = read()
            stamp = core.stamp()
            try:
                d = detect(im, intr)
            except ValueError:
                continue
            hits.append((stamp, im, d))
    (stamp, im, d), dev = choose(hits)
    pose = solve(d, intr)
    where = core.image_directory(root, "extrinsics") if role == "top" else root / "腕摄板位姿"
    where.mkdir(exist_ok=True)
    file = capture.next_capture_path(where)
    capture.save_png(file, im)
    meta = {
        k: setup[k]
        for k in (
            "image_size",
            "camera_role",
            "fourcc",
            "setup_id",
            "board_sha256",
            "printed_center_distance_mm",
            "synthetic",
        )
    }
    meta.update(
        camera_identity=ident,
        capture_id=file.stem,
        captured_at=stamp,
        image_sha256=core.digest(file),
        purpose="extrinsics" if role == "top" else "wrist_board_snapshot",
    )
    core.write_yaml(file.with_suffix(".yaml"), meta)
    stored, record = capture.image_record(root, file)
    capture.check_profile(record, intr)
    check = detect(stored, intr)
    need(np.allclose(d["points"], check["points"], atol=0.1), "原图复核失败")
    report = root / "reports" / ("board-" + stamp)
    report.mkdir(parents=True)
    capture.save_png(report / "detection.png", board.draw_detection(stored, check))
    pose.update(
        status="board_pose_only_not_robot_base",
        camera_role=role,
        setup_id=setup["setup_id"],
        units="mm",
        origin="Q03",
        axes=board.GEOMETRY["axes"],
        printed_center_distance_mm=board.printed_center_distance(intr),
        source_image=str(file.relative_to(root)),
        source_hash=meta["image_sha256"],
        K_sha256=digest,
        detected_frame_count=len(hits),
        max_deviation_from_median_px=dev,
        physical_accuracy_verified=False,
        static_only_at_capture=(role == "wrist"),
    )
    path = root / "top_to_board.yaml" if role == "top" else report / "wrist_to_board_snapshot.yaml"
    core.write_yaml(path, pose, archive=True)
    print(f"{len(hits)}/12 帧识别成功，波动 {dev:.3f} px，重投影 RMS {pose['rms_px']:.3f} px")
    print(file, path, report / "detection.png", sep="\n")
    print("基准为板中心 Q03。腕摄位姿仅对应拍摄瞬间，未生成基座或手眼参数。")


def point(number, u, v, h):
    root, setup, intr, digest = calibration("top", number)
    pose = core.read_yaml(root / "top_to_board.yaml")
    need(
        pose["setup_id"] == setup["setup_id"]
        and pose["K_sha256"] == digest
        and core.digest(root / pose["source_image"]) == pose["source_hash"],
        "参考图或内参已更换，请重拍",
    )
    need(
        pose.get("status") == "board_pose_only_not_robot_base"
        and pose.get("units") == "mm"
        and pose.get("camera_role") == "top",
        "需要本轮毫米制的主摄到板位姿",
    )
    xyz = ray([u, v], intr, pose, h)
    print("板坐标 (mm)，相对 Q03，未独立验收", np.round(xyz, 3))
    hull = cv2.convexHull(np.array(list(pose["observed_uv_px"].values()), np.float32))
    if cv2.pointPolygonTest(hull, (float(u), float(v)), False) < 0:
        print("该像素在五圆包围区域外，需用独立实测点验证。")


def ref_pixels(points, size):
    a = core.numeric(points, (3, 2))
    need(np.all(a >= 0) and np.all(a < np.asarray(size)), "对准像素超出范围")
    center = np.median(a, axis=0)
    spread = np.max(np.linalg.norm(a[:, None] - a[None, :], axis=2))
    return center, float(spread)


def corner_center(points, intr):
    """Undistort before intersecting the two projected diagonals of a rectangle."""
    uv = core.numeric(points, (4, 2))
    need(np.all(uv >= 0) and np.all(uv < np.asarray(intr["image_size"])), "角点超出画面")
    k = np.array(intr["camera_matrix"], dtype=float)
    dist = np.array(intr["distortion_coefficients"], dtype=float)
    xy = cv2.undistortPoints(uv.reshape(-1, 1, 2), k, dist).reshape(-1, 2)
    need(
        cv2.isContourConvex(xy.astype("float32"))
        and np.min(np.linalg.norm(uv - np.roll(uv, 1, axis=0), axis=1)) > 5,
        "按边缘顺序点击四角，避免重复、交叉或过小的目标",
    )
    a, b, c, d = np.c_[xy, np.ones(4)]
    cross = np.cross(np.cross(a, c), np.cross(b, d))
    need(abs(cross[2]) > 1e-10, "对角线退化")
    center = cv2.projectPoints((cross / cross[2]).reshape(1, 3), np.zeros(3), np.zeros(3), k, dist)[
        0
    ].reshape(2)
    need(np.all(center >= 0) and np.all(center < np.asarray(intr["image_size"])), "中心超出画面")
    return center.tolist()


def wrist(action, number, target, corners=False):
    root, setup, intr, digest = calibration("wrist", number)
    path = root / ("wrist_aim_" + target + ".yaml")
    size = setup["image_size"]
    samples = []
    if action == "aim":
        ref = core.read_yaml(path)
        need(
            ref["setup_id"] == setup["setup_id"] and ref["K_sha256"] == digest and ref["target"] == target,
            "腕摄参数或目标不匹配，请重做对准",
        )
        center, spread = ref_pixels(ref["reference_uv_px"], size)
        need(
            ref.get("status") == "pixel_reference_only_unvalidated"
            and ref.get("image_size") == size
            and ref.get("camera_identity", {}).get("selected_path") == setup["camera_device"],
            "请复核腕摄机位和参考图",
        )
        print("复现观察条件", ref["condition"], "三次参考像素最大间距", round(spread, 2), "px")
        if input("确认工作间隙、开度、安装和相对姿态相同，回车继续，其他键退出 > ").strip():
            return
    else:
        print("仅做图像对准。先用夹具或独立标记确认夹持中心正对目标。")
        print("同一工作间隙、姿态和开度，独立重新对准三次。看不见标记或无法确认中心就退出。")
        condition = input(
            "记录腕摄到夹爪的安装测量、工作间隙、开度和姿态（注明单位及测量基准，回车取消）> "
        ).strip()
        if not condition:
            return
    if hasattr(cv2, "currentUIFramework") and not cv2.currentUIFramework():
        raise ValueError("腕摄点选需要图形环境和带 GUI 的 OpenCV")
    window = "C01 wrist | SPACE freeze | click target | S confirm | R retry | Q exit"
    limit = 4 if corners else 1
    print("按矩形边缘顺序点四个角，顺逆时针均可，勿点不同高度的角。" if corners else "点击目标中心。")
    selected = []

    def click(event, xp, yp, flags, data):
        if event == cv2.EVENT_LBUTTONDOWN and frozen is not None and len(selected) < limit:
            selected.append([xp, yp])

    frozen = None
    try:
        with stream(setup, intr) as (read, ident):
            cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(window, click)
            while True:
                im = read()
                display = im.copy() if frozen is None else frozen.copy()
                if action == "aim":
                    cv2.drawMarker(
                        display,
                        tuple(np.rint(center).astype(int).tolist()),
                        (0, 240, 255),
                        cv2.MARKER_CROSS,
                        35,
                        2,
                    )
                txt = (
                    "SPACE freeze / Q exit"
                    if frozen is None
                    else "Click center / S confirm / R retry / Q exit"
                )
                picked = None
                if frozen is not None:
                    if corners:
                        txt = f"Corners {len(selected)}/4 in order | R retry | S save"
                    for pos in selected:
                        cv2.circle(display, tuple(pos), 3, (0, 230, 0), -1)
                    if len(selected) == limit:
                        try:
                            picked = corner_center(selected, intr) if corners else selected[0]
                        except ValueError:
                            txt = "Invalid corners | R retry"
                        if picked is not None:
                            cv2.drawMarker(
                                display,
                                tuple(np.rint(picked).astype(int).tolist()),
                                (0, 0, 255),
                                cv2.MARKER_CROSS,
                                17,
                                1,
                            )
                            if action == "aim":
                                dx, dy = np.asarray(picked) - center
                                txt = f"target - aim   dx {dx:+.1f} dy {dy:+.1f} px   R live"
                            else:
                                txt = "S save / R retry / Q exit"
                cv2.putText(display, txt, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 80), 2)
                cv2.imshow(window, display)
                key = cv2.waitKey(15) & 255
                if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    return
                if key == ord("r"):
                    frozen = None
                    selected.clear()
                if key == 32 and frozen is None:
                    frozen = im.copy()
                    selected.clear()
                if key == ord("s") and action == "mark" and picked is not None:
                    samples.append((picked, frozen, selected.copy()))
                    print("已选", len(samples), "/3", picked, "请独立重新对准后再冻结。", flush=True)
                    frozen = None
                    selected.clear()
                    if len(samples) == 3:
                        break
    finally:
        cv2.destroyAllWindows()
    uv = [p for p, im, _ in samples]
    center, spread = ref_pixels(uv, size)
    where = root / "腕摄对准" / (target + "-" + core.stamp())
    where.mkdir(parents=True)
    hashes = {}
    for i, (_, im, _) in enumerate(samples, 1):
        f = where / f"ref{i}.png"
        capture.save_png(f, im)
        hashes[str(f.relative_to(root))] = core.digest(f)
    record = {
        "status": "pixel_reference_only_unvalidated",
        "setup_id": setup["setup_id"],
        "selection": "rectangle" if corners else "center",
        "clicks_px": [v[2] for v in samples],
        "target": target,
        "condition": condition,
        "image_size": size,
        "K_sha256": digest,
        "camera_identity": ident,
        "reference_uv_px": uv,
        "aim_uv_px": center.tolist(),
        "max_pair_distance_px": spread,
        "source_images": hashes,
        "physical_accuracy_verified": False,
    }
    core.write_yaml(where / "reference.yaml", record)
    print("三次参考", uv, "像素中位数", center, "最大两两差", round(spread, 2), "px")
    if input("核对三次结果，输入 y 启用此预览参考，其他键只保留记录 > ").strip().lower() == "y":
        core.write_yaml(path, record, archive=True)
        print(path, "仅供同一观察条件下的像素对准，不输出深度或抓取指令。")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    for cmd in ("top-pose", "wrist-pose", "point", "mark", "aim"):
        p = sub.add_parser(cmd)
        p.add_argument("--round", type=int, required=True)
        if cmd == "point":
            p.add_argument("u", type=float)
            p.add_argument("v", type=float)
            p.add_argument("--height", type=float, required=True, help="相对标定板印刷面高度，mm")
        elif cmd in ("mark", "aim"):
            p.add_argument("target", choices=["block", "box"])
            p.add_argument("--corners", action="store_true", help="依次点同一矩形的四角，计算对角线交点")
    a = ap.parse_args()
    if a.action == "point":
        point(a.round, a.u, a.v, a.height)
    elif a.action in ("mark", "aim"):
        wrist(a.action, a.round, a.target, a.corners)
    else:
        pose_capture(a.action.split("-")[0], a.round)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, KeyError, OSError, cv2.error, EOFError, KeyboardInterrupt) as error:
        sys.exit("未完成。" + str(error))
