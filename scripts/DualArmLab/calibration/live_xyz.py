"""Read-only live block/rim diagnostics. No robot driver or motion output."""

import argparse
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from ..geometry import transform
from . import capture, core, positions, quick_view, visual


def locate_rim(gray: np.ndarray, detector) -> np.ndarray | None:
    """Propose the four lip edges from opposite line pairs for this tray at VGA scale."""
    found = detector.detect(gray)[0]
    if found is None:
        return None
    lines = found.reshape(-1, 2, 2).astype(float)
    length = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    keep = np.flatnonzero((length >= 28) & (length < 167))
    segments = lines[keep]
    lengths = length[keep]
    if len(segments) < 4:
        return None
    directions = (segments[:, 1] - segments[:, 0]) / lengths[:, None]
    mid = segments.mean(axis=1)
    normals = np.column_stack([-directions[:, 1], directions[:, 0]])
    straight = np.column_stack([normals, -np.sum(normals * mid, axis=1)])
    parallel = np.triu(np.abs(directions @ directions.T) > 0.994, 1)
    pairs = []
    for a, b in zip(*np.where(parallel), strict=True):
        delta = mid[b] - mid[a]
        if (
            84 < abs(delta @ normals[a]) < 172
            and abs(delta @ directions[a]) < 91
            and lengths[a] + lengths[b] > 81
        ):
            pairs.append((a, b))
    best = None
    best_cost = 1e9
    for idx, (a, b) in enumerate(pairs):
        for c, d in pairs[idx + 1 :]:
            if abs(directions[a] @ directions[c]) > 0.21:
                continue
            ids = [a, c, b, d]
            edges = straight[ids]
            points = np.cross(np.roll(edges, 1, axis=0), edges)
            quad = points[:, :2] / points[:, 2, None]
            if (quad < 2).any() or (quad >= [638, 478]).any():
                continue
            nxt = np.roll(quad, -1, axis=0)
            widths = np.linalg.norm(nxt - quad, axis=1)
            sides = np.sort((widths[:2] + widths[2:]) / 2)
            if not (88 < sides[0] < 133 and 119 < sides[1] < 169):
                continue
            if np.max(abs(widths[:2] - widths[2:])) > 20:
                continue
            coverage = lengths[ids] / widths
            offset = np.linalg.norm(mid[ids] - (quad + nxt) / 2, axis=1) / widths
            if (offset + coverage / 2 > 0.56).any() or coverage.sum() < 1.5:
                continue
            cost = np.linalg.norm((sides - [114, 146]) / [13, 15]) + offset.sum() - 0.75 * coverage.sum()
            if cost < best_cost:
                best_cost = cost
                best = quad
    return best


def load_model(number: int, diagnostic: Path):
    folder, cfg, intr, digest = visual.calibration("top", number)
    pose = positions.load_pose(folder, cfg, digest)
    meta = core.read_yaml(diagnostic)
    visual.need(
        meta.get("status") == "diagnostic_only"
        and meta.get("allowed_for_motion") is False
        and meta["length_unit"] == "m"
        and meta["base_frame"] == "base_link"
        and meta["top_intrinsics_sha256"] == digest
        and meta["top_pose_sha256"] == core.digest(folder / "top_to_board.yaml"),
        "本轮主摄或位姿已变，请重新测量",
    )
    matrix = transform(meta["T_base_board"], "T_base_board")
    cb = core.numeric(pose["T_camera_from_board"], (4, 4)).copy()
    cb[:3, 3] /= 1000
    visual.need(
        np.allclose(transform(meta["T_base_camera"], "T_base_camera") @ cb, matrix, atol=1e-7),
        "主摄与基座矩阵不一致",
    )
    heights = (cfg["block_top_height_mm"], cfg["box_rim_height_mm"])
    return folder, cfg, Tracker(intr, pose, matrix, heights, core.digest(diagnostic))


def distances(cube: dict, rim: dict) -> dict:
    delta = np.subtract(rim["estimated_base_mm"], cube["estimated_base_mm"])
    planar = np.subtract(rim["board_mm"], cube["board_mm"])
    return {
        "table_mm": float(np.linalg.norm(planar[:2])),
        "base_xy_mm": float(np.linalg.norm(delta[:2])),
        "space_mm": float(np.linalg.norm(delta)),
        "base_delta_mm": delta.tolist(),
    }


class Tracker:
    def __init__(self, intr: dict, pose: dict, matrix: np.ndarray, heights: tuple, source: str):
        self.intr, self.pose, self.matrix = intr, pose, matrix
        self.heights = heights
        self.source = source
        self.detector = cv.createLineSegmentDetector(cv.LSD_REFINE_STD)
        self.guide = None

    def analyze(self, frame: np.ndarray):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        rim = positions.find_rim(gray, self.guide, self.detector) if self.guide is not None else None
        if rim is None:
            proposal = locate_rim(gray, self.detector)
            if proposal is not None:
                rim = positions.find_rim(gray, proposal, self.detector)
        result = {
            "status": "diagnostic_only",
            "allowed_for_motion": False,
            "physical_accuracy_verified": False,
            "diagnostic_sha256": self.source,
            "base_frame": "base_link",
            "unit": "mm",
            "cube": None,
            "rim": None,
            "distances": None,
        }
        if rim is None:
            return result, None, []
        self.guide = rim.copy()
        candidates = positions.blocks(gray, rim)
        for key, poly, h in zip(
            ("cube", "rim"), (candidates[0] if len(candidates) == 1 else None, rim), self.heights, strict=True
        ):
            if poly is not None:
                uv = visual.corner_center(poly, self.intr)
                result[key] = quick_view.project(uv, h, self.intr, self.pose, self.matrix)
                result[key]["corners_px"] = poly.tolist()
        if result["cube"] is not None:
            result["distances"] = distances(result["cube"], result["rim"])
        return result, rim, candidates


BG = "#0a1422"
PANEL = "#15253a"
TEXT = "#eff6ff"
SUB = "#a9bfd7"
GREEN = "#45ebc6"
BLUE = "#69bdff"
AMBER = "#ffd27a"


class LiveView:
    def __init__(self, win, read, tracker: Tracker, folder: Path, probe: bool = False):
        import tkinter as tk

        self.win, self.read, self.tracker = win, read, tracker
        self.directory = folder / "物体采图" / ("实时基座坐标-" + core.stamp())
        self.frame = self.result = None
        self.last_time = 0.0
        self.probe = probe
        self.scores = []
        self.stats_start = time.monotonic()
        self.fps_count = 0
        self.seq = 0
        self.state = None
        self.hold_until = 0.0
        win.title("DualArmLab    ·    C01 实时基座坐标    |    主摄")
        win.configure(bg=BG)
        win.protocol("WM_DELETE_WINDOW", win.quit)
        sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
        scale = min(1.72, (sw - 456) / 640, (sh - 210) / 480)
        self.w, self.h = round(640 * scale), round(480 * scale)
        self.scale = np.array([self.w / 640, self.h / 480])
        self.small = sh < 890

        def label(parent, text, size=11, fg=TEXT, bold=False, anchor="w"):
            return tk.Label(
                parent,
                text=text,
                bg=parent["bg"],
                fg=fg,
                anchor=anchor,
                justify="left",
                font=("Noto Sans CJK SC", size - int(self.small), "bold" if bold else "normal"),
            )

        header = tk.Frame(win, bg=BG)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=17, pady=12)
        label(header, "C01    /    实时基座坐标", 16, TEXT, True).pack(side="left")
        self.live = label(header, "●   正在读取主摄", 11, SUB)
        self.live.pack(side="left", padx=25)
        label(header, "临时外参    ·    仅供观察    ·    不控制机械臂", 11, AMBER, True).pack(side="right")
        self.canvas = tk.Canvas(win, width=self.w, height=self.h, bg=PANEL, highlightthickness=0)
        self.canvas.grid(row=1, column=0, padx=(16, 12), sticky="n")
        self.image_id = self.canvas.create_image(0, 0, anchor="nw")
        side = tk.Frame(win, bg=BG, width=385)
        side.grid(row=1, column=1, padx=(0, 16), sticky="nsew")
        self.rows = {}
        pad = 5 if self.small else 11

        def card():
            frame = tk.Frame(side, bg=PANEL, padx=15, pady=pad)
            frame.pack(fill="both", expand=True, pady=(0, 7))
            return frame

        for name, key, color, height in zip(
            ("方块顶面", "盒口中心"), ("cube", "rim"), (GREEN, BLUE), tracker.heights, strict=True
        ):
            c = card()
            line = tk.Frame(c, bg=PANEL)
            line.pack(fill="x")
            label(line, "●  " + name, 13, color, True).pack(side="left")
            label(line, f"预设高度  {height:g} mm", 10, SUB).pack(side="right")
            grid = tk.Frame(c, bg=PANEL)
            grid.pack(fill="x", pady=pad // 2)
            numbers = []
            for i, axis in enumerate("XYZ"):
                grid.columnconfigure(i, weight=1, uniform="axis")
                label(grid, axis + "  / mm", 10, SUB).grid(row=0, column=i, sticky="w")
                value = label(grid, "—", 16, TEXT, True)
                value.grid(row=1, column=i, sticky="w")
                numbers.append(value)
            pixel = label(c, "等待识别", 10, color)
            pixel.pack(fill="x")
            self.rows[key] = (numbers, pixel)
        c = card()
        label(c, "两中心的距离   /   mm", 12, TEXT, True).pack(fill="x")
        self.metrics = {}
        for key, name in [("table_mm", "桌面投影"), ("base_xy_mm", "基座 XY"), ("space_mm", "三维直线")]:
            line = tk.Frame(c, bg=PANEL)
            line.pack(fill="x", pady=1)
            label(line, name, 11, SUB).pack(side="left")
            val = label(
                line, "—", 16 if key == "table_mm" else 13, AMBER if key == "table_mm" else TEXT, True
            )
            val.pack(side="right")
            self.metrics[key] = val
        self.delta = label(c, "方块 → 盒口    ΔXYZ   —", 10, SUB)
        self.delta.pack(fill="x", pady=3)
        tilt = np.rad2deg(np.arccos(np.clip(tracker.matrix[2, 2], -1, 1)))
        label(side, f"板面相对基座 XY 估计倾角 {tilt:.1f}°\n相机或底座移动后须重测外参", 10, AMBER).pack(
            fill="x"
        )
        foot = tk.Frame(win, bg=BG)
        foot.grid(row=2, column=0, columnspan=2, padx=16, pady=12, sticky="ew")
        self.hint = label(foot, "正在识别盒口和盒外方块…", 11, SUB)
        self.hint.pack(side="left", fill="x", expand=True)
        for name, cmd, shade in [
            ("退出  Q", win.quit, PANEL),
            ("重新识别  R", self.reset, PANEL),
            ("保存本帧  S", self.save, "#087463"),
        ]:
            btn = tk.Button(
                foot,
                text=name,
                command=cmd,
                bg=shade,
                fg=TEXT,
                activebackground="#365877",
                activeforeground=TEXT,
                relief="flat",
                bd=0,
                font=("Noto Sans CJK SC", 11, "bold"),
                padx=14,
                pady=7,
            )
            btn.pack(side="right", padx=(7, 0))
            if cmd == self.save:
                self.save_btn = btn
                self.save_btn.config(state="disabled")
        for key, action in [("q", win.quit), ("Escape", win.quit), ("s", self.save), ("r", self.reset)]:
            win.bind("<Key-" + key + ">", lambda _, fn=action: fn())
        print("本次记录目录", self.directory, flush=True)

    def reset(self):
        self.tracker.guide = None
        self.result = None
        self.hold_until = 0.0
        self.save_btn.config(state="disabled")

    def save(self):
        if not self.result or not self.result["distances"] or time.monotonic() - self.last_time > 0.6:
            self.win.bell()
            return
        stamp = core.stamp()
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / (stamp + ".png")
        try:
            capture.save_png(path, self.frame)
            core.write_yaml(
                path.with_suffix(".yaml"),
                dict(
                    self.result,
                    image=path.name,
                    image_sha256=core.digest(path),
                    captured_at=self.capture_time,
                ),
            )
        except OSError as exc:
            self.hint.config(text=f"未保存   {exc}", fg=AMBER)
        else:
            self.hint.config(text=f"已保存原图和坐标    {stamp}", fg=GREEN)
            print("已保存", path, flush=True)
        self.hold_until = time.monotonic() + 2.5

    def draw(self, frame: np.ndarray, result: dict, candidates: list) -> None:
        import tkinter as tk

        view = cv.resize(frame, (self.w, self.h), interpolation=cv.INTER_LINEAR)
        self.photo = tk.PhotoImage(data=cv.imencode(".ppm", view)[1].tobytes(), format="PPM")
        c = self.canvas
        c.itemconfig(self.image_id, image=self.photo)
        c.delete("overlay")
        ds = result["distances"]
        if ds:
            start, end = (np.array(result[k]["pixel"]) * self.scale for k in ("cube", "rim"))
            mid = (start + end) * 0.5
            c.create_line(*start, *end, width=3, fill=BG, dash=(8, 4), tags="overlay")
            x, y = mid
            c.create_rectangle(x - 50, y - 13, x + 50, y + 13, fill=BG, outline="", tags="overlay")
            c.create_text(
                x, y, text=f"{ds['table_mm']:.1f} mm", fill=AMBER, font=("Sans", 10, "bold"), tags="overlay"
            )
        if len(candidates) > 1:
            for quad in candidates:
                c.create_polygon(
                    *(quad * self.scale).ravel(), fill="", outline=AMBER, width=2, tags="overlay"
                )
        for key, color, caption in [("cube", GREEN, "方块"), ("rim", BLUE, "盒口")]:
            item = result[key]
            values, pixel = self.rows[key]
            for i, widget in enumerate(values):
                widget.config(text=f"{item['estimated_base_mm'][i]:.1f}" if item else "—")
            if not item:
                pixel.config(
                    text="多个候选，未选定" if key == "cube" and len(candidates) > 1 else "等待识别", fg=AMBER
                )
                continue
            u, v = item["pixel"]
            pixel.config(text=f"中心像素    ( {u:.1f} ,  {v:.1f} )", fg=color)
            poly = np.array(item["corners_px"]) * self.scale
            x, y = np.array(item["pixel"]) * self.scale
            for stroke, thickness in [(BG, 4), (color, 2)]:
                c.create_polygon(*poly.ravel(), fill="", outline=stroke, width=thickness, tags="overlay")
            c.create_oval(x - 6, y - 6, x + 6, y + 6, outline=BG, fill=color, width=2, tags="overlay")
            tx = min(max(x, 30), self.w - 30)
            ty = max(poly[:, 1].min() - 18, 14)
            c.create_rectangle(tx - 26, ty - 13, tx + 26, ty + 13, fill=BG, outline="", tags="overlay")
            c.create_text(
                tx, ty, text=caption, font=("Noto Sans CJK SC", 10, "bold"), fill=color, tags="overlay"
            )
        for name, widget in self.metrics.items():
            widget.config(text=f"{ds[name]:.1f}" if ds else "—")
        vector = "   ".join(f"{v:+.1f}" for v in ds["base_delta_mm"]) if ds else "—"
        self.delta.config(text="方块 → 盒口   ΔXYZ    " + vector)
        self.save_btn.config(state="normal" if ds else "disabled")
        if ds:
            hint = "两个目标已识别    ·    连线标注桌面投影距离，移动方块即可刷新"
        elif not result["rim"]:
            hint = "未锁定盒口    ·    请露出完整四边，保持主摄不动"
        elif len(candidates) > 1:
            hint = "盒外发现多个候选    ·    请只留一个黑色方块"
        else:
            hint = "已找到盒口    ·    请将一个黑色方块平放在盒外桌面，移开手"
        if time.monotonic() >= self.hold_until or not ds:
            self.hint.config(text=hint, fg=GREEN if ds else AMBER)
        if self.state != hint and (self.state is None or self.seq % 10 == 0):
            self.state = hint
            print(hint, flush=True)

    def step(self, frame: np.ndarray):
        self.capture_time = core.stamp()
        self.frame = frame
        result, _, candidates = self.tracker.analyze(frame)
        self.seq += 1
        self.result = result
        self.draw(frame, result, candidates)
        self.last_time = time.monotonic()
        self.fps_count += 1
        elapsed = self.last_time - self.stats_start
        if elapsed >= 1:
            self.live.config(
                text=f"●   直播    640 × 480    /    {self.fps_count / elapsed:.1f} fps", fg=GREEN
            )
            self.stats_start = self.last_time
            self.fps_count = 0
        if self.probe and self.seq <= 12:
            self.scores.append(result)
            if self.seq == 12:
                valid = [s for s in self.scores if s["distances"]]
                self.directory.mkdir(parents=True, exist_ok=True)
                core.write_yaml(
                    self.directory / "启动检查.yaml", {"frames": self.scores, "valid": len(valid)}
                )
                print("启动检查", len(valid), "/ 12", flush=True)
                if valid:
                    print(
                        "基座坐标中位数",
                        *[
                            np.median([s[k]["estimated_base_mm"] for s in valid], axis=0).round(2).tolist()
                            for k in ("cube", "rim")
                        ],
                        flush=True,
                    )
                    print(
                        "距离中位数",
                        *[
                            round(float(np.median([s["distances"][k] for s in valid])), 2)
                            for k in ("table_mm", "base_xy_mm", "space_mm")
                        ],
                        flush=True,
                    )

    def tick(self):
        try:
            self.step(self.read())
        except (RuntimeError, ValueError, OSError, cv.error) as exc:
            self.reset()
            self.canvas.delete("overlay")
            self.canvas.itemconfig(self.image_id, image="")
            for values, pixel in self.rows.values():
                for widget in values + [pixel]:
                    widget.config(text="—")
            for widget in [*self.metrics.values(), self.delta]:
                widget.config(text="—")
            self.live.config(text="●   已停止", fg=AMBER)
            self.hint.config(text=f"请退出后检查主摄。{exc}", fg=AMBER)
            print("已停止", exc, flush=True)
            return
        self.win.after(20, self.tick)


def main():
    import tkinter as tk

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--probe", action="store_true", help="将启动时的 12 帧坐标写入本次目录")
    args = parser.parse_args()
    cv.setNumThreads(2)
    folder, setup, tracker = load_model(args.round, args.diagnostic)
    with visual.stream(setup, tracker.intr) as (read, _):
        win = tk.Tk()
        try:
            monitor = LiveView(win, read, tracker, folder, args.probe)
            monitor.tick()
            win.mainloop()
        finally:
            win.destroy()


if __name__ == "__main__":
    main()
