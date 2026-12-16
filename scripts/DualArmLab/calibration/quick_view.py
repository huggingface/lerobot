"""Read-only C01 click-through preview. Never exports calibration or commands a robot."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from . import core, positions, visual

LABELS = ("板中心 Q03", "方块顶面", "盒口中心")
COLORS = ("#ffd471", "#4cffe2", "#69caff")


def project(uv, height, intr, pose, transform):
    xyz = visual.ray(uv, intr, pose, height)
    base = (transform @ np.r_[xyz / 1000.0, 1.0])[:3] * 1000.0
    return {"pixel": list(uv), "board_mm": xyz.tolist(), "estimated_base_mm": base.tolist()}


def run(window, read, directory, intr, pose, matrix, heights):
    import tkinter as tk

    window.title("C01   ·   主摄实机点选   /   临时估计，禁止用于运动")
    window.configure(bg="#0e1929")
    window.protocol("WM_DELETE_WINDOW", window.quit)
    scale = min(1.8, (window.winfo_screenwidth() - 440) / 640, (window.winfo_screenheight() - 230) / 480)
    width, height = round(scale * 640), round(scale * 480)
    canvas = tk.Canvas(window, width=width, height=height, bg="black", highlightthickness=0)
    canvas.grid(row=1, column=0, padx=14, pady=10)
    panel = tk.Frame(window, bg="#17263a", padx=14, pady=12)
    panel.grid(row=1, column=1, sticky="ns", padx=(0, 14), pady=10)

    def label(parent, text, size, color):
        return tk.Label(
            parent,
            text=text,
            font=("Noto Sans CJK SC", size, "bold"),
            fg=color,
            bg=parent["bg"],
            anchor="w",
            justify="left",
            wraplength=355 if parent == panel else width,
        )

    title = label(window, "主摄实时预览    ·    单击目标后冻结画面", 14, "white")
    title.grid(row=0, column=0, sticky="w", padx=15, pady=(12, 0))
    label(window, "仅供联调   ·   不控制机械臂", 12, COLORS[0]).grid(row=0, column=1, pady=(12, 0))
    label(panel, "点选对象   /   预设高度", 13, "white").pack(fill="x")
    choice = tk.IntVar(value=0)
    for i, name in enumerate(LABELS):
        tk.Radiobutton(
            panel,
            text=f"{i + 1}    {name}   ·   {heights[i]:g} mm",
            variable=choice,
            value=i,
            indicatoron=False,
            fg=COLORS[i],
            selectcolor="#345279",
            bg="#1e324d",
            font=("Noto Sans CJK SC", 12, "bold"),
            bd=0,
            pady=8,
        ).pack(fill="x", pady=3)
        window.bind(str(i + 1), lambda _, j=i: choice.set(j))
    label(panel, "基座 XYZ 试算   /   mm", 12, "white").pack(fill="x", pady=(12, 4))
    values = [label(panel, name + "    —", 11, color) for name, color in zip(LABELS, COLORS, strict=True)]
    for w in values:
        w.pack(fill="x", pady=5)
    dist = label(panel, "水平间距    —", 14, "white")
    dist.pack(fill="x", pady=9)
    label(panel, "点选记录会自动保存。若支架或底座移动，旧坐标失效。", 10, "#b2c3dc").pack(fill="x")
    label(
        window,
        "按 1 点板中心   ·   空格恢复实时并清空标记   ·   按 2 点方块，再按 3 点盒口   ·   Q 退出",
        11,
        "#bbd4f4",
    ).grid(row=2, column=0, columnspan=2, pady=(3, 12), padx=14, sticky="w")
    points = {}
    frame = None
    frozen = False
    image_id = canvas.create_image(0, 0, anchor="nw")

    def resume(_=None):
        nonlocal frozen, frame
        frozen = False
        frame = None
        points.clear()
        canvas.delete("marks")
        for w, name in zip(values, LABELS, strict=True):
            w.config(text=name + "    —")
        dist.config(text="水平间距    —")
        title.config(text="主摄实时预览    ·    单击目标后冻结画面")

    def click(event):
        nonlocal frozen
        if frame is None:
            return
        uv = [event.x * 640 / width, event.y * 480 / height]
        if not (0 <= uv[0] < 640 and 0 <= uv[1] < 480):
            return
        i = choice.get()
        frozen = True
        title.config(text="已冻结    ·    可继续点选同一帧    ·    空格恢复实时")
        row = project(uv, heights[i], intr, pose, matrix)
        points[i] = row
        tag = f"point{i}"
        canvas.delete(tag)
        x, y = event.x, event.y
        canvas.create_oval(x - 7, y - 7, x + 7, y + 7, width=3, outline=COLORS[i], tags=("marks", tag))
        canvas.create_text(
            x, y - 21, text=str(i + 1), font=("Sans", 13, "bold"), fill="#111827", tags=("marks", tag)
        )
        xyz = "    ".join(f"{v:.1f}" for v in row["estimated_base_mm"])
        values[i].config(text=LABELS[i] + f"   ({uv[0]:.0f}, {uv[1]:.0f}) px\n" + xyz)
        data = {
            "status": "diagnostic_only",
            "allowed_for_motion": False,
            "physical_accuracy_verified": False,
            "points": {LABELS[j]: r for j, r in points.items()},
        }
        if 1 in points and 2 in points:
            xy = float(np.linalg.norm(np.subtract(points[1]["board_mm"][:2], points[2]["board_mm"][:2])))
            data["board_plane_distance_mm"] = xy
            dist.config(text=f"水平间距    {xy:.1f} mm")
        name = core.stamp()
        capture_path = directory / (name + ".png")
        if not cv2.imwrite(str(capture_path), frame):
            title.config(text="原图保存失败，请检查磁盘空间")
            return
        core.write_yaml(capture_path.with_suffix(".yaml"), data)

    def tick():
        nonlocal frame
        try:
            current = read()
            if not frozen:
                frame = current
                image = cv2.resize(frame, (width, height))
                canvas.photo = tk.PhotoImage(data=cv2.imencode(".ppm", image)[1].tobytes(), format="PPM")
                canvas.itemconfig(image_id, image=canvas.photo)
        except (OSError, RuntimeError, ValueError, cv2.error) as err:
            resume()
            canvas.itemconfig(image_id, image="")
            title.config(text=f"主摄中断    {err}")
            return
        window.after(40, tick)

    canvas.bind("<Button-1>", click)
    window.bind("<space>", resume)
    window.bind("q", lambda _: window.quit())
    tk.Button(panel, text="恢复实时  /  清空标记", command=resume, pady=6).pack(fill="x", pady=9)
    tick()
    print("主摄实时点选就绪", directory, flush=True)
    window.mainloop()


def main():
    import tkinter as tk

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    args = parser.parse_args()
    folder, setup, intr, digest = visual.calibration("top", args.round)
    pose = positions.load_pose(folder, setup, digest)
    data = core.read_yaml(args.diagnostic)
    visual.need(
        data["status"] == "diagnostic_only"
        and data["allowed_for_motion"] is False
        and data["length_unit"] == "m"
        and data["top_intrinsics_sha256"] == digest
        and data["top_pose_sha256"] == core.digest(folder / "top_to_board.yaml"),
        "本轮参数已变化",
    )
    matrix = core.numeric(data["T_base_board"], (4, 4))
    heights = (0, setup["block_top_height_mm"], setup["box_rim_height_mm"])
    with visual.stream(setup, intr) as (read, _):
        window = tk.Tk()
        try:
            run(window, read, args.diagnostic.parent, intr, pose, matrix, heights)
        finally:
            window.destroy()


if __name__ == "__main__":
    main()
