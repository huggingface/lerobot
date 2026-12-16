"""Read-only cue cards for a running manual C01 wrist capture. No camera or serial access."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from . import core, handeye, visual

# Q03 location in the wrist image, approximate roll relative to P01, action.
STEPS = [
    ("中央", 0, "托稳腕部，肩肘自然弯曲，腕摄斜向下看板。让 J4、J5 两边都有调整余量。"),
    ("中央略上", 0, "肩肘配合稍抬高、后撤，镜头略朝下，图案比首张小一圈。"),
    ("略左", 0, "小幅摆 J1，肩肘配合从侧面看板。图案向右跑就反向微调。"),
    ("略右", 0, "小幅反向摆 J1，经过中间，换另一侧观察。"),
    ("中央", 0, "回中距，轻调 J4 让镜头更朝下。肩肘配合找回中心，板面看起来更正。"),
    ("中央", 0, "镜头比首张更斜看板，远近两排圆大小有差别。后撤一点避免切边。"),
    ("中央", 15, "回到首张附近的俯仰，轻转 J5，肩肘微调让板回中。"),
    ("中央", 30, "沿上一方向多转一点，略抬高后撤，让方向码和外圈都有白边。"),
    ("中央", -15, "回到首张滚转，再向相反方向轻转。肩肘微调，保持中距。"),
    ("中央", -30, "沿上一方向多转一点，略后撤。检查线缆余量和画面四边。"),
    ("左上少许", -20, "镜头更朝下，J1 小摆，肩肘配合把图案移向左上。"),
    ("右上少许", -20, "保持滚转，换到另一侧，稍拉远并增加斜视。"),
    ("右下少许", 20, "回中后向正方向滚转，镜头更朝下，调肩肘让图案略偏右下。"),
    ("左下少许", 20, "保持滚转，换侧后撤，镜头比上张更斜。"),
    ("中央略上", 30, "镜头更朝下，调整肩肘改变距离，图案保持中等大小。"),
    ("中央略下", 30, "同侧滚转，后撤并更斜地看板。注意下方外圈留白。"),
    ("中央略上", -30, "经过中间姿态，向反方向滚转，镜头更朝下，稍后撤。"),
    ("中央略下", -30, "保持这一侧滚转，镜头更斜，肩肘配合让板回到画面内。"),
    ("略左", -10, "回中距，J1 小摆，从一侧更正地看板，图案略大于上一张。"),
    ("略右", 10, "从另一侧斜看，略后撤，调整 J4 让透视与上一张明显不同。"),
    ("中央", -7, "重新回到常用观察距离，轻微向下俯视，独立停稳，不沿用上一姿态。"),
    ("左上少许", 12, "从一侧轻斜看，中距偏远。不要把方向码顶到边缘。"),
    ("右上少许", -12, "换另一侧，镜头比上一张更朝下，维持中距。"),
    ("左下少许", -22, "略后撤，轻斜看板，肩肘自然弯曲。避免大幅伸展。"),
    ("右下少许", 22, "回到另一侧，中距，镜头更朝下，整板留白。采完先保留板位。"),
]


def card(index: int, start: float | None = None) -> tuple[str, str, str]:
    pos, delta, text = STEPS[index]
    roll = "J5 以这个姿态为参考" if not index else f"J5 比首张 {delta:+d}° 左右"
    if index and start is not None:
        target = start + delta
        if -145 <= target <= 150:
            roll += f"   约 {target:+.0f}°"
        else:
            roll = "J5 靠近边界，缩小滚转，勿强转"
    return pos, roll, text


def last_quality(folder: Path, n: int, intr: dict) -> str:
    path = folder / f"P{n:02d}"
    det = visual.detect(cv2.imread(str(path / "raw.png")), intr)
    xy = np.vstack([det["marker_corners"], *[g[0].reshape(-1, 2) for g in det["contours"]]])
    margin = min(xy.min(), (np.array(intr["image_size"]) - 1 - xy).min())
    msg = f"P{n:02d} 已保存   ·   最小留白 {margin:.0f} px"
    if margin < 20:
        msg += "。下张先退远一点。"
    if n > 1:

        def pose(i):
            return np.array(core.read_yaml(folder / f"P{i:02d}" / "pair.yaml")["before"]["T_base_tool"])

        a = pose(n)
        closest = min(handeye.difference(a, pose(i))[1] for i in range(1, n))
        msg += f"\n与此前最接近的朝向差 {closest:.1f}°。"
        if closest < 3:
            msg += "建议下张改变俯仰或滚转。"
    return msg


def show(folder: Path, intr: dict) -> None:
    import tkinter as tk

    win = tk.Tk()
    win.title("C01 摆位提示  ·  " + folder.name)
    win.configure(bg="#112034")
    width = min(415, win.winfo_screenwidth() - 36)
    win.geometry(f"{width}x625-12+70")
    win.resizable(False, True)
    win.protocol("WM_DELETE_WINDOW", win.destroy)

    def label(size, color="#f1f6ff", bold=False):
        w = tk.Label(
            win,
            bg="#112034",
            fg=color,
            anchor="w",
            justify="left",
            wraplength=width - 42,
            font=("Noto Sans CJK SC", size, "bold" if bold else "normal"),
        )
        w.pack(fill="x", padx=17, pady=5)
        return w

    title = label(15, "#64e8ce", True)
    position = label(13, "#ffffff", True)
    roll = label(11, "#ffcd7b", True)
    cue = label(12)
    label(10, "#b5c9e3").config(
        text="方向看腕摄里的中间圆。角度相对 P01，不逐组累加。看不全就减小偏移或退远，别动板。"
    )
    label(10, "#b5c9e3").config(
        text="五圆和 ID7 完整，四周留白。托稳停 1～2 秒，在采集窗口按 S。提示窗不控制设备。"
    )
    last = label(10, "#ffcd7b")
    upcoming = label(10, "#90b9ff")
    seen = -1

    def poll():
        nonlocal seen
        try:
            n = next((i - 1 for i in range(1, 26) if not (folder / f"P{i:02d}" / "pair.yaml").is_file()), 25)
            if n != seen:
                anchor = core.read_yaml(folder / "P01" / "pair.yaml")["before"]["state"][4] if n else None
                if n == 25:
                    title.config(text="25 / 25   已保存")
                    position.config(text="请保持板、主摄、底座和腕摄支架不动")
                    roll.config(text="")
                    cue.config(text="托稳从臂，在采集窗口按 Q 退出，等待复核。")
                else:
                    pos, turn, text = card(n, anchor)
                    title.config(text=f"P{n + 1:02d}  /  25     " + ("求解" if n < 20 else "独立验证"))
                    position.config(text="Q03    " + pos)
                    roll.config(text=turn)
                    cue.config(text=text)
                upcoming.config(
                    text=f"下一组 P{n + 2:02d}   ·   {STEPS[n + 1][0]}   ·   相对首张 {STEPS[n + 1][1]:+d}°"
                    if n < 24
                    else ""
                )
                last.config(text=last_quality(folder, n, intr) if n else "等待首张。不要靠开合夹爪凑姿态。")
                seen = n
        except (ValueError, KeyError, OSError, cv2.error, TypeError):
            last.config(text="上一组暂时无法复核，以采集窗口为准。")
        win.after(800, poll)

    poll()
    win.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--session", required=True)
    args = parser.parse_args()
    if not args.session.replace("-", "").replace("_", "").isalnum():
        parser.error("会话名无效")
    folder, _, intr, _ = visual.calibration("wrist", args.round)
    show(folder / "手眼标定" / args.session, intr)


if __name__ == "__main__":
    main()
