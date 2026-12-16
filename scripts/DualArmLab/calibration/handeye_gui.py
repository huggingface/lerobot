"""Single-owner Tk preview for the existing C01 eye-in-hand collector."""

import time
import tkinter as tk
from contextlib import ExitStack
from tkinter import messagebox

import cv2
import numpy as np

from ..joints import joint_label
from . import board, visual
from .handeye import FIT, TOTAL, joint_status

BG, PANEL, TEXT, MUTED = "#0d1420", "#182437", "#edf4ff", "#b6c6d9"
GREEN, GOLD, RED, BLUE = "#60e2b3", "#ffcb74", "#ff9292", "#77c6ff"


def hint(reason: str) -> str:
    if "found none" in reason:
        return "未识别 ID7。让黑白方码和四周白边完整入镜，避开遮挡和反光。"
    if "too small" in reason:
        return "ID7 太小。保持整板入镜，适当缩短拍摄距离。"
    if "ring groups" in reason:
        return "已找到 ID7。请让五个圆的外圈都完整入镜，避免手和夹爪遮挡。"
    if "Duplicate direction" in reason:
        return "画面里有多个方向码，请只保留一张标定板。"
    return reason


class Panel:
    def __init__(self, win, folder, setup, intr, digest, tools, fk, connect, save):
        self.win, self.folder, self.setup, self.intr = win, folder, setup, intr
        self.tools, self.digest, self.fk = tools, digest, fk
        self.connect, self.save = connect, save
        self.camera, self.arm = ExitStack(), ExitStack()
        self.read = self.sample = None
        self.k = np.array(intr["camera_matrix"])
        self.d = np.array(intr["distortion_coefficients"])
        self.last = self.last_save = 0.0
        self.joints_ok = self.found = self.busy = False
        win.title(f"DualArmLab   ·   腕摄手眼标定   /   {folder.name}")
        win.configure(bg=BG)
        win.geometry(f"{min(1350, win.winfo_screenwidth()-40)}x{min(890, win.winfo_screenheight()-90)}")
        win.minsize(880, 590)
        win.protocol("WM_DELETE_WINDOW", win.quit)
        for key in ("<Escape>", "q", "Q"):
            win.bind(key, lambda e: win.quit())
        for key in ("<Return>", "<KP_Enter>", "s", "S"):
            win.bind(key, lambda e: self.capture())

        head = tk.Frame(win, bg=BG)
        head.pack(fill="x", padx=20, pady=(13, 10))
        self.label(head, "腕摄手眼标定", 17, TEXT, True).pack(side="left")
        self.label(head, f"    {folder.name}   /   640 × 480   /   只读", 11, BLUE).pack(side="left")
        self.progress = self.label(head, "", 12, GREEN, True)
        self.progress.pack(side="right")
        self.status_progress()
        foot = tk.Frame(win, bg=BG)
        foot.pack(side="bottom", fill="x", padx=20, pady=12)
        self.button(foot, "退出   Q", win.quit, MUTED).pack(side="right")
        self.notice = self.label(foot, "先确认画面来自腕摄。固定板和底座，始终托稳从臂。", 11, MUTED)
        self.notice.pack(side="left", fill="x", expand=True)
        self.notice.bind("<Configure>", lambda e: self.notice.configure(wraplength=max(e.width-12, 120)))

        side = tk.Frame(win, bg=PANEL, width=344)
        side.pack(side="right", fill="y", padx=(10, 20))
        side.pack_propagate(False)
        self.snap = self.button(side, "采集本组   Enter", self.capture, GREEN)
        self.snap.pack(side="bottom", fill="x", padx=15, pady=(5, 14))
        self.snap.configure(state="disabled")
        self.link = self.button(side, "确认示教并连接从臂", self.link_arm, BLUE)
        self.link.pack(side="bottom", fill="x", padx=15, pady=4)
        self.link.configure(state="disabled")
        self.vision = self.label(side, "正在打开腕摄…", 12, GOLD, True)
        self.vision.pack(anchor="w", padx=15, pady=(14, 2))
        self.tip = self.label(side, "等待画面", 10, MUTED)
        self.tip.configure(wraplength=310, height=3)
        self.tip.pack(fill="x", padx=15)
        self.arm_status = self.label(side, "从臂未连接", 12, BLUE, True)
        self.arm_status.pack(anchor="w", padx=15, pady=(9, 3))
        self.label(side, "关节        当前角度          FK 模型范围", 10, MUTED).pack(anchor="w", padx=15)
        self.joints = []
        for name, (low, high) in fk.limits.items():
            row = tk.Frame(side, bg=PANEL)
            row.pack(fill="x", padx=15, pady=3)
            self.label(row, joint_label(name), 11, MUTED, True).pack(side="left")
            self.label(row, f"{low:.1f}° ～ {high:.1f}°", 10, MUTED).pack(side="right")
            angle = self.label(row, "—", 11, TEXT, True)
            angle.pack(side="left", padx=(18, 0))
            self.joints.append(angle)
        self.video = tk.Label(win, bg="#050a11", fg=MUTED, text="等待腕摄画面", font=("Noto Sans CJK SC", 12))
        self.video.pack(fill="both", expand=True, padx=(20, 0))
        win.after(75, self.open_camera)

    @staticmethod
    def label(parent, text, size, color, bold=False):
        return tk.Label(parent, text=text, anchor="w", justify="left", bg=parent["bg"], fg=color,
                        font=("Noto Sans CJK SC", size, "bold" if bold else "normal"))

    @staticmethod
    def button(parent, text, fn, color):
        return tk.Button(parent, text=text, command=fn, bg=color, fg=BG, activebackground=TEXT,
                         disabledforeground="#47556b", relief="flat", cursor="hand2",
                         font=("Noto Sans CJK SC", 11, "bold"), padx=12, pady=7, takefocus=False)

    def status_progress(self):
        n = len(self.tools)
        stage = "求解组" if n < FIT else "留出验证"
        text = f"{stage}   P{n+1:02d}     已保存 {n} / {TOTAL}" if n < TOTAL else "已完成   25 / 25"
        self.progress.configure(text=text)

    def open_camera(self):
        self.link.configure(state="disabled")
        try:
            self.read, _ = self.camera.enter_context(visual.stream(self.setup, self.intr))
        except Exception as exc:
            self.camera_error(exc)
            return
        self.link.configure(text="确认示教并连接从臂", command=self.link_arm, state="normal")
        self.notice.configure(text="确认画面来自腕摄。固定五圆板和底座，始终托稳从臂。", fg=MUTED)
        self.tick()

    def drop_arm(self):
        self.sample = None
        self.joints_ok = False
        self.snap.configure(state="disabled")
        self.arm_status.configure(text="从臂未连接", fg=GOLD)
        for label in self.joints:
            label.configure(text="—", fg=MUTED)
        self.link.configure(state="normal", text="确认示教并连接从臂", command=self.link_arm)
        self.arm.close()

    def camera_error(self, exc):
        self.read = None
        self.drop_arm()
        self.camera.close()
        self.video.configure(image="", text="腕摄未连接，请关闭旧采集窗口后重试")
        self.vision.configure(text="腕摄未连接", fg=RED)
        self.tip.configure(text="旧终端若仍在采集，输入 q 并回车。请勿同时运行两个采集程序。")
        self.notice.configure(text=str(exc), fg=RED)
        self.link.configure(text="重试打开腕摄", command=self.open_camera, state="normal")

    def link_arm(self):
        if not self.read or self.sample or self.busy:
            return
        self.busy = True
        try:
            if not messagebox.askyesno(
                "手动示教确认",
                "请确认从臂已卸力并托稳，允许手动示教。腕摄与工具刚性同转，板和底座已固定，"
                "续采时安装与板位均未变化。\n\n现在开始只读关节角度？", parent=self.win, default="no"
            ) or not self.read:
                return
            self.sample = self.arm.enter_context(self.connect(self.fk, manual=True))
            self.link.configure(text="从臂已连接  ·  只读", state="disabled")
            self.notice.configure(text="保持托稳。停稳后按回车或 S 采集，Q 退出。", fg=TEXT)
            self.last = 0.0
        except Exception as exc:
            self.drop_arm()
            self.notice.configure(text=f"连接失败，{exc}", fg=RED)
        finally:
            self.busy = False

    def update_arm(self):
        row = self.sample()
        self.last = time.monotonic()
        self.joints_ok = row["outside_model"] == []
        self.arm_status.configure(text="关节在模型范围内" if self.joints_ok else
                                  "超限   " + "、".join(row["outside_model"]), fg=GREEN if self.joints_ok else RED)
        for i, label in enumerate(self.joints):
            out = f"J{i+1}" in row["outside_model"]
            label.configure(text=f"{row['state'][i]:+.2f}°", fg=RED if out else TEXT)

    def tick(self):
        try:
            frame = self.read()
            det = board.detect_board(frame, self.k, self.d)
            self.found = det["found"]
            self.vision.configure(text="五圆和 ID7 已识别" if self.found else "标定板识别不完整",
                                  fg=GREEN if self.found else GOLD)
            self.tip.configure(text="停稳后采集。程序会再次核对画面与关节读数。" if self.found
                               else hint(det.get("reason", "")))
            view = board.draw_detection(frame, det)
            scale = max(0.1, min(self.video.winfo_width()/640, self.video.winfo_height()/480))
            view = cv2.resize(view, (round(640*scale), round(480*scale)))
            self.photo = tk.PhotoImage(data=cv2.imencode(".ppm", view)[1].tobytes(), format="PPM")
            self.video.configure(image=self.photo, text="")
        except Exception as exc:
            self.camera_error(exc)
            return
        if self.sample and time.monotonic() - self.last > 0.30:
            try:
                self.update_arm()
            except Exception as exc:
                self.drop_arm()
                self.notice.configure(text=f"已暂停关节读取，{exc}", fg=RED)
        ready = self.found and self.joints_ok and not self.busy and len(self.tools) < TOTAL
        self.snap.configure(state="normal" if ready else "disabled")
        self.win.after(20, self.tick)

    def checked_sample(self):
        row = self.sample()
        if row["outside_model"]:
            raise ValueError("关节超限  " + joint_status(row, self.fk.limits, outside_only=True))
        return row

    def capture(self):
        if self.busy or self.snap["state"] == "disabled" or time.monotonic() - self.last_save < 0.8:
            return
        self.busy = True
        self.snap.configure(state="disabled")
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            result = self.save(self.folder, self.tools, self.read, self.checked_sample, self.intr, self.digest)
            self.status_progress()
            self.notice.configure(text=result, fg=GREEN)
            if len(self.tools) == TOTAL:
                self.drop_arm()
                self.link.configure(text="采集完成，按 Q 退出", state="disabled")
        except ValueError as exc:
            self.notice.configure(text="未保存  " + hint(str(exc)), fg=GOLD)
        except Exception as exc:
            self.drop_arm()
            self.notice.configure(text=f"采集暂停，请检查记录和连接。{exc}", fg=RED)
        finally:
            self.last_save = time.monotonic()
            self.busy = False


def run(*args) -> None:
    win = tk.Tk()
    try:
        panel = Panel(win, *args)
        with panel.camera, panel.arm:
            win.mainloop()
    finally:
        win.destroy()
