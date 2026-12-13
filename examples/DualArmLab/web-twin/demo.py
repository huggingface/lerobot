"""
界面使用说明
1. 在 web-twin 目录运行 python3 live.py，浏览器打开 http://127.0.0.1:8765/。
   只用手动仿真和历史回放时，可直接双击 DualArmLab.html。
2. 手动仿真：拖动 J1–J6 滑块。取消“从臂跟随主臂”可单独选臂；“初始姿态”复位双臂。
   点“开始采集”，操作后点“停止采集”，再点“导出 CSV”。刷新前请导出，采集中不能换模式。
3. 实机同步：已有 DualArmLab 遥操程序输出日志时，点“实机同步”查看两臂实测值。
   等待表示还没有新数据；超时会保留最后姿态。页面只读，退出同步不会停止真实机械臂。
4. 历史回放：点“历史回放”查看内置示例，或“导入 CSV”载入本页导出的文件。
   点“播放”或拖动时间条，可调倍速。导入双臂 robot.csv 前先选择度数或旧版归一化。
5. 黑色为主臂，白色为从臂。J1–J5 显示度数，J6 为开度百分比，0% 表示闭合。
   左上角可切换自由、全局、从臂腕部和俯视视角。“复位视角”只改变镜头。
"""

from math import cos, pi, sin


def make_demo() -> list[list[float]]:
    def arm(t: float) -> list[int]:
        phase = 2 * pi * t / 10
        degrees = [35 * sin(phase), -50 - 12 * cos(2 * phase), 45 + 20 * sin(2 * phase),
                   28 + 20 * cos(2 * phase), 30 * sin(phase)]
        opening = 50 + 40 * cos(phase)
        return [round(2048 + value * 4095 / 360) for value in degrees] + [round(4095 * opening / 100)]

    return [[i / 20, *arm(i / 20), *arm(max(0, i - 2) / 20)] for i in range(798)]
