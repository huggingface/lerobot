# SO-101 双臂 MuJoCo 离线仿真

下载并双击 `DualArmLab.html`，使用支持 WebGL 2、WebAssembly 和 DecompressionStream 的新版 Chromium 打开。页面可离线运行，无需连接机械臂或安装 Python。黑色为主臂，白色为从臂。

## 基本操作

1. 在「手动仿真」中拖动六个滑块。J1–J5 显示角度，J6 显示开度（0% 闭合，100% 全开）。右侧两列是仿真反馈。
2. 取消「从臂跟随主臂」即可选择并单独控制从臂。重新勾选会保留主臂目标，让从臂跟随。可切换至从臂腕部视角观察。
3. 点击「开始采集」，操作后停止并导出 CSV。按仿真时间 20 Hz 采样，包含双臂反馈与目标（12 轴均为弧度）、手柄和夹爪位姿（米、四元数 wxyz）。刷新或重新采集前请先导出。
4. 切换到「历史回放」，播放内置合成示例或拖动进度条。导入 CSV 会替换当前回放，刷新可恢复示例。

## 数据与单位

- 本页导出的 CSV 按 `sim_s` 和 12 个反馈弧度列回放，无需选择单位。
- 双臂 `robot.csv` 需要 `state_ns`，以及 `leader_` 和 `state_` 两组列。后缀依次为 `shoulder_pan`、`shoulder_lift`、`elbow_flex`、`wrist_flex`、`wrist_roll`、`gripper`。默认前五轴为 LeRobot 度数，J6 为 0–100% 开度。旧会话若前五轴为 −100 至 100 的归一化值，导入前选择「旧版归一化」。此模式按模型范围近似回放。
- `demo.py` 用三角函数生成 798 帧示例，从臂延迟两帧。构建无需实机标定或采集文件。示例使用虚拟编码器，前五轴按 LeRobot 的 `(读数 − 标定中点) × 360 / 4095` 转为度数，示例中点固定为 2048。J6 将虚拟读数 0–4095 换成开度百分比，再按各自模型的闭合角和全开角线性换算。
- v1.1.0 初始姿态和复位时两臂开度均为 0%。主臂扳机为 0°–45°，从臂按当前 STL 指尖接触位置将仿真下限修正至约 −11.41°，全开沿用约 100°。开度百分比表示角行程比例。此修正仅影响模型，不改变实机标定。旧版仿真 CSV 仍按记录的弧度还原姿态，显示的百分比按新零位计算。
- 手动模式使用零重力简化位置伺服，仿真步长 2 ms。回放直接设置姿态。当前不模拟碰撞或抓取，也不录制相机视频。

## 从源码构建

在本目录使用 Python 3、Node.js 24 和 Git 执行以下命令。已有模型仓库时可设置环境变量 `SO_ARM100` 指向仓库根目录，跳过前两行。

```bash
git clone --filter=blob:none --no-checkout https://github.com/TheRobotStudio/SO-ARM100.git
git -C SO-ARM100 checkout 141aea7bcac2744d92998e30268c413202a56f96 -- Simulation/SO101
npm ci
npm run build
npx playwright install chromium
npm test
```

build.py 从 TheRobotStudio/SO-ARM100 的 URDF 生成双臂 MJCF，忽略虚拟参考坐标系的惯性。页面内嵌 SO-ARM100 模型网格与 MuJoCo WASM（Apache-2.0，见仓库根目录 LICENSE），以及 Three.js（见 THREE-LICENSE.txt）。测试使用 Chromium 离线检查联动、角度换算、录制和回放。
