# C01 腕摄 Eye-in-Hand 标定

适用于随从臂 `gripper_frame_link` 一起运动的刚性腕摄。两台相机新采集统一使用 **640×480 原始像素**。主摄与腕摄各自标定。旧的高清轮次保留作离线复核，不能将高清相机矩阵直接用于 640×480。

## 1　先确认安装和环境

- 机械臂组确认腕摄与工具帧刚性连接，尤其确认转动 J5 后两者之间没有相对运动。若支架在 J5 上游，必须先更正安装或共同重新定义参考帧。卡尺量得的镜筒距离和腕摄像素准星不能代替手眼外参。
- 在仓库根目录运行。内参采集用带图形界面的 OpenCV、NumPy 和 PyYAML。采集手眼配对时需要团队的 LeRobot、串口读取及 Placo 正运动学环境。离线求解不需要接通机械臂。
- 用 `python -m scripts.DualArmLab.calibration.field devices` 核对实际 USB 口。在用户目录配置 `~/Work/DualArmLab/data/calibration/camera_ports.yaml`，或执行 `python -m scripts.DualArmLab.calibration.field pair --top-port 主摄口号 --wrist-port 腕摄口号`。端口号取自 by-path，示例为 1.3。先分别预览核实机位，关闭其他采集窗口。

## 2　腕摄内参

支撑并固定腕部，移动五圆板。每张保持五圆和方向码 ID7 全部可见。覆盖近远、中心及可用边缘，左右及上下倾斜。不要改变镜头对焦或裁剪。下例按实测同排圆心距 42 mm、腕摄第一轮演示。实际使用本机实测值和终端打印的轮次。

```bash
python -m scripts.DualArmLab.calibration.field wrist probe
python -m scripts.DualArmLab.calibration.field wrist start --printed-center-distance 42
# 按 s 保存约 30～40 张，按 q 退出。若要续拍使用 wrist more --round 1
python -m scripts.DualArmLab.calibration.field wrist fit --round 1
python -m scripts.DualArmLab.calibration.field wrist independent --round 1
# 另拍至少 10 张有效新姿态，按 q 退出
python -m scripts.DualArmLab.calibration.field wrist check --round 1
```

核对独立图检测和误差。结果保留在 `~/Work/DualArmLab/图片/腕摄/第001次标定/`，内参文件用于本地求解，最终交接使用第 4 节导出的团队格式。

## 3　固定标定板，采 20 + 5 组静止姿态

将五圆板平放并固定在桌面上，Q03 为原点。保持底座、标定板、相机安装及对焦不动。机械臂组全程支撑从臂，确认可以安全手动示教。程序通过团队 `pose.read_follower(FollowerFK(), manual=True)` 只读从臂，检查卸力、校准和模式，不下发运动、改力矩或改写关节零位。不要同时运行另一个占用串口或腕摄的程序。

```bash
python -m scripts.DualArmLab.calibration.handeye collect --round 1 --session W01
```

1. 先在腕摄预览中确认可用板位，退出预览再采样。每次换姿态，停稳，按回车。程序在两次 FK 读取之间获取腕摄图像，检查画面稳定性。失败时按提示重采当前编号，q 退出。相同轮次和会话名可以续采。若板、底座、安装或模型变动，另开会话。
2. P01～P20 用于求解，保持整板入镜，覆盖不同距离、左右位置和多种朝向，至少绕两个不平行轴转动。避免只平移或只绕一个轴旋转。不要强扳关节，碰到阻力或线缆拉紧就停止。
3. P21～P25 使用另外五个未参与求解的姿态，覆盖工作区中心和周边。按编号预先划分，禁止看误差后调换分组。采集时不要用活动爪或爪尖触碰圆心。
4. 每组存 `raw.png`、`pair.yaml`。复核前后从臂、模型和舵机校准标识一致。当前程序以 1 秒时间窗、前后 FK 变化不超过 1 mm 和 0.5°、相邻画面五圆偏移不超过 2 px 作为采样筛查。这些值是初始工程参数，不能当作验收精度。图像时间为本机取帧完成时间，非硬件曝光同步。

## 4　求解与交付

统一使用 4×4 齐次矩阵，平移列单位 m。团队 `T_base_tool` 从 `gripper_frame_link` 到 `base_link`。每幅图由 solvePnP 求板到腕摄的 `T_wrist_board`，将毫米平移除以 1000 一次。按 [OpenCV 手眼标定接口](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) 将上述两者依次作为 gripper2base 和 target2cam。使用 PARK 方法求相机到工具的 `T_tool_wrist`，不再求逆。

使用同批主摄交接文件中的 calibration_id。若尚未生成主摄交接包，先核实计划配对的 **640×480 主摄轮次**，其 setup_id 就是该批交接号。下例的第 007 轮只作示例，请替换为实际轮次。

```bash
TOP="$HOME/Work/DualArmLab/图片/第007次标定/setup.yaml"
BATCH=$(python -c 'import sys,yaml; s=yaml.safe_load(open(sys.argv[1])); assert s["image_size"]==[640,480] and s["camera_role"]=="top" and not s["synthetic"]; print(s["setup_id"])' "$TOP")
python -m scripts.DualArmLab.calibration.handeye solve --round 1 --session W01 --calibration-id "$BATCH"
```

结果写入腕摄本轮 `手眼标定/W01/result-时间戳/`。每次生成新目录。保留配对原图和记录以便复算。个人数据不进入 Git。

| 文件 | 核对内容 |
|---|---|
| wrist_intrinsics.yaml | V1，camera=wrist，原始 640×480，K、D 和相机身份 |
| wrist_to_tool.yaml | tool_frame=gripper_frame_link，length_unit=m，T_tool_wrist |
| handeye_errors.yaml | 训练组和留出组每个姿态的平移误差、旋转误差、RMS、最大值，原图和 FK 记录摘要 |

对每个姿态计算 `T_base_board = T_base_tool @ T_tool_wrist @ T_wrist_board`。只用前 20 组的平均平移和正交化平均旋转确定固定板参考。后 5 组逐一与该参考比较。平移误差以 mm 报告，旋转误差以度报告。检查是否有特定方向偏差。团队尚未指定手眼验收阈值，程序不自动宣告实机合格。固定板一致性不能证明主摄到底座的绝对定位误差。

复核后将腕摄两个 YAML 与同批主摄两个团队格式 YAML 放入仓库外的全新交接目录，保留误差报告。用 `python scripts/DualArmLab/so101.py calibration-check --calibration-dir 交接目录 --json` 核对。主摄尚缺基座实测时不要补造 top_to_base.yaml。
