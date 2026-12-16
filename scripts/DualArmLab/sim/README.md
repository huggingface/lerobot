# SO-101 仿真组交接

[虚实统一接口 V1](../../../docs/DualArmLab/虚实统一接口与数据采集规范-v1.0.md) · [视觉标定与底座坐标](../../../docs/DualArmLab/视觉标定与机械臂交接.md) · [首批实验细则](../../../docs/DualArmLab/README.md) · [训练与部署计划](../../../docs/DualArmLab/协作与部署.md)

## 交付目标

**抓取黑色小方块，放入白框内。** 按视频复现场景，浅色桌面摆 4 个黑色小方块和 1 个开口向上的白框。SO-101 每次抓 1 块，逐个放进同一个白框。

首轮只摆 1 块，交付一集能回读的完整抓放示教。通过后再做连续 4 块，期间不清空白框。分别统计每次抓放结果和整轮结果，最后 4 块都留在白框内且夹爪撤离才算整轮完成。混色任务留到后续阶段。

真机和仿真共用 DualArmLab 仓库、任务描述、关节和数据协议。仿真同学使用独立环境，按文件交接。真机命令无需安装 Isaac Sim，仿真进程不打开串口或实机相机。MuJoCo 网页继续承担显示、调试和回放。

本目录目前只存方案。以下子命令**尚未注册**，供仿真组实现入口时使用。新 Python 文件最上方依次写明用途、环境、入口、帮助、示例和运行影响。

| 计划入口 | 文件分工 | 首次验收 |
|---|---|---|
| `python scripts/DualArmLab/so101.py sim check` | `entry.py` 读取 `configs/DualArmLab/sim.yaml`，在仿真环境调用检查 | 输出设备、版本、任务注册和资产状态，能启动单环境并重置 |
| `python scripts/DualArmLab/so101.py sim run` | `scene.py` 负责模型、物体和桌面，`task.py` 负责重置、成功与失败，`camera.py` 负责双摄 | 先抬起方块，再完整入框，失败后可重置 |
| `python scripts/DualArmLab/so101.py sim export` | `adapter.py` 负责关节与坐标转换，`export.py` 负责时序、回合和导出 | 在本仓库的真机环境中能回读第 0 集，能解码两路视频并核对动作 |
| `python scripts/DualArmLab/so101.py sim train` | `entry.py` 调用仿真训练程序，`task.py` 提供奖励、终止条件和评估 | 可复现的短训、检查点恢复、独立随机种子下的成功率和失败原因 |

计划配置至少记录场景和资产版本、随机种子、方块数量与边长、白框内长宽与框沿高度、相机参数、关节映射、物理步长、并行数和本地输出路径。方块材质、质量和接触参数以实物测量或试验为准，未测值标明为假设。仓库保留转换代码、配置模板和测试，个人路径、录制数据及权重留在机器本地。

## 从抬起到入框

1. 从 [LeIsaac 的 SO-101 LiftCube](https://lightwheelai.github.io/leisaac/resources/available_env/) 开始。先用一套固定布局验证重置、关节读写、开合与抬起。[原任务](https://github.com/LightwheelAI/leisaac/blob/main/source/leisaac/leisaac/tasks/lift_cube/lift_cube_env_cfg.py)的高度判据只用于检查抬升。
2. 加入实测框口和样件，使用同一任务控制器或人工操作得到第一条完整轨迹。依次标出接手、闭爪、离桌、框上、松爪、撤离。要求方块释放后稳定留在白框内至少 1 秒，夹爪已退出。记录超时、滑落、撞框和掉出等失败原因。用成功和失败各一例测试判据。
3. 导出第一条成功轨迹，不必等强化学习收敛。随后再进行位置、摩擦、光照和延迟随机化。强化学习可用仿真真值计分，导出给 ACT 的观测只含两路图像和六维状态。四块场景按物体 ID 计数，已入框的方块不能重复得分。
4. 首个强化学习试验单独记录奖励项和成功率。靠近、闭爪、离桌、接近框口可提供分段奖励，最终计分要求释放并稳定留在框内。防止策略通过反复闭爪、推入或一直夹住样件获取虚假成功。

## 导出约定与回读

[MuJoCo 网页](../../../examples/DualArmLab/web-twin/README.md)导出的 CSV 按仿真时间以 20 Hz 记录双臂关节弧度，没有同步双摄。它用于姿态检查和回放，不能直接作为 ACT 训练集。训练仿真按下表生成独立的 30 Hz LeRobotDataset。

| 项目 | 实现与交接 |
|---|---|
| 轴序和单位 | 依次为 `shoulder_pan.pos`、`shoulder_lift.pos`、`elbow_flex.pos`、`wrist_flex.pos`、`wrist_roll.pos`、`gripper.pos`。J1–J5 按实测零点和方向从弧度换算到度。J6 按全闭与全开端点映射到 0–100% 开度。用两个已知姿态和一个独立姿态复核 |
| 状态和请求 | `observation.state` 是下发前实测，`action` 是调节前绝对请求，均为 `float32[6]`。若仿真输入是末端位姿，导出逆运动学解算后的关节请求。保留连续开度，不能截取位姿前六项或用事后观测代替请求 |
| J6 | 对照真机空抓、接触、保持、释放。记录指尖距离、接触、滑移和受阻，接触力须注明单位。无法观测的舵机电流、负载填 `null`，不伪造原值 |
| 双摄 | `observation.images.top` 固定到底座，`observation.images.wrist` 随工具运动。写入 RGB `uint8[480,640,3]`。对齐视场、方向、遮挡和畸变处理。无字幕、检测框或真值叠加 |
| 时间轴 | 初始物理步长 1/120 秒，每 2 步读反馈，每 4 步采样和更新策略。按仿真时间保存观测后再应用请求。只配对当时已可用画面，检查缺帧和重复 |
| 交付物 | LeRobotDataset v3.0，`robot_type=so_follower`，30 Hz。单块任务 `pick_black_cube_into_white_bin` 沿用 [so101.yaml](../../../configs/DualArmLab/so101.yaml) 的 `dataset.single_task`，实际数据集 ID 按仿真批次分配。附布局、标定、单位映射、随机种子、关键帧、控制记录和时间配对表 |

在本仓库的 `dualarmlab` 环境回读。把示例目录换成仿真组导出的根目录。以下命令均不会接管真机。

```bash
# 检查第一集的动作、时间和帧序
python scripts/DualArmLab/so101.py replay --root ~/data/sim_trial --episode 0

# 检查训练元信息与参数
python scripts/DualArmLab/so101.py train --root ~/data/sim_trial --dry-run

# 使用独立输出目录做两步 CPU 解码和训练联测
python scripts/DualArmLab/so101.py train --root ~/data/sim_trial --device cpu --steps 2 --batch-size 1 --num-workers 0 --output-dir ~/dualarmlab-models/sim_trial_smoke
```

这些命令只验证接入和少量抽样。还应逐帧核对两路图像，检查 G、L、R 三个时刻的状态、意图与接触结果，保留回读记录。完整 `dataset-check` 另行开发。测试权重和未经验证的仿真动作不要直接用于真机。

## 5090 机时与容器

- **显存。** [RTX 5090 标称显存为 32 GB](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/)。[Isaac Sim 最低配置](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)列出 16 GB 显存与 32 GB 内存，并说明 Isaac Lab 训练需要额外内存和显存。最低配置无法推导本场景的实际占用。双摄渲染、并行数、场景复杂度和策略训练都会影响峰值。
- **安装。** 仅使用已获授权的机器和配额。容器可选。[LeIsaac 安装文档](https://lightwheelai.github.io/leisaac/docs/getting_started/installation/)提供独立 Conda 和 pip 路线，示例采用 Python 3.11。先核对显卡驱动、Isaac Sim、Isaac Lab、LeIsaac 与 PyTorch 的兼容版本并锁定。共享服务器若采用容器，应验证 NVIDIA 运行时、GPU、渲染能力、资产缓存和输出卷。无窗口运行双摄时仍要启用渲染并检查实际图像。
- **第一次用时。** 环境与资产已就绪后，建议先申请 30–60 分钟做启动和短测。此为排期建议，下载、首次缓存和排错另计。先测单环境无相机，再加主摄和腕摄。按 1、2、4 个环境逐级增加，参考 [Isaac Lab 相机基准](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/how-to/estimate_how_many_cameras_can_run.html)，每档记录预热后环境步数、渲染帧率、峰值显存、系统内存及重置错误。不要同时启动 ACT 训练干扰测量。
- **正式训练。** 环境就绪后先完成任务重置、奖励、动作、双摄和成功判据检查，再跑能保存并重新加载的短训。用目标总环境步数除以实测每秒总环境步数，另加启动、重置、评估与存档耗时。若测速已包含重置，则无需重复计入。ACT 单独按[训练步速](../../../docs/DualArmLab/协作与部署.md)估时。

| 设备与版本 | 环境数 | 相机 | 启动秒数 | 显存峰值 / 系统内存 | 总环境步/秒 | 双摄有效 FPS | 重置和结果 |
|---|---:|---|---:|---|---:|---|---|
| 待填写 | 1 | 无 / 主摄 / 双摄 | 待测 | 待测 | 待测 | 待测 | 待测 |
