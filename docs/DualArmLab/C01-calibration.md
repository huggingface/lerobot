# C01 双摄内参与固定主摄外参标定

第一阶段统一采用 **五组同心圆 + ArUco ID 7**。中间圆心 Q03 是板原点，X 向纸面右、Y 向纸面上，Z 从印刷正面向外。C01 轮次内的三维位置、平面高度和变换平移使用毫米，导出的团队矩阵平移使用米；K 的焦距/主点使用像素，畸变系数无量纲。腕摄按 [Eye-in-Hand 操作单](./C01-handeye.md) 采集 20 组求解和 5 组验证。

公共板参数在 `configs/DualArmLab/calibration_board.json`。打印 `assets/C01_five_rings_aruco_A4.pdf`：A4纵向、100%实际大小；同排两圆心距44mm、上下两排圆心距76.210mm、圆组外径36mm。左上方16mm ArUco ID7用于方向核对。六圆试验板已经退出本流程，不得混用其图片或坐标。

程序位于 `scripts/DualArmLab/calibration/`，不连接机械臂、不控制舵机、不写相机固件。使用仓库 Python 环境中的 NumPy、OpenCV、PyYAML。仓库默认安装的 OpenCV 可能是 headless 构建：离线求解可用，采图/点选需要带 GUI 的构建和图形桌面；不要在同一环境同时保留相互覆盖的两种 OpenCV wheel。采集前在实际操作电脑检查GUI构建是否可用。

如果实际打印确认是**整张图等比例缩放**，公共 JSON/PDF 保持原版；在个人 `setup.yaml` 的 `printed_center_distance_mm` 填入实测 Q01–Q02（同排两圆心）距离，单位毫米。默认44。程序统一按“实测距离 / 44”缩放全部用于求解的三维板坐标；方向码匹配和圆环比值不受整体缩放影响。不要分别设置外径比例与圆心距比例。

例如同排圆心距42mm，对应比例0.954545，外径约34.36mm、上下两排圆心距约72.75mm、方向码边长约15.27mm。这些是统一缩放推算值，不能替代实测。应复核横、纵尺寸；若两个方向的缩放不同，不适用此选项。尺寸不确定度仍需纳入实机验收。

在**首次采图前**设置尺寸。新建会话可用 `init --printed-center-distance 42`；已有空会话只修改本地 `setup.yaml`，不要重复初始化。已有图像/结果时保留原会话，为新打印板使用新的 `--root`。每帧与内外参都会记录打印尺寸；程序拒绝混用不同尺寸的数据。旧记录没有此字段时按原44mm处理。

## 采图环境：避免 headless 窗口错误

仓库主环境依赖 `opencv-python-headless`，会报告 `GUI: NONE`。桌面采图应使用独立虚拟环境，只安装 NumPy、PyYAML 和带窗口的 `opencv-python`，不要混装多个 `cv2` 包。以下命令在仓库根目录执行，环境目录应为尚不存在的新目录：

```bash
uv venv --python 3.12 ~/Work/DualArmLab/environment/.venv-calibration
uv pip install --python ~/Work/DualArmLab/environment/.venv-calibration/bin/python numpy==2.5.5 opencv-python==4.14.0.94 PyYAML==6.0.4
source ~/Work/DualArmLab/environment/.venv-calibration/bin/activate
uv run --no-project --active --offline python -c "import cv2; print(cv2.getBuildInformation())"
```

核对 `GUI` 为可用后端（如QT5）并验证窗口。后续本文的 `uv run --active --no-sync` 命令应在此已激活环境运行；也可统一改用 `uv run --no-project --active --offline`，它不会同步仓库训练依赖。不要在此环境执行 `uv sync` 或安装整个 LeRobot。内参、外参和验收在同一标定环境计算；项目主环境继续用于训练。

若两台相机名称相同且没有唯一序列号，`devices` 列出的 `by-id` 名称可能冲突。采图时用 `--device /dev/v4l/by-path/实际端口-video-index0`，先遮挡主摄镜头确认画面，再保存。确认后将该路径填入个人 `setup.yaml` 的 `camera_device`；更换USB端口需重新核对身份，不能按 `/dev/videoN` 编号猜测相机角色。

## 同型号相机的本机端口

`so101.py check` 和团队双摄录像优先读取本机的 `~/Work/DualArmLab/data/calibration/camera_ports.yaml`。文件只写机位和稳定端口，缺省时沿用团队配置。把下例中的路径替换为 `devices` 输出的实际路径。单独排查腕摄时只保留 wrist 一行，主摄不会占用这个端口，双摄录像会提示机位不足。切换回两台时逐台遮挡镜头确认，使用不同的物理端口。配置不包含内参或机械臂参数。

```yaml
top: /dev/v4l/by-path/实际主摄路径-video-index0
wrist: /dev/v4l/by-path/实际腕摄路径-video-index0
```

单机内参可按下文使用独立的 `--camera-role wrist` 和 `--device`。两路均通过 V4L2 读取，选用该机位自己的参数。USB 设备尚未出现时先检查系统连接，换分辨率无法修复 USB 描述符读取失败。

## 仓库内现场入口

从仓库根目录执行。相机映射与本机采集数据保存在 `~/Work/DualArmLab/`，不写入 Git。先通过 devices 和预览确认本机角色，设置上节的本机端口文件。首次采集按现场尺寸设置模板，示例为 42 mm 同排圆心距，方块顶面和盒口高 20、42 mm。已有模板时沿用实测尺寸。

```bash
python -m scripts.DualArmLab.calibration.field top probe
python -m scripts.DualArmLab.calibration.field top start --printed-center-distance 42 --block-height 20 --box-height 42
# 下例轮号 1 替换为本机 start 打印的轮号
python -m scripts.DualArmLab.calibration.field top fit --round 1
python -m scripts.DualArmLab.calibration.field top independent --round 1
python -m scripts.DualArmLab.calibration.field top check --round 1
# 固定五圆板，全板可见，关闭预览后执行
python -m scripts.DualArmLab.calibration.visual top-pose --round 1
```

最后一步使用连续 12 帧，要求至少 8 帧完整、五点最大波动不超过 2 px。输出 `top_to_board.yaml` 和原图。这里的平移单位为 mm，求得的是相机与板的关系。使用 handoff 导出团队米制文件，缺少基座实测时只做板位交接。腕摄见 [手眼操作单](./C01-handeye.md)。visual 的 mark 和 aim 只做局部像素对准，不能生成手眼矩阵。

## 两个机位分开采集

主摄和腕摄各用一份模板，各自按轮保存。未声明机位的旧版数据按主摄读取。主摄额外支持到从臂基座的变换，腕摄先做内参与独立图检查，再使用 handeye 模块配对采集从臂 FK 和固定板图像。程序会拒绝在腕摄目录求固定外参。

先激活图形环境并进入仓库根目录。下例使用 Bash。在设备列表中核实两台相机的实际位置，逐台遮挡确认画面。将两处设备路径替换为本机路径。两个机位的参数不能共用。打印间距和两个高度使用现场测量值。

```bash
# 定义本次终端使用的命令
c01_camera() { python -m scripts.DualArmLab.calibration "$@"; }
c01_camera devices
DATA="$HOME/Work/DualArmLab/data/calibration"
IMAGES="$HOME/Work/DualArmLab/图片"

# 每个模板只在首次创建时运行，示例尺寸均为毫米
c01_camera --root "$DATA/C01" init --camera-role top --device /dev/v4l/by-path/主摄路径 --printed-center-distance 42 --block-height 20 --box-height 42
c01_camera --root "$DATA/C01_wrist" init --camera-role wrist --device /dev/v4l/by-path/腕摄路径 --printed-center-distance 42

# 主摄和腕摄分别执行下一组命令，切换机位时改成 ROLE=wrist
ROLE=top
c01_round() {
    if [[ "$ROLE" == wrist ]]; then
        c01_camera --root "$DATA/C01_wrist" --rounds-dir "$IMAGES/腕摄" "$@"
    else
        c01_camera --root "$DATA/C01" --rounds-dir "$IMAGES" "$@"
    fi
}
# 开始新轮，S 保存，Q 退出。中断后用下一行注释中的续拍命令
c01_round capture --purpose intrinsics
# c01_round capture --purpose intrinsics --resume
c01_round intrinsics
c01_round capture --purpose intrinsics_validation
c01_round check-intrinsics
```

每轮自动生成 `第001次标定` 等目录。新轮不继承旧的求解结果、基座测量值或验收状态。图号 Q01、Q02 等和板上点号是两套编号。原图与同名 YAML 在本轮根目录，独立图在 `独立检查/`。选择以前的轮次时使用 `c01_round --round 1 check-intrinsics`。单轮结果写入 `top_intrinsics.yaml` 或 `wrist_intrinsics.yaml`。

主摄外参、验收和物体图片分别在本轮的 `外参采图/`、`定位验证/` 和 `物体采图/`。下面的命令只演示顺序，图号以实际保存结果为准。每个采集阶段结束后先完成相应测量，再求解。

```bash
# 回到主摄，选择本次实际轮号
ROLE=top
N=1
ROUND=$(printf '%s/第%03d次标定' "$IMAGES" "$N")
# 在板位置固定时保存专用图，按第 2 节填入实测坐标
c01_round --round "$N" capture --purpose extrinsics
c01_round --round "$N" extrinsics --image "$ROUND/外参采图/Q01.png"
# 在两个目标高度采集独立点图，按第 4 节填写 validation_input.csv
c01_round --round "$N" capture --purpose validation
c01_round --round "$N" pick --image "$ROUND/定位验证/Q01.png"
c01_round --round "$N" validate
# 通过后用新物体图的实际像素执行第 3 节中的 map
c01_round --round "$N" capture --purpose objects
c01_round --round "$N" pick --image "$ROUND/物体采图/Q01.png"
```

`check-intrinsics` 的 `point_statistics_px` 统计全部通过图中各圆心的像素残差。每张有效图贡献 5 个点。报告列出样本数、中位数、P95、最大值和 RMS。每幅图独立估计板位姿，不能据此推算真实抓取误差。定位验收输出同样的毫米统计，汇总字段为 `xy_statistics_mm`，各高度见 `xy_by_surface_mm`。逐点通过条件仍含测量不确定度。

主摄 `top_to_base.yaml` 中的 `T_base_from_camera` 用毫米。交给团队时读取 `team_interface.T_base_camera`，平移已换算为米，旋转保持不变。验收通过前不要把输出接入控制程序。

## 单会话模式

后续示例演示不带 `--rounds-dir` 的单会话布局。上面采用按轮方案的用户可以沿用 `c01_round` 命令，不需要重复初始化或另拍一套。

## 数据位置与文件

默认保存到 `~/Work/DualArmLab/data/calibration/C01/`，可用全局 `--root` 选择主目录下另一个仓库外数据目录。源码和公共板图提交 Git；相机实拍、个人测量、内外参及验证 CSV 不提交。

| 文件                      | 内容                                                                   |
| ------------------------- | ---------------------------------------------------------------------- |
| `setup.yaml`              | 相机路径、成像模式、台面基座Z、两种表面高度、基座XYZ来源、固定状态确认 |
| `top_intrinsics.yaml`     | K、D、成像尺寸、设备身份、拟合误差、数据来源                           |
| `top_to_base.yaml`        | `T_base_from_camera`，满足 `p_base_mm = R @ p_camera_mm + t_mm`        |
| `validation.csv`          | 每个独立验收点的预测/实测坐标、误差、参考不确定度及通过状态            |
| `validation_summary.yaml` | 两个高度的验收结果、已验证范围以及参数散列                             |
| `base_points.csv`         | 五个圆心的独立基座XYZ实测值                                            |
| `validation_input.csv`    | 未参与拟合的中心/四周测试点和独立真值                                  |

初始化生成的是 `not_calibrated` 空模板；验收输出 CSV 只有表头，不是已完成的实验。后续更新固定文件名时，旧结果归档到 `history/`。图像原始文件及其身份/分辨率/散列记录保留在 `images/`。

## 1. 首次准备与采图

在仓库根目录执行。以下命令中的 `uv` 使用已激活的项目环境：

```bash
uv run --active --no-sync python -m scripts.DualArmLab.calibration init
uv run --active --no-sync python -m scripts.DualArmLab.calibration devices
```

已有C01目录不要重复初始化。填写 `setup.yaml`：设备稳定路径、方块顶面和盒口高出台面的毫米高度。`table_z_base_mm` 必须是实际台面在从臂基座坐标系中的Z，不能填关节角，也不能把相机到桌面的距离填进去。

新采集统一使用 640×480 原图，首选 YUYV、30 FPS。首张可记录相机实际返回的像素格式。若驱动返回其他宽高，程序停止采集，不做缩放或裁剪。已有高清轮次仅供离线复核。

固定外置主摄，采集内参图：

```bash
uv run --active --no-sync python -m scripts.DualArmLab.calibration capture --purpose intrinsics
```

S保存原始帧，Q/Esc退出。建议30-50张，程序至少接受20张。板在中心及四周、多个距离和倾角出现，五圆与方向码完整入镜。保持相机自身焦距、对焦、分辨率不变；此阶段改变板姿态。不要只平移水平板，否则内参不可稳定辨识。标记太小或遮挡时重新取图。

```bash
uv run --active --no-sync python -m scripts.DualArmLab.calibration intrinsics
```

检查标定板中心 Q03 是否覆盖画面上下、左右及中央。若某一半完全空缺，应在该区域补拍并重新求解。续拍时，预览会使用同一轮、同一相机和成像模式的已有内参辅助识别，保存的 PNG 仍是原始画面。

程序先用原图估算初值，再用畸变校正后的几何关系核对方向码和圆心，重复三次。至少需要 20 张输入，初值和中间轮至少需要 10 张合格图，最终至少需要 20 张通过原有检查才会写入内参。每轮通过数记录在 accepted_counts_by_pass，板中心范围记录在 board_center_range_px。补拍后需重新执行 intrinsics，另拍的独立检查图要保留在独立检查目录。

检查 `reports/intrinsics-.../` 中 Q01-Q05 叠加图和拒绝记录。五圆的圆心来自同心圆锥曲线计算，并在去畸变后迭代；ArUco只确认点序，角点不代替圆心参与内参拟合。默认固定k3=0以减少稀疏五点过拟合。该方案仍需实拍验证，不能用低拟合RMS直接证明毫米精度。

## 2. 固定主摄到从臂基座外参

**前提：有可信的从臂基座XYZ。当前只有关节角时，这一步尚不能完成。** 可由经过验证的机械臂几何/零位/关节方向与工具中心模型得到XYZ，或用可追溯的测量方法建立基座坐标；不能凭未知连杆长度猜测。本改动不提供未经验证的SO-101正运动学，也不自动移动机械臂。

把板固定在台面上的一个姿态，之后不要挪动板、相机或基座。使用选定的测量方法记录五个圆心的基座XYZ，填入 `base_points.csv`，并在 `setup.yaml` 说明 `base_xyz_source`。确认安装关系未变后，设置 `same_fixed_setup_confirmed: true`。

点号与板面位置：

```text
ArUco 7
          Q01     Q02
              Q03       <- (0,0,0)
          Q04     Q05
```

各点标称坐标以公共JSON为准；使用等比例打印板时，求解坐标统一乘以 `printed_center_distance_mm / 44`。`base_points.csv` 始终填实际测得的基座XYZ，不能拿板坐标代替。固定板姿态下采图并选择对应原图：

```bash
uv run --active --no-sync python -m scripts.DualArmLab.calibration capture --purpose extrinsics
uv run --active --no-sync python -m scripts.DualArmLab.calibration extrinsics --image ~/Work/DualArmLab/data/calibration/C01/images/extrinsics/实际文件名.png
```

程序拟合 `T_base_from_board`，估计 `T_camera_from_board`，计算
`T_base_from_camera = T_base_from_board @ inverse(T_camera_from_board)`。
至少四个不共线基座参考点才能求解；建议使用全部五点。检查点号、单位、拟合残差和叠加图。相机自身内参发生变化后，旧外参会因散列不匹配而失效。

## 3. 方块顶面与盒口分别定位

两种表面的基座Z分别是：

```text
block_top: table_z_base_mm + block_top_height_mm
box_rim:   table_z_base_mm + box_rim_height_mm
```

本版支持与基座XY平行的水平表面。若台面或盒口倾斜，应先定义实际平面，不能套用固定Z。若标定板有厚度，测量台面Z时要排除板厚；两种物体高度都从实际台面量起。

流程是原始像素去畸变 → 相机射线 → 转到基座坐标系 → 与指定高度平面求交。没有高度就不能从固定单目像素唯一得到三维位置。板可在完成外参后移走，但相机和从臂基座的相对关系要保持。

采物体图并点选像素：

```bash
uv run --active --no-sync python -m scripts.DualArmLab.calibration capture --purpose objects
uv run --active --no-sync python -m scripts.DualArmLab.calibration pick --image ~/Work/DualArmLab/data/calibration/C01/images/objects/实际文件名.png
```

鼠标点击后终端输出u、v。待完成真实验收后调用：

```bash
uv run --active --no-sync python -m scripts.DualArmLab.calibration map --image ~/Work/DualArmLab/data/calibration/C01/images/objects/实际文件名.png --u 512 --v 384 --surface block_top
```

512、384只是命令示例，必须替换为实际目标像素。盒口使用 `--surface box_rim`。验收前可加 `--preview` 查看计算结果，此时明确标记为未验证、不用于机械臂动作。程序始终只输出位置，不执行抓取。

## 4. 用未参与拟合的点验收

两个高度分别设置工作区中心、左前、右前、左后、右后五处独立点，建议每处重复三帧。真实XYZ来自独立测量，不用本程序预测值回填。样本不能复用内参/外参拟合图和外参参考点。记录测量方法与参考不确定度。

```bash
uv run --active --no-sync python -m scripts.DualArmLab.calibration capture --purpose validation
uv run --active --no-sync python -m scripts.DualArmLab.calibration pick --image ~/Work/DualArmLab/data/calibration/C01/images/validation/实际文件名.png
```

在 `validation_input.csv` 填入相对C01目录的图片路径、u/v、实测XYZ及参考不确定度。`region`使用模板中的五个区域名；重复拍摄可新增行，点号和帧组合不能重复。

```bash
uv run --active --no-sync python -m scripts.DualArmLab.calibration validate
```

验收采用已有±5mm目标的保守定义：每点平面欧氏误差加所填参考不确定度不超过5mm；同时输出XYZ误差供排查。两种高度都必须覆盖中心和四周。通过后只允许在相应四周测试点围成的区域内进行已验证定位；这不是对整个区域或所有姿态的连续精度证明。改动安装、成像模式、参数或高度配置后重新验收。

## 验证程序与阶段边界

```bash
uv run --active --no-sync pytest tests/scripts/test_DualArmLab_c01_calibration.py -q
```

测试覆盖按公共板几何生成的合成图识别、五圆点序、方向码缺失/错误/镜像、内参合成恢复、坐标变换方向、毫米/米错误、两个高度的射线求交、独立点验证以及参数更新失效。合成结果不能充当个人实测参数。

固定主摄与腕摄分别求解。抓取规划、逆运动学、TCP 验证和电机动作另行实现。

技术参考：

- OpenCV camera model / calibration: https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
- OpenCV ArUco canonical corner ordering: https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html
- Concentric-circle perspective/distortion research: https://www.mdpi.com/2076-3417/14/5/1813 （本实现不宣称复现该论文全部算法或精度）

## 可迁移流程与提测约定

此流程提供两个机位各自的内参和独立检查，以及固定主摄的基座外参、两种水平表面定位和独立点验收。电机动作和逆运动学不在此流程内。腕部手眼标定由独立的 handeye 模块执行。

```mermaid
flowchart LR
  A[建立本机相机会话] --> B[采内参图片并求K和D]
  B --> C[新图片检查固定K和D]
  C --> D[测量圆心基座XYZ并求外参]
  D --> E[两个高度独立毫米误差验收]
  E --> F[输出目标基座XYZ]
```

### 环境与设备确认

- 项目使用Python 3.12及以上、NumPy、OpenCV 4.10及以上、PyYAML。依赖版本以仓库锁文件为准。新电脑先按项目安装说明建立环境，再运行本页命令。
- 离线计算和自测支持headless OpenCV，不需要相机、机械臂、GPU、RealSense SDK、RLIA或Placo。实时采集和鼠标点选使用Linux V4L2与图形桌面，并需要GUI版OpenCV。
- 若现有环境只有headless OpenCV，可在专用采图环境中将其替换为兼容的GUI版 `opencv-python`；不要让多个OpenCV wheel覆盖同一个cv2目录。使用本页 `--no-sync` 命令保留已检查的采图环境，重新同步依赖后再次确认GUI可用。
- `init` 将 `camera_device` 留空。运行 `devices` 后明确选择主摄稳定路径；不要直接按video0/video1猜测角色。相机重连改变video编号不会单独使参数失效，设备身份、端口绑定、成像模式和安装关系仍须核对。
- 拍摄前固定焦距/对焦，记录曝光、光照、距离范围、相机安装照片和软件版本。不要在预览与保存间改变分辨率；S保存的是原始分辨率、无叠加标注的帧。

### 独立内参图片检查

另采至少10张未参与内参拟合的图片，覆盖实际工作距离、画面中心和四周，并包含不同倾角。不要挑选与训练图片相同的文件。建议保存所有失败记录，排查后新增数据，不为降低误差而删除不利的验收结果。

```bash
uv run --active --no-sync python -m scripts.DualArmLab.calibration capture --purpose intrinsics_validation
uv run --active --no-sync python -m scripts.DualArmLab.calibration check-intrinsics
```

结果位于 `reports/intrinsics-check-*/held_out_intrinsics.yaml`，记录接受/拒绝原因、每幅图RMS与最大像素误差，以及所用内参散列。这里固定K和D，只拟合每幅新图的板位姿，因此是独立图片上的模型一致性检查；五个点也参与了该图位姿计算，不能把它当独立位姿真值测试或毫米定位精度证明。

当前不把其他设备提测材料中的0.1px门限套到USB单目主摄。五点标定板的实际可用性仍由真实数据决定；若出现边缘误差大、参数不稳定或毫米验收不通过，应补充姿态覆盖、检查打印和测量，必要时评估更丰富的内参靶标。不能将低拟合RMS直接等同于已满足±5mm。

### 基座XYZ输入契约

`base_points.csv` 的表头是：

```csv
point_id,base_x_mm,base_y_mm,base_z_mm
```

点号必须为Q01至Q05。至少四个点完整填写XYZ，建议五个；完全未测的行可以保留空白，部分填写、重复点号、非有限值或单位错误会拒绝。基座坐标系应采用经过实机核验的机械臂定义，右手系，所有位置单位mm。关节角只有经正确模型、零位、方向和TCP偏移转换后，才能作为XYZ来源。记录模型版本、关节映射和核验方法；只存在一个运动学计算接口不代表其绝对位置精度已验证。

`table_z_base_mm` 是实际桌面在基座坐标系中的高度。本版假设桌面和目标表面平行于基座XY。两个目标高度分别相对实际桌面测量，不能以相机距离、标定板厚度或关节角替代。

### 输出接口与失效条件

| 输出                      | 主要字段/约定                                                                                                     | 下游使用方法                                 |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------- | -------------------------------------------- |
| `top_intrinsics.yaml`     | `camera_matrix` 3×3；`distortion_coefficients` 长度5，顺序k1/k2/p1/p2/k3；`image_size` 为宽/高；成像参数单位pixel | 原始像素先去畸变；不能将缩放预览坐标直接输入 |
| `top_to_base.yaml`        | `T_base_from_camera` 4×4；平移单位mm；`p_base = R @ p_camera + t`                                                 | 相机射线变到基座后，与指定Z平面求交          |
| `validation.csv`          | 实测与预测XYZ、XY/XYZ误差、参考不确定度、逐点passed                                                               | 结合summary检查两个高度的覆盖与误差          |
| `validation_summary.yaml` | 整体验收、两个高度的验证范围、输入/参数散列、synthetic标志                                                        | 仅真实数据通过且散列一致时允许已验证定位     |

内外参文件中的 `calibrated_unvalidated` 表示已经求出参数，不是完整物理验收状态；是否通过验收看 `validation_summary.yaml`。修改内参会使旧外参失效；修改基座参考点会要求重做外参；修改高度、安装确认、验收真值或其他setup字段会使原验收失效。`validate` 未通过时仍写出逐点结果，但命令以非零退出码结束。

程序级调用可使用 `workflow.map_pixel(root, image_path, [u, v], surface, preview=False)`，返回 `base_xyz_mm`、`validated_for_this_surface` 和 `robot_command: false`。该接口执行会话/设备/参数/验收范围检查。`core.pixel_to_base` 仅是无文件的数学函数，调用它的下游必须自行履行同等校验。

### 跨电脑、跨设备迁移

| 情况                       | 迁移步骤                                                                                         |
| -------------------------- | ------------------------------------------------------------------------------------------------ |
| 团队成员同步算法           | Git同步源码、公共板JSON/PDF与文档；在本机建立独立环境和仓库外会话                                |
| 换另一台相机，即使型号相同 | 新会话、新内参；重做相机到基座外参及验收                                                         |
| 同一相机换电脑             | 可备份本地会话作追溯；检查设备身份、路径、焦距、分辨率、安装是否一致，先复验；变化按对应阶段重标 |
| 改拍摄分辨率/裁剪/对焦     | 新成像模式单独标定；不要自动复用旧模式参数                                                       |
| 移动主摄或机械臂底座       | 重做外参、台面高度确认和两个高度验收                                                             |
| 只移动目标                 | 在相同水平面、已验证范围内通常不重标；目标高度改变时更新高度并复验                               |

默认 `~/Work/DualArmLab/data/calibration/C01/` 仅存本机数据。不同相机/安装可用全局 `--root` 在 `~/Work/DualArmLab/data/calibration/` 下建立新会话目录；不要覆盖旧会话。备份整套setup、图片及其同名YAML、测量CSV、标定结果、history和reports。提交Git前用 `git status` 检查，个人实测值与原图不提交。D405的IR1/IR2、厂家XML和设备写入工具不用于此USB单目流程。

### 一键离线流程测试

输出目录必须不存在，并位于Git仓库外。下面目录名只是示例，重跑时换新名称：

```bash
uv run --active --no-sync python -m scripts.DualArmLab.calibration self-test --output ~/Work/DualArmLab/data/synthetic/c01-smoke-new
uv run --active --no-sync pytest tests/scripts/test_DualArmLab_c01_calibration.py -q
```

自测生成25幅标定图、13幅独立内参检查图，再运行内参、外参、两个高度各5点验收、预览坐标查询及合成结果拒绝作为真实验收的检查。输出 `self_test_summary.yaml`，始终标明synthetic=true和physical_accuracy_verified=false；禁止输出到默认个人C01目录，不连接设备，不写电机。合成例子的高度和相机参数仅为测试数据。

### 实机提测与交付记录

提交代码PR时可完成离线提测；真实标定是否完成须另列状态。实机记录至少包含：

1. Git提交号、操作系统、Python/OpenCV版本、相机身份/模式与焦距设置。
2. 板版本、打印尺寸实测、安装照片、采集距离/倾角/画面覆盖、原图数量和拒绝原因。
3. 内参拟合误差、独立图片检查结果、基座XYZ测量来源与不确定度、外参参考残差。
4. 两个实际高度上的中心/四周独立验证位置，每处建议3帧；逐点误差、最大误差、失败样本和可用范围。
5. 结果文件路径、参数散列、复测日期和结论：待测/未通过/在已测试点与配置下通过。

最终毫米验收使用独立测量真值，不能把同一运动学模型的预测直接当真值回填。软件测试通过、RMS小或PR已合并，都不能替代实机±5mm验收。

## 与虚实统一接口的单位边界

团队虚实接口的 `T_base_camera` 使用米，C01本地文件和测量CSV按标定约定使用毫米；两者变换方向相同。对接时仅把平移和目标位置除以1000一次，旋转矩阵保持不变。可用 `core.transform_in_meters(extrinsics)` 得到米制矩阵；该函数只转换单位，不替代真实验收、设备身份或安装确认。禁止把整个4×4矩阵除以1000。

联调时把定位程序的输入模式与对应相机的内参对齐。不同分辨率可能有不同的裁切或视场，不能把一套内参直接套用到另一种模式。已有高清数据仅做历史离线检查。新采集使用 640×480 原始画面，另起一轮求内参、畸变和对应外参。

比较同一会话的多个内参候选时，可在同一组独立图片上指定已保存的历史YAML：

```bash
uv run --active --no-sync python -m scripts.DualArmLab.calibration check-intrinsics --intrinsics /absolute/path/to/saved_top_intrinsics.yaml
```

该操作不覆盖当前内参，每次生成单独报告；候选必须匹配同一设备、成像模式、板版本和会话身份。

## 原图分辨率与团队接口交接

固定主摄和腕摄分别保存各自的内参。两路新采集均使用 640×480 原始图像像素。训练模块的默认图像尺寸不变。先把网络输入、带黑边的预览或裁剪框中的坐标还原到原图，保留真实帧的宽和高。不要把 16∶9 画面直接当作 4∶3 画面。

C01 轮次内的矩阵平移使用 mm。团队接口中 `T_A_B` 将 B 系的点变换到 A 系，矩阵平移和输出坐标使用 m。两套文件同名但结构不同，必须用单独目录。交接程序仅将平移从 mm 换算成 m，使用 `T_base_camera = T_base_board @ inv(T_camera_board)` 并复核原有结果。

### 1　只核对原图

在仓库根目录运行。把 `ROUND` 和 `FRAME` 换成本轮目录及其中的外参原图。程序只读取本轮文件，核对相机身份、轮次、原图哈希、板版本、打印间距、图像模式和点序。没有 `--out` 时只显示复算结果。

```bash
ROUND="$HOME/Work/DualArmLab/图片/第001次标定"
FRAME="外参采图/Q01.png"
python -m scripts.DualArmLab.calibration.handoff --root "$ROUND" --image "$FRAME"
python -m scripts.DualArmLab.calibration.handoff --root "$ROUND" --image "$FRAME" --out "$ROUND/团队接口/板位复核-01"
```

这个阶段只有 `top_intrinsics.yaml`、`T_camera_board.yaml` 和 `board_pairs_template.csv`。后者已有点号、板坐标和原图像素，基座列留空。Q03 原点属于标定板。模板供两组对点，求解时统一将测得的基座坐标填入本轮的 `base_points.csv`。请勿把模板、板坐标、机械臂模型原点或团队合成示例当作实测输入。

### 2　核对主摄到底座的外参

按本手册第 2 节实测。若桌面确已测得平行于底座 XY，在本轮 `setup.yaml` 记录 `table_parallel_base_xy_confirmed: true`，并填写实际 `table_z_base_mm`、`base_xyz_source`，确认装置未移动后记录 `same_fixed_setup_confirmed: true`。台面有倾角时，应先建立实际平面模型，不能使用这个水平面导出入口。完成上述核对再求解。

```bash
python -m scripts.DualArmLab.calibration --root "$ROUND" extrinsics --image "$ROUND/$FRAME"
python -m scripts.DualArmLab.calibration.handoff --root "$ROUND" --image "$FRAME" --with-base --out "$ROUND/团队接口/底座复核-01"
```

此时新增 `top_to_base.yaml`，状态为待独立验收。曾经求解成功的同一轮无需重复运行第一行。相机、底座或标定板发生相对移动时，重新拍摄与测量对应点。所有导出目录必须位于 Git 之外，使用新名称保留历史。

### 3　核对两个高度的独立点

按第 4 节采集独立验证图，将实测数据写入 `validation_input.csv`。方块和盒口分别采用自己的实际高度。每个高度至少含工作区中心及四周，建议每点重新对准三次。每条记录的平面欧氏误差加参考测量不确定度都应不超过 5 mm。

```bash
python -m scripts.DualArmLab.calibration --root "$ROUND" validate
OUT="$ROUND/团队接口/独立验收-01"
python -m scripts.DualArmLab.calibration.handoff --root "$ROUND" --image "$FRAME" --with-validation --out "$OUT"
python scripts/DualArmLab/so101.py calibration-check --calibration-dir "$OUT" --image-wh 640 480 --max-error-mm 5 --json
```

团队 main V1 只接受 640×480，使用该版本时省略 `--image-wh 640 480`。历史高清原图仅限离线复核。若在本分支导出历史数据，须显式传 `--native-size`，读取时传 `--image-wh 宽 高`。该扩展不能交给只接受 640×480 的旧版读取器。调用 Python 接口时从实际帧传入 `image_wh=(frame.shape[1], frame.shape[0])`。

`--with-validation` 重新读取原图和独立点，检查两个高度、空间覆盖和误差上限，再用团队程序复算。C01 的 `block_top`、`box_rim` 对应团队的 `cube_top`、`box_opening`。交接目录写入团队格式的 `validation.csv` 和 `validation_summary.yaml`。外参文件保留求解阶段的状态，验收状态以同目录的摘要和可追溯原始记录为准。团队命令的误差阈值单独检查测得的误差，不能代替 C01 的参考不确定度和覆盖范围检查。合成数据始终标记为 synthetic。真实结果只适用于本轮机位、图像模式、目标平面和验收点覆盖区域，不会自动控制机械臂。
