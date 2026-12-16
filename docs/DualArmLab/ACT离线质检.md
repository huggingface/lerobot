# ACT 训练数据离线质检

用于首批单块示教。规则见[实验细则第 3～5 节](README.md)、[虚实统一接口 V1.0 第 4、6 节](虚实统一接口与数据采集规范-v1.0.md)和[示教验收工作簿](SO101-首批示教与验收.xlsx)的“批次”“示教”“真机”“留档”页。

## VS Code 终端

用 VS Code 打开仓库根目录，选择装有本仓库 LeRobot 和 `dataset` 依赖的 Python 3.12 环境。以下命令不会启动训练或打开设备。

```bash
# 激活项目环境
conda activate dualarmlab

# 运行合成样例
python scripts/DualArmLab/so101.py dataset-check --manifest examples/DualArmLab/act_qc/manifest.json --frames examples/DualArmLab/act_qc/frames.csv

# 用较短的动作窗口检查同一批数据，向终端输出 JSON
python scripts/DualArmLab/so101.py dataset-check --manifest examples/DualArmLab/act_qc/manifest.json --frames examples/DualArmLab/act_qc/frames.csv --chunk-size 3 --json

# 仅当环境缺少 pytest 时安装测试工具
python -m pip install "pytest>=8.1,<10"

# 跑合成数据测试，含本地 LeRobot v3 写入与回读
python -m pytest -q tests/scripts/test_DualArmLab_dataset_check.py
```

合成样例中三份原始数据集各有第 0 集。训练集含两段相邻的 6 帧和 7 帧，验证集含一段 6 帧。默认从 [train_act.yaml](../../configs/DualArmLab/train_act.yaml) 读取 `chunk_size`。当 K 为 30 时应检查 19 个窗口，预计补齐 500 步。样例中的 real 和 sim 是模拟的来源标签，不能计入正式实验。

## 准备本地输入

**将训练集和验证集放在同一份清单中检查**。单独检查一组片段时，终端和 JSON 的 `warnings` 会提示无法完整检查跨集合泄漏。保留原始 episode。将以下两个 UTF-8 文件放在本地实验目录，文件名可自定。

### 1. 质检清单 JSON

按[合成清单](../../examples/DualArmLab/act_qc/manifest.json)整理工作簿和批次说明。工具不改写或计算 Excel 公式。这份清单用于汇总多个批次，和每个批次随附的 V1 `manifest.json` 分开保存。

| `episodes` 中每条原片的字段 | 来源与含义 |
|---|---|
| `trial_id`、`batch_id`、`episode_index` | 工作簿编号、批次和集内序号。序号从 0 起，取原始集号，不能用 T01 中的数字代替 |
| `dataset_id`、`source` | 按批次关联“批次”页的实际数据集 ID，从批次说明取 `real` 或 `sim`。每批独立 ID |
| `split` | 试录 PIL → `pilot`，训练 T → `train`，验证 V → `val`，换框位 D → `control`，验收 A → `acceptance`，留档 → `archive` |
| `cube`、`box` | 方块区 P1～P5、框位 B1～B3。按实际布局核对 |
| `status`、`total_frames`、`S`、`G`、`L`、`B`、`R`、`E` | 试录、训练、验证取“示教”页 Q 列记录状态（须为“合格”）、I 列总帧数、J～O 列六个原始帧号。仅登记有原片的试次，失败重录保留原编号并单独留档 |

- **原片归属**按 `(dataset_id, episode_index)` 唯一确定。训练和验证分批，同一原片的相邻帧、裁剪及标注跟随原用途。失败条目可留在原批次。试录、换框位、验收和留档均不能进入 ACT 训练或验证。
- **冻结布局**为 P1/B3、P2/B1、P3/B2、P4/B3、P5/B1。真机与仿真均保留给验收。训练和验证可使用相同的非冻结组合，实际落点是否不同仍需核对场地记录。
- **阶段帧**必须为整数，满足 `0 ≤ S < G < L < B < R < E < total_frames`。保留 `[S, E+1)`，例如 42 到 218 共 177 帧。

`clips` 每条对应一个独立派生 episode。填派生 `dataset_id`、`episode_index`、`split`，用 `source_dataset_id`、`source_episode_index` 指回原片。每个派生数据集只装一种用途，不能与原片同 ID。每条原片只计一次。按实际 `meta/episodes` 填全局半开区间 `[dataset_from_index, dataset_to_index)`。若已用 `--dataset` 指向该数据集，可省略这两个字段，若填写则与磁盘比对。

可选的 `annotations` 每条填 `source_dataset_id`、`source_episode_index`、`source_frame_index` 和 `split`。例如训练原片中 S 之前抽取的起始图也不能分给验证集。

### 2. 派生帧映射 CSV

参考[合成帧表](../../examples/DualArmLab/act_qc/frames.csv)。请从裁剪记录导出实际映射，避免按期望的 S/E 反推一份表来验证自身。每个派生数据集从第 0 集、第 0 行开始，提交所有集。每集的行按实际读取顺序排列。

| 列 | 含义 |
|---|---|
| `dataset_id,episode_index,index,frame_index` | 派生数据集、派生集号、数据集全局行号、从 0 重排的集内帧号 |
| `source_dataset_id,source_episode_index` | 本行来自的完整原片，须与清单一致 |
| `top,wrist,state,action` | 四路实际使用的**原始 episode 内帧号**，应逐行等于 `S + frame_index`，最后一行为 E。使用已完成时间配对的帧号，勿填相机硬件序号、控制序号或关节值 |
| 可选 `action_indices,action_is_pad` | 两列同时提供，每行各填一个长度为 K 的 JSON 数组，分别为采样器实际取用的派生数据集全局行号和布尔填充标志，含逗号的 CSV 单元格用双引号包裹 |

对每个起点，工具调用 LeRobot 的 `delta_window`，把依据元数据取到的结果与逐帧映射独立确定的片段边界比较。K 取预测长度。以全局行 5 为上一集末行为例，K 为 3 时，取值必须为 `[5,5,5]`，填充标志为 `[false,true,true]`。即使后两步已标填充，也不能读取下一集的行 6、7。提供可选列时再核对实际窗口，未提供时报告的 `recorded_windows` 为 0。

## 比对本地 LeRobot v3 数据集

```bash
# 将 ID 和目录换成清单中的派生数据集和本地路径
python scripts/DualArmLab/so101.py dataset-check \
  --manifest ~/data/qc.json --frames ~/data/frames.csv \
  --dataset local/act_train ~/data/train --dataset local/act_val ~/data/val --json
```

每个 `--dataset ID DIR` 直接核对该目录的 `meta/info.json`、`meta/episodes` 集边界和 `data` 中的索引列。未指定目录时仅检查清单和帧映射。退出码 0 表示所提供的索引通过，1 表示发现异常或输入不可读，2 表示命令参数错误。按报告中的错误码、清单位置、原集号和 CSV 行号定位。同一片段的同类逐帧错误只报第一处。

本工具不改数据、不解码视频，也不验证画面内容或重新做时间配对。来源映射和工作簿复核结果需要由采集与裁剪环节如实提供。双摄时序沿用[录像与日志报告](运行与联调.md)。
