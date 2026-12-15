# 视觉标定离线样例

从 DualArmLab 仓库根目录执行。第一条命令只需 Python、NumPy、OpenCV 和 PyYAML。

```bash
# 复算一个像素并检查十个独立点
python scripts/DualArmLab/so101.py calibration-check --calibration-dir examples/DualArmLab/calibration --pixel 299.91627215 280.21953308 --height-mm 30

# 按板系和底座系对应点配准
python scripts/DualArmLab/so101.py calibration-check --board-pairs examples/DualArmLab/calibration/board_pairs.csv

# 使用装有 LeRobot kinematics 的环境复算固定探针偏移
python scripts/DualArmLab/so101.py calibrate-tcp --kind probe --samples examples/DualArmLab/calibration/pivot.jsonl
```

应分别得到主摄投影 `(260, −60, 30) mm`、板原点 `(260, −60, 5) mm`、探针在工具系的偏移 `(3, −2, 12) mm`。`validation.csv` 中故意设置了 0.5 mm 水平探针误差。全部为合成几何，不能给实机使用。

## 交接材料

- [现场流程与程序接口](../../../docs/DualArmLab/视觉标定与机械臂交接.md)写明矩阵方向、单位、机位和现场验收顺序。
- `top_intrinsics.yaml` 与 `top_to_base.yaml` 展示主摄必填字段。腕摄文件成对提供，可在主摄通过后补交。
- [空白板点表](board_pairs_template.csv)预留五个点号。请依据实际板版图核实编号、方向和单位，另存为 `board_pairs.csv`。板系与底座系的 XYZ 填毫米。
- [空白验收表](validation_template.csv)预留两个高度、每个高度五点、每点三次。另存为 `validation.csv`。一轮只测部分点时只保留已测行，缺项不要写零。
- 个人标定文件在仓库外按版本存放，例如 `~/dualarmlab-calibration/C01/`。保留 `source: synthetic` 的原样例，实测文件单独填写 `source: real` 和实测标定号。
