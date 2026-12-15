# 用途  标记 DualArmLab 工具包，供视觉、标定和真机程序从同一位置导入。
# 环境  在仓库根目录执行 conda activate dualarmlab
# 入口  终端用 so101.py，Python 程序从 scripts.DualArmLab 的子模块导入所需接口。
# 帮助  python scripts/DualArmLab/so101.py --help
# 示例  from scripts.DualArmLab.vision_calibration import TopCalibration
# 说明  导入包本身不加载硬件、运动学、相机或训练依赖。
# 保留已有的 DualArmLab 目录大小写，兼容仓库内的命令和导入路径。
# ruff: noqa: N999
"""DualArmLab 的 SO-101 本地工具。各子模块按需导入。"""
