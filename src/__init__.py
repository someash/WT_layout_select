"""
山地风机选点系统 (Mountain Wind Turbine Siting System)

基于贪心算法在山地地形上进行风机点位的智能选择系统。

模块说明:
- data_loader: 数据加载模块
- terrain_processor: 地形处理模块
- site_selector: 选点算法模块
- visualizer: 可视化模块
"""

__version__ = "0.1.0"
__author__ = "Your Name"

from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent

# 数据目录
DATA_DIR = PROJECT_ROOT / "data"
DEM_DIR = DATA_DIR / "dem"
BOUNDARY_DIR = DATA_DIR / "boundary"
SENSITIVE_DIR = DATA_DIR / "sensitive"
WIND_POWER_DIR = DATA_DIR / "wind_power"

# 输出目录
OUTPUT_DIR = PROJECT_ROOT / "output"
RESULT_DIR = OUTPUT_DIR / "results"
FIGURE_DIR = OUTPUT_DIR / "figures"
LOG_DIR = OUTPUT_DIR / "logs"

__all__ = [
    "__version__",
    "__author__",
    "PROJECT_ROOT",
    "DATA_DIR",
    "DEM_DIR",
    "BOUNDARY_DIR",
    "SENSITIVE_DIR",
    "WIND_POWER_DIR",
    "OUTPUT_DIR",
    "RESULT_DIR",
    "FIGURE_DIR",
    "LOG_DIR",
]
