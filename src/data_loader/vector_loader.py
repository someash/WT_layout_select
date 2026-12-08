"""
矢量文件统一读取模块

为风场边界、敏感因素、既有点位等所有矢量图层提供统一的读取入口，
保证 KML / KMZ / GPKG 三种格式行为一致。
"""

import logging
from pathlib import Path
import geopandas as gpd

logger = logging.getLogger(__name__)

# 支持的矢量格式后缀
SUPPORTED_VECTOR_SUFFIXES = {'.kml', '.kmz', '.gpkg'}


def read_vector_file(path) -> gpd.GeoDataFrame:
    """
    统一读取矢量文件（KML / KMZ / GPKG）

    Args:
        path: 矢量文件路径（str 或 Path）

    Returns:
        GeoDataFrame

    Raises:
        ValueError: 不支持的格式或文件不存在
    """
    path = Path(path)
    if not path.exists():
        raise ValueError(f"矢量文件不存在: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_VECTOR_SUFFIXES:
        raise ValueError(
            f"不支持的矢量格式: {suffix}（文件: {path.name}）。"
            f"支持: {sorted(SUPPORTED_VECTOR_SUFFIXES)}"
        )

    # KML/KMZ 需显式指定 KML 驱动（部分环境的 geopandas 不能自动识别）
    if suffix in ('.kml', '.kmz'):
        gdf = gpd.read_file(path, driver='KML')
    else:
        gdf = gpd.read_file(path)

    return gdf
