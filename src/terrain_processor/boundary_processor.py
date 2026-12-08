"""
风场边界处理模块

负责风场边界数据的加载、验证、内缩和栅格化
"""

import logging
from pathlib import Path
from typing import Optional, Tuple
import geopandas as gpd
from shapely.geometry import Polygon, LineString, MultiPolygon
import rasterio
from rasterio import features
import numpy as np

logger = logging.getLogger(__name__)


class BoundaryProcessor:
    """风场边界处理器"""

    def __init__(self, output_dir: Path):
        """
        初始化边界处理器

        Args:
            output_dir: 输出目录
        """
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_boundary(self, boundary_path: Path) -> gpd.GeoDataFrame:
        """
        加载风场边界数据

        支持格式：KML, KMZ, GPKG
        几何类型：Polygon或LineString（闭合）

        Args:
            boundary_path: 边界文件路径

        Returns:
            GeoDataFrame对象

        Raises:
            ValueError: 文件格式不支持或几何类型无效
        """
        logger.info(f"加载风场边界: {boundary_path}")

        # 统一矢量读取（KML/KMZ/GPKG）
        from src.data_loader.vector_loader import read_vector_file
        try:
            gdf = read_vector_file(boundary_path)

            logger.info(f"边界数据加载成功，共{len(gdf)}个要素")
            logger.info(f"原始坐标系: {gdf.crs}")

            return gdf

        except Exception as e:
            raise ValueError(f"边界文件加载失败: {e}")

    def validate_and_convert_boundary(self, gdf: gpd.GeoDataFrame) -> Polygon:
        """
        验证并转换边界几何

        Args:
            gdf: GeoDataFrame对象

        Returns:
            Polygon对象

        Raises:
            ValueError: 几何类型无效或边界不闭合
        """
        logger.info("验证边界几何")

        # 取第一个要素
        if len(gdf) == 0:
            raise ValueError("边界文件为空")

        geom = gdf.geometry.iloc[0]

        # 处理MultiPolygon
        if isinstance(geom, MultiPolygon):
            logger.info("检测到MultiPolygon，取面积最大的多边形")
            geom = max(geom.geoms, key=lambda p: p.area)

        # 转换LineString为Polygon
        if isinstance(geom, LineString):
            logger.info("检测到LineString，转换为Polygon")
            if not geom.is_closed:
                raise ValueError("LineString边界未闭合")
            geom = Polygon(geom)

        # 验证是否为Polygon
        if not isinstance(geom, Polygon):
            raise ValueError(f"不支持的几何类型: {type(geom)}")

        # 验证几何有效性
        if not geom.is_valid:
            logger.warning("边界几何无效，尝试修复")
            geom = geom.buffer(0)
            if not geom.is_valid:
                raise ValueError("边界几何无效且无法修复")

        logger.info(f"边界验证通过，面积: {geom.area:.2f} 平方单位")
        return geom

    def inset_boundary(
        self,
        boundary_geom: Polygon,
        inset_distance: float
    ) -> Polygon:
        """
        边界内缩

        Args:
            boundary_geom: 边界几何对象
            inset_distance: 内缩距离（米）

        Returns:
            内缩后的边界几何对象

        Raises:
            ValueError: 内缩后边界消失
        """
        if inset_distance <= 0:
            logger.info("内缩距离为0，跳过内缩")
            return boundary_geom

        logger.info(f"边界内缩: {inset_distance}米")

        # 负缓冲实现内缩
        inset_geom = boundary_geom.buffer(-inset_distance)

        # 验证内缩后的边界
        if inset_geom.is_empty:
            raise ValueError(f"内缩距离{inset_distance}米过大，边界完全消失")

        if isinstance(inset_geom, MultiPolygon):
            logger.warning("内缩后产生多个多边形，取面积最大的")
            inset_geom = max(inset_geom.geoms, key=lambda p: p.area)

        logger.info(f"边界内缩完成，面积: {inset_geom.area:.2f} 平方单位")
        return inset_geom

    def reproject_boundary(
        self,
        gdf: gpd.GeoDataFrame,
        target_crs: str
    ) -> gpd.GeoDataFrame:
        """
        重投影边界到目标坐标系

        Args:
            gdf: GeoDataFrame对象
            target_crs: 目标坐标系（如"EPSG:4525"）

        Returns:
            重投影后的GeoDataFrame对象
        """
        if gdf.crs is None:
            logger.warning("边界数据缺少坐标系信息，假设为WGS84")
            gdf = gdf.set_crs("EPSG:4326")

        if gdf.crs.to_string() == target_crs:
            logger.info("边界坐标系已是目标坐标系，跳过重投影")
            return gdf

        logger.info(f"重投影边界: {gdf.crs} -> {target_crs}")
        gdf_reprojected = gdf.to_crs(target_crs)
        logger.info("边界重投影完成")

        return gdf_reprojected

    def rasterize_boundary(
        self,
        boundary_geom: Polygon,
        reference_raster_path: Path,
        output_path: Optional[Path] = None
    ) -> Path:
        """
        将边界栅格化

        Args:
            boundary_geom: 边界几何对象
            reference_raster_path: 参考栅格文件路径（用于获取分辨率和范围）
            output_path: 输出文件路径（可选）

        Returns:
            栅格化后的边界掩码文件路径
        """
        if output_path is None:
            output_path = self.output_dir / "boundary_mask.tif"

        logger.info("栅格化边界")

        with rasterio.open(reference_raster_path) as src:
            # 栅格化
            mask = features.rasterize(
                [(boundary_geom, 1)],
                out_shape=src.shape,
                transform=src.transform,
                fill=0,
                all_touched=False,
                dtype=rasterio.uint8
            )

            # 保存掩码
            meta = src.meta.copy()
            meta.update(dtype=rasterio.uint8, compress='lzw', count=1)

            with rasterio.open(output_path, 'w', **meta) as dst:
                dst.write(mask, 1)

        logger.info(f"边界栅格化完成: {output_path}")
        return output_path

    def check_self_intersection(self, boundary_geom: Polygon) -> bool:
        """
        检查边界是否自相交

        Args:
            boundary_geom: 边界几何对象

        Returns:
            True表示自相交，False表示不自相交
        """
        if not boundary_geom.is_simple:
            logger.warning("警告：边界存在自相交")
            return True
        return False

    def get_boundary_info(self, boundary_geom: Polygon, crs: str) -> dict:
        """
        获取边界信息

        Args:
            boundary_geom: 边界几何对象
            crs: 坐标系

        Returns:
            边界信息字典
        """
        bounds = boundary_geom.bounds
        centroid = boundary_geom.centroid

        info = {
            "area": boundary_geom.area,
            "perimeter": boundary_geom.length,
            "bounds": {
                "minx": bounds[0],
                "miny": bounds[1],
                "maxx": bounds[2],
                "maxy": bounds[3]
            },
            "centroid": {
                "x": centroid.x,
                "y": centroid.y
            },
            "crs": crs
        }

        logger.info("边界信息:")
        logger.info(f"  面积: {info['area']:.2f} 平方米")
        logger.info(f"  周长: {info['perimeter']:.2f} 米")
        logger.info(f"  中心: ({info['centroid']['x']:.2f}, {info['centroid']['y']:.2f})")

        return info
