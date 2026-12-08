"""
敏感因素处理模块

负责敏感因素数据的加载、缓冲区计算和合并
"""

import logging
from pathlib import Path
from typing import List, Optional
import geopandas as gpd
from shapely.geometry import Point, LineString, Polygon, MultiPolygon
from shapely.ops import unary_union
import rasterio
from rasterio import features
import numpy as np

logger = logging.getLogger(__name__)


class SensitiveProcessor:
    """敏感因素处理器"""

    def __init__(self, output_dir: Path):
        """
        初始化敏感因素处理器

        Args:
            output_dir: 输出目录（sensitivebuffer/）
        """
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_sensitive_factor(
        self,
        factor_path: Path,
        factor_type: str
    ) -> Optional[gpd.GeoDataFrame]:
        """
        加载敏感因素数据

        Args:
            factor_path: 敏感因素文件路径
            factor_type: 几何类型（point/line/polygon）

        Returns:
            GeoDataFrame对象，如果文件不存在返回None
        """
        if not factor_path.exists():
            logger.warning(f"敏感因素文件不存在，跳过: {factor_path}")
            return None

        logger.info(f"加载敏感因素: {factor_path}")

        try:
            # 统一矢量读取（KML/KMZ/GPKG）
            from src.data_loader.vector_loader import read_vector_file
            gdf = read_vector_file(factor_path)

            logger.info(f"敏感因素加载成功，共{len(gdf)}个要素")

            # 验证几何类型
            self._validate_geometry_type(gdf, factor_type)

            return gdf

        except Exception as e:
            logger.error(f"敏感因素加载失败: {e}")
            return None

    def _validate_geometry_type(self, gdf: gpd.GeoDataFrame, expected_type: str):
        """
        验证几何类型

        Args:
            gdf: GeoDataFrame对象
            expected_type: 期望的几何类型（point/line/polygon）
        """
        geom_types = gdf.geometry.geom_type.unique()

        type_mapping = {
            'point': ['Point', 'MultiPoint'],
            'line': ['LineString', 'MultiLineString'],
            'polygon': ['Polygon', 'MultiPolygon']
        }

        expected_types = type_mapping.get(expected_type, [])

        for geom_type in geom_types:
            if geom_type not in expected_types:
                logger.warning(
                    f"几何类型不匹配: 期望{expected_type}，实际包含{geom_type}"
                )

    def create_buffer(
        self,
        gdf: gpd.GeoDataFrame,
        buffer_distance: float,
        factor_name: str,
        target_crs: str
    ) -> gpd.GeoDataFrame:
        """
        创建缓冲区

        Args:
            gdf: GeoDataFrame对象
            buffer_distance: 缓冲距离（米）
            factor_name: 敏感因素名称
            target_crs: 目标坐标系

        Returns:
            缓冲区GeoDataFrame对象
        """
        logger.info(f"创建缓冲区: {factor_name}, 距离={buffer_distance}米")

        # 重投影到目标坐标系
        if gdf.crs is None:
            logger.warning("敏感因素数据缺少坐标系信息，假设为WGS84")
            gdf = gdf.set_crs("EPSG:4326")

        if gdf.crs.to_string() != target_crs:
            logger.info(f"重投影敏感因素: {gdf.crs} -> {target_crs}")
            gdf = gdf.to_crs(target_crs)

        # 创建缓冲区
        gdf_buffer = gdf.copy()
        gdf_buffer['geometry'] = gdf.geometry.buffer(
            buffer_distance,
            cap_style=1,  # round
            join_style=1  # round
        )

        logger.info(f"缓冲区创建完成，共{len(gdf_buffer)}个缓冲区")
        return gdf_buffer

    def save_buffer(
        self,
        gdf_buffer: gpd.GeoDataFrame,
        factor_name: str,
        save_kml: bool = True,
        save_gpkg: bool = True
    ):
        """
        保存缓冲区结果

        Args:
            gdf_buffer: 缓冲区GeoDataFrame对象
            factor_name: 敏感因素名称
            save_kml: 是否保存KML格式
            save_gpkg: 是否保存GPKG格式
        """
        # 保存GPKG格式
        if save_gpkg:
            gpkg_path = self.output_dir / f"{factor_name}_buffer.gpkg"
            gdf_buffer.to_file(gpkg_path, driver='GPKG')
            logger.info(f"缓冲区已保存(GPKG): {gpkg_path}")

        # 保存KML格式
        if save_kml:
            kml_path = self.output_dir / f"{factor_name}_buffer.kml"
            # KML需要WGS84坐标系
            gdf_wgs84 = gdf_buffer.to_crs("EPSG:4326")
            gdf_wgs84.to_file(kml_path, driver='KML')
            logger.info(f"缓冲区已保存(KML): {kml_path}")

    def merge_buffers(
        self,
        buffer_gdfs: List[gpd.GeoDataFrame],
        target_crs: str
    ) -> gpd.GeoDataFrame:
        """
        合并所有缓冲区

        Args:
            buffer_gdfs: 缓冲区GeoDataFrame列表
            target_crs: 目标坐标系

        Returns:
            合并后的GeoDataFrame对象
        """
        if not buffer_gdfs:
            logger.warning("没有缓冲区需要合并")
            return gpd.GeoDataFrame(geometry=[], crs=target_crs)

        logger.info(f"合并{len(buffer_gdfs)}个缓冲区")

        # 合并所有几何对象
        all_geoms = []
        for gdf in buffer_gdfs:
            all_geoms.extend(gdf.geometry.tolist())

        # 使用unary_union合并
        merged_geom = unary_union(all_geoms)

        # 创建新的GeoDataFrame
        gdf_merged = gpd.GeoDataFrame(
            {'geometry': [merged_geom]},
            crs=target_crs
        )

        logger.info("缓冲区合并完成")
        return gdf_merged

    def rasterize_buffer(
        self,
        gdf_buffer: gpd.GeoDataFrame,
        reference_raster_path: Path,
        output_path: Optional[Path] = None
    ) -> Path:
        """
        将缓冲区栅格化

        Args:
            gdf_buffer: 缓冲区GeoDataFrame对象
            reference_raster_path: 参考栅格文件路径
            output_path: 输出文件路径（可选）

        Returns:
            栅格化后的缓冲区掩码文件路径
        """
        if output_path is None:
            output_path = self.output_dir / "sensitive_buffer_mask.tif"

        logger.info("栅格化缓冲区")

        with rasterio.open(reference_raster_path) as src:
            # 确保坐标系一致
            if gdf_buffer.crs.to_string() != src.crs.to_string():
                logger.info(f"重投影缓冲区: {gdf_buffer.crs} -> {src.crs}")
                gdf_buffer = gdf_buffer.to_crs(src.crs)

            # 栅格化
            shapes = [(geom, 1) for geom in gdf_buffer.geometry]
            mask = features.rasterize(
                shapes,
                out_shape=src.shape,
                transform=src.transform,
                fill=0,
                all_touched=True,  # 边界像素包含
                dtype=rasterio.uint8
            )

            # 保存掩码
            meta = src.meta.copy()
            meta.update(dtype=rasterio.uint8, compress='lzw', count=1)

            with rasterio.open(output_path, 'w', **meta) as dst:
                dst.write(mask, 1)

        logger.info(f"缓冲区栅格化完成: {output_path}")
        return output_path

    def check_geometry_validity(self, gdf: gpd.GeoDataFrame) -> bool:
        """
        检查几何有效性

        Args:
            gdf: GeoDataFrame对象

        Returns:
            True表示所有几何有效，False表示存在无效几何
        """
        invalid_count = (~gdf.geometry.is_valid).sum()

        if invalid_count > 0:
            logger.warning(f"警告：存在{invalid_count}个无效几何对象")
            logger.warning("尝试修复无效几何...")

            # 尝试修复
            gdf['geometry'] = gdf.geometry.buffer(0)

            # 再次检查
            invalid_count_after = (~gdf.geometry.is_valid).sum()
            if invalid_count_after > 0:
                logger.warning(f"修复后仍有{invalid_count_after}个无效几何对象")
                return False
            else:
                logger.info("无效几何修复成功")

        return True
