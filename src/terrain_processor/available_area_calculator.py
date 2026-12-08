"""
可用区域计算模块

负责整合所有约束条件，生成最终可用区域
"""

import logging
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import rasterio
from rasterio import features
import geopandas as gpd
from shapely.geometry import shape, mapping

logger = logging.getLogger(__name__)


class AvailableAreaCalculator:
    """可用区域计算器"""

    def __init__(self, output_dir: Path):
        """
        初始化可用区域计算器

        Args:
            output_dir: 输出目录（finalmap/）
        """
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def calculate_available_area(
        self,
        geomorphon_mask_path: Path,
        boundary_mask_path: Path,
        sensitive_mask_path: Optional[Path],
        wind_power_coverage_mask_path: Optional[Path],
        reference_raster_path: Path,
        existing_mask_path: Optional[Path] = None,
        output_prefix: str = "available_area"
    ) -> Tuple[Path, Path, Path, Optional[Path]]:
        """
        计算可用区域

        Args:
            geomorphon_mask_path: 地貌适宜性掩码路径
            boundary_mask_path: 风场边界掩码路径
            sensitive_mask_path: 敏感因素避让掩码路径（可选）
            wind_power_coverage_mask_path: 风功率密度覆盖掩码路径（可选）
            reference_raster_path: 参考栅格路径（用于获取元数据）
            existing_mask_path: 现有点位避让掩码路径（可选，已建风机椭圆预占）
            output_prefix: 输出文件前缀

        Returns:
            (TIF路径, GPKG路径, KML路径, 剔除区域KML路径)
        """
        logger.info("开始计算可用区域")

        # 读取各掩码
        with rasterio.open(geomorphon_mask_path) as src:
            geomorphon_mask = src.read(1).astype(bool)
            logger.info(f"地貌适宜性掩码: {geomorphon_mask.sum()} 个像素")

        with rasterio.open(boundary_mask_path) as src:
            boundary_mask = src.read(1).astype(bool)
            logger.info(f"风场边界掩码: {boundary_mask.sum()} 个像素")

        # 叠加约束条件
        available_mask = geomorphon_mask & boundary_mask

        # 如果有敏感因素掩码，排除敏感区域
        if sensitive_mask_path is not None and sensitive_mask_path.exists():
            with rasterio.open(sensitive_mask_path) as src:
                sensitive_mask = src.read(1).astype(bool)
                logger.info(f"敏感因素避让掩码: {sensitive_mask.sum()} 个像素")
                available_mask = available_mask & (~sensitive_mask)

        # 如果有现有点位避让掩码，排除已建风机占用的区域
        if existing_mask_path is not None and existing_mask_path.exists():
            with rasterio.open(existing_mask_path) as src:
                existing_mask = src.read(1).astype(bool)
                logger.info(f"现有点位避让掩码: {existing_mask.sum()} 个像素")
                available_mask = available_mask & (~existing_mask)

        # 记录叠加敏感因素后的可用区域
        available_before_wind_power = available_mask.sum()

        # 如果有风功率密度覆盖掩码，排除无覆盖区域
        excluded_by_wind_power_mask = None
        excluded_kml_path = None

        if wind_power_coverage_mask_path is not None and wind_power_coverage_mask_path.exists():
            with rasterio.open(wind_power_coverage_mask_path) as src:
                wind_power_coverage_mask = src.read(1).astype(bool)
                logger.info(f"风功率密度覆盖掩码: {wind_power_coverage_mask.sum()} 个像素有覆盖")

                # 计算被风功率密度约束剔除的区域
                excluded_by_wind_power_mask = available_mask & (~wind_power_coverage_mask)
                excluded_pixels = excluded_by_wind_power_mask.sum()

                if excluded_pixels > 0:
                    # 读取参考栅格元数据
                    with rasterio.open(reference_raster_path) as ref_src:
                        transform = ref_src.transform
                        crs = ref_src.crs
                        pixel_area = abs(transform.a * transform.e)

                    excluded_area_m2 = excluded_pixels * pixel_area
                    excluded_ratio = excluded_pixels / available_before_wind_power * 100

                    logger.warning(f"警告：发现{excluded_pixels}个像素无风功率密度数据")
                    logger.warning(f"  剔除面积: {excluded_area_m2:.2f} 平方米 ({excluded_area_m2/10000:.2f} 公顷)")
                    logger.warning(f"  占可用区域比例: {excluded_ratio:.1f}%")
                    logger.warning(f"  这些区域已从可用区域中剔除")

                    # 输出被剔除区域的KML
                    excluded_kml_path = self._save_excluded_area_kml(
                        excluded_by_wind_power_mask,
                        transform,
                        crs,
                        self.output_dir / "excluded_by_wind_power.kml"
                    )

                # 更新可用区域
                available_mask = available_mask & wind_power_coverage_mask

        # 统计可用区域
        available_pixels = available_mask.sum()
        logger.info(f"最终可用区域: {available_pixels} 个像素")

        # 读取参考栅格元数据
        with rasterio.open(reference_raster_path) as src:
            meta = src.meta.copy()
            transform = src.transform
            crs = src.crs

            # 计算可用面积
            pixel_area = abs(transform.a * transform.e)  # 像素面积（平方米）
            available_area_m2 = available_pixels * pixel_area
            logger.info(f"可用面积: {available_area_m2:.2f} 平方米 ({available_area_m2/10000:.2f} 公顷)")

        # 保存TIF格式
        tif_path = self.output_dir / f"{output_prefix}.tif"
        self._save_mask_as_tif(available_mask, meta, tif_path)

        # 矢量化并保存GPKG和KML格式
        gpkg_path = self.output_dir / f"{output_prefix}.gpkg"
        kml_path = self.output_dir / f"{output_prefix}.kml"
        self._vectorize_and_save(available_mask, transform, crs, gpkg_path, kml_path)

        logger.info("可用区域计算完成")
        return tif_path, gpkg_path, kml_path, excluded_kml_path

    def _save_excluded_area_kml(
        self,
        excluded_mask: np.ndarray,
        transform,
        crs,
        output_path: Path
    ) -> Path:
        """
        保存被剔除区域为KML格式

        Args:
            excluded_mask: 被剔除区域掩码
            transform: 仿射变换
            crs: 坐标系
            output_path: 输出文件路径

        Returns:
            输出文件路径
        """
        logger.info("矢量化被剔除区域（无风功率密度覆盖）")

        # 矢量化
        shapes_gen = features.shapes(
            excluded_mask.astype(np.uint8),
            mask=excluded_mask,
            transform=transform
        )

        # 转换为几何对象列表
        geometries = []
        for geom, value in shapes_gen:
            if value == 1:
                geometries.append(shape(geom))

        if not geometries:
            logger.info("无被剔除区域")
            return None

        logger.info(f"被剔除区域矢量化完成，共{len(geometries)}个多边形")

        # 创建GeoDataFrame
        gdf = gpd.GeoDataFrame(
            {
                'area_id': range(1, len(geometries) + 1),
                'area_m2': [geom.area for geom in geometries],
                'reason': ['无风功率密度覆盖'] * len(geometries)
            },
            geometry=geometries,
            crs=crs
        )

        # 保存KML格式（需要转换到WGS84）
        gdf_wgs84 = gdf.to_crs("EPSG:4326")
        gdf_wgs84.to_file(output_path, driver='KML')
        logger.info(f"被剔除区域已保存(KML): {output_path}")

        return output_path

    def _save_mask_as_tif(
        self,
        mask: np.ndarray,
        meta: dict,
        output_path: Path
    ):
        """
        保存掩码为TIF格式

        Args:
            mask: 布尔掩码数组
            meta: 栅格元数据
            output_path: 输出文件路径
        """
        meta.update(dtype=rasterio.uint8, count=1, compress='lzw')

        with rasterio.open(output_path, 'w', **meta) as dst:
            dst.write(mask.astype(np.uint8), 1)

        logger.info(f"可用区域掩码已保存(TIF): {output_path}")

    def _vectorize_and_save(
        self,
        mask: np.ndarray,
        transform,
        crs,
        gpkg_path: Path,
        kml_path: Path
    ):
        """
        矢量化掩码并保存为GPKG和KML格式

        Args:
            mask: 布尔掩码数组
            transform: 仿射变换
            crs: 坐标系
            gpkg_path: GPKG输出路径
            kml_path: KML输出路径
        """
        logger.info("矢量化可用区域")

        # 矢量化
        shapes_gen = features.shapes(
            mask.astype(np.uint8),
            mask=mask,
            transform=transform
        )

        # 转换为几何对象列表
        geometries = []
        for geom, value in shapes_gen:
            if value == 1:
                geometries.append(shape(geom))

        if not geometries:
            logger.warning("可用区域为空，无法生成矢量文件")
            return

        logger.info(f"矢量化完成，共{len(geometries)}个多边形")

        # 创建GeoDataFrame
        gdf = gpd.GeoDataFrame(
            {
                'area_id': range(1, len(geometries) + 1),
                'area_m2': [geom.area for geom in geometries]
            },
            geometry=geometries,
            crs=crs
        )

        # 保存GPKG格式
        gdf.to_file(gpkg_path, driver='GPKG')
        logger.info(f"可用区域已保存(GPKG): {gpkg_path}")

        # 保存KML格式（需要转换到WGS84）
        gdf_wgs84 = gdf.to_crs("EPSG:4326")
        gdf_wgs84.to_file(kml_path, driver='KML')
        logger.info(f"可用区域已保存(KML): {kml_path}")

    def get_available_area_statistics(
        self,
        available_mask: np.ndarray,
        transform
    ) -> dict:
        """
        获取可用区域统计信息

        Args:
            available_mask: 可用区域布尔掩码
            transform: 仿射变换

        Returns:
            统计信息字典
        """
        # 计算像素数量
        available_pixels = available_mask.sum()
        total_pixels = available_mask.size

        # 计算面积
        pixel_area = abs(transform.a * transform.e)
        available_area_m2 = available_pixels * pixel_area
        total_area_m2 = total_pixels * pixel_area

        # 计算利用率
        utilization_rate = (available_pixels / total_pixels * 100) if total_pixels > 0 else 0

        stats = {
            "available_pixels": int(available_pixels),
            "total_pixels": int(total_pixels),
            "available_area_m2": float(available_area_m2),
            "available_area_ha": float(available_area_m2 / 10000),
            "total_area_m2": float(total_area_m2),
            "utilization_rate": float(utilization_rate)
        }

        logger.info("可用区域统计:")
        logger.info(f"  可用像素: {stats['available_pixels']}/{stats['total_pixels']}")
        logger.info(f"  可用面积: {stats['available_area_ha']:.2f} 公顷")
        logger.info(f"  利用率: {stats['utilization_rate']:.1f}%")

        return stats
