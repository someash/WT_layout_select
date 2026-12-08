"""
地形评分计算器（无风功率密度模式）

当未提供风功率密度谱时，使用地形评分（高程+地貌加权）替代风功率密度
计算机会成本。

机会成本公式：
    机会成本 = -H_score × Ellipse_Area + A × B_terrain

其中：
    H_score = w_elev × Elevation_norm + w_geo × Geomorphon_score
    Elevation_norm = (H_point - H_min) / (H_max - H_min)
    Geomorphon_score = 地貌评分（peak=1.0, ridge=0.9, shoulder=0.6, flat=0.5）

几何逻辑(椭圆/窗口栅格化/安全膨胀)继承自 EllipseMaskMixin (修改项 C1+C2+P2+P4)
"""

import logging
import numpy as np
import rasterio
from rasterio import Affine
from shapely.geometry import Point
from typing import Tuple

from .ellipse_mask import EllipseMaskMixin

logger = logging.getLogger(__name__)


class TerrainScoreCalculator(EllipseMaskMixin):
    """地形评分计算器（无风功率密度模式）"""

    def __init__(
        self,
        rotor_diameter: float,
        major_axis_factor: float,
        minor_axis_factor: float,
        dominant_wind_direction: float,
        dem_path: str,
        terrain_score_path: str,
        available_mask_path: str,
        elevation_weight: float = 0.5,
        geomorphon_weight: float = 0.5
    ):
        """
        初始化地形评分计算器

        Args:
            rotor_diameter: 风轮直径(米)
            major_axis_factor: 长轴倍数
            minor_axis_factor: 短轴倍数
            dominant_wind_direction: 主风向角度(度)
            dem_path: DEM文件路径
            terrain_score_path: 地形评分文件路径
            available_mask_path: 可用区域掩码路径
            elevation_weight: 高程权重(0-1)
            geomorphon_weight: 地貌权重(0-1)
        """
        self.rotor_diameter = rotor_diameter
        self.major_axis_factor = major_axis_factor
        self.minor_axis_factor = minor_axis_factor
        self.dominant_wind_direction = dominant_wind_direction
        self.elevation_weight = elevation_weight
        self.geomorphon_weight = geomorphon_weight

        # 计算椭圆参数
        self.semi_major_axis = major_axis_factor * rotor_diameter
        self.semi_minor_axis = minor_axis_factor * rotor_diameter
        self.ellipse_area = np.pi * self.semi_major_axis * self.semi_minor_axis

        logger.info(f"地形评分计算器初始化")
        logger.info(f"  椭圆参数: 半长轴={self.semi_major_axis:.1f}m, 半短轴={self.semi_minor_axis:.1f}m")
        logger.info(f"  权重配置: 高程={elevation_weight}, 地貌={geomorphon_weight}")
        logger.info(f"  地貌评分: peak=1.0, ridge=0.9, shoulder=0.6, flat=0.5")

        # 加载DEM数据
        self.dem_dataset = rasterio.open(dem_path)
        self.dem_data = self.dem_dataset.read(1)

        # 计算全场区高程范围（用于归一化）
        valid_dem = self.dem_data[self.dem_data > -9999]
        self.elev_min = float(valid_dem.min())
        self.elev_max = float(valid_dem.max())
        logger.info(f"  高程范围: {self.elev_min:.1f}m - {self.elev_max:.1f}m")

        # 加载地形评分
        self.terrain_score_dataset = rasterio.open(terrain_score_path)
        self.terrain_score_data = self.terrain_score_dataset.read(1)
        # 对应修改项 P4: 地形评分作为"资源"供基类向量化采样交集均值
        self._resource_datasets = [self.terrain_score_dataset]
        self._resource_arrays = [self.terrain_score_data.astype(np.float32)]

        # 可用掩码(基类引用)
        self.available_mask_dataset = rasterio.open(available_mask_path)
        self.available_mask = self.available_mask_dataset.read(1)
        self.available_transform = self.available_mask_dataset.transform

    # create_exclusion_ellipse / calculate_ellipse_intersection_area 继承自 EllipseMaskMixin
    # (对应修改项 C2 + P2 + P4)

    def calculate_point_score(self, x: float, y: float) -> float:
        """
        计算点位综合地形评分 H_score

        H_score = w_elev × Elevation_norm + w_geo × Geomorphon_score
        """
        # 查询高程
        row, col = self.dem_dataset.index(x, y)
        if 0 <= row < self.dem_dataset.height and 0 <= col < self.dem_dataset.width:
            elevation = float(self.dem_data[row, col])
        else:
            elevation = self.elev_min

        # 高程归一化
        if self.elev_max > self.elev_min:
            elevation_norm = (elevation - self.elev_min) / (self.elev_max - self.elev_min)
        else:
            elevation_norm = 0.5

        # 查询地貌评分
        row, col = self.terrain_score_dataset.index(x, y)
        if 0 <= row < self.terrain_score_dataset.height and 0 <= col < self.terrain_score_dataset.width:
            geo_score = float(self.terrain_score_data[row, col])
        else:
            geo_score = 0.0

        return self.elevation_weight * elevation_norm + self.geomorphon_weight * geo_score

    def calculate_opportunity_cost(
        self,
        point: Point,
        available_mask_fine: np.ndarray = None,
        fine_transform: Affine = None
    ) -> Tuple[float, 'Polygon']:
        """
        计算风机点位的机会成本（地形评分版本）

        机会成本 = -H_score × Ellipse_Area + A × B_terrain
        - H_score: 点位综合地形评分
        - Ellipse_Area: 椭圆总面积
        - A: 椭圆与可用区域的交集面积
        - B_terrain: 区域A的平均地形评分
        """
        ellipse = self.create_exclusion_ellipse(point)
        point_score = self.calculate_point_score(point.x, point.y)
        intersection_area, avg_terrain_score = self.calculate_ellipse_intersection_area(
            ellipse, available_mask_fine, fine_transform
        )
        opportunity_cost = -point_score * self.ellipse_area + intersection_area * avg_terrain_score
        return opportunity_cost, ellipse

    def query_wind_power_density(self, x: float, y: float) -> float:
        """
        兼容接口：在地形评分模式下返回地形评分

        这是为了兼容GreedySelector的调用，实际返回的是地形评分而非风功率密度。
        """
        return self.calculate_point_score(x, y)

    def close(self):
        """关闭所有数据集"""
        self.dem_dataset.close()
        self.terrain_score_dataset.close()
        self.available_mask_dataset.close()
