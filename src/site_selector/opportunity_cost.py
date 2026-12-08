"""
机会成本计算模块

实现风机选点的机会成本计算公式
"""

import logging
import numpy as np
import rasterio
from shapely.geometry import Point
from typing import Tuple, List

from .ellipse_mask import EllipseMaskMixin

logger = logging.getLogger(__name__)


class OpportunityCostCalculator(EllipseMaskMixin):
    """机会成本计算器"""

    def __init__(
        self,
        rotor_diameter: float,
        major_axis_factor: float,
        minor_axis_factor: float,
        dominant_wind_direction: float,
        wind_power_paths: List[str],
        wind_power_band: int,
        available_mask_path: str
    ):
        """
        初始化机会成本计算器

        Args:
            rotor_diameter: 风轮直径(米)
            major_axis_factor: 长轴倍数(主风向前后各多少倍D)
            minor_axis_factor: 短轴倍数(垂直主风向左右各多少倍D)
            dominant_wind_direction: 主风向角度(度,正北为0°,顺时针)
            wind_power_paths: 风功率密度文件路径列表
            wind_power_band: 风功率密度所在波段
            available_mask_path: 可用区域掩码路径
        """
        self.rotor_diameter = rotor_diameter
        self.major_axis_factor = major_axis_factor
        self.minor_axis_factor = minor_axis_factor
        self.dominant_wind_direction = dominant_wind_direction
        self.wind_power_band = wind_power_band
        self.available_mask_path = available_mask_path

        # 计算椭圆参数
        self.semi_major_axis = major_axis_factor * rotor_diameter  # 半长轴
        self.semi_minor_axis = minor_axis_factor * rotor_diameter  # 半短轴
        self.ellipse_area = np.pi * self.semi_major_axis * self.semi_minor_axis

        logger.info(f"椭圆参数: 半长轴={self.semi_major_axis:.1f}m, 半短轴={self.semi_minor_axis:.1f}m")
        logger.info(f"椭圆面积: {self.ellipse_area:.1f}m²")

        # 加载风功率密度数据
        # 对应修改项 P4: 把各文件波段一次性读入内存数组, 后续查询走数组索引而非逐次磁盘读取
        self.wind_power_datasets = []
        self._resource_datasets = []
        self._resource_arrays = []
        for path in wind_power_paths:
            try:
                dataset = rasterio.open(path)
                self.wind_power_datasets.append(dataset)
                self._resource_datasets.append(dataset)
                self._resource_arrays.append(dataset.read(self.wind_power_band).astype(np.float32))
                logger.info(f"加载风功率密度文件: {path}")
            except Exception as e:
                logger.warning(f"无法加载风功率密度文件 {path}: {e}")

        # 加载可用区域掩码
        self.available_mask_dataset = rasterio.open(available_mask_path)
        self.available_mask = self.available_mask_dataset.read(1)
        self.available_transform = self.available_mask_dataset.transform

    # create_exclusion_ellipse / calculate_ellipse_intersection_area 继承自 EllipseMaskMixin
    # (对应修改项 C2 + P2 + P4)

    def query_wind_power_density(self, x: float, y: float) -> float:
        """
        查询点位的风功率密度

        对应修改项 P4: 优先查内存缓存数组, 不再每次 dataset.read 整波段
        """
        values = []

        for dataset, arr in zip(self.wind_power_datasets, self._resource_arrays):
            try:
                row, col = dataset.index(x, y)
                if 0 <= row < arr.shape[0] and 0 <= col < arr.shape[1]:
                    value = float(arr[row, col])
                    if np.isfinite(value) and value > 0:
                        values.append(value)
            except Exception:
                continue

        if values:
            return float(np.mean(values))
        else:
            # 如果没有值,查找最近的有效值
            logger.warning(f"点位({x:.1f}, {y:.1f})无风功率密度数据,查找最近值")
            return self._find_nearest_value(x, y)

    def _find_nearest_value(self, x: float, y: float, search_radius: float = 500.0) -> float:
        """
        查找最近的有效风功率密度值

        对应修改项 P4: 直接在内存数组中做窗口搜索, 不再逐像素 dataset.read
        """
        for dataset, arr in zip(self.wind_power_datasets, self._resource_arrays):
            try:
                center_row, center_col = dataset.index(x, y)
                pixel_size = abs(dataset.transform[0])
                search_pixels = int(search_radius / pixel_size)

                min_row = max(0, center_row - search_pixels)
                max_row = min(arr.shape[0], center_row + search_pixels + 1)
                min_col = max(0, center_col - search_pixels)
                max_col = min(arr.shape[1], center_col + search_pixels + 1)

                data = arr[min_row:max_row, min_col:max_col]
                valid_mask = (data > 0) & ~np.isnan(data)
                if valid_mask.any():
                    rows, cols = np.where(valid_mask)
                    distances = np.sqrt(
                        (rows - (center_row - min_row)) ** 2 +
                        (cols - (center_col - min_col)) ** 2
                    )
                    nearest_idx = np.argmin(distances)
                    return float(data[rows[nearest_idx], cols[nearest_idx]])
            except Exception:
                continue

        logger.warning(f"在{search_radius}米范围内未找到有效风功率密度值")
        return 0.0

    def calculate_opportunity_cost(
        self,
        point: Point,
        available_mask_fine: np.ndarray = None,
        fine_transform: 'Affine' = None
    ) -> Tuple[float, 'Polygon']:
        """
        计算风机点位的机会成本

        机会成本 = -风机点位的风功率密度 × 椭圆面积 + A × B
        - A: 椭圆排斥区域与可用区域的交集面积
        - B: 区域A的风功率密度均值
        - 机会成本越低(越负) = 该位置越优

        Args:
            point: 风机点位
            available_mask_fine: 精细化的可用区域掩码（10倍分辨率），如果为None则使用原始分辨率
            fine_transform: 精细化掩码的仿射变换，如果为None则使用原始transform

        Returns:
            (机会成本, 椭圆排斥区域)
        """
        # 创建椭圆排斥区域
        ellipse = self.create_exclusion_ellipse(point)

        # 查询点位的风功率密度
        point_wind_power = self.query_wind_power_density(point.x, point.y)

        # 计算椭圆与可用区域的交集
        intersection_area, avg_wind_power = self.calculate_ellipse_intersection_area(
            ellipse, available_mask_fine, fine_transform
        )

        # 计算机会成本
        opportunity_cost = -point_wind_power * self.ellipse_area + intersection_area * avg_wind_power

        return opportunity_cost, ellipse

    def close(self):
        """关闭所有数据集"""
        for dataset in self.wind_power_datasets:
            dataset.close()
        self.available_mask_dataset.close()
