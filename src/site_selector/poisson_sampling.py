"""
泊松圆盘采样模块

实现泊松圆盘采样算法,用于在可用区域生成候选风机点位
"""

import logging
import numpy as np
import rasterio
from shapely.geometry import Point, MultiPoint
from shapely.ops import unary_union
import geopandas as gpd
from typing import List, Tuple, Optional
from scipy import ndimage

logger = logging.getLogger(__name__)


class PoissonSampler:
    """泊松圆盘采样器"""

    def __init__(self, radius: float, max_attempts: int = 30):
        """
        初始化泊松采样器

        Args:
            radius: 采样半径(米),候选点之间的最小距离
            max_attempts: 最大采样尝试次数
        """
        self.radius = radius
        self.max_attempts = max_attempts

    def sample_from_raster(
        self,
        available_mask_path: str,
        crs: str
    ) -> gpd.GeoDataFrame:
        """
        从栅格掩码中进行泊松采样

        Args:
            available_mask_path: 可用区域栅格掩码路径
            crs: 坐标系

        Returns:
            候选点GeoDataFrame
        """
        logger.info(f"开始泊松采样,半径={self.radius}米")

        # 读取可用区域掩码
        with rasterio.open(available_mask_path) as src:
            mask = src.read(1)
            transform = src.transform
            bounds = src.bounds
            pixel_size = abs(transform[0])  # 像素大小(米)

        # 获取可用像素数量
        available_count = np.sum(mask == 1)
        if available_count == 0:
            logger.warning("没有可用区域,无法生成候选点")
            return gpd.GeoDataFrame(geometry=[], crs=crs)

        logger.info(f"可用像素数量: {available_count}")

        # 执行基于栅格的泊松采样
        sampled_points = self._poisson_disk_sampling_raster(mask, transform, pixel_size)

        logger.info(f"泊松采样完成,生成{len(sampled_points)}个候选点")

        # 创建GeoDataFrame
        geometries = [Point(x, y) for x, y in sampled_points]
        gdf = gpd.GeoDataFrame(geometry=geometries, crs=crs)

        return gdf

    def _poisson_disk_sampling_raster(
        self,
        mask: np.ndarray,
        transform: 'Affine',
        pixel_size: float
    ) -> List[Tuple[float, float]]:
        """
        基于栅格的多起点泊松圆盘采样算法

        Args:
            mask: 可用区域掩码(1=可用, 0=不可用)
            transform: 仿射变换
            pixel_size: 像素大小(米)

        Returns:
            采样点坐标列表
        """
        height, width = mask.shape

        # 步骤1: 识别所有连通的可用区域碎片
        labeled_mask, num_fragments = ndimage.label(mask)
        logger.info(f"识别到{num_fragments}个连通区域碎片")

        # 步骤2: 为每个碎片分别进行泊松采样
        all_sampled_points = []

        for fragment_id in range(1, num_fragments + 1):
            # 获取当前碎片的掩码
            fragment_mask = (labeled_mask == fragment_id).astype(np.uint8)
            fragment_pixels = np.argwhere(fragment_mask == 1)

            if len(fragment_pixels) == 0:
                continue

            # 计算碎片面积
            fragment_area = len(fragment_pixels) * pixel_size * pixel_size
            logger.info(f"碎片{fragment_id}: {len(fragment_pixels)}像素, 面积{fragment_area:.0f}m²")

            # 对该碎片进行泊松采样
            fragment_points = self._sample_single_fragment(
                fragment_mask,
                transform,
                pixel_size
            )

            logger.info(f"碎片{fragment_id}生成{len(fragment_points)}个候选点")
            all_sampled_points.extend(fragment_points)

        logger.info(f"多起点泊松采样完成,共生成{len(all_sampled_points)}个候选点")

        return all_sampled_points

    def _sample_single_fragment(
        self,
        fragment_mask: np.ndarray,
        transform: 'Affine',
        pixel_size: float
    ) -> List[Tuple[float, float]]:
        """
        对单个连通区域碎片进行泊松采样

        Args:
            fragment_mask: 碎片掩码(1=该碎片, 0=其他)
            transform: 仿射变换
            pixel_size: 像素大小(米)

        Returns:
            采样点坐标列表
        """
        height, width = fragment_mask.shape

        # 计算网格单元大小(像素) - 确保至少为1
        cell_size_pixels = max(1, int(np.ceil(self.radius / pixel_size / np.sqrt(2))))

        # 创建采样网格(用于快速查找) - 存储点的索引
        grid = {}  # key=(grid_row, grid_col), value=point_idx列表

        # 存储采样点
        sampled_points = []
        active_list = []

        # 随机选择第一个可用像素作为起点
        available_pixels = np.argwhere(fragment_mask == 1)
        if len(available_pixels) == 0:
            return []

        first_idx = np.random.randint(0, len(available_pixels))
        first_pixel = available_pixels[first_idx]
        first_row, first_col = first_pixel

        # 转换为地理坐标
        x, y = rasterio.transform.xy(transform, first_row, first_col, offset='center')
        sampled_points.append((float(x), float(y)))
        active_list.append(0)

        # 添加到网格
        grid_row = first_row // cell_size_pixels
        grid_col = first_col // cell_size_pixels
        grid[(grid_row, grid_col)] = [0]

        # 主循环
        radius_pixels = self.radius / pixel_size
        iteration = 0
        max_total_iterations = 10000  # 单个碎片的最大迭代次数

        while active_list and iteration < max_total_iterations:
            iteration += 1

            # 随机选择一个活跃点
            active_idx = np.random.randint(0, len(active_list))
            point_idx = active_list[active_idx]
            point_x, point_y = sampled_points[point_idx]

            # 转换回像素坐标
            # 注意: (~transform) * (x, y) 返回 (col_float, row_float)
            point_col, point_row = ~transform * (point_x, point_y)
            point_row = int(point_row)
            point_col = int(point_col)

            # 尝试生成新点
            found = False
            for _ in range(self.max_attempts):
                # 在半径r到2r之间随机生成一个点
                angle = np.random.uniform(0, 2 * np.pi)
                distance_pixels = np.random.uniform(radius_pixels, 2 * radius_pixels)

                new_row = int(point_row + distance_pixels * np.sin(angle))
                new_col = int(point_col + distance_pixels * np.cos(angle))

                # 检查是否在范围内
                if new_row < 0 or new_row >= height or new_col < 0 or new_col >= width:
                    continue

                # 检查是否在该碎片的可用区域内
                if fragment_mask[new_row, new_col] != 1:
                    continue

                # 检查与已有点的距离
                new_x, new_y = rasterio.transform.xy(transform, new_row, new_col, offset='center')

                # 使用网格快速检查周围的点
                new_grid_row = new_row // cell_size_pixels
                new_grid_col = new_col // cell_size_pixels

                valid = True
                # 检查周围的网格单元
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        check_key = (new_grid_row + dr, new_grid_col + dc)

                        if check_key in grid:
                            for neighbor_idx in grid[check_key]:
                                neighbor_x, neighbor_y = sampled_points[neighbor_idx]
                                dist = np.sqrt((new_x - neighbor_x)**2 + (new_y - neighbor_y)**2)
                                if dist < self.radius:
                                    valid = False
                                    break

                        if not valid:
                            break

                    if not valid:
                        break

                if valid:
                    # 添加新点
                    sampled_points.append((float(new_x), float(new_y)))
                    new_idx = len(sampled_points) - 1
                    active_list.append(new_idx)

                    # 添加到网格
                    grid_key = (new_grid_row, new_grid_col)
                    if grid_key not in grid:
                        grid[grid_key] = []
                    grid[grid_key].append(new_idx)

                    found = True
                    break

            # 如果没有找到新点,移除该活跃点
            if not found:
                active_list.pop(active_idx)

        return sampled_points
