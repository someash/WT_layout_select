"""
简化地形分类模块

基于坡度和局部高程特征的地形分类算法
作为GRASS Geomorphon的替代方案

输出与GRASS Geomorphon兼容：
- 1: flat (平坦地)
- 2: peak (山峰)
- 3: ridge (山脊)
- 4: shoulder (坡肩)
- 5: spur (支脊)
- 6: slope (斜坡)
- 7: hollow (洼地)
- 8: footslope (坡脚)
- 9: valley (山谷)
- 10: pit (坑穴)
- 255: NoData
"""

import logging
import numpy as np
import rasterio
from scipy import ndimage
from pathlib import Path
from typing import Tuple

logger = logging.getLogger(__name__)


class TerrainClassifier:
    """简化地形分类器"""

    def __init__(self, flat_threshold: float = 1.0):
        """
        初始化地形分类器

        Args:
            flat_threshold: 平坦度阈值（度），低于此值的坡度归类为flat
        """
        self.flat_threshold = flat_threshold
        logger.info(f"地形分类器初始化，平坦度阈值: {flat_threshold}度")

    def calculate_slope(self, dem: np.ndarray, 
                       resolution_x: float, resolution_y: float) -> np.ndarray:
        """
        计算坡度（度）

        Args:
            dem: DEM数据
            resolution_x: X方向分辨率（米）
            resolution_y: Y方向分辨率（米）

        Returns:
            坡度数组（度）
        """
        # 使用中心差分计算梯度
        dy, dx = np.gradient(dem, resolution_y, resolution_x)
        
        # 计算坡度（度）
        slope = np.arctan(np.sqrt(dx**2 + dy**2)) * 180 / np.pi
        
        return slope

    def identify_peaks(self, dem: np.ndarray, slope: np.ndarray) -> np.ndarray:
        """
        识别山顶（局部最大值）

        条件：
        - 局部最大值
        - 周围8个方向都向下倾斜

        Args:
            dem: DEM数据
            slope: 坡度数据

        Returns:
            山顶掩码
        """
        # 使用最大滤波器找到局部最大值
        local_max = ndimage.maximum_filter(dem, size=3, mode='constant', cval=-np.inf)
        peaks = (dem == local_max) & (slope > 0)
        
        return peaks

    def identify_ridges(self, dem: np.ndarray, slope: np.ndarray, 
                       peaks: np.ndarray) -> np.ndarray:
        """
        识别山脊

        条件：
        - 不是山顶
        - 至少两个相反方向向上倾斜
        - 坡度大于阈值

        Args:
            dem: DEM数据
            slope: 坡度数据
            peaks: 山顶掩码

        Returns:
            山脊掩码
        """
        # 计算二阶导数（曲率）
        dy, dx = np.gradient(dem)
        dyy, dyx = np.gradient(dy)
        dxy, dxx = np.gradient(dx)
        
        # 计算轮廓曲率
        curvature = -(dxx * dy**2 - 2 * dxy * dx * dy + dyy * dx**2) / \
                    (dx**2 + dy**2 + 1e-10)**1.5
        
        # 山脊：正曲率，高坡度，不是山顶
        ridges = (curvature > 0) & (slope > self.flat_threshold) & (~peaks)
        
        return ridges

    def identify_valleys(self, dem: np.ndarray, slope: np.ndarray) -> np.ndarray:
        """
        识别山谷

        条件：
        - 负曲率
        - 坡度大于阈值

        Args:
            dem: DEM数据
            slope: 坡度数据

        Returns:
            山谷掩码
        """
        # 计算曲率
        dy, dx = np.gradient(dem)
        dyy, dyx = np.gradient(dy)
        dxy, dxx = np.gradient(dx)
        
        curvature = -(dxx * dy**2 - 2 * dxy * dx * dy + dyy * dx**2) / \
                    (dx**2 + dy**2 + 1e-10)**1.5
        
        # 山谷：负曲率，高坡度
        valleys = (curvature < 0) & (slope > self.flat_threshold)
        
        return valleys

    def identify_shoulders(self, dem: np.ndarray, slope: np.ndarray,
                          ridges: np.ndarray, valleys: np.ndarray) -> np.ndarray:
        """
        识别坡肩

        条件：
        - 坡度变化较大的区域
        - 不是山脊或山谷

        Args:
            dem: DEM数据
            slope: 坡度数据
            ridges: 山脊掩码
            valleys: 山谷掩码

        Returns:
            坡肩掩码
        """
        # 计算坡度梯度
        slope_dy, slope_dx = np.gradient(slope)
        slope_gradient = np.sqrt(slope_dx**2 + slope_dy**2)
        
        # 坡肩：坡度变化大，不是山脊或山谷
        shoulders = (slope_gradient > np.percentile(slope_gradient, 75)) & \
                    (~ridges) & (~valleys) & (slope > self.flat_threshold)
        
        return shoulders

    def classify(self, dem_path: Path, output_path: Path,
                resolution_x: float = None, resolution_y: float = None) -> Path:
        """
        执行地形分类

        Args:
            dem_path: DEM文件路径
            output_path: 输出文件路径
            resolution_x: X方向分辨率（米），None时从DEM读取
            resolution_y: Y方向分辨率（米），None时从DEM读取

        Returns:
            输出文件路径
        """
        logger.info(f"开始地形分类: {dem_path}")

        # 读取DEM
        with rasterio.open(dem_path) as src:
            dem = src.read(1)
            transform = src.transform
            crs = src.crs
            meta = src.meta.copy()
            
            # 获取分辨率
            if resolution_x is None:
                resolution_x = abs(transform[0])
            if resolution_y is None:
                resolution_y = abs(transform[4])
        
        logger.info(f"DEM尺寸: {dem.shape[1]}x{dem.shape[0]}")
        logger.info(f"分辨率: {resolution_x:.2f}m x {resolution_y:.2f}m")

        # 处理NoData
        nodata_mask = (dem == meta.get('nodata', -9999)) | np.isnan(dem)
        
        # 计算坡度
        logger.info("计算坡度...")
        slope = self.calculate_slope(dem, resolution_x, resolution_y)
        
        # 初始化分类结果
        terrain = np.zeros_like(dem, dtype=np.uint8)
        
        # 1. 识别平地（flat）
        logger.info("识别平地...")
        flat_mask = slope < self.flat_threshold
        terrain[flat_mask] = 1
        
        # 2. 识别山顶（peak）
        logger.info("识别山顶...")
        peaks = self.identify_peaks(dem, slope)
        terrain[peaks] = 2
        
        # 3. 识别山脊（ridge）
        logger.info("识别山脊...")
        ridges = self.identify_ridges(dem, slope, peaks)
        terrain[ridges] = 3
        
        # 4. 识别山谷（valley）
        logger.info("识别山谷...")
        valleys = self.identify_valleys(dem, slope)
        terrain[valleys] = 9
        
        # 5. 识别坡肩（shoulder）
        logger.info("识别坡肩...")
        shoulders = self.identify_shoulders(dem, slope, ridges, valleys)
        terrain[shoulders] = 4
        
        # 6. 剩余区域分类为斜坡（slope）
        logger.info("分类斜坡...")
        remaining = (terrain == 0) & (~nodata_mask) & (slope >= self.flat_threshold)
        terrain[remaining] = 6
        
        # 7. 简单区分其他类型（基于局部特征）
        # spur: 山脊的分支
        # hollow: 小洼地
        # footslope: 坡脚
        # pit: 坑穴
        
        # 使用形态学操作进一步分类
        logger.info("细分地形类型...")
        
        # spur: 山脊的末端（细长的山脊）
        ridge_labeled, num_ridges = ndimage.label(ridges)
        for i in range(1, num_ridges + 1):
            ridge_mask = (ridge_labeled == i)
            # 计算每个山脊的形状特征
            # 细长的归类为spur
            # 这里简化处理：较小的山脊归类为spur
            if np.sum(ridge_mask) < 50:  # 阈值可调
                terrain[ridge_mask] = 5  # spur
        
        # footslope: 坡度较缓的斜坡底部
        # 简化：较低海拔的斜坡
        dem_normalized = (dem - np.min(dem)) / (np.max(dem) - np.min(dem) + 1e-10)
        footslope_mask = (terrain == 6) & (dem_normalized < 0.3) & (slope < 10)
        terrain[footslope_mask] = 8
        
        # hollow: 小洼地（坡度较缓的凹陷）
        hollow_mask = (terrain == 9) & (slope < 5)
        terrain[hollow_mask] = 7
        
        # pit: 局部最小值（不是山谷的深坑）
        local_min = ndimage.minimum_filter(dem, size=3, mode='constant', cval=np.inf)
        pits = (dem == local_min) & (~valleys) & (~flat_mask)
        terrain[pits] = 10
        
        # 设置NoData
        terrain[nodata_mask] = 255
        
        # 保存结果
        logger.info(f"保存地形分类结果: {output_path}")
        
        meta.update({
            'dtype': rasterio.uint8,
            'count': 1,
            'compress': 'lzw'
        })
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with rasterio.open(output_path, 'w', **meta) as dst:
            dst.write(terrain, 1)
            dst.set_band_description(1, "Terrain Classification")
        
        # 统计各类别数量
        logger.info("地形分类统计:")
        class_names = {
            1: 'flat', 2: 'peak', 3: 'ridge', 4: 'shoulder',
            5: 'spur', 6: 'slope', 7: 'hollow', 8: 'footslope',
            9: 'valley', 10: 'pit'
        }
        for class_id, name in class_names.items():
            count = np.sum(terrain == class_id)
            if count > 0:
                logger.info(f"  {name}({class_id}): {count} 像素")
        
        logger.info("地形分类完成")
        return output_path
