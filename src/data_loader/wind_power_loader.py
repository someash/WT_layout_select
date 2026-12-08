"""
风功率密度处理模块

负责风功率密度数据的加载和点查询
支持多个风功率密度谱文件
"""

import logging
from pathlib import Path
from typing import Tuple, Optional, List
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling, calculate_default_transform, transform as warp_transform
from shapely.geometry import Point

logger = logging.getLogger(__name__)


class WindPowerProcessor:
    """风功率密度处理器"""

    def __init__(self):
        """初始化风功率密度处理器"""
        self.wind_power_datasets = []  # 存储多个数据集
        self.crs = None

    def load_wind_power_files(
        self,
        wind_power_paths: List[Path],
        band: int = 3
    ):
        """
        加载多个风功率密度数据文件

        Args:
            wind_power_paths: 风功率密度文件路径列表
            band: 风功率密度所在波段（默认第3波段）
        """
        logger.info(f"加载{len(wind_power_paths)}个风功率密度数据文件")
        logger.info(f"使用波段: {band}")

        for i, wind_power_path in enumerate(wind_power_paths):
            logger.info(f"加载文件 {i+1}/{len(wind_power_paths)}: {wind_power_path}")

            with rasterio.open(wind_power_path) as src:
                # 读取指定波段
                data = src.read(band)
                transform = src.transform
                crs = src.crs
                nodata = src.nodata

                # 存储数据集信息
                dataset = {
                    'data': data,
                    'transform': transform,
                    'crs': crs,
                    'nodata': nodata,
                    'path': wind_power_path,
                    'shape': data.shape,
                    'resolution': src.res
                }

                self.wind_power_datasets.append(dataset)

                # 设置统一的坐标系（使用第一个文件的坐标系）
                if self.crs is None:
                    self.crs = crs

                logger.info(f"  形状: {data.shape}")
                logger.info(f"  坐标系: {crs}")
                logger.info(f"  分辨率: {src.res}")
                logger.info(f"  NoData值: {nodata}")

                # 数据质量检查
                self._check_data_quality(dataset, i+1)

        logger.info(f"所有风功率密度数据加载完成，共{len(self.wind_power_datasets)}个文件")

    def _check_data_quality(self, dataset: dict, file_index: int):
        """
        检查数据质量

        Args:
            dataset: 数据集字典
            file_index: 文件索引
        """
        data = dataset['data']
        nodata = dataset['nodata']

        # 统计有效数据
        if nodata is not None:
            valid_mask = data != nodata
        else:
            valid_mask = ~np.isnan(data)

        valid_count = valid_mask.sum()
        total_count = data.size
        valid_ratio = valid_count / total_count * 100

        logger.info(f"  有效数据: {valid_count}/{total_count} ({valid_ratio:.1f}%)")

        # 统计数值范围
        valid_data = data[valid_mask]
        if len(valid_data) > 0:
            min_val = valid_data.min()
            max_val = valid_data.max()
            mean_val = valid_data.mean()

            logger.info(f"  数值范围: [{min_val:.2f}, {max_val:.2f}] W/m^2")
            logger.info(f"  平均值: {mean_val:.2f} W/m^2")

            # 检查异常值
            if min_val < 0:
                logger.warning(f"警告：文件{file_index}存在负值风功率密度（最小值={min_val:.2f}）")
            if max_val > 2000:
                logger.warning(f"警告：文件{file_index}存在异常大值风功率密度（最大值={max_val:.2f}）")

    def query_point(
        self,
        x: float,
        y: float,
        crs: Optional[str] = None
    ) -> Tuple[Optional[float], bool]:
        """
        查询点位的风功率密度

        查询逻辑：
        1. 对所有文件进行查询
        2. 优先选择有数值的文件
        3. 如果多个文件都有值，取平均值
        4. 如果都没值，寻找最近的有效值并标记

        Args:
            x: X坐标
            y: Y坐标
            crs: 坐标系（如果与风功率密度数据不同，需要转换）

        Returns:
            (风功率密度值, 是否为最近值标记)
            - 如果正常查询到值：(value, False)
            - 如果使用最近值：(value, True)
            - 如果完全无法查询：(None, False)
        """
        if not self.wind_power_datasets:
            raise RuntimeError("风功率密度数据未加载")

        # 坐标转换（如果需要）
        if crs is not None and crs != self.crs.to_string():
            logger.debug(f"坐标转换: {crs} -> {self.crs.to_string()}")
            xs, ys = warp_transform(crs, self.crs, [x], [y])
            x, y = xs[0], ys[0]

        # 对所有文件进行查询
        valid_values = []
        all_nodata = True

        for i, dataset in enumerate(self.wind_power_datasets):
            value = self._query_single_dataset(dataset, x, y)

            if value is not None:
                valid_values.append(value)
                all_nodata = False

        # 如果有有效值，返回平均值
        if valid_values:
            avg_value = np.mean(valid_values)
            if len(valid_values) > 1:
                logger.debug(f"点位({x:.2f}, {y:.2f})在{len(valid_values)}个文件中有值，取平均: {avg_value:.2f}")
            return float(avg_value), False

        # 如果所有文件都没有值，寻找最近的有效值
        if all_nodata:
            logger.warning(f"点位({x:.2f}, {y:.2f})不在任何风功率密度谱范围内，寻找最近有效值")
            nearest_value = self._find_nearest_valid_value_multi(x, y)
            if nearest_value is not None:
                return float(nearest_value), True  # 标记为使用最近值
            else:
                logger.error(f"点位({x:.2f}, {y:.2f})无法找到最近有效值")
                return None, False

        return None, False

    def _query_single_dataset(
        self,
        dataset: dict,
        x: float,
        y: float
    ) -> Optional[float]:
        """
        查询单个数据集

        Args:
            dataset: 数据集字典
            x: X坐标
            y: Y坐标

        Returns:
            风功率密度值，如果无效返回None
        """
        data = dataset['data']
        transform = dataset['transform']
        nodata = dataset['nodata']

        # 将地理坐标转换为像素坐标
        # 注意：~transform * (x, y) 返回 (col, row)，需要交换顺序
        col, row = ~transform * (x, y)
        row, col = int(round(row)), int(round(col))

        # 检查是否在范围内
        if not (0 <= row < data.shape[0] and 0 <= col < data.shape[1]):
            return None

        # 获取栅格值
        value = data[row, col]

        # 检查是否为NoData
        if self._is_nodata(value, nodata):
            return None

        return float(value)

    def _is_nodata(self, value: float, nodata: Optional[float]) -> bool:
        """
        判断是否为NoData

        Args:
            value: 栅格值
            nodata: NoData值

        Returns:
            True表示NoData，False表示有效值
        """
        if nodata is not None:
            return value == nodata
        else:
            return np.isnan(value)

    def _find_nearest_valid_value_multi(
        self,
        x: float,
        y: float,
        max_search_radius: int = 10
    ) -> Optional[float]:
        """
        在所有数据集中寻找最近的有效栅格值

        Args:
            x: X坐标
            y: Y坐标
            max_search_radius: 最大搜索半径（像素）

        Returns:
            最近的有效值，如果找不到返回None
        """
        # 对每个数据集进行搜索
        for dataset in self.wind_power_datasets:
            nearest_value = self._find_nearest_in_dataset(
                dataset, x, y, max_search_radius
            )
            if nearest_value is not None:
                return nearest_value

        return None

    def _find_nearest_in_dataset(
        self,
        dataset: dict,
        x: float,
        y: float,
        max_search_radius: int
    ) -> Optional[float]:
        """
        在单个数据集中寻找最近的有效值

        Args:
            dataset: 数据集字典
            x: X坐标
            y: Y坐标
            max_search_radius: 最大搜索半径

        Returns:
            最近的有效值，如果找不到返回None
        """
        data = dataset['data']
        transform = dataset['transform']
        nodata = dataset['nodata']

        # 将地理坐标转换为像素坐标
        # 注意：~transform * (x, y) 返回 (col, row)，需要交换顺序
        col, row = ~transform * (x, y)
        row, col = int(round(row)), int(round(col))

        rows, cols = data.shape

        # 逐渐扩大搜索半径
        for radius in range(1, max_search_radius + 1):
            # 搜索范围
            row_min = max(0, row - radius)
            row_max = min(rows, row + radius + 1)
            col_min = max(0, col - radius)
            col_max = min(cols, col + radius + 1)

            # 提取搜索区域
            search_area = data[row_min:row_max, col_min:col_max]

            # 查找有效值
            if nodata is not None:
                valid_mask = search_area != nodata
            else:
                valid_mask = ~np.isnan(search_area)

            if valid_mask.any():
                # 返回第一个有效值
                valid_values = search_area[valid_mask]
                return float(valid_values[0])

        return None

    def query_points_batch(
        self,
        points: List[Tuple[float, float]],
        crs: Optional[str] = None
    ) -> List[Tuple[Optional[float], bool]]:
        """
        批量查询点位的风功率密度

        Args:
            points: 点位坐标列表 [(x1, y1), (x2, y2), ...]
            crs: 坐标系

        Returns:
            结果列表 [(value1, is_nearest1), (value2, is_nearest2), ...]
        """
        logger.info(f"批量查询{len(points)}个点位的风功率密度")

        results = []
        nearest_count = 0

        for x, y in points:
            value, is_nearest = self.query_point(x, y, crs)
            results.append((value, is_nearest))
            if is_nearest:
                nearest_count += 1

        # 统计查询结果
        valid_count = sum(1 for v, _ in results if v is not None)
        logger.info(f"查询完成，有效结果: {valid_count}/{len(points)}")
        if nearest_count > 0:
            logger.warning(f"其中{nearest_count}个点位使用了最近值（将标记*）")

        return results

    def create_coverage_mask(
        self,
        reference_raster_path: Path,
        output_path: Optional[Path] = None
    ) -> Tuple[np.ndarray, Path]:
        """
        创建风功率密度覆盖掩码

        检查参考栅格的每个像素，如果至少一个风功率密度谱文件有值，则标记为有效

        Args:
            reference_raster_path: 参考栅格路径（用于获取范围和分辨率）
            output_path: 输出掩码文件路径（可选）

        Returns:
            (覆盖掩码数组, 输出文件路径)
        """
        if not self.wind_power_datasets:
            raise RuntimeError("风功率密度数据未加载")

        logger.info("创建风功率密度覆盖掩码")

        with rasterio.open(reference_raster_path) as src:
            height, width = src.shape
            transform = src.transform
            crs = src.crs

            # 初始化覆盖掩码（全部为False）
            coverage_mask = np.zeros((height, width), dtype=bool)

            # 遍历每个像素
            logger.info(f"检查{height}x{width}={height*width}个像素的风功率密度覆盖情况")

            for row in range(height):
                for col in range(width):
                    # 计算像素中心的地理坐标
                    x, y = transform * (col + 0.5, row + 0.5)

                    # 查询所有风功率密度谱文件
                    has_value = False
                    for dataset in self.wind_power_datasets:
                        value = self._query_single_dataset(dataset, x, y)
                        if value is not None:
                            has_value = True
                            break

                    coverage_mask[row, col] = has_value

            # 统计覆盖情况
            covered_pixels = coverage_mask.sum()
            total_pixels = coverage_mask.size
            coverage_ratio = covered_pixels / total_pixels * 100

            logger.info(f"风功率密度覆盖情况:")
            logger.info(f"  有覆盖: {covered_pixels}/{total_pixels} ({coverage_ratio:.1f}%)")
            logger.info(f"  无覆盖: {total_pixels - covered_pixels} ({100 - coverage_ratio:.1f}%)")

            # 保存掩码
            if output_path is None:
                output_path = reference_raster_path.parent / "wind_power_coverage_mask.tif"

            meta = src.meta.copy()
            meta.update(dtype=rasterio.uint8, count=1, compress='lzw')

            with rasterio.open(output_path, 'w', **meta) as dst:
                dst.write(coverage_mask.astype(np.uint8), 1)

            logger.info(f"风功率密度覆盖掩码已保存: {output_path}")

        return coverage_mask, output_path

    def get_statistics(self) -> dict:
        """
        获取所有风功率密度文件的统计信息

        Returns:
            统计信息字典
        """
        if not self.wind_power_datasets:
            raise RuntimeError("风功率密度数据未加载")

        all_stats = []

        for i, dataset in enumerate(self.wind_power_datasets):
            data = dataset['data']
            nodata = dataset['nodata']

            # 有效数据掩码
            if nodata is not None:
                valid_mask = data != nodata
            else:
                valid_mask = ~np.isnan(data)

            valid_data = data[valid_mask]

            if len(valid_data) == 0:
                stats = {
                    "file_index": i + 1,
                    "path": str(dataset['path']),
                    "count": 0,
                    "min": None,
                    "max": None,
                    "mean": None,
                    "std": None
                }
            else:
                stats = {
                    "file_index": i + 1,
                    "path": str(dataset['path']),
                    "count": len(valid_data),
                    "min": float(valid_data.min()),
                    "max": float(valid_data.max()),
                    "mean": float(valid_data.mean()),
                    "std": float(valid_data.std())
                }

            all_stats.append(stats)

        return {
            "num_files": len(self.wind_power_datasets),
            "files": all_stats
        }
