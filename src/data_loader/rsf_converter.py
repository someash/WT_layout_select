"""
RSF文件解析与转换模块

将Meteodyn WT导出的RSF文件转换为多波段GeoTIFF格式
集成到WT_layout_select项目中

RSF文件格式说明：
- 固定宽度文本格式
- 列11-20: X坐标 (m)
- 列21-30: Y坐标 (m)
- 列31-38: 地面Z高程 (m)
- 列39-43: 网格高度H (m)
- 列44-48: A-全局威布尔系数
- 列49-54: k-全局威布尔系数
- 列55-69: 功率密度 (W/m²)
- 列70+: 扇区数据（可选）
"""

import logging
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.crs import CRS
from pathlib import Path
from typing import Tuple, Dict, List, Optional

logger = logging.getLogger(__name__)


class RSFConverter:
    """RSF文件转换器"""

    def __init__(self, zone: int, projection_system: str = 'CGCS2000'):
        """
        初始化转换器

        Args:
            zone: 投影带号
            projection_system: 投影系统类型，'CGCS2000' 或 'WGS84_UTM'
        """
        self.zone = zone
        self.projection_system = projection_system.upper()

        if self.projection_system not in ['CGCS2000', 'WGS84_UTM']:
            raise ValueError(f"不支持的投影系统: {projection_system}")

    def parse_rsf_file(self, rsf_path: Path) -> List[Dict]:
        """
        解析RSF文件

        Args:
            rsf_path: RSF文件路径

        Returns:
            数据点列表
        """
        logger.info(f"解析RSF文件: {rsf_path}")
        data_points = []

        with open(rsf_path, 'r', encoding='utf-8') as file:
            for line_num, line in enumerate(file, 1):
                if len(line.strip()) == 0:
                    continue

                try:
                    # 按照RSF文件格式解析固定宽度字段
                    x_coord = float(line[10:20].strip())
                    y_coord = float(line[20:30].strip())
                    z_ground = float(line[30:38].strip())
                    h_height = float(line[38:43].strip())
                    # 列44-48: A系数
                    a_coeff = float(line[43:48].strip()) if len(line) > 43 else 0.0
                    # 列49-54: k系数
                    k_coeff = float(line[48:54].strip()) if len(line) > 48 else 0.0
                    # 列55-69: 功率密度
                    power_density = float(line[54:69].strip()) if len(line) > 54 else 0.0

                    data_point = {
                        'x': x_coord,
                        'y': y_coord,
                        'z_ground': z_ground,
                        'h_height': h_height,
                        'a_coeff': a_coeff,
                        'k_coeff': k_coeff,
                        'power_density': power_density
                    }

                    data_points.append(data_point)

                except (ValueError, IndexError) as e:
                    logger.warning(f"第{line_num}行数据解析错误: {e}")
                    continue

        logger.info(f"成功解析 {len(data_points)} 个数据点")
        return data_points

    def calculate_grid_resolution(self, data_points: List[Dict]) -> Tuple[float, float]:
        """
        计算格点间距

        Args:
            data_points: 数据点列表

        Returns:
            (x_resolution, y_resolution)
        """
        x_coords = sorted(set(point['x'] for point in data_points))
        y_coords = sorted(set(point['y'] for point in data_points))

        x_diffs = [x_coords[i+1] - x_coords[i] for i in range(len(x_coords)-1)]
        x_resolution = min(x_diffs) if x_diffs else 50.0

        y_diffs = [y_coords[i+1] - y_coords[i] for i in range(len(y_coords)-1)]
        y_resolution = min(y_diffs) if y_diffs else 50.0

        logger.info(f"格点间距: X={x_resolution:.1f}m, Y={y_resolution:.1f}m")
        return x_resolution, y_resolution

    def get_crs(self) -> CRS:
        """
        获取坐标系

        Returns:
            rasterio CRS对象
        """
        if self.projection_system == 'CGCS2000':
            epsg_code = 4488 + self.zone
            logger.info(f"使用CGCS2000/3-degree Gauss-Kruger Zone {self.zone} (EPSG:{epsg_code})")
        elif self.projection_system == 'WGS84_UTM':
            epsg_code = 32600 + self.zone
            logger.info(f"使用WGS84/UTM Zone {self.zone}N (EPSG:{epsg_code})")

        return CRS.from_epsg(epsg_code)

    def create_raster_grids(self, data_points: List[Dict],
                           x_res: float, y_res: float) -> Tuple[np.ndarray, ...]:
        """
        创建栅格数据

        Args:
            data_points: 数据点列表
            x_res: X方向分辨率
            y_res: Y方向分辨率

        Returns:
            (z_grid, h_grid, a_grid, k_grid, power_grid, transform)
        """
        x_coords = [point['x'] for point in data_points]
        y_coords = [point['y'] for point in data_points]

        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)

        cols = int((x_max - x_min) / x_res) + 1
        rows = int((y_max - y_min) / y_res) + 1

        logger.info(f"栅格尺寸: {cols}列 × {rows}行")

        # 初始化栅格数组
        z_grid = np.full((rows, cols), np.nan, dtype=np.float32)
        h_grid = np.full((rows, cols), np.nan, dtype=np.float32)
        a_grid = np.full((rows, cols), np.nan, dtype=np.float32)
        k_grid = np.full((rows, cols), np.nan, dtype=np.float32)
        power_grid = np.full((rows, cols), np.nan, dtype=np.float32)

        # 填充数据
        for point in data_points:
            col = int(round((point['x'] - x_min) / x_res))
            row = int(round((y_max - point['y']) / y_res))

            if 0 <= row < rows and 0 <= col < cols:
                z_grid[row, col] = point['z_ground']
                h_grid[row, col] = point['h_height']
                a_grid[row, col] = point['a_coeff']
                k_grid[row, col] = point['k_coeff']
                power_grid[row, col] = point['power_density']

        # 创建仿射变换
        transform = from_origin(
            x_min - x_res / 2,
            y_max + y_res / 2,
            x_res,
            y_res
        )

        return z_grid, h_grid, a_grid, k_grid, power_grid, transform

    def convert(self, rsf_path: Path, output_path: Path) -> Path:
        """
        执行RSF到TIF的转换

        Args:
            rsf_path: RSF文件路径
            output_path: 输出TIF文件路径

        Returns:
            输出文件路径
        """
        logger.info(f"开始RSF转换: {rsf_path} -> {output_path}")

        # 1. 解析RSF
        data_points = self.parse_rsf_file(rsf_path)

        if not data_points:
            raise ValueError(f"RSF文件解析失败或为空: {rsf_path}")

        # 2. 计算分辨率
        x_res, y_res = self.calculate_grid_resolution(data_points)

        # 3. 创建栅格
        z_grid, h_grid, a_grid, k_grid, power_grid, transform = \
            self.create_raster_grids(data_points, x_res, y_res)

        # 4. 获取坐标系
        crs = self.get_crs()

        # 5. 写入TIF
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with rasterio.open(
            output_path,
            'w',
            driver='GTiff',
            height=z_grid.shape[0],
            width=z_grid.shape[1],
            count=5,  # 5个波段
            dtype=z_grid.dtype,
            crs=crs,
            transform=transform,
            compress='lzw'
        ) as dst:
            dst.write(z_grid, 1)
            dst.write(h_grid, 2)
            dst.write(a_grid, 3)
            dst.write(k_grid, 4)
            dst.write(power_grid, 5)

            dst.set_band_description(1, "Ground Elevation Z (m)")
            dst.set_band_description(2, "Grid Height H (m)")
            dst.set_band_description(3, "Weibull A")
            dst.set_band_description(4, "Weibull k")
            dst.set_band_description(5, "Power Density (W/m²)")

        logger.info(f"RSF转换完成: {output_path}")
        return output_path

    @staticmethod
    def is_rsf_file(file_path: Path) -> bool:
        """
        检查文件是否为RSF格式

        Args:
            file_path: 文件路径

        Returns:
            True如果是RSF文件
        """
        if not file_path.exists():
            return False

        # 检查扩展名
        if file_path.suffix.lower() != '.rsf':
            return False

        # 检查文件内容（读取第一行验证格式）
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                first_line = f.readline()
                # 检查是否为固定宽度格式
                if len(first_line) >= 69:
                    float(first_line[10:20].strip())  # X坐标
                    float(first_line[20:30].strip())  # Y坐标
                    return True
        except (ValueError, IndexError):
            pass

        return False
