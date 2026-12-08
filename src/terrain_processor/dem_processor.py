"""
DEM数据处理模块

负责DEM数据的加载、裁剪、合并、投影转换和Geomorphon地貌分类
"""

import logging
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
import rasterio
from rasterio.warp import (
    calculate_default_transform,
    reproject,
    Resampling,
    transform_bounds,
)
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.merge import merge
from rasterio.mask import mask as rasterio_mask
from shapely.geometry import box
import geopandas as gpd
from pyproj import CRS

logger = logging.getLogger(__name__)


class DEMProcessor:
    """DEM数据处理器"""

    def __init__(self, output_dir: Path):
        """
        初始化DEM处理器

        Args:
            output_dir: 输出目录（geomorphon/）
        """
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_and_clip_dem_tiles(
        self,
        dem_paths: List[Path],
        boundary_geom,
        target_crs: str,
        buffer_distance: float = 1000.0,
    ) -> Path:
        """
        加载并裁剪DEM瓦片

        Args:
            dem_paths: DEM文件路径列表
            boundary_geom: 风场边界几何对象（CGCS2000坐标系）
            target_crs: 目标CGCS2000坐标系（如"EPSG:4525"）
            buffer_distance: 缓冲区距离（米），默认1000米

        Returns:
            裁剪后的DEM文件路径
        """
        logger.info(f"开始裁剪DEM瓦片，共{len(dem_paths)}个文件")

        # 创建缓冲区
        boundary_buffered = boundary_geom.buffer(buffer_distance)

        # 读取第一个DEM文件的坐标系
        with rasterio.open(dem_paths[0]) as src:
            dem_crs = src.crs

        # 将边界转换到DEM坐标系
        logger.info(f"将边界从{target_crs}转换到DEM坐标系: {dem_crs}")
        gdf_boundary = gpd.GeoDataFrame(
            [1], geometry=[boundary_buffered], crs=target_crs
        )
        gdf_boundary_dem = gdf_boundary.to_crs(dem_crs)
        boundary_buffered_dem = gdf_boundary_dem.geometry.iloc[0]

        # 如果只有一个DEM文件，直接裁剪
        if len(dem_paths) == 1:
            logger.info(f"裁剪单个DEM文件: {dem_paths[0]}")
            clipped_path = self.output_dir / "dem_clipped.tif"
            self._clip_single_dem(dem_paths[0], boundary_buffered_dem, clipped_path)
            return clipped_path

        # 多个DEM文件：先裁剪每个瓦片，再合并
        clipped_tiles = []
        for i, dem_path in enumerate(dem_paths):
            logger.info(f"裁剪DEM瓦片 {i + 1}/{len(dem_paths)}: {dem_path}")
            clipped_tile_path = self.output_dir / f"dem_tile{i + 1}_clipped.tif"
            self._clip_single_dem(dem_path, boundary_buffered_dem, clipped_tile_path)
            clipped_tiles.append(clipped_tile_path)

        # 合并裁剪后的瓦片
        logger.info("合并裁剪后的DEM瓦片")
        merged_path = self.output_dir / "dem_clipped_merged.tif"
        self._merge_dem_tiles(clipped_tiles, merged_path)

        # 删除临时裁剪文件
        for tile_path in clipped_tiles:
            tile_path.unlink()

        return merged_path

    def _clip_single_dem(self, dem_path: Path, boundary_geom, output_path: Path):
        """
        裁剪单个DEM文件

        Args:
            dem_path: DEM文件路径
            boundary_geom: 边界几何对象（含缓冲区）
            output_path: 输出文件路径
        """
        with rasterio.open(dem_path) as src:
            # 裁剪
            out_image, out_transform = rasterio_mask(
                src, [boundary_geom], crop=True, all_touched=True
            )

            # 更新元数据
            out_meta = src.meta.copy()
            out_meta.update(
                {
                    "driver": "GTiff",
                    "height": out_image.shape[1],
                    "width": out_image.shape[2],
                    "transform": out_transform,
                    "compress": "lzw",
                }
            )

            # 保存裁剪结果
            with rasterio.open(output_path, "w", **out_meta) as dst:
                dst.write(out_image)

        logger.info(f"DEM裁剪完成: {output_path}")

    def _merge_dem_tiles(self, tile_paths: List[Path], output_path: Path):
        """
        合并多个DEM瓦片

        Args:
            tile_paths: DEM瓦片路径列表
            output_path: 输出文件路径
        """
        # 打开所有瓦片
        src_files = [rasterio.open(path) for path in tile_paths]

        # 合并
        mosaic, out_transform = merge(src_files)

        # 获取元数据
        out_meta = src_files[0].meta.copy()
        out_meta.update(
            {
                "driver": "GTiff",
                "height": mosaic.shape[1],
                "width": mosaic.shape[2],
                "transform": out_transform,
                "compress": "lzw",
            }
        )

        # 保存合并结果
        with rasterio.open(output_path, "w", **out_meta) as dst:
            dst.write(mosaic)

        # 关闭所有源文件
        for src in src_files:
            src.close()

        logger.info(f"DEM合并完成: {output_path}")

    def reproject_to_cgcs2000(
        self, dem_path: Path, target_crs: str, output_path: Optional[Path] = None
    ) -> Path:
        """
        将DEM重投影到CGCS2000坐标系

        Args:
            dem_path: DEM文件路径
            target_crs: 目标坐标系（如"EPSG:4525"）
            output_path: 输出文件路径（可选）

        Returns:
            重投影后的DEM文件路径
        """
        if output_path is None:
            output_path = self.output_dir / "dem_cgcs2000.tif"

        logger.info(f"开始重投影DEM到{target_crs}")

        with rasterio.open(dem_path) as src:
            # 将源栅格的边界精确投影到目标坐标系
            # 与QGIS/GDAL行为一致：保持原始像素数，让x/y分辨率自然不同（非正方形）
            left, bottom, right, top = transform_bounds(
                src.crs, target_crs, *src.bounds
            )
            out_width = src.width
            out_height = src.height
            out_transform = transform_from_bounds(
                left, bottom, right, top, out_width, out_height
            )

            x_res = (right - left) / out_width
            y_res = (top - bottom) / out_height
            logger.info(f"输出分辨率: x={x_res:.4f}m, y={y_res:.4f}m")

            # 更新元数据
            kwargs = src.meta.copy()
            kwargs.update(
                {
                    "crs": target_crs,
                    "transform": out_transform,
                    "width": out_width,
                    "height": out_height,
                    "compress": "lzw",
                }
            )

            # 重投影
            with rasterio.open(output_path, "w", **kwargs) as dst:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=rasterio.band(dst, 1),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=out_transform,
                    dst_crs=target_crs,
                    resampling=Resampling.bilinear,
                )

        logger.info(f"DEM重投影完成: {output_path}")
        return output_path

    def run_geomorphon(
        self,
        dem_path: Path,
        output_path: Path = None,
        search: int = 3,
        skip: int = 0,
        flat: float = 1.0,
        dist: int = 0,
        grass_path: str = None,
    ) -> Path:
        """
        运行Geomorphon地貌分类

        使用GRASS GIS的r.geomorphon工具进行地貌分类

        Args:
            dem_path: DEM文件路径
            output_path: 输出文件路径
            search: 搜索半径（像素）
            skip: 跳过像素数
            flat: 平坦度阈值（度）
            dist: 距离权重
            grass_path: GRASS GIS安装路径（可选，默认自动查找）

        Returns:
            输出文件路径
        """
        if output_path is None:
            output_path = self.output_dir / "geomorphon_classification.tif"

        logger.info("开始Geomorphon地貌分类")
        logger.info(f"参数: search={search}, skip={skip}, flat={flat}, dist={dist}")

        try:
            # 使用GRASS GIS的r.geomorphon
            # 创建临时GRASS数据库
            with tempfile.TemporaryDirectory() as tmpdir:
                grassdb = Path(tmpdir) / "grassdata"
                location = "temp_location"
                mapset = "PERMANENT"

                # 读取DEM坐标系
                with rasterio.open(dem_path) as src:
                    epsg_code = src.crs.to_epsg()

                # 执行GRASS GIS工作流
                self._run_grass_workflow(
                    grassdb,
                    location,
                    mapset,
                    epsg_code,
                    dem_path,
                    output_path,
                    search,
                    skip,
                    flat,
                    dist,
                    grass_path,
                )

            logger.info(f"Geomorphon分类完成: {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"Geomorphon分类失败: {e}")
            logger.error("请确保已安装GRASS GIS并配置环境变量")
            raise

    def _run_grass_workflow(
        self,
        grassdb: Path,
        location: str,
        mapset: str,
        epsg_code: int,
        dem_path: Path,
        output_path: Path,
        search: int,
        skip: int,
        flat: float,
        dist: int,
        grass_path: str = None,
    ):
        """
        运行完整的GRASS GIS工作流（使用--exec方式）

        Args:
            grassdb: GRASS数据库路径
            location: Location名称
            mapset: Mapset名称
            epsg_code: EPSG代码
            dem_path: DEM文件路径
            output_path: 输出文件路径
            search: 搜索半径
            skip: 跳过像素数
            flat: 平坦度阈值
            dist: 距离权重
            grass_path: GRASS GIS安装路径（可选）
        """
        import shutil

        # 创建GRASS数据库目录
        grassdb.mkdir(parents=True, exist_ok=True)

        # 查找grass84命令
        grass_cmd = None
        
        # 1. 首先检查配置的路径
        if grass_path:
            configured_path = Path(grass_path)
            if configured_path.exists():
                grass_cmd = str(configured_path)
                logger.info(f"使用配置的GRASS路径: {grass_cmd}")
        
        # 2. 检查系统PATH
        if not grass_cmd:
            grass_cmd = shutil.which("grass84")
            if grass_cmd:
                logger.info(f"使用系统PATH中的GRASS: {grass_cmd}")
        
        # 3. 尝试常见的OSGeo4W安装路径
        if not grass_cmd:
            osgeo_paths = [
                r"C:\Users\ZhongWenbo\AppData\Local\Programs\OSGeo4W\bin\grass84.bat",
                r"C:\OSGeo4W\bin\grass84.bat",
                r"C:\OSGeo4W64\bin\grass84.bat",
                r"C:\Program Files\QGIS 3.x\bin\grass84.bat",
            ]
            for path in osgeo_paths:
                if Path(path).exists():
                    grass_cmd = path
                    logger.info(f"使用自动检测的GRASS路径: {grass_cmd}")
                    break

        if not grass_cmd:
            raise FileNotFoundError(
                "找不到grass84命令。请确保已安装GRASS GIS 8.4 (OSGeo4W)，"
                "或在配置文件中指定grass_path，"
                "或将GRASS GIS的bin目录添加到系统PATH环境变量中。"
            )

        logger.info(f"使用GRASS命令: {grass_cmd}")

        # 创建location
        location_path = grassdb / location
        mapset_path = location_path / mapset

        logger.info(f"创建GRASS location: {location_path}")

        # 使用命令行创建location
        cmd = [grass_cmd, "-c", f"EPSG:{epsg_code}", "-e", str(location_path)]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.info(f"Location创建成功")

        # 转换路径为Unix风格（GRASS在Windows上也使用/）
        dem_path_unix = str(dem_path).replace("\\", "/")
        output_path_unix = str(output_path).replace("\\", "/")

        # 创建GRASS Python脚本
        # 所有命令在一个会话中执行
        python_script = f"""#!/usr/bin/env python3
import grass.script as gs

# 导入DEM
print("导入DEM...")
gs.run_command('r.in.gdal', input=r"{dem_path_unix}", output='dem', overwrite=True)

# 设置计算区域
print("设置计算区域...")
gs.run_command('g.region', raster='dem')

# 运行geomorphon
print("运行r.geomorphon...")
gs.run_command('r.geomorphon', elevation='dem', forms='geomorphon',
               search={search}, skip={skip}, flat={flat}, dist={dist}, overwrite=True)

# 导出结果（指定Byte类型和NoData值）
print("导出结果...")
gs.run_command('r.out.gdal', input='geomorphon', output=r"{output_path_unix}",
               format='GTiff', type='Byte', nodata=255,
               createopt='COMPRESS=LZW', overwrite=True)

print("完成!")
"""

        # 保存脚本到临时文件
        script_path = grassdb / "geomorphon_workflow.py"
        script_path.write_text(python_script, encoding="utf-8")

        logger.info(f"创建GRASS Python脚本: {script_path}")

        # 执行GRASS Python脚本
        logger.info("执行GRASS GIS工作流")
        cmd = [grass_cmd, str(mapset_path), "--exec", "python", str(script_path)]

        logger.info(f"执行命令: {' '.join(cmd)}")
        result = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=120
        )

        logger.info(f"GRASS stdout:\n{result.stdout}")
        if result.stderr:
            logger.info(f"GRASS stderr:\n{result.stderr}")

        if result.returncode != 0:
            logger.error(f"GRASS工作流执行失败 (返回码: {result.returncode})")
            raise RuntimeError(
                f"GRASS Python脚本执行失败:\nstdout: {result.stdout}\nstderr: {result.stderr}"
            )

        # 检查输出文件是否生成
        logger.info(f"检查输出文件: {output_path}")
        if not output_path.exists():
            # 尝试查找可能的输出位置
            logger.error(f"输出文件未找到: {output_path}")
            logger.error(f"输出路径（Unix格式）: {output_path_unix}")
            logger.error(f"当前工作目录: {Path.cwd()}")

            # 检查是否在当前目录生成了文件
            possible_output = Path(output_path.name)
            if possible_output.exists():
                logger.info(f"在当前目录找到输出文件: {possible_output}")
                import shutil

                shutil.move(str(possible_output), str(output_path))
                logger.info(f"已移动到目标位置: {output_path}")
            else:
                raise FileNotFoundError(
                    f"GRASS GIS执行完成但输出文件未生成: {output_path}\n"
                    f"请检查GRASS GIS输出日志"
                )

        logger.info(f"Geomorphon分类完成，输出文件: {output_path}")

        # 添加RAT (Raster Attribute Table) 以便QGIS显示类别名称
        self._add_geomorphon_rat(output_path)

    def _add_geomorphon_rat(self, geomorphon_path: Path):
        """
        为Geomorphon分类结果添加RAT (Raster Attribute Table)

        Args:
            geomorphon_path: Geomorphon分类结果文件路径
        """
        try:
            from osgeo import gdal, gdalconst

            logger.info("为Geomorphon结果添加RAT...")

            # 打开文件（可写模式）
            ds = gdal.Open(str(geomorphon_path), gdalconst.GA_Update)
            if ds is None:
                logger.warning(f"无法打开文件添加RAT: {geomorphon_path}")
                return

            band = ds.GetRasterBand(1)

            # 创建RAT
            rat = gdal.RasterAttributeTable()

            # 添加列
            rat.CreateColumn("Value", gdal.GFT_Integer, gdal.GFU_MinMax)
            rat.CreateColumn("Class", gdal.GFT_String, gdal.GFU_Name)

            # Geomorphon类别定义
            geomorphon_classes = {
                1: "flat",
                2: "peak",
                3: "ridge",
                4: "shoulder",
                5: "spur",
                6: "slope",
                7: "hollow",
                8: "footslope",
                9: "valley",
                10: "pit",
            }

            # 设置行数
            rat.SetRowCount(len(geomorphon_classes))

            # 填充数据
            for idx, (value, class_name) in enumerate(geomorphon_classes.items()):
                rat.SetValueAsInt(idx, 0, value)
                rat.SetValueAsString(idx, 1, class_name)

            # 将RAT关联到波段
            band.SetDefaultRAT(rat)

            # 关闭数据集以保存更改
            ds = None

            logger.info("RAT添加成功")

        except ImportError:
            logger.warning("GDAL Python绑定未安装，跳过RAT添加")
        except Exception as e:
            logger.warning(f"添加RAT失败: {e}")

    def _init_grass_session(
        self, grassdb: Path, location: str, mapset: str, dem_path: Path
    ):
        """
        初始化GRASS会话（已废弃，使用_run_grass_workflow代替）

        Args:
            grassdb: GRASS数据库路径
            location: Location名称
            mapset: Mapset名称
            dem_path: DEM文件路径（用于获取坐标系）
        """
        import os
        import shutil

        # 创建GRASS数据库目录
        grassdb.mkdir(parents=True, exist_ok=True)

        # 读取DEM坐标系
        with rasterio.open(dem_path) as src:
            epsg_code = src.crs.to_epsg()

        # 查找grass84命令
        grass_cmd = shutil.which("grass84")
        if not grass_cmd:
            # 尝试常见的OSGeo4W安装路径
            osgeo_paths = [
                r"C:\Users\ZhongWenbo\AppData\Local\Programs\OSGeo4W\bin\grass84.bat",
                r"C:\OSGeo4W\bin\grass84.bat",
                r"C:\OSGeo4W64\bin\grass84.bat",
                r"C:\Program Files\QGIS 3.x\bin\grass84.bat",
            ]
            for path in osgeo_paths:
                if Path(path).exists():
                    grass_cmd = path
                    break

            if not grass_cmd:
                raise FileNotFoundError(
                    "找不到grass84命令。请确保已安装GRASS GIS 8.4 (OSGeo4W)，"
                    "或将GRASS GIS的bin目录添加到系统PATH环境变量中。"
                )

        logger.info(f"使用GRASS命令: {grass_cmd}")

        # 创建location
        cmd = [grass_cmd, "-c", f"EPSG:{epsg_code}", "-e", str(grassdb / location)]
        subprocess.run(cmd, check=True, capture_output=True)

    def _grass_import_raster(self, raster_path: Path, map_name: str):
        """
        导入栅格到GRASS

        Args:
            raster_path: 栅格文件路径
            map_name: GRASS中的地图名称
        """
        cmd = ["r.in.gdal", f"input={raster_path}", f"output={map_name}"]
        subprocess.run(cmd, check=True, capture_output=True)

    def _grass_run_geomorphon(
        self,
        input_map: str,
        output_map: str,
        search: int,
        skip: int,
        flat: float,
        dist: int,
    ):
        """
        运行r.geomorphon

        Args:
            input_map: 输入DEM地图名称
            output_map: 输出地貌分类地图名称
            search: 搜索半径
            skip: 跳过像素数
            flat: 平坦度阈值
            dist: 距离权重
        """
        cmd = [
            "r.geomorphon",
            f"elevation={input_map}",
            f"forms={output_map}",
            f"search={search}",
            f"skip={skip}",
            f"flat={flat}",
            f"dist={dist}",
        ]
        subprocess.run(cmd, check=True, capture_output=True)

    def _grass_export_raster(self, map_name: str, output_path: Path):
        """
        从GRASS导出栅格

        Args:
            map_name: GRASS中的地图名称
            output_path: 输出文件路径
        """
        cmd = [
            "r.out.gdal",
            f"input={map_name}",
            f"output={output_path}",
            "format=GTiff",
            "createopt=COMPRESS=LZW",
        ]
        subprocess.run(cmd, check=True, capture_output=True)

    def filter_suitable_terrain(
        self, geomorphon_path: Path, output_path: Optional[Path] = None
    ) -> Path:
        """
        筛选适宜地形

        适宜地形类型：flat(1), peak(2), ridge(3), shoulder(4)
        不适宜地形：valley(5), hollow(6), footslope(7), spur(8), slope(9), pit(10)

        Args:
            geomorphon_path: Geomorphon分类结果路径
            output_path: 输出文件路径（可选）

        Returns:
            适宜地形掩码文件路径
        """
        if output_path is None:
            output_path = self.output_dir / "suitable_terrain_mask.tif"

        logger.info("筛选适宜地形")

        with rasterio.open(geomorphon_path) as src:
            geomorphon = src.read(1)

            # 适宜地形类型：1, 2, 3, 4
            suitable_mask = np.isin(geomorphon, [1, 2, 3, 4]).astype(np.uint8)

            # 保存掩码
            meta = src.meta.copy()
            meta.update(dtype=rasterio.uint8, compress="lzw")

            with rasterio.open(output_path, "w", **meta) as dst:
                dst.write(suitable_mask, 1)

        logger.info(f"适宜地形筛选完成: {output_path}")
        return output_path

    def create_terrain_score(self, geomorphon_path: Path, output_path: Path = None) -> Path:
        """
        生成地形评分文件（无风功率密度模式时使用）

        基于Geomorphon地貌分类结果，为每种适宜地形类型分配评分：
        - peak(山峰): 1.0
        - ridge(山脊): 0.9
        - shoulder(坡肩): 0.6
        - flat(平坦地): 0.5

        Args:
            geomorphon_path: Geomorphon分类结果路径
            output_path: 输出文件路径（可选）

        Returns:
            地形评分文件路径
        """
        if output_path is None:
            output_path = self.output_dir / "terrain_score.tif"

        logger.info("生成地形评分文件")
        logger.info("  地貌评分: peak=1.0, ridge=0.9, shoulder=0.6, flat=0.5")

        with rasterio.open(geomorphon_path) as src:
            geomorphon = src.read(1)

            # 创建评分数组（float32）
            terrain_score = np.zeros_like(geomorphon, dtype=np.float32)
            terrain_score[geomorphon == 1] = 0.5   # flat
            terrain_score[geomorphon == 2] = 1.0   # peak
            terrain_score[geomorphon == 3] = 0.9   # ridge
            terrain_score[geomorphon == 4] = 0.6   # shoulder
            # 5-10保持0（不适宜地形）

            # 保存评分文件
            meta = src.meta.copy()
            meta.update(dtype=rasterio.float32, compress="lzw")

            with rasterio.open(output_path, "w", **meta) as dst:
                dst.write(terrain_score, 1)

        logger.info(f"地形评分文件生成完成: {output_path}")
        return output_path

    def detect_cgcs2000_zone(self, boundary_geom) -> str:
        """
        自动检测CGCS2000投影带号

        Args:
            boundary_geom: 风场边界几何对象（WGS84坐标系）

        Returns:
            EPSG代码字符串（如"EPSG:4525"）

        Raises:
            ValueError: 无法确定投影带号
        """
        # 计算边界中心经度
        centroid = boundary_geom.centroid
        longitude = centroid.x

        # 计算3度带号
        zone = int((longitude + 1.5) / 3)

        # CGCS2000 3度带的EPSG代码：EPSG:4488 + 带号
        epsg_code = 4488 + zone

        logger.info(
            f"自动检测CGCS2000投影带: 中心经度={longitude:.2f}°, 带号={zone}, EPSG:{epsg_code}"
        )

        # 验证EPSG代码是否有效
        try:
            crs = CRS.from_epsg(epsg_code)
            return f"EPSG:{epsg_code}"
        except Exception as e:
            raise ValueError(
                f"无法确定CGCS2000投影带号，请在project.toml的[coordinate_system]中设置target_crs参数"
            )

    def check_cross_zone(self, boundary_geom) -> bool:
        """
        检查风场是否跨越投影带

        Args:
            boundary_geom: 风场边界几何对象（WGS84坐标系）

        Returns:
            True表示跨带，False表示不跨带
        """
        # 获取边界范围
        minx, miny, maxx, maxy = boundary_geom.bounds

        # 计算最小和最大经度对应的带号
        zone_min = int((minx + 1.5) / 3)
        zone_max = int((maxx + 1.5) / 3)

        if zone_min != zone_max:
            logger.warning(
                f"警告：风场跨越多个CGCS2000投影带（带号{zone_min}到{zone_max}）"
            )
            logger.warning("这可能导致投影变形较大，影响距离计算精度")
            logger.warning("建议确保风场边界完全位于单个投影带范围内")
            return True

        return False
