"""
Part1主流程：数据加载与预处理

整合所有处理步骤，生成可用区域
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import numpy as np

# 导入配置加载模块
from src.data_loader.config_loader import (
    ConfigLoader,
    ConfigValidator,
    MainConfig,
    SensitiveConfig,
    ProjectConfig
)

# 导入处理模块
from src.terrain_processor.dem_processor import DEMProcessor
from src.terrain_processor.boundary_processor import BoundaryProcessor
from src.terrain_processor.sensitive_processor import SensitiveProcessor
from src.data_loader.wind_power_loader import WindPowerProcessor
from src.data_loader.rsf_converter import RSFConverter
from src.terrain_processor.available_area_calculator import AvailableAreaCalculator
from src.terrain_processor.terrain_classifier import TerrainClassifier
from src.site_selector.ellipse_mask import create_exclusion_ellipse_geom


logger = logging.getLogger(__name__)


class Part1Pipeline:
    """Part1数据处理流水线"""

    def __init__(self, project_dir: Path):
        """
        初始化流水线

        Args:
            project_dir: 项目目录路径
        """
        self.project_dir = project_dir
        self.main_dir = project_dir / "main"
        self.sensitive_dir = project_dir / "sensitive"
        self.output_dir = project_dir / "output"

        # 创建输出子目录
        self.geomorphon_dir = self.output_dir / "geomorphon"
        self.sensitivebuffer_dir = self.output_dir / "sensitivebuffer"
        self.finalmap_dir = self.output_dir / "finalmap"
        self.logs_dir = self.output_dir / "logs"

        for dir_path in [self.geomorphon_dir, self.sensitivebuffer_dir,
                         self.finalmap_dir, self.logs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # 初始化处理器
        self.dem_processor = DEMProcessor(self.geomorphon_dir)
        self.boundary_processor = BoundaryProcessor(self.geomorphon_dir)
        self.sensitive_processor = SensitiveProcessor(self.sensitivebuffer_dir)
        self.wind_power_processor = WindPowerProcessor()
        self.available_area_calculator = AvailableAreaCalculator(self.finalmap_dir)

        # 配置对象
        self.main_config: MainConfig = None
        self.sensitive_config: SensitiveConfig = None
        self.project_config: ProjectConfig = None

        # 中间结果路径
        self.dem_clipped_path = None
        self.dem_cgcs2000_path = None
        self.geomorphon_path = None
        self.suitable_terrain_path = None
        self.boundary_mask_path = None
        self.sensitive_mask_path = None
        self.wind_power_coverage_mask_path = None
        self.existing_mask_path = None
        self.target_crs = None

    def setup_logging(self):
        """配置日志系统"""
        # 生成日志文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = self.logs_dir / f"run_{timestamp}.log"

        # 配置日志格式
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        date_format = '%Y-%m-%d %H:%M:%S'

        # 获取日志级别
        log_level = logging.INFO
        if self.project_config:
            level_str = self.project_config.logging.level.upper()
            log_level = getattr(logging, level_str, logging.INFO)

        # 配置根日志记录器
        logging.basicConfig(
            level=log_level,
            format=log_format,
            datefmt=date_format,
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler(sys.stdout)
            ]
        )

        logger.info("=" * 80)
        logger.info("山地风机选点系统 - Part1: 数据加载与预处理")
        logger.info("=" * 80)
        logger.info(f"项目目录: {self.project_dir}")
        logger.info(f"日志文件: {log_file}")

    def load_configs(self):
        """加载配置文件"""
        logger.info("步骤1: 加载配置文件")

        config_loader = ConfigLoader(self.project_dir)

        # 加载配置
        self.main_config = config_loader.load_main_config()
        self.sensitive_config = config_loader.load_sensitive_config()
        self.project_config = config_loader.load_project_config()

        logger.info(f"项目名称: {self.main_config.project_name}")
        logger.info(f"项目描述: {self.main_config.project_description}")

        # 验证文件路径
        config_loader.validate_file_paths(self.main_config, self.sensitive_config)

        # 验证参数范围
        ConfigValidator.validate_parameters(self.main_config, self.project_config)

        logger.info("配置文件加载完成")

    def process_boundary(self):
        """处理风场边界"""
        logger.info("步骤2: 处理风场边界")

        # 加载边界
        boundary_path = self.main_dir / self.main_config.boundary.path
        gdf_boundary = self.boundary_processor.load_boundary(boundary_path)

        # 验证并转换边界
        boundary_geom = self.boundary_processor.validate_and_convert_boundary(gdf_boundary)

        # 检查自相交
        self.boundary_processor.check_self_intersection(boundary_geom)

        # 确定目标坐标系
        if self.main_config.coordinate_system.auto_detect:
            # 自动检测CGCS2000投影带
            # 首先需要确保边界在WGS84坐标系
            if gdf_boundary.crs is None or gdf_boundary.crs.to_epsg() != 4326:
                gdf_boundary_wgs84 = gdf_boundary.to_crs("EPSG:4326")
                boundary_geom_wgs84 = self.boundary_processor.validate_and_convert_boundary(gdf_boundary_wgs84)
            else:
                boundary_geom_wgs84 = boundary_geom

            self.target_crs = self.dem_processor.detect_cgcs2000_zone(boundary_geom_wgs84)

            # 检查是否跨投影带
            self.dem_processor.check_cross_zone(boundary_geom_wgs84)
        else:
            self.target_crs = self.main_config.coordinate_system.target_crs
            if not self.target_crs:
                raise ValueError("未设置target_crs且auto_detect=False")

        logger.info(f"目标坐标系: {self.target_crs}")

        # 重投影边界到目标坐标系
        gdf_boundary = self.boundary_processor.reproject_boundary(gdf_boundary, self.target_crs)
        boundary_geom = self.boundary_processor.validate_and_convert_boundary(gdf_boundary)

        # 边界内缩（如果需要）
        boundary_geom = self.boundary_processor.inset_boundary(
            boundary_geom,
            self.main_config.boundary.inset_distance
        )

        # 获取边界信息
        self.boundary_processor.get_boundary_info(boundary_geom, self.target_crs)

        # 保存边界几何（用于后续处理）
        self.boundary_geom = boundary_geom

        logger.info("风场边界处理完成")

    def process_dem(self):
        """处理DEM数据"""
        logger.info("步骤3: 处理DEM数据")

        # 构建DEM文件路径列表
        dem_paths = [self.main_dir / path for path in self.main_config.elevation.paths]

        # 裁剪DEM瓦片
        self.dem_clipped_path = self.dem_processor.load_and_clip_dem_tiles(
            dem_paths,
            self.boundary_geom,
            self.target_crs,
            buffer_distance=self.main_config.elevation.clip_buffer_distance
        )

        # 重投影到CGCS2000
        self.dem_cgcs2000_path = self.dem_processor.reproject_to_cgcs2000(
            self.dem_clipped_path,
            self.target_crs
        )

        # 根据配置选择地貌分类方法
        if self.main_config.elevation.geomorphon_method == "grass":
            # 使用GRASS Geomorphon
            logger.info("使用GRASS Geomorphon进行地貌分类")
            self.geomorphon_path = self.dem_processor.run_geomorphon(
                self.dem_cgcs2000_path,
                search=self.main_config.elevation.geomorphon_search,
                skip=self.main_config.elevation.geomorphon_skip,
                flat=self.main_config.elevation.geomorphon_flat,
                dist=self.main_config.elevation.geomorphon_dist,
                grass_path=getattr(self.main_config.elevation, 'grass_path', None)
            )
        else:
            # 使用Python简化地形分类
            logger.info("使用Python简化地形分类")
            classifier = TerrainClassifier(
                flat_threshold=self.main_config.elevation.geomorphon_flat
            )
            self.geomorphon_path = self.geomorphon_dir / "geomorphon_classification.tif"
            classifier.classify(
                self.dem_cgcs2000_path,
                self.geomorphon_path
            )

        # 筛选适宜地形
        self.suitable_terrain_path = self.dem_processor.filter_suitable_terrain(
            self.geomorphon_path
        )

        # 生成地形评分文件（无风功率密度模式时使用）
        self.terrain_score_path = self.dem_processor.create_terrain_score(
            self.geomorphon_path
        )

        logger.info("DEM数据处理完成")

    def process_boundary_mask(self):
        """生成边界掩码"""
        logger.info("步骤4: 生成边界掩码")

        self.boundary_mask_path = self.boundary_processor.rasterize_boundary(
            self.boundary_geom,
            self.dem_cgcs2000_path
        )

        logger.info("边界掩码生成完成")

    def process_sensitive_factors(self):
        """处理敏感因素"""
        logger.info("步骤5: 处理敏感因素")

        buffer_gdfs = []

        # 处理每个敏感因素
        for factor in tqdm(self.sensitive_config.factors, desc="处理敏感因素"):
            factor_path = self.sensitive_dir / factor.path

            # 加载敏感因素
            gdf = self.sensitive_processor.load_sensitive_factor(
                factor_path,
                factor.type
            )

            if gdf is None:
                continue

            # 检查几何有效性
            self.sensitive_processor.check_geometry_validity(gdf)

            # 创建缓冲区
            gdf_buffer = self.sensitive_processor.create_buffer(
                gdf,
                factor.buffer_distance,
                factor.name,
                self.target_crs
            )

            # 保存缓冲区
            self.sensitive_processor.save_buffer(
                gdf_buffer,
                factor.name,
                save_kml=True,
                save_gpkg=True
            )

            buffer_gdfs.append(gdf_buffer)

        # 合并所有缓冲区
        if buffer_gdfs and self.sensitive_config.merge_all:
            logger.info("合并所有敏感因素缓冲区")
            gdf_merged = self.sensitive_processor.merge_buffers(
                buffer_gdfs,
                self.target_crs
            )

            # 保存合并结果
            self.sensitive_processor.save_buffer(
                gdf_merged,
                "all_sensitive",
                save_kml=True,
                save_gpkg=True
            )

            # 栅格化合并后的缓冲区
            self.sensitive_mask_path = self.sensitive_processor.rasterize_buffer(
                gdf_merged,
                self.dem_cgcs2000_path
            )
        else:
            logger.info("无敏感因素或不需要合并")
            self.sensitive_mask_path = None

        logger.info("敏感因素处理完成")

    def convert_rsf_files(self):
        """自动转换RSF文件为TIF格式"""
        if not self.main_config.wind_power.has_rsf_files:
            return
        
        logger.info("步骤5.5: 自动转换RSF文件为TIF格式")
        
        # 获取投影带号（从已检测到的target_crs解析）
        if self.target_crs and self.target_crs.startswith("EPSG:"):
            epsg_code = int(self.target_crs.split(":")[-1])
            zone = epsg_code - 4488
            logger.info(f"  使用CGCS2000投影带号: {zone} (EPSG:{epsg_code})")
        else:
            # 默认使用37带
            zone = 37
            logger.warning(f"  无法解析投影带号，使用默认值: {zone}")
        
        # 创建转换器
        converter = RSFConverter(zone=zone, projection_system='CGCS2000')
        
        # 转换所有RSF文件
        converted_paths = []
        for rsf_path_str in self.main_config.wind_power.rsf_paths:
            rsf_path = self.main_dir / rsf_path_str
            
            if not rsf_path.exists():
                logger.warning(f"  RSF文件不存在: {rsf_path}")
                continue
            
            # 检查是否已存在转换后的TIF
            tif_path = rsf_path.with_suffix('.tif')
            if tif_path.exists():
                logger.info(f"  已存在转换后的TIF: {tif_path.name}")
                converted_paths.append(str(tif_path.name))
                continue
            
            # 执行转换
            try:
                converter.convert(rsf_path, tif_path)
                converted_paths.append(str(tif_path.name))
                logger.info(f"  转换完成: {rsf_path.name} -> {tif_path.name}")
            except Exception as e:
                logger.error(f"  转换失败: {rsf_path.name}: {e}")
                raise
        
        # 更新配置中的路径（将RSF替换为TIF）
        if converted_paths:
            tif_paths = self.main_config.wind_power.tif_paths
            all_paths = converted_paths + tif_paths
            self.main_config.wind_power.paths = all_paths
            logger.info(f"  风功率密度文件路径已更新: {len(all_paths)} 个文件")
    
    def process_wind_power_coverage(self):
        """处理风功率密度覆盖检查（可选）"""
        if not self.main_config.wind_power.has_wind_power:
            logger.info("步骤6: 跳过风功率密度覆盖检查（未配置风功率密度文件）")
            self.wind_power_coverage_mask_path = None
            return

        logger.info("步骤6: 检查风功率密度覆盖")

        # 加载风功率密度文件
        wind_power_paths = [self.main_dir / path for path in self.main_config.wind_power.paths]
        self.wind_power_processor.load_wind_power_files(
            wind_power_paths,
            band=self.main_config.wind_power.band
        )

        # 创建覆盖掩码
        coverage_mask, self.wind_power_coverage_mask_path = self.wind_power_processor.create_coverage_mask(
            self.dem_cgcs2000_path,
            output_path=self.geomorphon_dir / "wind_power_coverage_mask.tif"
        )

        logger.info("风功率密度覆盖检查完成")

    def process_existing_turbines(self):
        """处理现有点位避让（可选）

        将已建风机点位的避让椭圆预先从可用区域中扣除。
        椭圆参数留空时默认与新机参数一致（project.toml）。
        """
        cfg = self.main_config.existing_turbines
        if cfg is None or not cfg.enabled:
            logger.info("步骤6.6: 无现有点位避让配置")
            self.existing_mask_path = None
            return

        logger.info("步骤6.6: 处理现有点位避让")

        # 椭圆参数解析：留空(None)则使用新机参数
        proj = self.project_config
        major = cfg.major_axis_factor if cfg.major_axis_factor is not None \
            else proj.exclusion_ellipse.major_axis_factor
        minor = cfg.minor_axis_factor if cfg.minor_axis_factor is not None \
            else proj.exclusion_ellipse.minor_axis_factor
        wind_dir = cfg.dominant_wind_direction if cfg.dominant_wind_direction is not None \
            else proj.exclusion_ellipse.dominant_wind_direction
        diameter = cfg.rotor_diameter if cfg.rotor_diameter is not None \
            else proj.turbine.rotor_diameter

        logger.info(f"  椭圆参数: {major}D×{minor}D, 风向{wind_dir}°, 风轮直径{diameter}m")
        logger.info(f"  （留空参数已默认采用新机参数）")

        # 加载现有点位
        existing_path = self.main_dir / cfg.path
        if not existing_path.exists():
            logger.warning(f"  现有点位文件不存在，跳过避让: {existing_path}")
            self.existing_mask_path = None
            return

        import geopandas as gpd
        from src.data_loader.vector_loader import read_vector_file
        gdf = read_vector_file(existing_path)
        if gdf.crs is None:
            raise ValueError(f"现有点位文件缺少坐标系信息: {existing_path}")
        gdf = gdf.to_crs(self.target_crs)
        logger.info(f"  加载现有点位: {len(gdf)} 个")

        # 统计边界内数量（仅用于日志），但所有点位都参与避让——
        # 边界外既有点的避让椭圆同样会伸入边界内，必须一并扣除
        inside = gdf.geometry.within(self.boundary_geom)
        logger.info(f"  其中位于风场边界内: {int(inside.sum())} 个, "
                    f"边界外: {int((~inside).sum())} 个（边界外点位的椭圆若伸入边界同样避让）")

        # 读取参考栅格元数据（DEM网格）
        import rasterio
        from rasterio.features import rasterize
        from shapely.geometry import mapping as shp_mapping
        with rasterio.open(self.dem_cgcs2000_path) as src:
            transform = src.transform
            crs = src.crs
            height, width = src.height, src.width

        # 对所有点位创建椭圆并栅格化到掩码（rasterize自动裁剪栅格外部分）
        existing_mask = np.zeros((height, width), dtype=bool)
        semi_long = major * diameter
        semi_short = minor * diameter
        for geom in gdf.geometry:
            el = create_exclusion_ellipse_geom(
                geom, semi_long, semi_short, wind_dir
            )
            em = rasterize(
                [shp_mapping(el)],
                out_shape=(height, width),
                transform=transform,
                fill=0, default_value=1, dtype=np.uint8
            ).astype(bool)
            existing_mask |= em

        # 1px安全膨胀（与贪心盖除一致，对应修改项C1）
        from scipy.ndimage import binary_dilation
        existing_mask = binary_dilation(existing_mask, structure=np.ones((3, 3)))

        # 统计
        pixel_area = abs(transform.a * transform.e)
        excluded_area = existing_mask.sum() * pixel_area
        logger.info(f"  避让区域面积: {excluded_area/10000:.2f} 公顷 "
                    f"({existing_mask.sum()} 个像素)")

        # 保存避让掩码
        self.existing_mask_path = self.geomorphon_dir / "existing_turbines_mask.tif"
        meta = {'driver': 'GTiff', 'height': height, 'width': width, 'count': 1,
                'dtype': 'uint8', 'crs': crs, 'transform': transform,
                'compress': 'lzw'}
        with rasterio.open(self.existing_mask_path, 'w', **meta) as dst:
            dst.write(existing_mask.astype(np.uint8), 1)
        logger.info(f"  避让掩码已保存: {self.existing_mask_path}")

        # 同时保存椭圆矢量（便于QGIS核查）
        ellipses = [
            create_exclusion_ellipse_geom(geom, semi_long, semi_short, wind_dir)
            for geom in gdf.geometry
        ]
        ell_gdf = gpd.GeoDataFrame(geometry=ellipses, crs=self.target_crs)
        ell_gdf.to_file(self.geomorphon_dir / "existing_turbines_ellipses.gpkg",
                        driver='GPKG')
        logger.info(f"  避让椭圆矢量已保存: existing_turbines_ellipses.gpkg")

    def calculate_available_area(self):
        """计算可用区域"""
        logger.info("步骤7: 计算可用区域")

        # 根据是否有风功率密度数据，显示不同的处理信息
        if self.main_config.wind_power.has_wind_power:
            logger.info("  模式: 风功率密度模式（检查风功率密度覆盖）")
        else:
            logger.info("  模式: 地形评分模式（仅基于地形约束）")

        tif_path, gpkg_path, kml_path, excluded_kml_path = self.available_area_calculator.calculate_available_area(
            self.suitable_terrain_path,
            self.boundary_mask_path,
            self.sensitive_mask_path,
            self.wind_power_coverage_mask_path,
            self.dem_cgcs2000_path,
            existing_mask_path=self.existing_mask_path
        )

        logger.info("可用区域计算完成")
        logger.info(f"  TIF: {tif_path}")
        logger.info(f"  GPKG: {gpkg_path}")
        logger.info(f"  KML: {kml_path}")
        if excluded_kml_path:
            logger.info(f"  被剔除区域KML: {excluded_kml_path}")

    def run(self):
        """运行完整流水线"""
        try:
            # 加载配置
            self.load_configs()

            # 配置日志
            self.setup_logging()

            # 处理边界
            self.process_boundary()

            # 处理DEM
            self.process_dem()

            # 生成边界掩码
            self.process_boundary_mask()

            # 处理敏感因素
            self.process_sensitive_factors()

            # 自动转换RSF文件（如果有）
            self.convert_rsf_files()

            # 检查风功率密度覆盖
            self.process_wind_power_coverage()

            # 现有点位避让（可选）
            self.process_existing_turbines()

            # 计算可用区域
            self.calculate_available_area()

            logger.info("=" * 80)
            logger.info("Part1处理完成！")
            logger.info("=" * 80)

        except Exception as e:
            logger.error(f"Part1处理失败: {e}", exc_info=True)
            raise


def run_part1(project_name: str):
    """
    运行Part1流水线

    Args:
        project_name: 项目名称
    """
    # 获取项目目录
    root_dir = Path(__file__).parent.parent.parent

    # 先尝试projects目录，如果不存在则尝试example目录
    project_dir = root_dir / "projects" / project_name
    if not project_dir.exists():
        project_dir = root_dir / "example" / project_name

    if not project_dir.exists():
        raise FileNotFoundError(f"项目目录不存在: {project_dir}")

    # 创建并运行流水线
    pipeline = Part1Pipeline(project_dir)
    pipeline.run()


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python -m src.terrain_processor.part1_pipeline <project_name>")
        sys.exit(1)

    project_name = sys.argv[1]
    run_part1(project_name)
