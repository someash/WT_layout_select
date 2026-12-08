"""
配置文件加载和验证模块

负责加载和验证main.toml、sensitive.toml、project.toml配置文件
"""

import toml
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass


logger = logging.getLogger(__name__)


@dataclass
class BoundaryConfig:
    """风场边界配置"""
    type: str
    path: str
    inset_distance: float = 0.0


@dataclass
class ElevationConfig:
    """DEM高程数据配置"""
    type: str
    paths: List[str]
    clip_buffer_distance: float = 1000.0
    geomorphon_search: int = 3
    geomorphon_skip: int = 0
    geomorphon_flat: float = 1.0
    geomorphon_dist: int = 0
    geomorphon_method: str = "python"  # "python" 或 "grass"
    grass_path: str = ""  # GRASS GIS安装路径（可选）


@dataclass
class WindPowerConfig:
    """风功率密度配置（可选）"""
    type: str
    paths: List[str]  # 支持多个风功率密度谱文件，空列表表示无WPD输入
    band: int = 3
    hub_height_band: Optional[int] = 2
    elevation_band: Optional[int] = 1
    
    @property
    def has_wind_power(self) -> bool:
        """检查是否有风功率密度数据"""
        return len(self.paths) > 0
    
    @property
    def has_rsf_files(self) -> bool:
        """检查是否包含RSF文件"""
        return any(path.lower().endswith('.rsf') for path in self.paths if path)
    
    @property
    def tif_paths(self) -> List[str]:
        """获取TIF文件路径列表（排除RSF文件）"""
        return [path for path in self.paths if not path.lower().endswith('.rsf')]
    
    @property
    def rsf_paths(self) -> List[str]:
        """获取RSF文件路径列表"""
        return [path for path in self.paths if path.lower().endswith('.rsf')]


@dataclass
class TerrainScoringConfig:
    """地形评分配置（无风功率密度模式时使用）"""
    elevation_weight: float = 0.5   # 高程权重 (0-1)
    geomorphon_weight: float = 0.5  # 地貌权重 (0-1)


@dataclass
class ExistingTurbinesConfig:
    """现有点位避让配置（可选）

    用于在选点时避开已建风机点位：将这些点位的避让椭圆预先从可用区域中扣除。
    椭圆参数（长轴倍数/短轴倍数/风向/风轮直径）留空(None)时，默认与新机参数一致。
    """
    type: str = "existing_turbines"
    path: str = ""  # 点位文件（GPKG/KML/KMZ），相对于main目录；留空表示无现有点位
    major_axis_factor: Optional[float] = None
    minor_axis_factor: Optional[float] = None
    dominant_wind_direction: Optional[float] = None
    rotor_diameter: Optional[float] = None

    @property
    def enabled(self) -> bool:
        """是否启用现有点位避让"""
        return bool(self.path)


@dataclass
class CoordinateSystemConfig:
    """坐标系配置"""
    target_crs: str = ""
    auto_detect: bool = True


@dataclass
class MainConfig:
    """主数据配置"""
    project_name: str
    project_description: str
    boundary: BoundaryConfig
    elevation: ElevationConfig
    wind_power: WindPowerConfig
    coordinate_system: CoordinateSystemConfig
    existing_turbines: ExistingTurbinesConfig = None  # 可选，现有点位避让


@dataclass
class SensitiveFactor:
    """敏感因素配置"""
    name: str
    type: str  # point, line, polygon
    path: str
    buffer_distance: float
    description: str = ""


@dataclass
class SensitiveConfig:
    """敏感因素总配置"""
    merge_all: bool
    factors: List[SensitiveFactor]


@dataclass
class TurbineConfig:
    """风机参数配置"""
    model: str
    rated_power: float
    hub_height: float
    rotor_diameter: float


@dataclass
class ExclusionEllipseConfig:
    """椭圆排斥区域配置"""
    major_axis_factor: float
    minor_axis_factor: float
    dominant_wind_direction: float


@dataclass
class PoissonSamplingConfig:
    """泊松采样配置"""
    r1: float
    r2: float
    max_attempts: int
    random_seed: Optional[str] = None


@dataclass
class AlgorithmConfig:
    """贪心算法配置"""
    max_iterations: int
    k_dynamic: int = 50        # 修改项 P1: 每轮重算成本的候选数
    subsample: float = 1.0     # 修改项 F2: 每方案候选池子采样比例


@dataclass
class OutputScenariosConfig:
    """多方案输出配置"""
    num_attempts: int


@dataclass
class OutputConfig:
    """输出配置"""
    save_intermediate: bool
    generate_report: bool
    export_formats: List[str]


@dataclass
class LoggingConfig:
    """日志配置"""
    level: str
    log_dir: str


@dataclass
class ProjectConfig:
    """项目总配置"""
    project_name: str
    version: str
    created_date: str
    description: str
    turbine: TurbineConfig
    exclusion_ellipse: ExclusionEllipseConfig
    poisson_sampling: PoissonSamplingConfig
    algorithm: AlgorithmConfig
    output_scenarios: OutputScenariosConfig
    output: OutputConfig
    logging: LoggingConfig
    terrain_scoring: TerrainScoringConfig = None  # 可选，无WPD时使用


class ConfigLoader:
    """配置文件加载器"""

    def __init__(self, project_dir: Path):
        """
        初始化配置加载器

        Args:
            project_dir: 项目目录路径
        """
        self.project_dir = project_dir
        self.main_dir = project_dir / "main"
        self.sensitive_dir = project_dir / "sensitive"

    def load_main_config(self) -> MainConfig:
        """
        加载主数据配置文件

        Returns:
            MainConfig对象

        Raises:
            FileNotFoundError: 配置文件不存在
            ValueError: 配置文件格式错误
        """
        config_path = self.main_dir / "main.toml"
        if not config_path.exists():
            raise FileNotFoundError(f"主数据配置文件不存在: {config_path}")

        try:
            data = toml.load(config_path)

            # 解析配置
            boundary = BoundaryConfig(
                type=data["boundary"]["type"],
                path=data["boundary"]["path"],
                inset_distance=data["boundary"].get("inset_distance", 0.0)
            )

            elevation = ElevationConfig(
                type=data["elevation"]["type"],
                paths=data["elevation"]["paths"],
                clip_buffer_distance=data["elevation"].get("clip_buffer_distance", 1000.0),
                geomorphon_search=data["elevation"].get("geomorphon_search", 3),
                geomorphon_skip=data["elevation"].get("geomorphon_skip", 0),
                geomorphon_flat=data["elevation"].get("geomorphon_flat", 1.0),
                geomorphon_dist=data["elevation"].get("geomorphon_dist", 0)
            )

            wind_power = WindPowerConfig(
                type=data["wind_power"]["type"],
                paths=data["wind_power"]["paths"],  # 改为paths列表
                band=data["wind_power"].get("band", 3),
                hub_height_band=data["wind_power"].get("hub_height_band", 2),
                elevation_band=data["wind_power"].get("elevation_band", 1)
            )

            coordinate_system = CoordinateSystemConfig(
                target_crs=data["coordinate_system"].get("target_crs", ""),
                auto_detect=data["coordinate_system"].get("auto_detect", True)
            )

            # 现有点位避让配置（可选）
            et = data.get("existing_turbines", {})
            existing_turbines = ExistingTurbinesConfig(
                type=et.get("type", "existing_turbines"),
                path=et.get("path", ""),
                major_axis_factor=et.get("major_axis_factor"),
                minor_axis_factor=et.get("minor_axis_factor"),
                dominant_wind_direction=et.get("dominant_wind_direction"),
                rotor_diameter=et.get("rotor_diameter")
            )

            return MainConfig(
                project_name=data["project"]["name"],
                project_description=data["project"]["description"],
                boundary=boundary,
                elevation=elevation,
                wind_power=wind_power,
                coordinate_system=coordinate_system,
                existing_turbines=existing_turbines
            )

        except KeyError as e:
            raise ValueError(f"主数据配置文件缺少必需字段: {e}")
        except Exception as e:
            raise ValueError(f"主数据配置文件解析失败: {e}")

    def load_sensitive_config(self) -> SensitiveConfig:
        """
        加载敏感因素配置文件

        Returns:
            SensitiveConfig对象

        Raises:
            FileNotFoundError: 配置文件不存在
            ValueError: 配置文件格式错误
        """
        config_path = self.sensitive_dir / "sensitive.toml"
        if not config_path.exists():
            raise FileNotFoundError(f"敏感因素配置文件不存在: {config_path}")

        try:
            data = toml.load(config_path)

            # 解析敏感因素列表
            factors = []
            for factor_data in data.get("factors", []):
                factor = SensitiveFactor(
                    name=factor_data["name"],
                    type=factor_data["type"],
                    path=factor_data["path"],
                    buffer_distance=factor_data["buffer_distance"],
                    description=factor_data.get("description", "")
                )
                factors.append(factor)

            return SensitiveConfig(
                merge_all=data["general"].get("merge_all", True),
                factors=factors
            )

        except KeyError as e:
            raise ValueError(f"敏感因素配置文件缺少必需字段: {e}")
        except Exception as e:
            raise ValueError(f"敏感因素配置文件解析失败: {e}")

    def load_project_config(self) -> ProjectConfig:
        """
        加载项目总配置文件

        Returns:
            ProjectConfig对象

        Raises:
            FileNotFoundError: 配置文件不存在
            ValueError: 配置文件格式错误
        """
        config_path = self.project_dir / "project.toml"
        if not config_path.exists():
            raise FileNotFoundError(f"项目总配置文件不存在: {config_path}")

        try:
            data = toml.load(config_path)

            # 解析各部分配置
            turbine = TurbineConfig(
                model=data["turbine"]["model"],
                rated_power=data["turbine"]["rated_power"],
                hub_height=data["turbine"]["hub_height"],
                rotor_diameter=data["turbine"]["rotor_diameter"]
            )

            exclusion_ellipse = ExclusionEllipseConfig(
                major_axis_factor=data["exclusion_ellipse"]["major_axis_factor"],
                minor_axis_factor=data["exclusion_ellipse"]["minor_axis_factor"],
                dominant_wind_direction=data["exclusion_ellipse"]["dominant_wind_direction"]
            )

            poisson_sampling = PoissonSamplingConfig(
                r1=data["poisson_sampling"]["r1"],
                r2=data["poisson_sampling"]["r2"],
                max_attempts=data["poisson_sampling"]["max_attempts"],
                random_seed=data["poisson_sampling"].get("random_seed") or None
            )

            algorithm = AlgorithmConfig(
                max_iterations=data["algorithm"]["max_iterations"],
                k_dynamic=data["algorithm"].get("k_dynamic", 50),
                subsample=data["algorithm"].get("subsample", 1.0)
            )

            output_scenarios = OutputScenariosConfig(
                num_attempts=data["output_scenarios"]["num_attempts"]
            )

            output = OutputConfig(
                save_intermediate=data["output"]["save_intermediate"],
                generate_report=data["output"]["generate_report"],
                export_formats=data["output"]["export_formats"]
            )

            logging_config = LoggingConfig(
                level=data["logging"]["level"],
                log_dir=data["logging"]["log_dir"]
            )

            # 加载地形评分配置（可选，无WPD时使用）
            terrain_scoring_data = data.get("terrain_scoring", {})
            terrain_scoring = TerrainScoringConfig(
                elevation_weight=terrain_scoring_data.get("elevation_weight", 0.5),
                geomorphon_weight=terrain_scoring_data.get("geomorphon_weight", 0.5)
            )

            return ProjectConfig(
                project_name=data["project"]["name"],
                version=data["project"]["version"],
                created_date=data["project"]["created_date"],
                description=data["project"]["description"],
                turbine=turbine,
                exclusion_ellipse=exclusion_ellipse,
                poisson_sampling=poisson_sampling,
                algorithm=algorithm,
                output_scenarios=output_scenarios,
                output=output,
                logging=logging_config,
                terrain_scoring=terrain_scoring
            )

        except KeyError as e:
            raise ValueError(f"项目总配置文件缺少必需字段: {e}")
        except Exception as e:
            raise ValueError(f"项目总配置文件解析失败: {e}")

    def validate_file_paths(self, main_config: MainConfig, sensitive_config: SensitiveConfig):
        """
        验证配置文件中的文件路径是否存在

        Args:
            main_config: 主数据配置
            sensitive_config: 敏感因素配置

        Raises:
            FileNotFoundError: 文件不存在
        """
        # 验证边界文件
        boundary_path = self.main_dir / main_config.boundary.path
        if not boundary_path.exists():
            raise FileNotFoundError(f"风场边界文件不存在: {boundary_path}")

        # 验证DEM文件
        for dem_path in main_config.elevation.paths:
            full_path = self.main_dir / dem_path
            if not full_path.exists():
                raise FileNotFoundError(f"DEM文件不存在: {full_path}")

        # 验证风功率密度文件（可选）
        if main_config.wind_power.has_wind_power:
            for wind_power_path in main_config.wind_power.paths:
                full_path = self.main_dir / wind_power_path
                if not full_path.exists():
                    raise FileNotFoundError(f"风功率密度文件不存在: {full_path}")
        else:
            logger.info("未配置风功率密度文件，将启用地形评分模式")

        # 验证敏感因素文件
        for factor in sensitive_config.factors:
            factor_path = self.sensitive_dir / factor.path
            if not factor_path.exists():
                logger.warning(f"敏感因素文件不存在（将跳过）: {factor_path}")


class ConfigValidator:
    """配置参数验证器"""

    # 参数合理范围
    PARAM_RANGES = {
        "geomorphon_flat": (0.5, 15.0),
        "r1": (20.0, 100.0),
        "r2": (3.0, 20.0),
        "major_axis_factor": (3.0, 10.0),
        "minor_axis_factor": (2.0, 6.0),
        "boundary_inset_distance": (0.0, 500.0),
        "dominant_wind_direction": (0.0, 360.0),
        "max_iterations": (1000, 50000),
        "num_attempts": (5, 20)
    }

    @classmethod
    def validate_parameters(cls, main_config: MainConfig, project_config: ProjectConfig):
        """
        验证配置参数是否在合理范围内

        Args:
            main_config: 主数据配置
            project_config: 项目总配置
        """
        warnings = []

        # 验证geomorphon_flat
        value = main_config.elevation.geomorphon_flat
        min_val, max_val = cls.PARAM_RANGES["geomorphon_flat"]
        if not (min_val <= value <= max_val):
            warnings.append(
                f"geomorphon_flat={value}不在推荐范围[{min_val}, {max_val}]内"
            )

        # 验证r1
        value = project_config.poisson_sampling.r1
        min_val, max_val = cls.PARAM_RANGES["r1"]
        if not (min_val <= value <= max_val):
            warnings.append(
                f"r1={value}不在推荐范围[{min_val}, {max_val}]内"
            )

        # 验证r2
        value = project_config.poisson_sampling.r2
        min_val, max_val = cls.PARAM_RANGES["r2"]
        if not (min_val <= value <= max_val):
            warnings.append(
                f"r2={value}不在推荐范围[{min_val}, {max_val}]内"
            )

        # 验证r1 > r2
        if project_config.poisson_sampling.r1 <= project_config.poisson_sampling.r2:
            warnings.append(
                f"r1({project_config.poisson_sampling.r1}) 必须大于 r2({project_config.poisson_sampling.r2})"
            )

        # 验证major_axis_factor
        value = project_config.exclusion_ellipse.major_axis_factor
        min_val, max_val = cls.PARAM_RANGES["major_axis_factor"]
        if not (min_val <= value <= max_val):
            warnings.append(
                f"major_axis_factor={value}不在推荐范围[{min_val}, {max_val}]内"
            )

        # 验证minor_axis_factor
        value = project_config.exclusion_ellipse.minor_axis_factor
        min_val, max_val = cls.PARAM_RANGES["minor_axis_factor"]
        if not (min_val <= value <= max_val):
            warnings.append(
                f"minor_axis_factor={value}不在推荐范围[{min_val}, {max_val}]内"
            )

        # 验证boundary_inset_distance
        value = main_config.boundary.inset_distance
        min_val, max_val = cls.PARAM_RANGES["boundary_inset_distance"]
        if not (min_val <= value <= max_val):
            warnings.append(
                f"boundary_inset_distance={value}不在推荐范围[{min_val}, {max_val}]内"
            )

        # 验证dominant_wind_direction
        value = project_config.exclusion_ellipse.dominant_wind_direction
        min_val, max_val = cls.PARAM_RANGES["dominant_wind_direction"]
        if not (min_val <= value <= max_val):
            warnings.append(
                f"dominant_wind_direction={value}不在推荐范围[{min_val}, {max_val}]内"
            )

        # 验证max_iterations
        value = project_config.algorithm.max_iterations
        min_val, max_val = cls.PARAM_RANGES["max_iterations"]
        if not (min_val <= value <= max_val):
            warnings.append(
                f"max_iterations={value}不在推荐范围[{min_val}, {max_val}]内"
            )

        # 验证num_attempts
        value = project_config.output_scenarios.num_attempts
        min_val, max_val = cls.PARAM_RANGES["num_attempts"]
        if not (min_val <= value <= max_val):
            warnings.append(
                f"num_attempts={value}不在推荐范围[{min_val}, {max_val}]内"
            )

        # 输出警告
        if warnings:
            logger.warning("配置参数验证警告：")
            for warning in warnings:
                logger.warning(f"  - {warning}")
            logger.warning("参数不在推荐范围内，选点可能不符合通常要求")
