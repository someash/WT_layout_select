"""
Part2主流程：风机选点算法

整合两阶段泊松采样和贪心选点,实现多方案生成和输出
"""

import logging
import sys
import time
import numpy as np
import rasterio
from pathlib import Path
from datetime import datetime
import pandas as pd
import geopandas as gpd
from pyproj import Transformer

# 导入配置加载模块
from src.data_loader.config_loader import (
    ConfigLoader,
    ProjectConfig
)

# 导入选点模块
from src.site_selector.poisson_sampling import PoissonSampler
from src.site_selector.opportunity_cost import OpportunityCostCalculator
from src.site_selector.terrain_score_calculator import TerrainScoreCalculator
from src.site_selector.greedy_selector import GreedySelector

logger = logging.getLogger(__name__)

# Geomorphon地貌类型映射
GEOMORPHON_NAMES = {
    1: 'flat',
    2: 'peak',
    3: 'ridge',
    4: 'shoulder',
    5: 'spur',
    6: 'slope',
    7: 'hollow',
    8: 'footslope',
    9: 'valley',
    10: 'pit'
}


class Part2Pipeline:
    """Part2风机选点流水线"""

    def __init__(self, project_dir: Path):
        self.project_dir = project_dir
        self.main_dir = project_dir / "main"
        self.output_dir = project_dir / "output"
        self.finalmap_dir = self.output_dir / "finalmap"
        self.geomorphon_dir = self.output_dir / "geomorphon"
        self.layout_dir = self.output_dir / "layout"
        self.results_dir = self.layout_dir / "results"

        self.layout_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.project_config: ProjectConfig = None
        self.available_area_path = None
        self.wind_power_paths = []
        self.wind_power_band = 3
        self.elevation_band = 1
        self.target_crs = None
        self.random_seed = None

    def setup_logging(self):
        """配置日志系统"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = self.output_dir / "logs" / f"part2_run_{timestamp}.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)

        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        date_format = '%Y-%m-%d %H:%M:%S'

        log_level = logging.INFO
        if self.project_config:
            level_str = self.project_config.logging.level.upper()
            log_level = getattr(logging, level_str, logging.INFO)

        # 修复 Windows GBK 终端编码问题
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')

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
        logger.info("山地风机选点系统 - Part2: 风机选点算法")
        logger.info("=" * 80)
        logger.info(f"项目目录: {self.project_dir}")
        logger.info(f"日志文件: {log_file}")

    def load_configs(self):
        """加载配置文件"""
        logger.info("步骤1: 加载配置文件")

        config_loader = ConfigLoader(self.project_dir)
        self.main_config = config_loader.load_main_config()
        main_config = self.main_config
        self.project_config = config_loader.load_project_config()

        logger.info(f"项目名称: {main_config.project_name}")
        logger.info(f"风机型号: {self.project_config.turbine.model}")
        logger.info(f"风轮直径: {self.project_config.turbine.rotor_diameter}米")

        # 检测运行模式
        self.use_wind_power = main_config.wind_power.has_wind_power
        
        if self.use_wind_power:
            logger.info("=" * 80)
            logger.info("[风功率密度模式]")
            logger.info("检测到风功率密度谱文件，使用风功率密度进行机会成本计算")
            logger.info("=" * 80)
            # RSF路径解析：Part1已将RSF转换为同名TIF缓存（RSFConverter），
            # 本阶段加载的是栅格数据，必须解析为TIF路径（RSF为文本格式无法直接读取）
            resolved_paths = []
            for path in main_config.wind_power.paths:
                if path.lower().endswith('.rsf'):
                    tif_path = path[:-4] + '.tif'
                    if not (self.main_dir / tif_path).exists():
                        raise FileNotFoundError(
                            f"RSF文件尚未转换: {path}\n"
                            f"请先运行Part1完成RSF自动转换（生成 {tif_path}）"
                        )
                    logger.info(f"RSF已转换，使用TIF缓存: {tif_path}")
                    resolved_paths.append(tif_path)
                else:
                    resolved_paths.append(path)
            self.wind_power_paths = [self.main_dir / path for path in resolved_paths]
            self.wind_power_band = main_config.wind_power.band
            self.elevation_band = main_config.wind_power.elevation_band or 1
        else:
            logger.info("=" * 80)
            logger.info("[地形评分模式]")
            logger.info("未检测到风功率密度谱文件，使用地形评分进行机会成本计算")
            logger.info("机会成本公式: -H_score × Ellipse_Area + A × B_terrain")
            logger.info(f"权重配置: 高程={self.project_config.terrain_scoring.elevation_weight}, "
                       f"地貌={self.project_config.terrain_scoring.geomorphon_weight}")
            logger.info("地貌评分: peak=1.0, ridge=0.9, shoulder=0.6, flat=0.5")
            logger.info("=" * 80)
            self.wind_power_paths = []
            self.wind_power_band = 3
            self.elevation_band = 1

        # 处理随机种子
        seed_str = self.project_config.poisson_sampling.random_seed
        if seed_str:
            try:
                self.random_seed = int(seed_str)
                np.random.seed(self.random_seed)
                logger.info(f"使用固定随机种子: {self.random_seed}")
            except ValueError:
                logger.warning(f"随机种子格式错误: {seed_str}, 将自动生成")
                self.random_seed = None

        if self.random_seed is None:
            self.random_seed = np.random.randint(0, 2**31)
            logger.info(f"自动生成随机种子: {self.random_seed}")

        # 获取目标坐标系
        if main_config.coordinate_system.auto_detect:
            dem_path = self.output_dir / "geomorphon" / "dem_cgcs2000.tif"
            with rasterio.open(dem_path) as src:
                self.target_crs = src.crs.to_string()
        else:
            self.target_crs = main_config.coordinate_system.target_crs

        logger.info(f"目标坐标系: {self.target_crs}")
        logger.info("配置文件加载完成")

    def check_part1_results(self):
        """检查Part1结果是否存在"""
        logger.info("步骤2: 检查Part1结果")

        self.available_area_path = self.finalmap_dir / "available_area.tif"
        if not self.available_area_path.exists():
            raise FileNotFoundError(
                f"未找到Part1结果: {self.available_area_path}\n请先运行Part1生成可用区域"
            )

        logger.info(f"可用区域文件: {self.available_area_path}")
        logger.info("Part1结果检查完成")

    def _query_elevation(self, x: float, y: float) -> float:
        """从风功率密度文件第1波段查询地面高程"""
        for path in self.wind_power_paths:
            try:
                with rasterio.open(path) as src:
                    row, col = src.index(x, y)
                    if 0 <= row < src.height and 0 <= col < src.width:
                        val = src.read(self.elevation_band)[row, col]
                        if val is not None and not np.isnan(val):
                            return float(val)
            except Exception:
                continue
        return float('nan')

    def _query_geomorphon_type(self, x: float, y: float, geomorphon_path: str) -> str:
        """从地貌分类栅格查询地貌类型"""
        try:
            with rasterio.open(geomorphon_path) as src:
                row, col = src.index(x, y)
                if 0 <= row < src.height and 0 <= col < src.width:
                    val = int(src.read(1)[row, col])
                    return GEOMORPHON_NAMES.get(val, 'unknown')
        except Exception:
            pass
        return 'unknown'

    def _wake_pairs(self, xy, semi_long, semi_short):
        """
        向量化椭圆重叠对检查 (对应修改项 F1)
        返回所有椭圆对 (i, j) (i < j) 中两椭圆相交的对
        """
        from math import cos, sin, radians
        n = len(xy)
        if n < 2:
            return []
        a = radians(90 - self.project_config.exclusion_ellipse.dominant_wind_direction)
        ca, sa = cos(a), sin(a)
        pairs = []
        for i in range(n):
            dx = xy[i + 1:, 0] - xy[i, 0]
            dy = xy[i + 1:, 1] - xy[i, 1]
            ex = dx * ca + dy * sa
            ey = -dx * sa + dy * ca
            hit = (ex / semi_long) ** 2 + (ey / semi_short) ** 2 < 1.0
            for j in np.nonzero(hit)[0]:
                pairs.append((i, i + 1 + int(j)))
        return pairs

    def _load_existing_points(self) -> list:
        """加载现有点位（用于尾流验证区分既有/新选）"""
        cfg = getattr(self, 'main_config', None)
        if cfg is None:
            return []
        cfg = cfg.existing_turbines
        if cfg is None or not cfg.enabled:
            return []
        existing_path = self.main_dir / cfg.path
        if not existing_path.exists():
            return []
        try:
            from src.data_loader.vector_loader import read_vector_file
            gdf = read_vector_file(existing_path)
            if gdf.crs is None:
                return []
            gdf = gdf.to_crs(self.target_crs)
            return [p for p in gdf.geometry]
        except Exception as e:
            logger.warning(f"加载现有点位用于验证失败: {e}")
            return []

    def _verify_scenario(self, turbines: gpd.GeoDataFrame) -> dict:
        """
        对单个方案做尾流对验证 (对应修改项 F1)
        返回统计字典；若配置了现有点位避让，同时纳入验证并区分既有/涉及新选对
        """
        D = self.project_config.turbine.rotor_diameter
        cfg = self.project_config.exclusion_ellipse
        semi_long = cfg.major_axis_factor * D
        semi_short = cfg.minor_axis_factor * D
        # 硬尾流轴比排除椭圆略小, 用于验证是否还能再塞
        hard_long, hard_short = 0.8 * semi_long, 0.8 * semi_short

        # 合并既有点位与新选点位，并打标
        existing_pts = self._load_existing_points()
        new_xy = [(p.x, p.y) for p in turbines.geometry]
        old_xy = [(p.x, p.y) for p in existing_pts]
        all_xy = np.array(old_xy + new_xy)
        labels = ['existing'] * len(old_xy) + ['selected'] * len(new_xy)

        if len(all_xy) < 2:
            return {"hard_pairs": 0, "soft_pairs": 0,
                    "hard_legacy_pairs": 0, "soft_legacy_pairs": 0}

        def _split(pairs):
            legacy = sum(1 for i, j in pairs
                         if labels[i] == 'existing' and labels[j] == 'existing')
            return legacy, len(pairs) - legacy

        hard = self._wake_pairs(all_xy, hard_long, hard_short)
        soft = self._wake_pairs(all_xy, semi_long, semi_short)
        h_legacy, h_involving_new = _split(hard)
        s_legacy, s_involving_new = _split(soft)
        return {
            "hard_pairs": h_involving_new,
            "soft_pairs": s_involving_new,
            "hard_legacy_pairs": h_legacy,
            "soft_legacy_pairs": s_legacy,
        }

    def run_single_scenario(
        self,
        scenario_id: int,
        scenario_seed: int,
        subsample: float = 1.0
    ) -> gpd.GeoDataFrame:
        """
        运行单个选点方案

        Args:
            scenario_id: 方案编号
            scenario_seed: 本方案的随机种子
            subsample: 候选池随机子采样比例 (对应修改项 F2; 1.0=不采样)
        """
        logger.info("=" * 80)
        logger.info(f"开始方案{scenario_id}选点 (随机种子: {scenario_seed})")
        logger.info("=" * 80)

        # 设置本方案的随机种子
        np.random.seed(scenario_seed)

        scenario_dir = self.results_dir / str(scenario_id)
        scenario_dir.mkdir(parents=True, exist_ok=True)

        # 初始化机会成本计算器（根据模式选择）
        if self.use_wind_power:
            cost_calculator = OpportunityCostCalculator(
                rotor_diameter=self.project_config.turbine.rotor_diameter,
                major_axis_factor=self.project_config.exclusion_ellipse.major_axis_factor,
                minor_axis_factor=self.project_config.exclusion_ellipse.minor_axis_factor,
                dominant_wind_direction=self.project_config.exclusion_ellipse.dominant_wind_direction,
                wind_power_paths=[str(p) for p in self.wind_power_paths],
                wind_power_band=self.wind_power_band,
                available_mask_path=str(self.available_area_path)
            )
        else:
            dem_path = str(self.geomorphon_dir / "dem_cgcs2000.tif")
            terrain_score_path = str(self.geomorphon_dir / "terrain_score.tif")
            cost_calculator = TerrainScoreCalculator(
                rotor_diameter=self.project_config.turbine.rotor_diameter,
                major_axis_factor=self.project_config.exclusion_ellipse.major_axis_factor,
                minor_axis_factor=self.project_config.exclusion_ellipse.minor_axis_factor,
                dominant_wind_direction=self.project_config.exclusion_ellipse.dominant_wind_direction,
                dem_path=dem_path,
                terrain_score_path=terrain_score_path,
                available_mask_path=str(self.available_area_path),
                elevation_weight=self.project_config.terrain_scoring.elevation_weight,
                geomorphon_weight=self.project_config.terrain_scoring.geomorphon_weight
            )

        greedy_selector = GreedySelector(
            cost_calculator=cost_calculator,
            max_iterations=self.project_config.algorithm.max_iterations,
            k_dynamic=self.project_config.algorithm.k_dynamic
        )
        rng = np.random.default_rng(scenario_seed)

        def _subsample(cands: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
            """候选池随机子采样 (对应修改项 F2: 增大方案间差异)"""
            if subsample >= 1.0 or len(cands) == 0:
                return cands
            keep = rng.random(len(cands)) < subsample
            logger.info(f"子采样 {int(keep.sum())}/{len(cands)} 候选点")
            return cands[keep].reset_index(drop=True)

        # 第一阶段
        logger.info("第一阶段: 初始选点")
        logger.info(f"采样半径r1={self.project_config.poisson_sampling.r1}米")

        sampler1 = PoissonSampler(
            radius=self.project_config.poisson_sampling.r1,
            max_attempts=self.project_config.poisson_sampling.max_attempts
        )
        candidates1 = _subsample(
            sampler1.sample_from_raster(str(self.available_area_path), self.target_crs)
        )
        turbines1, updated_mask_path1 = greedy_selector.select_turbines(
            candidates1, str(self.available_area_path), scenario_dir,
            output_filename="available_area_phase1.tif"
        )
        if len(turbines1) > 0:
            turbines1['phase'] = 1
        logger.info(f"第一阶段完成,选择{len(turbines1)}个风机点位")

        # 第二阶段
        logger.info("第二阶段: 精细化补充选点")
        logger.info(f"采样半径r2={self.project_config.poisson_sampling.r2}米")

        sampler2 = PoissonSampler(
            radius=self.project_config.poisson_sampling.r2,
            max_attempts=self.project_config.poisson_sampling.max_attempts
        )
        candidates2 = _subsample(
            sampler2.sample_from_raster(updated_mask_path1, self.target_crs)
        )
        turbines2, updated_mask_path2 = greedy_selector.select_turbines(
            candidates2, updated_mask_path1, scenario_dir,
            output_filename="available_area_phase2.tif"
        )
        if len(turbines2) > 0:
            turbines2['phase'] = 2
        logger.info(f"第二阶段完成,选择{len(turbines2)}个风机点位")

        # 合并两阶段结果
        parts = [t for t in [turbines1, turbines2] if len(t) > 0]
        if parts:
            all_turbines = pd.concat(parts, ignore_index=True)
            all_turbines['turbine_id'] = range(1, len(all_turbines) + 1)
        else:
            all_turbines = gpd.GeoDataFrame(geometry=[], crs=self.target_crs)

        logger.info(f"方案{scenario_id}完成,共选择{len(all_turbines)}个风机点位")

        cost_calculator.close()
        return all_turbines

    def save_scenario_results(
        self,
        turbines: gpd.GeoDataFrame,
        scenario_id: int,
        scenario_seed: int,
        runtime: float
    ):
        """保存方案结果"""
        if len(turbines) == 0:
            logger.warning(f"方案{scenario_id}没有选中任何风机点位")
            return

        scenario_dir = self.results_dir / str(scenario_id)
        geomorphon_path = str(self.geomorphon_dir / "geomorphon_classification.tif")

        # 添加经纬度坐标
        transformer = Transformer.from_crs(self.target_crs, "EPSG:4326", always_xy=True)
        lons, lats = transformer.transform(turbines['X'].values, turbines['Y'].values)
        turbines = turbines.copy()
        turbines['longitude'] = lons
        turbines['latitude'] = lats

        # 查询高程和地貌类型
        elevations = []
        geomorphon_types = []
        for _, row in turbines.iterrows():
            elevations.append(self._query_elevation(row['X'], row['Y']))
            geomorphon_types.append(self._query_geomorphon_type(row['X'], row['Y'], geomorphon_path))
        turbines['elevation'] = elevations
        turbines['geomorphon_type'] = geomorphon_types

        # 保存GPKG
        gpkg_path = scenario_dir / f"candidate_points{scenario_id}.gpkg"
        turbines.to_file(gpkg_path, driver="GPKG")
        logger.info(f"保存GPKG: {gpkg_path}")

        # 保存KML
        kml_path = scenario_dir / f"candidate_points{scenario_id}.kml"
        turbines.to_crs("EPSG:4326").to_file(kml_path, driver="KML")
        logger.info(f"保存KML: {kml_path}")

        # 保存CSV（含随机种子注释行）
        csv_path = scenario_dir / f"candidate_points{scenario_id}.csv"
        
        # 根据模式选择CSV列
        if self.use_wind_power:
            csv_cols = [
                'turbine_id', 'X', 'Y', 'longitude', 'latitude',
                'wind_power_density', 'elevation', 'geomorphon_type',
                'iteration', 'opportunity_cost', 'phase'
            ]
        else:
            csv_cols = [
                'turbine_id', 'X', 'Y', 'longitude', 'latitude',
                'terrain_score', 'elevation', 'geomorphon_type',
                'iteration', 'opportunity_cost', 'phase'
            ]
            # 重命名列（将wind_power_density替换为terrain_score）
            if 'wind_power_density' in turbines.columns:
                turbines = turbines.rename(columns={'wind_power_density': 'terrain_score'})
        
        csv_data = turbines[csv_cols].copy()
        with open(csv_path, 'w', encoding='utf-8-sig', newline='') as f:
            f.write(f"# random_seed={scenario_seed}\n")
            csv_data.to_csv(f, index=False)
        logger.info(f"保存CSV: {csv_path}")

    def generate_comparison_report(self, all_scenarios: list, runtimes: list, seeds: list):
        """生成方案对比报告"""
        logger.info("生成方案对比报告")

        comparison_data = []
        for i, turbines in enumerate(all_scenarios, 1):
            if len(turbines) > 0:
                phase1 = turbines[turbines['phase'] == 1] if 'phase' in turbines.columns else turbines
                phase2 = turbines[turbines['phase'] == 2] if 'phase' in turbines.columns else gpd.GeoDataFrame()
                
                # 根据模式选择评分列
                if self.use_wind_power:
                    score_col = 'wind_power_density'
                    score_label = 'wind_power'
                else:
                    score_col = 'terrain_score'
                    score_label = 'terrain'
                    # 与save_scenario_results保持一致：兼容接口查询列名为wind_power_density
                    if 'wind_power_density' in turbines.columns:
                        turbines = turbines.rename(columns={'wind_power_density': 'terrain_score'})
                
                scores = turbines[score_col]
                # 尾流对验证 (对应修改项 F1)
                verify = self._verify_scenario(turbines)
                comparison_data.append({
                    'scenario_id': i,
                    'total_count': len(turbines),
                    'phase1_count': len(phase1),
                    'phase2_count': len(phase2),
                    f'avg_{score_label}': round(scores.mean(), 2),
                    f'min_{score_label}': round(scores.min(), 2),
                    f'max_{score_label}': round(scores.max(), 2),
                    'score': round(len(turbines) * scores.mean(), 2),
                    'hard_wake_pairs': verify["hard_pairs"],
                    'soft_wake_pairs': verify["soft_pairs"],
                    'hard_legacy_pairs': verify["hard_legacy_pairs"],
                    'soft_legacy_pairs': verify["soft_legacy_pairs"],
                    'runtime': round(runtimes[i - 1], 1),
                    'random_seed': seeds[i - 1]
                })
            else:
                comparison_data.append({
                    'scenario_id': i,
                    'total_count': 0,
                    'phase1_count': 0,
                    'phase2_count': 0,
                    'avg_wind_power' if self.use_wind_power else 'avg_terrain': 0,
                    'min_wind_power' if self.use_wind_power else 'min_terrain': 0,
                    'max_wind_power' if self.use_wind_power else 'max_terrain': 0,
                    'score': 0,
                    'hard_wake_pairs': 0,
                    'soft_wake_pairs': 0,
                    'runtime': round(runtimes[i - 1], 1),
                    'random_seed': seeds[i - 1]
                })

        df = pd.DataFrame(comparison_data)
        report_path = self.layout_dir / "scenarios_comparison.csv"
        df.to_csv(report_path, index=False, encoding='utf-8-sig')
        logger.info(f"方案对比报告已保存: {report_path}")

    def run(self):
        """运行完整流水线"""
        try:
            self.load_configs()
            self.setup_logging()
            self.check_part1_results()

            num_scenarios = self.project_config.output_scenarios.num_attempts
            logger.info(f"将生成{num_scenarios}个独立方案")

            all_scenarios = []
            runtimes = []
            seeds = []

            for i in range(1, num_scenarios + 1):
                # 每个方案使用不同但可复现的种子
                scenario_seed = (self.random_seed + i) % (2**31)
                seeds.append(scenario_seed)

                t_start = time.time()
                turbines = self.run_single_scenario(
                    i, scenario_seed,
                    subsample=self.project_config.algorithm.subsample
                )
                runtime = time.time() - t_start
                runtimes.append(runtime)

                self.save_scenario_results(turbines, i, scenario_seed, runtime)
                all_scenarios.append(turbines)

            self.generate_comparison_report(all_scenarios, runtimes, seeds)

            logger.info("=" * 80)
            logger.info("Part2处理完成！")
            logger.info("=" * 80)

        except Exception as e:
            logger.error(f"Part2处理失败: {e}", exc_info=True)
            raise


def run_part2(project_name: str):
    root_dir = Path(__file__).parent.parent.parent

    project_dir = root_dir / "projects" / project_name
    if not project_dir.exists():
        project_dir = root_dir / "example" / project_name

    if not project_dir.exists():
        raise FileNotFoundError(f"项目目录不存在: {project_dir}")

    pipeline = Part2Pipeline(project_dir)
    pipeline.run()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python -m src.site_selector.part2_pipeline <project_name>")
        sys.exit(1)

    run_part2(sys.argv[1])
