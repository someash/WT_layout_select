"""
贪心选点算法模块

实现基于机会成本的贪心风机选点算法

对应修改项:
- P1: K-dynamic 前瞻 — 每轮只对 Top-K 存活候选重算动态成本, 而非全部候选
- P2: 窗口栅格化盖除 — 椭圆只栅格化其包围盒窗口
- P3: 像素检查淘汰 — 候选点被掩膜吃掉直接 O(1) 判死, 替代全量点-in-多边形
- C1: 盖除时椭圆加 1 像素安全膨胀
"""

import logging
import numpy as np
import rasterio
from rasterio import Affine
from shapely.geometry import Point
import geopandas as gpd
from typing import List, Tuple
from pathlib import Path

from .opportunity_cost import OpportunityCostCalculator

logger = logging.getLogger(__name__)


class GreedySelector:
    """贪心选点算法"""

    def __init__(
        self,
        cost_calculator: OpportunityCostCalculator,
        max_iterations: int = 10000,
        k_dynamic: int = 50
    ):
        """
        初始化贪心选择器

        Args:
            cost_calculator: 机会成本计算器
            max_iterations: 最大迭代次数
            k_dynamic: K-dynamic 前瞻窗口 (对应修改项 P1)
                每轮只对初始成本最低的 K 个存活候选重算动态成本
        """
        self.cost_calculator = cost_calculator
        self.max_iterations = max_iterations
        self.k_dynamic = k_dynamic

    def select_turbines(
        self,
        candidates: gpd.GeoDataFrame,
        available_mask_path: str,
        output_dir: Path,
        output_filename: str = "available_area_updated.tif"
    ) -> Tuple[gpd.GeoDataFrame, str]:
        """
        执行贪心选点算法

        Args:
            candidates: 候选点GeoDataFrame
            available_mask_path: 可用区域掩码路径
            output_dir: 输出目录
            output_filename: 更新后掩码文件名

        Returns:
            (选中的风机点位GeoDataFrame, 更新后的可用区域掩码路径)
        """
        if len(candidates) == 0:
            logger.warning("没有候选点,无法选点")
            return gpd.GeoDataFrame(geometry=[], crs=candidates.crs), available_mask_path

        logger.info(f"开始贪心选点,候选点数量: {len(candidates)}, K-dynamic={self.k_dynamic}")

        # 读取可用区域掩码
        with rasterio.open(available_mask_path) as src:
            available_mask = src.read(1)
            profile = src.profile
            transform = src.transform
            crs = src.crs

        # 10倍精细化参数
        refinement_factor = 10

        # 检查输入mask是否已经是精细化的
        pixel_size = abs(transform[0])
        is_already_refined = pixel_size < 5.0

        if is_already_refined:
            logger.info(f"输入掩码已经是精细化的（分辨率={pixel_size:.2f}m），直接使用")
            available_mask_fine = available_mask
            fine_transform = transform
        else:
            logger.info(
                f"将可用区域掩码精细化到10倍分辨率: "
                f"{available_mask.shape} -> {(
                    available_mask.shape[0] * refinement_factor,
                    available_mask.shape[1] * refinement_factor
                )}"
            )
            available_mask_fine = np.repeat(
                np.repeat(available_mask, refinement_factor, axis=0),
                refinement_factor, axis=1
            )
            fine_transform = transform * Affine.scale(1.0 / refinement_factor, 1.0 / refinement_factor)

        fine_h, fine_w = available_mask_fine.shape

        def point_consumed(p: Point) -> bool:
            """候选点是否已被掩膜吃掉 (对应修改项 P3)"""
            # 注意: (~fine_transform) * (x, y) 返回 (col_float, row_float)
            c, r = (~fine_transform * (p.x, p.y))
            r, c = int(r), int(c)
            return not (0 <= r < fine_h and 0 <= c < fine_w and available_mask_fine[r, c])

        # ---- 阶段 0: 计算所有候选点的静态成本 A0 并排序 ----
        logger.info("阶段0: 计算候选点静态成本")
        pool = []
        for idx, row in candidates.iterrows():
            p = row.geometry
            if point_consumed(p):
                continue
            cost0, ellipse = self.cost_calculator.calculate_opportunity_cost(
                p, available_mask_fine, fine_transform
            )
            pool.append({"p": p, "el": ellipse, "cost0": cost0})

        # 按静态成本升序排: 成本越低(越负)的点越优
        pool.sort(key=lambda d: d["cost0"])
        alive = [True] * len(pool)
        logger.info(f"候选池: {len(pool)} 个有效点 (原始 {len(candidates)})")

        # ---- 贪心主循环 (对应修改项 P1: 每轮只重算 Top-K) ----
        selected = []
        iteration = 0
        while iteration < self.max_iterations:
            # 取前 k_dynamic 个仍存活的候选 (索引连续, 前面的先死)
            idxs = [i for i, a in enumerate(alive) if a][: self.k_dynamic]
            if not idxs:
                break

            best_i, best_cost = None, None
            for i in idxs:
                c = pool[i]
                if point_consumed(c["p"]):          # P3
                    alive[i] = False
                    continue
                # 动态成本: 只重算这 K 个 (P1)
                dyn_cost, _ = self.cost_calculator.calculate_opportunity_cost(
                    c["p"], available_mask_fine, fine_transform
                )
                c["cost"] = dyn_cost
                if best_cost is None or dyn_cost < best_cost:
                    best_i, best_cost = i, dyn_cost

            if best_i is None:
                # Top-K全部被判死(低成本候选空间聚集,被已选椭圆一锅端盖除)
                # 不终止——跳过这批死点,下一轮取下一批存活候选(alive单调递减,不会死循环)
                continue

            iteration += 1
            c = pool[best_i]
            alive[best_i] = False
            # 盖除椭圆: 窗口栅格化 + 1px 膨胀 (P2 + C1)
            self.cost_calculator.stamp_ellipse(c["el"], available_mask_fine, fine_transform)
            selected.append({"p": c["p"], "cost": best_cost})
            logger.info(
                f"迭代{iteration}: 选择点位({c['p'].x:.1f}, {c['p'].y:.1f}), "
                f"机会成本={best_cost:.1f}"
            )

        logger.info(f"贪心选点完成,共选择{len(selected)}个风机点位")

        # 保存更新后的精细化可用区域掩码
        updated_mask_path = output_dir / output_filename
        fine_profile = profile.copy()
        fine_profile.update({
            'height': available_mask_fine.shape[0],
            'width': available_mask_fine.shape[1],
            'transform': fine_transform
        })
        with rasterio.open(updated_mask_path, 'w', **fine_profile) as dst:
            dst.write(available_mask_fine, 1)

        logger.info(f"保存精细化可用区域掩码: {available_mask_fine.shape}")

        # 创建选中风机的GeoDataFrame
        if selected:
            turbines_gdf = gpd.GeoDataFrame(
                geometry=[d["p"] for d in selected],
                crs=crs
            )
            turbines_gdf['turbine_id'] = range(1, len(turbines_gdf) + 1)

            # 查询风功率密度/地形评分 (兼容接口)
            wind_power_densities = []
            for d in selected:
                wp = self.cost_calculator.query_wind_power_density(d["p"].x, d["p"].y)
                wind_power_densities.append(wp)
            turbines_gdf['wind_power_density'] = wind_power_densities

            turbines_gdf['X'] = [d["p"].x for d in selected]
            turbines_gdf['Y'] = [d["p"].y for d in selected]
            turbines_gdf['opportunity_cost'] = [d["cost"] for d in selected]
            turbines_gdf['iteration'] = range(1, len(selected) + 1)

            return turbines_gdf, str(updated_mask_path)

        return gpd.GeoDataFrame(geometry=[], crs=crs), str(updated_mask_path)
