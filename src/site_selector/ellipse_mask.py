"""
机会成本计算器与地形评分计算器共享的椭圆-栅格计算基类

承载与具体评分模式无关的几何逻辑:
- 高精度椭圆构建(resolution=64, 修正约 2% 的面积偏差, 对应修改项 C2)
- 椭圆包围盒窗口栅格化(避免整幅掩码栅格化, 对应修改项 P2)
- 交集面积计算
- 窗口内资源均值采样(向量化, 对应修改项 P4)
- 椭圆掩码安全膨胀(消除贴边候选虚假零成本, 对应修改项 C1)
"""

import logging
import numpy as np
import rasterio
from rasterio import Affine
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from shapely.geometry import Point, mapping
from shapely.affinity import rotate, scale
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


def create_exclusion_ellipse_geom(point: 'Point', semi_major_axis: float,
                                  semi_minor_axis: float,
                                  dominant_wind_direction: float) -> 'Polygon':
    """创建椭圆排斥区域几何（独立函数版，供Part1现有点位避让等非计算器场景使用）

    Args:
        point: 椭圆中心点
        semi_major_axis: 半长轴（米），沿主风向
        semi_minor_axis: 半短轴（米），垂直主风向
        dominant_wind_direction: 主风向角度（度，正北为0°，顺时针）
    """
    el = scale(Point(0, 0).buffer(1, resolution=64),
               xfact=semi_major_axis, yfact=semi_minor_axis)
    # shapely 的 rotate 是逆时针, 0° 指向正东; 主风向 0° 指向正北, 顺时针
    rotation_angle = 90 - dominant_wind_direction
    el = rotate(el, rotation_angle, origin=(0, 0), use_radians=False)
    from shapely.affinity import translate
    return translate(el, xoff=point.x, yoff=point.y)


class EllipseMaskMixin:
    """椭圆排斥区域计算与可用掩码操作(共享基类)"""

    # 子类需提供
    semi_major_axis: float
    semi_minor_axis: float
    ellipse_area: float
    dominant_wind_direction: float
    # 可选: 缓存的资源栅格数组(子类采样窗口均值用)
    _resource_arrays: Optional[list]

    def create_exclusion_ellipse(self, point: Point) -> 'Polygon':
        """
        创建风机的椭圆排斥区域

        对应修改项 C2: 用 resolution=64 构建单位圆再缩放,
        比默认 buffer(1) 的每象限 8 段(32 边形)更接近真椭圆, 面积偏差从 ~2% 降到 <0.1%。
        """
        return create_exclusion_ellipse_geom(
            point, self.semi_major_axis, self.semi_minor_axis,
            self.dominant_wind_direction
        )

    @staticmethod
    def _translate_geom(geom, xoff: float, yoff: float) -> 'Polygon':
        from shapely.affinity import translate
        return translate(geom, xoff=xoff, yoff=yoff)

    def ellipse_window(self, ellipse: 'Polygon',
                       mask: np.ndarray, transform: Affine
                       ) -> Optional[Tuple[int, int, int, int, np.ndarray]]:
        """
        把椭圆栅格化到其包围盒覆盖的窗口内 (对应修改项 P2)

        Returns:
            (row0, row1, col0, col1, 窗口内椭圆布尔数组) 或 None(窗口为空)
        """
        minx, miny, maxx, maxy = ellipse.bounds
        inv = ~transform
        # 注意: (~transform) * (x, y) 返回 (col_float, row_float)
        c0f, r0f = inv * (minx, maxy)  # 左上: (minx, maxy) -> (col0, row0)
        c1f, r1f = inv * (maxx, miny)  # 右下: (maxx, miny) -> (col1, row1)
        H, W = mask.shape
        r0 = max(0, int(np.floor(r0f)))
        r1 = min(H, int(np.ceil(r1f)))
        c0 = max(0, int(np.floor(c0f)))
        c1 = min(W, int(np.ceil(c1f)))
        if r0 >= r1 or c0 >= c1:
            return None
        win_transform = transform * Affine.translation(c0, r0)
        em = rasterize(
            [mapping(ellipse)],
            out_shape=(r1 - r0, c1 - c0),
            transform=win_transform,
            fill=0, default_value=1, dtype=np.uint8
        ).astype(bool)
        return r0, r1, c0, c1, em

    def _window_avg_resource(
        self, window_transform: Affine, coarse: np.ndarray
    ) -> float:
        """
        计算粗分辨率交集掩码对应区域的资源均值 (向量化, 对应修改项 P4)

        Args:
            window_transform: 粗掩码窗口的仿射变换
            coarse: 粗分辨率布尔交集掩码
        Returns:
            有效像素的资源均值; 无有效值返回 0.0
        """
        rows, cols = np.nonzero(coarse)
        if len(rows) == 0 or not getattr(self, "_resource_arrays", None):
            return 0.0
        # 粗像素中心的全局坐标
        ys, xs = rasterio.transform.xy(
            window_transform, rows, cols, offset='center'
        )
        vals = []
        datasets = getattr(self, "_resource_datasets", None) or []
        arrays = getattr(self, "_resource_arrays", None) or []
        for dataset, arr in zip(datasets, arrays):
            # dataset.index 只接受标量, 向量化用 rasterio.transform.rowcol
            from rasterio.transform import rowcol
            inv = ~dataset.transform
            rr, cc = rowcol(inv, xs, ys)
            valid = (rr >= 0) & (rr < arr.shape[0]) & (cc >= 0) & (cc < arr.shape[1])
            if not valid.any():
                continue
            v = arr[rr[valid], cc[valid]]
            v = v[np.isfinite(v) & (v > 0)]
            if v.size:
                vals.append(v.mean())
        return float(np.mean(vals)) if vals else 0.0

    def calculate_ellipse_intersection_area(
        self,
        ellipse: 'Polygon',
        available_mask_fine: np.ndarray = None,
        fine_transform: Affine = None
    ) -> Tuple[float, float]:
        """
        计算椭圆与可用区域的交集面积及该区域的平均资源值

        对应修改项 P2 + P4: 窗口栅格化 + 向量化资源采样
        (原版对整幅精细掩码栅格化, 并对交集像素逐点双重循环查询资源)
        """
        if available_mask_fine is None:
            available_mask_fine = self.available_mask
            fine_transform = self.available_transform
            refinement_factor = 1
        else:
            refinement_factor = 10

        win = self.ellipse_window(ellipse, available_mask_fine, fine_transform)
        if win is None:
            return 0.0, 0.0
        r0, r1, c0, c1, em = win

        mask_window = available_mask_fine[r0:r1, c0:c1]
        intersection_fine = em & mask_window

        fine_pixel_area = abs(fine_transform.a * fine_transform.e)
        intersection_area = float(intersection_fine.sum()) * fine_pixel_area

        if refinement_factor > 1:
            # 精细交集降采样到原始分辨率(10×10 块内有任何交集即计入)
            coarse_h = mask_window.shape[0] // refinement_factor
            coarse_w = mask_window.shape[1] // refinement_factor
            if coarse_h == 0 or coarse_w == 0:
                return intersection_area, 0.0
            fh, fw = coarse_h * refinement_factor, coarse_w * refinement_factor
            intersection_coarse = (
                intersection_fine[:fh, :fw]
                .reshape(coarse_h, refinement_factor, coarse_w, refinement_factor)
                .any(axis=(1, 3))
            )
            # 窗口变换: 精细窗口左上角平移到粗像素网格对齐处
            dr = (r0 % refinement_factor)
            dc = (c0 % refinement_factor)
            coarse_transform = fine_transform * Affine.translation(dr, dc)
            return intersection_area, self._window_avg_resource(
                coarse_transform, intersection_coarse
            )

        return intersection_area, self._window_avg_resource(
            fine_transform, intersection_fine
        )

    @staticmethod
    def _dilate(mask: np.ndarray) -> np.ndarray:
        """3×3 二值膨胀 (对应修改项 C1, 椭圆盖除加 1 像素安全边距)"""
        from scipy.ndimage import binary_dilation
        return binary_dilation(mask, structure=np.ones((3, 3)))

    def stamp_ellipse(self, ellipse: 'Polygon',
                      mask: np.ndarray, transform: Affine) -> None:
        """
        把椭圆从掩码中盖除(带 1 像素安全膨胀), 原地修改 mask
        (对应修改项 C1 + P2)
        """
        win = self.ellipse_window(ellipse, mask, transform)
        if win is None:
            return
        r0, r1, c0, c1, em = win
        em = self._dilate(em)
        mask[r0:r1, c0:c1] &= ~em
