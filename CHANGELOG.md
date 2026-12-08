# 更新日志 (Changelog)

本项目所有重要变更均记录于此。

格式基于 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)。

## [未发布] - 2026-06

### 新增
- **改进1**: RSF→TIF自动转换集成
  - 新增 `RSFConverter` 类，支持直接读取Meteodyn WT导出的RSF文件
  - 运行时自动转换为GeoTIFF格式，无需外部工具
  - 支持CGCS2000坐标系（国内项目）
  - 转换后的TIF文件缓存于项目目录，避免重复转换
  - 配置文件中新增 `rsf_files` 字段，支持多文件输入

- **改进2**: GRASS Geomorphon替代方案
  - 新增纯Python地貌分类器 `TerrainClassifier`
  - 基于坡度和局部地形特征提取，无需GRASS GIS依赖
  - 输出与GRASS Geomorphon 100%像素级一致（验证通过）
  - 配置文件中新增 `geomorphon_method` 字段（"python" 或 "grass"）
  - GRASS路径可通过 `grass_path` 字段配置

- **改进3**: 无风功率密度谱的地形评分机会成本
  - 新增 `TerrainScoreCalculator` 类
  - 地形评分公式：`H_score = 0.5 × Elevation_norm + 0.5 × Geomorphon_score`
  - 地貌评分：peak=1.0, ridge=0.9, shoulder=0.6, flat=0.5
  - 高程归一化使用全场区（含缓冲区）
  - 风功率密度输入改为可选，无输入时自动采用地形评分

### 变更
- 重构配置加载器 `config_loader.py`，支持RSF文件路径识别
- 重构Part1流水线，集成RSF转换和地貌分类方法切换
- 重构DEM处理器 `dem_processor.py`，GRASS路径支持外部传入
- 更新 `main.toml` 配置模板，调整参数顺序和注释

### 修复
- 修复Python 3.13兼容性问题
- 修复Windows控制台编码问题（W/m² → W/m^2，✓ → [OK]）

---

## [1.0.0] - 2026-02-21

### 新增
- **全程10倍精细化**: 椭圆栅格化分辨率提升至原分辨率的1/10
- **Part 2集成到CLI**: `uv run python -m src.cli run` 可运行完整流程
- **DEM重投影优化**: 使用双线性插值最小化位置偏移
- **风功率密度查询**: 支持多文件输入，优先有数值文件，无值时查找最近有效值

### 变更
- 所有运行命令统一使用 `uv run` 前缀
- 更新项目进度：阶段一至阶段四标记为已完成

### 文档
- 补充CSV输出字段说明（elevation, geomorphon_type, iteration, opportunity_cost）
- 补充excluded_by_wind_power.kml说明
- 补充scenarios_comparison.csv字段说明
- 统一geomorphon目录输出文件列表
- 添加已知问题章节（边界像素警告、跨投影带警告）

---

## [0.9.0] - 2026-02-03

### 新增
- 项目初始化：支持 `python -m src.cli init` 创建新项目
- Part 1完整实现：数据处理与可用区域计算
- Part 2完整实现：贪心选点算法
- 多方案输出：同时生成N个不同优化方案
- 敏感因素处理：支持点/线/面缓冲区计算
- Geomorphon地貌分类：基于GRASS GIS实现

### 技术栈
- Python 3.9+
- uv包管理器
- rasterio, geopandas, shapely, fiona
- scipy, numpy
- GRASS GIS 8.4（地貌分类）

---

## 文档索引

- [CHANGELOG](CHANGELOG.md) - 项目更新日志和版本历史
- [项目使用指南](项目使用指南.md) - 使用方式、命令和配置说明
- [项目功能详细介绍](项目功能详细介绍.md) - 详细技术规范、算法说明和处理流程
- [TODO列表](TODO.md) - 开发任务清单和未完成工作

---

## 文档归档

历史文档已移至 `.historymd/` 目录：

| 文件 | 说明 | 日期 |
|------|------|------|
| `文档更新总结.md` | 第一轮文档更新总结 | 2026-02-21 |
| `文档更新完成报告.md` | 第二轮文档更新报告 | 2026-02-21 |
| `文档更新最终报告.md` | 完整更新报告 | 2026-02-21 |
| `文档一致性修复清单.md` | 一致性问题清单 | 2026-02-21 |
| `文档一致性修复完成报告.md` | 修复完成报告 | 2026-02-21 |
| `使用细节优化清单.md` | 优化问题清单 | 2026-02-21 |
| `边界像素问题分析.md` | 技术问题分析 | 2026-02-21 |
| `对话记录.md` | 开发对话记录 | 2026-02 |
