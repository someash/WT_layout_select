# 山地风机智能选点系统

基于贪心算法的风电机组自动布置工具——输入风场边界、DEM、风资源图谱与敏感因素，一键输出多套满足全部约束的风机布置方案。

## 核心功能

- **多约束可用区域分析**：地形地貌 + 风场边界 + 生态红线/居民区/基本农田/矿区/屋顶等敏感因素叠加
- **地貌智能分类**：自研纯 Python 分类器，与 GRASS Geomorphon 结果 100% 一致，**无需安装 GRASS**
- **双模式选点**：风功率密度模式 / 地形评分模式（无测风数据的前期阶段亦可出方案）
- **既有风机避让**：已建机组尾流参数化避让，适配改扩建项目
- **RSF 直接读取**：直接读取 Meteodyn WT 导出的 RSF 风资源图谱，自动转换
- **多方案输出**：一次生成 5 套比选方案（CSV 坐标表 + KML 点位 + GPKG 避让椭圆）

## 快速开始

```bash
# 1. 创建虚拟环境并安装（需先安装 uv：https://github.com/astral-sh/uv）
uv venv
uv pip install -e .

# 2. 运行真实案例（随附完整数据，复制到 projects/ 下）
#    将 案例1_岑溪_风功率密度模式 复制到 projects/ 后：
uv run python -m src.cli run projects/案例1_岑溪_风功率密度模式

# 3. 创建自己的项目（内置模板）
uv run python -m src.cli init my_wind_farm
# 编辑 projects/my_wind_farm/ 下的配置文件后放入数据，然后：
uv run python -m src.cli run projects/my_wind_farm
```

详细逐条命令见 [安装运行指南](安装运行指南.md)（如随参赛包提供）或下文文档。

## 文档导航

| 文档 | 内容 |
|------|------|
| [项目使用指南](项目使用指南.md) | 使用方法、命令、配置说明 |
| [项目功能详细介绍](项目功能详细介绍.md) | 技术规范、算法说明、处理流程 |
| [CHANGELOG](CHANGELOG.md) | 版本更新历史 |
| [TODO](TODO.md) | 开发计划 |

## 环境要求

- Python 3.9+（推荐通过 uv 自动管理）
- 可选：GRASS GIS 8.4+（仅当地貌分类选择 `grass` 模式时需要，默认 Python 模式无需安装）

## 许可证

MIT License
