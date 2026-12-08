"""
山地风机选点系统 - 命令行接口

提供项目初始化、运行等命令行功能
"""

import click
import shutil
from pathlib import Path


@click.group()
def cli():
    """山地风机选点系统 - 基于贪心算法的风机点位智能选择"""
    pass


@cli.command()
@click.argument('project_name')
def init(project_name):
    """
    初始化新项目

    从内置模板(src/templates)创建项目结构到projects/{project_name}

    Args:
        project_name: 项目名称
    """
    # 获取项目根目录
    root_dir = Path(__file__).parent.parent
    template_dir = Path(__file__).parent / "templates"
    projects_dir = root_dir / "projects"
    target_dir = projects_dir / project_name

    # 检查内置模板目录是否存在
    if not template_dir.exists():
        click.echo(f"错误：内置模板目录不存在: {template_dir}", err=True)
        return

    # 检查目标项目是否已存在
    if target_dir.exists():
        click.echo(f"错误：项目已存在: {target_dir}", err=True)
        click.echo("请使用不同的项目名称或删除现有项目")
        return

    # 创建projects目录（如果不存在）
    projects_dir.mkdir(parents=True, exist_ok=True)

    # 从内置模板创建项目结构
    try:
        # 创建目录结构
        (target_dir / "main").mkdir(parents=True, exist_ok=True)
        (target_dir / "sensitive").mkdir(parents=True, exist_ok=True)
        for sub in ["sensitivebuffer", "geomorphon", "finalmap", "layout/results", "logs"]:
            (target_dir / "output" / sub).mkdir(parents=True, exist_ok=True)

        # 复制配置模板
        shutil.copy(template_dir / "main.toml", target_dir / "main" / "main.toml")
        shutil.copy(template_dir / "sensitive.toml", target_dir / "sensitive" / "sensitive.toml")
        shutil.copy(template_dir / "project.toml", target_dir / "project.toml")

        click.echo(f"✓ 项目初始化成功: {target_dir}")
        click.echo(f"\n项目结构:")
        click.echo(f"  {target_dir}/")
        click.echo(f"  ├── main/              # 主数据目录")
        click.echo(f"  │   └── main.toml      # 主数据配置文件")
        click.echo(f"  ├── sensitive/         # 敏感因素目录")
        click.echo(f"  │   └── sensitive.toml # 敏感因素配置文件")
        click.echo(f"  ├── output/            # 输出结果目录")
        click.echo(f"  └── project.toml       # 项目总配置文件")
        click.echo(f"\n下一步:")
        click.echo(f"  1. 将数据文件放入 {target_dir}/main/ 和 {target_dir}/sensitive/")
        click.echo(f"  2. 编辑配置文件 (main.toml, sensitive.toml, project.toml)")
        click.echo(f"  3. 运行: uv run python -m src.cli run {project_name}")
    except Exception as e:
        click.echo(f"错误：项目初始化失败: {e}", err=True)


@cli.command()
@click.argument('project_path')
@click.option('--part', type=click.Choice(['1', '2', 'all']), default='all',
              help='运行哪个部分：1=数据预处理, 2=风机选点, all=全部')
def run(project_path, part):
    """
    运行风机选点程序

    Args:
        project_path: 项目路径（绝对路径或相对路径）
        part: 运行部分（1/2/all）
    """
    # 转换为Path对象并解析为绝对路径
    project_dir = Path(project_path).resolve()

    click.echo(f"运行项目: {project_dir}")
    click.echo(f"运行部分: Part {part}")

    # 检查项目是否存在
    if not project_dir.exists():
        click.echo(f"错误：项目目录不存在: {project_dir}", err=True)
        return

    # 检查必要的配置文件
    if not (project_dir / "project.toml").exists():
        click.echo(f"错误：项目配置文件不存在: {project_dir / 'project.toml'}", err=True)
        return

    try:
        if part in ['1', 'all']:
            click.echo("\n" + "=" * 60)
            click.echo("Part 1: 数据加载与预处理")
            click.echo("=" * 60)

            from src.terrain_processor.part1_pipeline import Part1Pipeline
            pipeline = Part1Pipeline(project_dir)
            pipeline.run()

            click.echo("\n[OK] Part 1 完成")

        if part in ['2', 'all']:
            click.echo("\n" + "=" * 60)
            click.echo("Part 2: 风机选点算法")
            click.echo("=" * 60)

            from src.site_selector.part2_pipeline import Part2Pipeline
            pipeline = Part2Pipeline(project_dir)
            pipeline.run()

            click.echo("\n[OK] Part 2 完成")

        click.echo("\n" + "=" * 60)
        click.echo("程序运行完成！")
        click.echo("=" * 60)

    except Exception as e:
        click.echo(f"\n错误：程序运行失败", err=True)
        click.echo(f"详细信息: {e}", err=True)
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    cli()
