#!/usr/bin/env python3
"""准备 WorldArena evaluate.py 所需的 summary.json + 帧目录结构。

输入：生成 mp4 目录 + WorldArena 风格 dataset（first_frame/, instructions/）。
输出：eval_root/{summary.json, data/, worldarena_eval_config.yaml}
"""
# 允许在类型提示中使用当前尚未定义的类（Python 3.7+ 的向前引用特性）
from __future__ import annotations

import argparse  # 命令行参数解析器
import json      # JSON 文件的读取和写入
import os        # 操作系统底层接口（创建软链接、路径解析）
import re        # 正则表达式模块（用于匹配回合/Episode 编号）
import shutil    # 高级文件操作（如递归删除文件夹）
import subprocess # 用于创建子进程执行其他外部脚本（如预处理命令）
import sys       # 系统相关参数和函数（用于动态修改环境变量 sys.path）
from pathlib import Path  # 面向对象的路径操作模块（更推荐的路径处理方式）

import yaml      # YAML 格式配置文件的读取和写入

# --- 动态路径初始化，确保能导入同目录下的本地模块 ---
LIB_DIR = Path(__file__).resolve().parent  # 当前脚本文件所在的绝对路径目录
PKG_ROOT = LIB_DIR.parent                  # 当前目录的上一级目录（项目根目录）
sys.path.insert(0, str(LIB_DIR))           # 将当前目录插入到 Python 寻找模块的最前端

# 从本地自定义文件中导入辅助函数
from build_eval_config import build_eval_config  # 用于生成评测所用的最终 YAML 配置文件
from paths_util import load_paths, upstream_root # 用于获取 Conda 虚拟环境路径以及上游源码根目录

# 全局静态常量定义
EP_RE = re.compile(r"episode(\d+)", re.I)       # 预留的正表达式，用于不区分大小写匹配 "episode" 后接数字
TASK = "fixed_scene_task"                       # 固定的评估任务名称（固定场景任务）

# 当用户没有提供真实的 Ground Truth (GT) 视频时，使用的假视频（Stub）占位符路径
# 在无 GT 评测（no_gt 模式，例如只评测视频美感或运动平滑度）时，WorldArena 仍要求这个字段有值
GT_STUB = PKG_ROOT / "cache/eval_stub/p0/p1/p2/p3/fixed_scene_task/q/r/s"


def parse_episodes(spec: str) -> list[int]:
    """
    解析用户输入的 episode 范围或列表字符串。
    
    支持两种输入格式:
      1. 连字符范围: "0-9"   -> 返回 [0, 1, 2, ..., 9]
      2. 逗号分隔: "1,3,5"  -> 返回 [1, 3, 5]
    """
    spec = spec.strip()
    if "-" in spec:  # 如果包含连字符，解析为连续的闭区间整数列表
        a, b = spec.split("-", 1)
        return list(range(int(a), int(b) + 1))
    # 否则按逗号切割，并过滤掉空字符串，转化为整数列表
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def load_instruction(dataset_root: Path, ep: int) -> str:
    """
    从测试集中加载指定 episode 对应的文本提示词/指令（Instruction）。
    路径：dataset_root/instructions/fixed_scene_task/episode{ep}.json
    """
    p = dataset_root / "instructions" / TASK / f"episode{ep}.json"
    if not p.is_file():
        raise FileNotFoundError(p)  # 如果文件不存在，抛出异常
        
    # 读取 JSON 并提取指令文本，兼容 "instruction" 或 "instruction_1" 两种常见的 Key 命名
    data = json.loads(p.read_text(encoding="utf-8"))
    text = data.get("instruction") or data.get("instruction_1") or ""
    
    if not text:
        raise ValueError(f"No instruction in {p}") # 指令内容为空则报错
    return text.strip()


def find_video(video_dir: Path, ep: int) -> Path | None:
    """
    在模型生成的视频目录中，尝试用多种可能的命名规则去匹配并寻找指定 episode 的视频。
    如果找到了，返回该视频的绝对路径；找不到则返回 None。
    """
    for name in (
        f"episode{ep}.mp4",                    # 命名规则 1: episode0.mp4
        f"{TASK}_episode{ep}.mp4",             # 命名规则 2: fixed_scene_task_episode0.mp4
        f"{TASK}_episode{ep}_generated.mp4",   # 命名规则 3: fixed_scene_task_episode0_generated.mp4
    ):
        p = video_dir / name
        if p.is_file():
            return p.resolve()  # 返回绝对路径
    return None


def resolve_gt_path(dataset_root: Path, ep: int, *, gt_stub_only: bool) -> Path:
    """
    确定评测所对应的 Ground Truth（真值视频）路径。
    
    gt_stub_only: 如果为 True，代表强制使用预设的虚拟占位路径（适合不需要真值对比的评测维度）
    """
    if gt_stub_only:
        return (GT_STUB / f"episode{ep}.mp4").resolve()
        
    # Prefer an eval-shaped GT path where TASK is five path components from the
    # file leaf. The upstream preprocessor derives its task id from that offset.
    eval_shaped = dataset_root / "eval_gt" / TASK / "q" / "r" / "s" / f"episode{ep}.mp4"
    if eval_shaped.is_file():
        return eval_shaped.absolute()

    # 如果没开启强行占位，先去测试集目录下寻找是否存在真实录制的 GT 视频
    real = dataset_root / "data" / TASK / "gt_video" / f"episode{ep}.mp4"
    if real.is_file():
        return real.absolute()
        
    # 如果找不到真实 GT 视频，则降级退回到占位符路径
    return (GT_STUB / f"episode{ep}.mp4").resolve()


def build_summary(
    dataset_root: Path,
    episodes: list[int],
    gen_symlink_dir: Path,
    video_dir: Path,
    *,
    gt_stub_only: bool,
) -> list[dict]:
    """
    核心业务逻辑 1：
    遍历所有需要处理的 episode，将模型生成的视频建立软链接统一规范命名，
    并收集对应的首帧路径、文本提示词、GT路径，最终组装成元数据列表。
    """
    gen_symlink_dir.mkdir(parents=True, exist_ok=True) # 创建用于存放规范化软链接的文件夹
    summary: list[dict] = []  # 存储最终元数据的列表
    missing: list[int] = []   # 记录缺失或不完整的回合编号

    for ep in episodes:
        # 1. 寻找生成的视频
        src = find_video(video_dir, ep)
        if src is None:
            missing.append(ep)
            continue
            
        # 2. 检查测试集中对应的首帧图像（评估条件之一）是否存在
        ff = dataset_root / "first_frame" / TASK / f"episode{ep}.png"
        if not ff.is_file():
            missing.append(ep)
            continue

        # 3. 读取文本指令
        inst = load_instruction(dataset_root, ep)
        
        # 4. 在目标目录中为生成的视频创建规范化名称的软链接（Symbolic Link）
        # 这样做可以避免复制大体积视频，同时将千奇百怪的原始命名统一修正为 WorldArena 要求的标准格式
        dst_name = f"{TASK}_episode{ep}.mp4"
        dst = gen_symlink_dir / dst_name
        if dst.exists() or dst.is_symlink():
            dst.unlink()  # 如果软链接已存在，先删除旧的，防止报错
        os.symlink(src, dst) # 创建软链接：指向 src 的快捷方式 dst

        # 5. 将该回合的评测信息结构化追加到 summary 列表中
        summary.append(
            {
                "gt_path": str(resolve_gt_path(dataset_root, ep, gt_stub_only=gt_stub_only)),
                "image": str(ff.resolve()),
                "prompt": [inst], # WorldArena 的 prompt 要求是列表格式
            }
        )

    # 打印警告信息或进行无数据中断
    if missing:
        print(f"Warning: skipped episodes: {missing}")
    if not summary:
        raise SystemExit("No valid episodes") # 如果没有任何有效数据，终止程序
    return summary


def run_preprocess(summary_path: Path, gen_dir: Path, output_base: Path) -> None:
    """
    核心业务逻辑 2：
    通过子进程调用外部上游脚本 `preprocess_datasets.py`。
    该外部脚本通常会将视频解码，拆解并缩放成一帧一帧的图片目录，这是某些重度评测指标（如光流计算）所必需的输入。
    """
    wq = upstream_root()        # 获取 WorldArena 上游核心代码库根目录
    paths = load_paths()        # 加载环境路径配置文件
    
    # 获取专有的 Conda 环境中的 Python 解释器路径，实现多环境无缝切换
    conda_base = Path(paths["conda"]["base"])
    env_name = paths["conda"]["no_gt"]
    py = conda_base / "envs" / env_name / "bin" / "python"
    
    # 容灾：如果配置的虚拟环境 Python 不存在，则回退使用当前运行本脚本的 Python 解释器
    if not py.is_file():
        py = Path(sys.executable)
        
    script = wq / "preprocess_datasets.py" # 确定预处理脚本的路径
    
    # 拼接完整的 Shell 命令
    cmd = [
        str(py),
        str(script),
        "--summary_json", str(summary_path),
        "--gen_video_dir", str(gen_dir),
        "--output_base", str(output_base),
    ]
    print(">>>", " ".join(cmd)) # 打印完整的执行命令供用户 Debug 查看
    # 启动子进程执行命令，check=True 表示若脚本执行失败则抛出异常，cwd 切换工作目录
    subprocess.run(cmd, check=True, cwd=str(wq))


def main() -> None:
    """
    程序主入口：解析命令行，串联起上述所有步骤。
    """
    ap = argparse.ArgumentParser(description=__doc__)
    # --video-dir: 存放你模型生成的各种模型原始 .mp4 视频的目录
    ap.add_argument("--video-dir", type=Path, required=True)
    # --dataset-root: 测试集的根目录（包含首帧、提示词）
    ap.add_argument("--dataset-root", type=Path, required=True)
    # --out-dir: 评测数据和配置最终输出的目标根目录
    ap.add_argument("--out-dir", type=Path, required=True)
    # --episodes: 指定要运行哪些回合，默认 0 到 999 
    ap.add_argument("--episodes", default="0-999")
    # --gt-stub-only: 开关参数。开启后不检查真实 GT，全部用空文件路径占位
    ap.add_argument(
        "--gt-stub-only",
        action="store_true",
        help="无真实 GT mp4 时强制 stub（no_gt 评测用）",
    )
    # --skip-preprocess: 开关参数。是否跳过耗时较长的“视频切帧”预处理阶段
    ap.add_argument("--skip-preprocess", action="store_true")
    args = ap.parse_args()

    # 统一将输入的路径全部转换为绝对路径，规避相对路径导致的层级错乱问题
    dataset_root = args.dataset_root.resolve()
    eval_root = args.out_dir.resolve()
    episodes = parse_episodes(args.episodes)
    video_dir = args.video_dir.resolve()

    # 规划输出目录之下的各个子目录和文件路径
    gen_symlink_dir = eval_root / "gen_symlinks"   # 统一视频快捷方式目录
    data_root = eval_root / "data"                 # 经过切帧处理后的高频视频帧图像目录
    summary_path = eval_root / "summary.json"       # 核心元数据索引文件
    eval_config_path = eval_root / "worldarena_eval_config.yaml" # 评测最终所需的总配置文件
    results_dir = eval_root / "results"             # 留给后续打分阶段使用的结果存放目录

    # 1. 收集和建立视频链接，生成元数据字典列表
    summary = build_summary(
        dataset_root,
        episodes,
        gen_symlink_dir,
        video_dir,
        gt_stub_only=args.gt_stub_only,
    )
    # 将字典列表序列化为 JSON 并存入硬盘文件中（支持中文等非 ASCII 字符，保持美化缩进）
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. 执行视频切帧预处理
    if not args.skip_preprocess:
        if data_root.exists():
            shutil.rmtree(data_root) # 如果之前生成过 data_root，先将其连根拔起清空，防止新旧数据混杂
        run_preprocess(summary_path, gen_symlink_dir, data_root)

    # 3. 构造预处理完成后，切帧图像数据集的规范存放子路径
    generated_dataset = data_root / "generated_dataset"
    gt_dataset = data_root / "gt_dataset"
    
    # 调用本地导入的辅助工具函数，把这些路径包装组装进最终的 worldarena_eval_config.yaml 中
    build_eval_config(
        eval_config_path,
        generated_dataset=generated_dataset,
        gt_dataset=gt_dataset,
        results_dir=results_dir,
    )

    # 4. 生成和打印本次数据准备的元数据简报（Meta），保存为 prepare_meta.json
    meta = {
        "eval_root": str(eval_root),
        "summary_json": str(summary_path),
        "eval_config": str(eval_config_path),
        "episodes": len(summary),
        "gt_stub_only": args.gt_stub_only,
    }
    (eval_root / "prepare_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # 将元数据简报漂亮地打印在控制台上，让开发者直观看到准备了多少个回合的数据
    print(json.dumps(meta, ensure_ascii=False, indent=2))


# 确保只有当前脚本被直接运行时才执行 main
if __name__ == "__main__":
    main()
