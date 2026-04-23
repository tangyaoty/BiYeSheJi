"""
ablation_runner.py — 消融实验自动化脚本

依次移除 6 个算子（每次移除一个）进行 PPO 训练，全程无需人工干预。

实验顺序：
  1. no_IntervalDestroy       (excluded_destroy_idx=0)
  2. no_LoadBalanceDestroy    (excluded_destroy_idx=1)
  3. no_ShipClusterDestroy    (excluded_destroy_idx=2)
  4. no_GreedyProfitRepair    (excluded_repair_idx=0)
  5. no_RegretRepair          (excluded_repair_idx=1)
  6. no_EarliestCompletionRepair (excluded_repair_idx=2)

输出：
  - CSV 等训练日志 → F:\\输出\\<实验标签>\\
  - 完整项目快照    → F:\\消融实验\\<实验标签>\\
"""

import os
import sys
import shutil
import traceback

# 确保 BiYeSheJi 目录在 path 中（当前文件所在目录）
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, r"D:\desktop\毕设\DRL")

# 输出路径
OUTPUT_CSV_BASE   = r"D:\desktop\data\消融实验"   # 每个实验 CSV 数据单独子文件夹
OUTPUT_PROJ_BASE  = r"G:\DRL\消融实验"             # 每个实验的完整项目快照

# 6 个消融实验配置
ABLATION_CONFIGS = [
    {
        "tag":                   "no_IntervalDestroy",
        "excluded_destroy_idx":  0,
        "excluded_repair_idx":   None,
    },
    {
        "tag":                   "no_LoadBalanceDestroy",
        "excluded_destroy_idx":  1,
        "excluded_repair_idx":   None,
    },
    {
        "tag":                   "no_ShipClusterDestroy",
        "excluded_destroy_idx":  2,
        "excluded_repair_idx":   None,
    },
    {
        "tag":                   "no_GreedyProfitRepair",
        "excluded_destroy_idx":  None,
        "excluded_repair_idx":   0,
    },
    {
        "tag":                   "no_RegretRepair",
        "excluded_destroy_idx":  None,
        "excluded_repair_idx":   1,
    },
    {
        "tag":                   "no_EarliestCompletionRepair",
        "excluded_destroy_idx":  None,
        "excluded_repair_idx":   2,
    },
]


def copy_project_snapshot(dst_dir: str):
    """将项目目录（除 __pycache__、*.pyc、drl_models 下大文件）复制到 dst_dir。"""
    src = PROJECT_ROOT
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)

    def ignore_fn(directory, contents):
        ignored = set()
        for item in contents:
            full = os.path.join(directory, item)
            if item == "__pycache__":
                ignored.add(item)
            elif item.endswith(".pyc"):
                ignored.add(item)
            # 跳过 drl_models 内 .zip 模型（体积大），保留目录结构
            elif os.path.isfile(full) and item.endswith(".zip"):
                ignored.add(item)
        return ignored

    shutil.copytree(src, dst_dir, ignore=ignore_fn)
    print(f"  ✅ 项目快照已保存至: {dst_dir}")


def run_one_experiment(cfg: dict):
    tag                  = cfg["tag"]
    excluded_destroy_idx = cfg["excluded_destroy_idx"]
    excluded_repair_idx  = cfg["excluded_repair_idx"]

    model_dir = os.path.join(r"D:\desktop\毕设\DRL\drl_models", tag)
    log_dir   = os.path.join(OUTPUT_CSV_BASE, tag)   # D:\desktop\data\消融实验\<tag>
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir,   exist_ok=True)

    print("\n" + "=" * 70)
    print(f"🚀 消融实验：{tag}")
    print(f"   excluded_destroy_idx = {excluded_destroy_idx}")
    print(f"   excluded_repair_idx  = {excluded_repair_idx}")
    print(f"   CSV 输出路径: {log_dir}")
    print(f"   模型保存路径: {model_dir}")
    print("=" * 70)

    from drl_train import main as train_main
    train_main(
        excluded_destroy_idx=excluded_destroy_idx,
        excluded_repair_idx=excluded_repair_idx,
        model_dir=model_dir,
        log_dir=log_dir,
        exp_tag=tag,
    )

    # 训练结束后，保存项目快照
    proj_snapshot_dir = os.path.join(OUTPUT_PROJ_BASE, tag)
    copy_project_snapshot(proj_snapshot_dir)

    print(f"\n✅ 实验 [{tag}] 完成\n")


def main():
    os.makedirs(OUTPUT_CSV_BASE,  exist_ok=True)
    os.makedirs(OUTPUT_PROJ_BASE, exist_ok=True)

    print("=" * 70)
    print("📋 消融实验计划（共 6 个实验，全程自动运行）")
    for i, cfg in enumerate(ABLATION_CONFIGS, 1):
        print(f"  {i}. {cfg['tag']}")
    print("=" * 70)

    failed = []
    for i, cfg in enumerate(ABLATION_CONFIGS, 1):
        print(f"\n\n{'#' * 70}")
        print(f"#  实验 {i}/{len(ABLATION_CONFIGS)}: {cfg['tag']}")
        print(f"{'#' * 70}")
        try:
            run_one_experiment(cfg)
        except Exception as e:
            print(f"\n❌ 实验 [{cfg['tag']}] 出错：{e}")
            traceback.print_exc()
            failed.append(cfg["tag"])
            print("继续下一个实验...\n")

    print("\n" + "=" * 70)
    print("📊 消融实验全部完成！")
    if failed:
        print(f"⚠️ 以下实验失败（已跳过）：{failed}")
    else:
        print("✅ 所有实验均成功完成")
    print(f"CSV 数据：{OUTPUT_CSV_BASE}\\<实验标签>")
    print(f"项目快照：{OUTPUT_PROJ_BASE}\\<实验标签>")
    print("=" * 70)


if __name__ == "__main__":
    main()
