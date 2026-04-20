"""
drl_visualize.py — DRL 训练与评估全流程可视化工具
所有图像保存至 VIZ_DIR = D:\\desktop\\data\\可视化结果
"""
import os
import sys
import math
import copy
import random

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from typing import List, Dict, Optional, Tuple

sys.path.insert(0, r"D:\desktop\毕设\BiYeSheJi")

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

VIZ_DIR = r"D:\desktop\data\可视化结果"
os.makedirs(VIZ_DIR, exist_ok=True)

DESTROY_NAMES = ["IntervalDestroy", "LoadBalanceDestroy", "ShipClusterDestroy"]
REPAIR_NAMES  = ["GreedyProfitRepair", "RegretRepair", "EarliestCompletionRepair"]


# ══════════════════════════════════════════════════════════════════
#  1. 训练收益 & 负载标准差曲线（双图）
# ══════════════════════════════════════════════════════════════════
def plot_training_curves(ep_profits: List[float],
                         ep_load_stds: List[float],
                         save_dir: str = VIZ_DIR):
    """
    双子图：上方为每个 episode 的 final_profit + 滑动平均；
            下方为每个 episode 的负载标准差 + 滑动平均。
    """
    save_dir = save_dir or VIZ_DIR
    os.makedirs(save_dir, exist_ok=True)

    eps = list(range(1, len(ep_profits) + 1))
    win = min(20, max(1, len(ep_profits) // 10))

    def smooth(vals, w):
        if w <= 1 or len(vals) < w:
            return list(range(1, len(vals) + 1)), vals
        arr = np.convolve(vals, np.ones(w) / w, mode='valid')
        x   = list(range(w, len(vals) + 1))
        return x, arr.tolist()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # ── 收益 ──
    ax1.plot(eps, ep_profits, color='#5B9BD5', linewidth=0.8, alpha=0.4, label='每轮收益')
    sx, sy = smooth(ep_profits, win)
    ax1.plot(sx, sy, color='#ED7D31', linewidth=2.0, label=f'滑动均值（窗口={win}）')
    best_val = max(ep_profits)
    best_ep  = ep_profits.index(best_val) + 1
    ax1.scatter([best_ep], [best_val], color='red', zorder=5, s=60,
                label=f'历史最优 = {best_val:.1f}')
    ax1.set_ylabel('收益（含奖励）', fontsize=11, fontweight='bold')
    ax1.set_title('DRL-ALNS 训练过程 ── 收益变化曲线', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=9, loc='lower right')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')

    # ── 负载标准差 ──
    if ep_load_stds:
        ax2.plot(eps[:len(ep_load_stds)], ep_load_stds,
                 color='#70AD47', linewidth=0.8, alpha=0.4, label='每轮负载标准差')
        sx2, sy2 = smooth(ep_load_stds, win)
        ax2.plot(sx2, sy2, color='#264E36', linewidth=2.0,
                 label=f'滑动均值（窗口={win}）')
        ax2.set_ylabel('负载标准差（秒）', fontsize=11, fontweight='bold')
        ax2.set_title('训练过程 ── 卫星负载标准差变化', fontsize=13, fontweight='bold')
        ax2.legend(fontsize=9, loc='upper right')
        ax2.grid(axis='y', alpha=0.3, linestyle='--')

    ax2.set_xlabel('Episode', fontsize=11, fontweight='bold')
    plt.tight_layout()

    path = os.path.join(save_dir, '01_训练收益与负载曲线.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    print(f'  → 已保存: {path}')
    plt.close()


# ══════════════════════════════════════════════════════════════════
#  2. 历史最优收益提升曲线
# ══════════════════════════════════════════════════════════════════
def plot_profit_improvement(ep_profits: List[float], save_dir: str = VIZ_DIR):
    """
    绘制累计最优收益（历史最大值）随 episode 的提升曲线，
    同时叠加每轮实际收益散点，直观展示探索-利用过程。
    """
    save_dir = save_dir or VIZ_DIR
    os.makedirs(save_dir, exist_ok=True)

    eps       = list(range(1, len(ep_profits) + 1))
    cum_best  = []
    best_so_far = -float('inf')
    for p in ep_profits:
        if p > best_so_far:
            best_so_far = p
        cum_best.append(best_so_far)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.scatter(eps, ep_profits, s=10, alpha=0.35, color='#5B9BD5', label='每轮收益')
    ax.plot(eps, cum_best, color='#FF0000', linewidth=2.0,
            label=f'历史最优（最终={cum_best[-1]:.1f}）')
    ax.fill_between(eps, ep_profits, cum_best, alpha=0.08, color='#5B9BD5')

    # 标注首次达到 95% 最优的 episode
    threshold = cum_best[-1] * 0.95
    for i, v in enumerate(cum_best):
        if v >= threshold:
            ax.axvline(i + 1, color='orange', linestyle='--', linewidth=1.2, alpha=0.8,
                       label=f'首次达到 95% 最优（ep {i + 1}）')
            break

    ax.set_xlabel('Episode', fontsize=11, fontweight='bold')
    ax.set_ylabel('收益', fontsize=11, fontweight='bold')
    ax.set_title('训练过程 ── 历史最优收益提升曲线', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()

    path = os.path.join(save_dir, '02_历史最优收益提升曲线.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    print(f'  → 已保存: {path}')
    plt.close()


# ══════════════════════════════════════════════════════════════════
#  3. 算子选择频率热图（3×3）
# ══════════════════════════════════════════════════════════════════
def plot_action_heatmap(action_counts: List[int], save_dir: str = VIZ_DIR):
    """
    action_counts: 长度 9 的列表，按 ACTION_MAP 顺序
                   [(d0,r0),(d0,r1),(d0,r2),(d1,r0),...,(d2,r2)]
    """
    save_dir = save_dir or VIZ_DIR
    os.makedirs(save_dir, exist_ok=True)

    matrix = np.array(action_counts, dtype=float).reshape(3, 3)
    total  = matrix.sum()
    pct    = matrix / total * 100 if total > 0 else matrix

    fig, ax = plt.subplots(figsize=(9, 6))
    cmap = LinearSegmentedColormap.from_list('blues', ['#EEF4FB', '#1A5276'])
    im = ax.imshow(pct, cmap=cmap, vmin=0)

    # 标注数值
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{pct[i, j]:.1f}%\n({int(matrix[i, j])}次)',
                    ha='center', va='center', fontsize=10,
                    color='white' if pct[i, j] > 30 else 'black')

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels([f'修复{j}\n{REPAIR_NAMES[j]}', ] if False else
                       [f'R{j}: {REPAIR_NAMES[j]}' for j in range(3)],
                       fontsize=9)
    ax.set_yticklabels([f'D{i}: {DESTROY_NAMES[i]}' for i in range(3)], fontsize=9)
    ax.set_xlabel('修复算子', fontsize=11, fontweight='bold')
    ax.set_ylabel('破坏算子', fontsize=11, fontweight='bold')
    ax.set_title(f'算子组合选择频率热图（总计 {int(total)} 次）',
                 fontsize=13, fontweight='bold')
    plt.colorbar(im, ax=ax, label='选择频率 (%)')
    plt.tight_layout()

    path = os.path.join(save_dir, '03_算子选择频率热图.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    print(f'  → 已保存: {path}')
    plt.close()


# ══════════════════════════════════════════════════════════════════
#  4. 收益分布箱线图（按训练阶段）
# ══════════════════════════════════════════════════════════════════
def plot_profit_boxplot(ep_profits: List[float], n_phases: int = 5,
                        save_dir: str = VIZ_DIR):
    """
    将训练过程均分为 n_phases 个阶段，分别绘制箱线图，
    展示收益分布随训练进展的变化（方差缩小、均值提升）。
    """
    save_dir = save_dir or VIZ_DIR
    os.makedirs(save_dir, exist_ok=True)

    n = len(ep_profits)
    if n < n_phases:
        n_phases = max(1, n)

    chunk = n // n_phases
    groups   = []
    labels   = []
    for i in range(n_phases):
        start = i * chunk
        end   = (i + 1) * chunk if i < n_phases - 1 else n
        groups.append(ep_profits[start:end])
        labels.append(f'阶段{i + 1}\nep{start + 1}-{end}')

    fig, ax = plt.subplots(figsize=(10, 6))
    bp = ax.boxplot(groups, patch_artist=True, notch=False,
                    medianprops=dict(color='red', linewidth=2))
    colors = plt.cm.Blues(np.linspace(0.3, 0.85, n_phases))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)

    # 标注中位数
    for i, (g, med) in enumerate(zip(groups, [np.median(g) for g in groups])):
        ax.text(i + 1, med, f'{med:.0f}', ha='center', va='bottom', fontsize=8, color='red')

    # 自适应 y 轴范围，避免数据挤在顶部
    all_vals = [v for g in groups for v in g]
    if all_vals:
        data_min = min(all_vals)
        data_max = max(all_vals)
        margin   = (data_max - data_min) * 0.15 if data_max > data_min else abs(data_max) * 0.1 + 1
        ax.set_ylim(max(0, data_min - margin), data_max + margin)

    ax.set_xticks(range(1, n_phases + 1))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('收益', fontsize=11, fontweight='bold')
    ax.set_title('训练各阶段收益分布（箱线图）', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()

    path = os.path.join(save_dir, '04_训练各阶段收益分布箱线图.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    print(f'  → 已保存: {path}')
    plt.close()


# ══════════════════════════════════════════════════════════════════
#  11. 每个 episode 原始收益折线图（突出每条数据）
# ══════════════════════════════════════════════════════════════════
def plot_raw_profit_per_episode(ep_profits: List[float], save_dir: str = VIZ_DIR):
    """
    用散点 + 折线图展示每个 episode 的原始（未平滑）收益，
    颜色按收益高低渐变，方便直观看出收益分布密度和极端值。
    """
    save_dir = save_dir or VIZ_DIR
    os.makedirs(save_dir, exist_ok=True)

    n   = len(ep_profits)
    eps = list(range(1, n + 1))
    arr = np.array(ep_profits, dtype=float)

    # 颜色映射：低收益→蓝，高收益→红
    norm   = plt.Normalize(arr.min(), arr.max())
    cmap   = plt.cm.RdYlGn
    colors = cmap(norm(arr))

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(eps, arr, color='#BBBBBB', linewidth=0.5, zorder=1)          # 连接线
    sc = ax.scatter(eps, arr, c=arr, cmap=cmap, s=12, zorder=2,
                    norm=norm, alpha=0.85)
    plt.colorbar(sc, ax=ax, label='收益值')

    # 标记最高点
    peak_ep = int(arr.argmax()) + 1
    peak_v  = arr.max()
    ax.annotate(f'最高 {peak_v:.0f}\n(ep {peak_ep})',
                xy=(peak_ep, peak_v), xytext=(peak_ep + max(1, n // 20), peak_v),
                arrowprops=dict(arrowstyle='->', color='red'),
                fontsize=8, color='red')

    ax.set_xlabel('Episode', fontsize=11, fontweight='bold')
    ax.set_ylabel('原始收益', fontsize=11, fontweight='bold')
    ax.set_title('训练过程 ── 每个 Episode 原始收益', fontsize=13, fontweight='bold')
    ax.grid(alpha=0.25, linestyle='--')
    plt.tight_layout()

    path = os.path.join(save_dir, '11_每Episode原始收益.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    print(f'  → 已保存: {path}')
    plt.close()


# ══════════════════════════════════════════════════════════════════
#  12. 全部 13 个场景分别测试的平均收益柱状图
# ══════════════════════════════════════════════════════════════════
def plot_all_scenes_eval(scene_profits: Dict[str, float],
                         scene_stds: Optional[Dict[str, float]] = None,
                         title: str = 'PPO 在全部场景上的平均收益',
                         save_dir: str = VIZ_DIR):
    """
    scene_profits: {'场景1': mean_profit, '场景2': ..., ...}，共 13 个场景
    scene_stds   : 可选，对应标准差，不传则不绘制误差棒
    """
    save_dir = save_dir or VIZ_DIR
    os.makedirs(save_dir, exist_ok=True)

    scenes = sorted(scene_profits.keys(),
                    key=lambda s: int(''.join(filter(str.isdigit, s)) or '0'))
    means  = [scene_profits[s] for s in scenes]
    stds   = [scene_stds.get(s, 0) for s in scenes] if scene_stds else None
    overall_mean = float(np.mean(means))

    # 颜色：高于均值→绿，低于均值→橙
    bar_colors = ['#4CAF50' if m >= overall_mean else '#FF9800' for m in means]

    fig, ax = plt.subplots(figsize=(max(10, len(scenes) * 0.9), 6))
    x = np.arange(len(scenes))
    bars = ax.bar(x, means, yerr=stds, color=bar_colors, alpha=0.85,
                  width=0.65, capsize=5, edgecolor='white', linewidth=0.8)

    # 数值标注
    for xi, (bar, m) in enumerate(zip(bars, means)):
        err = stds[xi] if stds else 0
        ax.text(xi, m + err + max(overall_mean * 0.01, 5),
                f'{m:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # 全场景均值水平线
    ax.axhline(overall_mean, color='#E53935', linestyle='--', linewidth=1.5,
               label=f'全场景均值 = {overall_mean:.1f}')

    # y 轴自适应
    all_tops = [m + (stds[i] if stds else 0) for i, m in enumerate(means)]
    ax.set_ylim(max(0, min(means) * 0.92), max(all_tops) * 1.08)

    ax.set_xticks(x)
    ax.set_xticklabels(scenes, fontsize=10, rotation=15, ha='right')
    ax.set_ylabel('平均收益', fontsize=11, fontweight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()

    path = os.path.join(save_dir, '12_全场景分别测试平均收益.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    print(f'  → 已保存: {path}')
    plt.close()


# ══════════════════════════════════════════════════════════════════
#  5. 各方法对比柱状图（场景 × 方法）
# ══════════════════════════════════════════════════════════════════
def plot_eval_comparison(results: Dict[str, Dict[str, List[float]]],
                         scene_list: List[str],
                         save_dir: str = VIZ_DIR):
    """
    results: {'PPO': {'场景1': [v0,v1,v2], '场景2': [...]}, 'Random': {...}, ...}
    为每个场景绘制分组柱状图（各方法对比），并单独绘制跨场景汇总对比。
    """
    save_dir = save_dir or VIZ_DIR
    os.makedirs(save_dir, exist_ok=True)

    method_names = list(results.keys())
    palette = ['#2196F3', '#F44336', '#4CAF50', '#FF9800', '#9C27B0']
    n_methods = len(method_names)

    # ── 每个场景单独一张图 ──
    for scene in scene_list:
        fig, ax = plt.subplots(figsize=(max(6, n_methods * 1.8), 5))
        xs = np.arange(n_methods)
        for j, method in enumerate(method_names):
            vals = results[method].get(scene, [])
            mean = np.mean(vals) if vals else 0
            std  = np.std(vals)  if len(vals) > 1 else 0
            bar  = ax.bar(xs[j], mean, yerr=std, color=palette[j % len(palette)],
                          alpha=0.82, width=0.55, capsize=5,
                          edgecolor='white', linewidth=0.8, label=method)
            ax.text(xs[j], mean + std + 10, f'{mean:.0f}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax.set_xticks(xs)
        ax.set_xticklabels(method_names, fontsize=10)
        ax.set_ylabel('收益（均值 ± 标准差）', fontsize=11, fontweight='bold')
        ax.set_title(f'{scene} ── 各方法收益对比', fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        plt.tight_layout()
        path = os.path.join(save_dir, f'05_{scene}_各方法收益对比.png')
        plt.savefig(path, dpi=200, bbox_inches='tight')
        print(f'  → 已保存: {path}')
        plt.close()

    # ── 跨场景汇总：分组柱状图 ──
    n_scenes  = len(scene_list)
    x_base    = np.arange(n_scenes)
    bar_w     = 0.8 / n_methods

    fig, ax = plt.subplots(figsize=(max(8, n_scenes * n_methods * 1.2), 6))
    for j, method in enumerate(method_names):
        offsets = x_base + (j - n_methods / 2 + 0.5) * bar_w
        means = []
        stds  = []
        for scene in scene_list:
            vals = results[method].get(scene, [])
            means.append(np.mean(vals) if vals else 0)
            stds.append(np.std(vals) if len(vals) > 1 else 0)
        ax.bar(offsets, means, bar_w * 0.9, yerr=stds, label=method,
               color=palette[j % len(palette)], alpha=0.82, capsize=4,
               edgecolor='white', linewidth=0.7)

    ax.set_xticks(x_base)
    ax.set_xticklabels(scene_list, fontsize=11)
    ax.set_ylabel('收益（均值 ± 标准差）', fontsize=11, fontweight='bold')
    ax.set_title('测试场景各方法综合对比', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    path = os.path.join(save_dir, '06_测试场景综合对比.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    print(f'  → 已保存: {path}')
    plt.close()


# ══════════════════════════════════════════════════════════════════
#  6. 各卫星工作时间柱状图（按场景 + 方法）
# ══════════════════════════════════════════════════════════════════
def plot_satellite_working_time(solution, satellites, scene_name: str,
                                method_name: str = 'PPO',
                                plan_duration: float = 86400,
                                save_dir: str = VIZ_DIR):
    """
    复用 visualization.plot_satellite_utilization 逻辑，绘制单场景各卫星
    任务数量 + 总工作时长双柱状图。
    """
    save_dir = save_dir or VIZ_DIR
    os.makedirs(save_dir, exist_ok=True)

    from visualization import plot_satellite_utilization, plot_task_type_stacked_bar, plot_time_ratio_bar

    prefix = os.path.join(save_dir, f'07_{scene_name}_{method_name}')
    plot_satellite_utilization(solution, satellites, plan_duration,
                               save_path=f'{prefix}_各卫星工作时间.png')
    plot_task_type_stacked_bar(solution, satellites,
                               save_path=f'{prefix}_各卫星任务类型.png')
    plot_time_ratio_bar(solution, satellites, plan_duration,
                        save_path=f'{prefix}_各卫星时间占比.png')


# ══════════════════════════════════════════════════════════════════
#  7. 算子在训练各阶段的选择偏好变化（折线图）
# ══════════════════════════════════════════════════════════════════
def plot_action_preference_trend(ep_action_counts: List[List[int]],
                                 n_phases: int = 5,
                                 save_dir: str = VIZ_DIR):
    """
    ep_action_counts: 每个 episode 对应一个长度 9 的选择次数列表
    按阶段汇总后，画出每个动作的选择频率折线图。
    """
    save_dir = save_dir or VIZ_DIR
    os.makedirs(save_dir, exist_ok=True)

    n = len(ep_action_counts)
    if n < n_phases:
        n_phases = max(1, n)
    chunk = n // n_phases

    phase_pcts = []  # shape: (n_phases, 9)
    phase_labels = []
    for i in range(n_phases):
        start = i * chunk
        end   = (i + 1) * chunk if i < n_phases - 1 else n
        seg   = np.array(ep_action_counts[start:end])  # (chunk, 9)
        total = seg.sum()
        pct   = seg.sum(axis=0) / total * 100 if total > 0 else np.zeros(9)
        phase_pcts.append(pct)
        phase_labels.append(f'阶段{i+1}\nep{start+1}-{end}')

    phase_pcts = np.array(phase_pcts)  # (n_phases, 9)

    from drl_env import ACTION_MAP
    colors = plt.cm.tab10(np.linspace(0, 0.9, 9))

    fig, ax = plt.subplots(figsize=(12, 6))
    for act_idx in range(9):
        d_idx, r_idx = ACTION_MAP[act_idx]
        label = f'D{d_idx}({DESTROY_NAMES[d_idx].split("Destroy")[0]})+R{r_idx}({REPAIR_NAMES[r_idx].split("Repair")[0]})'
        ax.plot(range(1, n_phases + 1), phase_pcts[:, act_idx],
                marker='o', linewidth=1.8, label=label, color=colors[act_idx])

    ax.set_xticks(range(1, n_phases + 1))
    ax.set_xticklabels(phase_labels, fontsize=8)
    ax.set_ylabel('选择频率 (%)', fontsize=11, fontweight='bold')
    ax.set_title('各算子组合选择偏好随训练进展变化', fontsize=13, fontweight='bold')
    ax.legend(fontsize=7, ncol=3, loc='upper right')
    ax.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()

    path = os.path.join(save_dir, '08_算子偏好变化趋势.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    print(f'  → 已保存: {path}')
    plt.close()


# ══════════════════════════════════════════════════════════════════
#  8. PPO 收益曲线对比（DRL-ALNS vs 纯ALNS基线，按episode迭代）
# ══════════════════════════════════════════════════════════════════
def plot_profit_vs_baseline(ep_profits: List[float],
                            baseline_profits: Dict[str, float],
                            save_dir: str = VIZ_DIR):
    """
    ep_profits      : 训练过程各 episode 收益
    baseline_profits: {'Random': 均值, 'FixedBest': 均值, 'Adaptive': 均值}
    在收益曲线上叠加基线水平线，直观展示 DRL 相对基线的提升。
    """
    save_dir = save_dir or VIZ_DIR
    os.makedirs(save_dir, exist_ok=True)

    eps = list(range(1, len(ep_profits) + 1))
    win = min(20, max(1, len(ep_profits) // 10))

    def smooth(vals, w):
        if w <= 1 or len(vals) < w:
            return list(range(1, len(vals) + 1)), vals
        arr = np.convolve(vals, np.ones(w) / w, mode='valid')
        return list(range(w, len(vals) + 1)), arr.tolist()

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(eps, ep_profits, color='#5B9BD5', linewidth=0.6, alpha=0.3)
    sx, sy = smooth(ep_profits, win)
    ax.plot(sx, sy, color='#2196F3', linewidth=2.2, label=f'DRL-ALNS（滑动均值 w={win}）')

    base_colors = {'Random': '#F44336', 'FixedBest': '#FF9800', 'Adaptive': '#4CAF50'}
    for name, val in baseline_profits.items():
        color = base_colors.get(name, 'gray')
        ax.axhline(val, color=color, linestyle='--', linewidth=1.5,
                   alpha=0.8, label=f'{name} 均值 = {val:.0f}')

    ax.set_xlabel('Episode', fontsize=11, fontweight='bold')
    ax.set_ylabel('收益', fontsize=11, fontweight='bold')
    ax.set_title('DRL-ALNS 训练收益 vs 基线方法', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()

    path = os.path.join(save_dir, '09_DRL收益vs基线对比.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    print(f'  → 已保存: {path}')
    plt.close()


# ══════════════════════════════════════════════════════════════════
#  9. 收益提升率雷达图（PPO vs 各基线，各场景）
# ══════════════════════════════════════════════════════════════════
def plot_improvement_radar(results: Dict[str, Dict[str, List[float]]],
                           scene_list: List[str],
                           save_dir: str = VIZ_DIR):
    """
    以 Random 为基准，绘制各方法在各场景的相对提升率雷达图。
    """
    save_dir = save_dir or VIZ_DIR
    os.makedirs(save_dir, exist_ok=True)

    methods = [m for m in results.keys() if m != 'Random']
    palette = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']

    n_scenes = len(scene_list)
    angles   = [n / n_scenes * 2 * math.pi * i for i in range(n_scenes)]
    angles  += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for j, method in enumerate(methods):
        vals = []
        for scene in scene_list:
            m_mean   = np.mean(results[method].get(scene, [0]))
            rand_mean = np.mean(results['Random'].get(scene, [1]))
            improve  = (m_mean - rand_mean) / max(rand_mean, 1) * 100
            vals.append(improve)
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=2, color=palette[j % len(palette)], label=method)
        ax.fill(angles, vals, alpha=0.15, color=palette[j % len(palette)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(scene_list, fontsize=11)
    ax.set_ylabel('相对 Random 提升率 (%)', fontsize=9)
    ax.set_title('各方法相对 Random 收益提升率（雷达图）',
                 fontsize=13, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
    plt.tight_layout()

    path = os.path.join(save_dir, '10_收益提升率雷达图.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    print(f'  → 已保存: {path}')
    plt.close()


# ══════════════════════════════════════════════════════════════════
#  入口函数：训练结束后调用，生成所有训练过程图
# ══════════════════════════════════════════════════════════════════
def save_training_plots(ep_profits: List[float],
                        ep_load_stds: List[float],
                        action_counts_total: List[int],
                        ep_action_counts: List[List[int]],
                        baseline_profits: Optional[Dict[str, float]] = None,
                        save_dir: str = VIZ_DIR):
    """
    训练结束后一键生成所有训练过程图：
      01 训练收益与负载曲线
      02 历史最优收益提升曲线
      03 算子选择频率热图
      04 训练各阶段收益分布箱线图
      08 算子偏好变化趋势
      09 DRL收益vs基线（可选）
    """
    print('\n📊 生成训练过程可视化图...')
    save_dir = save_dir or VIZ_DIR
    os.makedirs(save_dir, exist_ok=True)

    if ep_profits:
        plot_training_curves(ep_profits, ep_load_stds, save_dir)
        plot_profit_improvement(ep_profits, save_dir)
        plot_raw_profit_per_episode(ep_profits, save_dir)
        plot_profit_boxplot(ep_profits, save_dir=save_dir)
    if action_counts_total:
        plot_action_heatmap(action_counts_total, save_dir)
    if ep_action_counts:
        plot_action_preference_trend(ep_action_counts, save_dir=save_dir)
    if baseline_profits and ep_profits:
        plot_profit_vs_baseline(ep_profits, baseline_profits, save_dir)
    print(f'✅ 训练图已保存至: {save_dir}')


# ══════════════════════════════════════════════════════════════════
#  入口函数：评估结束后调用，生成所有评估结果图
# ══════════════════════════════════════════════════════════════════
def save_eval_plots(results: Dict[str, Dict[str, List[float]]],
                    scene_list: List[str],
                    solutions_best: Optional[Dict[str, Tuple]] = None,
                    save_dir: str = VIZ_DIR):
    """
    评估结束后一键生成所有评估结果图：
      05 每场景各方法收益对比
      06 跨场景综合对比
      07 各场景最优解卫星工作时间（需传入 solutions_best）
      10 收益提升率雷达图
    """
    print('\n📊 生成评估结果可视化图...')
    save_dir = save_dir or VIZ_DIR
    os.makedirs(save_dir, exist_ok=True)

    plot_eval_comparison(results, scene_list, save_dir)

    if len(scene_list) >= 3:
        plot_improvement_radar(results, scene_list, save_dir)

    # 各场景最优解的卫星工作图
    if solutions_best:
        for scene, (method, sol, sats) in solutions_best.items():
            plot_satellite_working_time(sol, sats, scene_name=scene,
                                        method_name=method, save_dir=save_dir)

    print(f'✅ 评估图已保存至: {save_dir}')
