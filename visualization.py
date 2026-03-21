import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import numpy as np
from typing import List, Dict
from Model import Solution, Satellite, TaskType

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def plot_satellite_schedules(solution: Solution, satellites: List[Satellite], 
                            plan_duration: float = 86400, save_path: str = None):
    """
    绘制12个卫星的时间窗口占用情况图
    
    参数:
        solution: 优化后的解
        satellites: 卫星列表
        plan_duration: 规划周期（秒）
        save_path: 保存路径，如果为None则显示图像
    """
    num_satellites = len(satellites)
    
    # 创建颜色映射
    colors = {
        TaskType.SEEK: '#FF6B6B',      # 红色 - 搜索
        TaskType.IDENTIFY: '#4ECDC4',  # 青色 - 识别
        TaskType.TRACK: "#55CB92"      # 浅绿 - 跟踪
    }
    
    # 创建图形，每个卫星一个子图
    fig, axes = plt.subplots(num_satellites, 1, figsize=(16, num_satellites * 1.2), 
                             sharex=True, constrained_layout=True)
    
    # 如果只有一个卫星，axes不是数组
    if num_satellites == 1:
        axes = [axes]
    
    # 为每个卫星绘制时间线
    for sat_idx, sat in enumerate(satellites):
        ax = axes[sat_idx]
        
        # 获取该卫星的所有调度任务
        if sat.sat_id in solution.satellite_schedules:
            tasks = solution.satellite_schedules[sat.sat_id]
            
            # 按船舶ID分组任务（用于y轴）
            ship_ids = sorted(set(task.demand_task.ship_id for task in tasks))
            ship_to_y = {ship_id: i for i, ship_id in enumerate(ship_ids)}
            
            # 绘制每个任务
            for task in tasks:
                ship_id = task.demand_task.ship_id
                y_pos = ship_to_y[ship_id]
                
                # 计算任务持续时间
                duration = task.end_time - task.start_time
                
                # 绘制条形
                color = colors[task.demand_task.task_type]
                rect = mpatches.Rectangle(
                    (task.start_time, y_pos - 0.4),
                    duration,
                    0.8,
                    facecolor=color,
                    edgecolor='black',
                    linewidth=0.5,
                    alpha=0.8
                )
                ax.add_patch(rect)
            
            # 设置y轴
            if ship_ids:
                ax.set_ylim(-0.5, len(ship_ids) - 0.5)
                ax.set_yticks(range(len(ship_ids)))
                ax.set_yticklabels([f'船{sid}' for sid in ship_ids], fontsize=7)
            else:
                ax.set_ylim(-0.5, 0.5)
                ax.set_yticks([])
        else:
            # 该卫星没有任务
            ax.set_ylim(-0.5, 0.5)
            ax.set_yticks([])
            ax.text(plan_duration / 2, 0, '无调度任务', 
                   ha='center', va='center', fontsize=10, color='gray')
        
        # 设置标题和标签
        task_count = len(solution.satellite_schedules.get(sat.sat_id, []))
        ax.set_ylabel(f'卫星{sat.sat_id}\n({task_count}任务)', 
                     fontsize=10, fontweight='bold')
        ax.grid(True, axis='x', alpha=0.3, linestyle='--')
        ax.set_xlim(0, plan_duration)
    
    # 设置最后一个子图的x轴标签
    axes[-1].set_xlabel('时间 (秒)', fontsize=12, fontweight='bold')
    
    # 创建图例
    legend_elements = [
        mpatches.Patch(facecolor=colors[TaskType.SEEK], edgecolor='black', 
                      label='搜索 (SEEK)', alpha=0.8),
        mpatches.Patch(facecolor=colors[TaskType.IDENTIFY], edgecolor='black', 
                      label='识别 (IDENTIFY)', alpha=0.8),
        mpatches.Patch(facecolor=colors[TaskType.TRACK], edgecolor='black', 
                      label='跟踪 (TRACK)', alpha=0.8)
    ]
    fig.legend(handles=legend_elements, loc='upper center', 
              bbox_to_anchor=(0.5, 0.99), ncol=3, fontsize=11, 
              frameon=True, fancybox=True, shadow=True)
    
    # 设置总标题
    total_tasks = sum(len(tasks) for tasks in solution.satellite_schedules.values())
    fig.suptitle(f'卫星时间窗口占用情况\n总收益: {solution.total_profit:.2f} | 总任务数: {total_tasks}', 
                fontsize=14, fontweight='bold', y=0.995)
    
    # 保存或显示
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存至: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_satellite_utilization(solution: Solution, satellites: List[Satellite], 
                               plan_duration: float = 86400, save_path: str = None):
    """
    绘制卫星利用率统计图
    
    参数:
        solution: 优化后的解
        satellites: 卫星列表
        plan_duration: 规划周期（秒）
        save_path: 保存路径
    """
    sat_ids = []
    task_counts = []
    total_times = []
    
    for sat in satellites:
        sat_ids.append(f'卫星{sat.sat_id}')
        
        if sat.sat_id in solution.satellite_schedules:
            tasks = solution.satellite_schedules[sat.sat_id]
            task_counts.append(len(tasks))
            total_time = sum(task.end_time - task.start_time for task in tasks)
            total_times.append(total_time / 3600)  # 转换为小时
        else:
            task_counts.append(0)
            total_times.append(0)
    
    # 创建图形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 任务数量柱状图
    bars1 = ax1.bar(range(len(sat_ids)), task_counts, color='steelblue', alpha=0.7)
    ax1.set_xlabel('卫星', fontsize=12, fontweight='bold')
    ax1.set_ylabel('任务数量', fontsize=12, fontweight='bold')
    ax1.set_title('各卫星调度任务数量', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(len(sat_ids)))
    ax1.set_xticklabels(sat_ids, rotation=45, ha='right')
    ax1.grid(True, axis='y', alpha=0.3)
    
    # 在柱子上添加数值标签
    for i, bar in enumerate(bars1):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=9)
    
    # 占用时间柱状图
    bars2 = ax2.bar(range(len(sat_ids)), total_times, color='coral', alpha=0.7)
    ax2.set_xlabel('卫星', fontsize=12, fontweight='bold')
    ax2.set_ylabel('总占用时间 (小时)', fontsize=12, fontweight='bold')
    ax2.set_title('各卫星总占用时间', fontsize=14, fontweight='bold')
    ax2.set_xticks(range(len(sat_ids)))
    ax2.set_xticklabels(sat_ids, rotation=45, ha='right')
    ax2.grid(True, axis='y', alpha=0.3)
    
    # 在柱子上添加数值标签
    for i, bar in enumerate(bars2):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}h',
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    # 保存或显示
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"统计图已保存至: {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_solution(solution: Solution, satellites: List[Satellite], 
                       plan_duration: float = 86400, output_dir: str = None):
    """
    完整的解决方案可视化（包含时间线图和统计图）
    
    参数:
        solution: 优化后的解
        satellites: 卫星列表
        plan_duration: 规划周期（秒）
        output_dir: 输出目录，如果为None则显示图像
    """
    if output_dir:
        import os
        os.makedirs(output_dir, exist_ok=True)
        schedule_path = os.path.join(output_dir, 'satellite_schedules.png')
        util_path = os.path.join(output_dir, 'satellite_utilization.png')
    else:
        schedule_path = None
        util_path = None
    
    # 绘制时间线图
    plot_satellite_schedules(solution, satellites, plan_duration, schedule_path)
    
    # 绘制统计图
    plot_satellite_utilization(solution, satellites, plan_duration, util_path)
    
    print("\n可视化完成！")


# ══════════════════════════════════════════════════════════════════════
#  以下四个函数由 output_stats.py 调用，用于统计报告图表
# ══════════════════════════════════════════════════════════════════════

import math as _math


def _get_sat_time_energy(solution: Solution, satellites: List[Satellite],
                         plan_duration: float):
    """内部辅助：计算每颗卫星的时间占比与能量占比列表"""
    labels, time_ratios, energy_ratios = [], [], []
    for sat in satellites:
        tasks = solution.satellite_schedules.get(sat.sat_id, [])
        busy = sum(st.end_time - st.start_time for st in tasks)
        time_r = busy / plan_duration if plan_duration > 0 else 0.0

        power = sat.sar_power_watts
        num_orbits = _math.ceil(plan_duration / sat.orbit_period_minutes)
        cap = power * sat.max_imaging_time_per_orbit * num_orbits
        energy_r = (power * busy) / cap if cap > 0 else 0.0

        labels.append(f"卫星{sat.sat_id}")
        time_ratios.append(time_r * 100)
        energy_ratios.append(energy_r * 100)
    return labels, time_ratios, energy_ratios


def plot_time_ratio_bar(solution: Solution, satellites: List[Satellite],
                        plan_duration: float = 86400,
                        save_path: str = None):
    """
    柱状图：各卫星执行任务时间占比（执行时间 / 规划周期 × 100%）
    """
    labels, time_ratios, _ = _get_sat_time_energy(solution, satellites, plan_duration)

    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(labels))
    bars = ax.bar(x, time_ratios, color='steelblue', alpha=0.82, width=0.55,
                  edgecolor='white', linewidth=0.8)

    # 在柱顶标注数值
    for bar, val in zip(bars, time_ratios):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f}%", ha='center', va='bottom', fontsize=9)

    ax.axhline(y=100, color='red', linestyle='--', linewidth=1, alpha=0.6, label='100% 上限')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
    ax.set_ylabel("执行时间占规划周期比例 (%)", fontsize=11, fontweight='bold')
    ax.set_title("各卫星执行任务时间占比", fontsize=13, fontweight='bold')
    ax.set_ylim(0, max(max(time_ratios, default=0) * 1.25, 5))
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  → 已保存: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_energy_ratio_bar(solution: Solution, satellites: List[Satellite],
                          plan_duration: float = 86400,
                          save_path: str = None):
    """
    柱状图：各卫星能量使用占比（实际耗能 / 最大可用能量 × 100%）
    """
    labels, _, energy_ratios = _get_sat_time_energy(solution, satellites, plan_duration)

    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(labels))

    # 用渐变色区分高低能耗
    cmap = plt.cm.RdYlGn_r
    colors = [cmap(v / 100) for v in energy_ratios]
    bars = ax.bar(x, energy_ratios, color=colors, alpha=0.85, width=0.55,
                  edgecolor='white', linewidth=0.8)

    for bar, val in zip(bars, energy_ratios):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f}%", ha='center', va='bottom', fontsize=9)

    ax.axhline(y=100, color='red', linestyle='--', linewidth=1, alpha=0.6, label='100% 上限')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
    ax.set_ylabel("能量使用占可用能量比例 (%)", fontsize=11, fontweight='bold')
    ax.set_title("各卫星能量使用占比", fontsize=13, fontweight='bold')
    ax.set_ylim(0, max(max(energy_ratios, default=0) * 1.25, 5))
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # 添加 colorbar 作为图例
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=100))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.01)
    cbar.set_label("能量使用率 (%)", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  → 已保存: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_task_type_stacked_bar(solution: Solution, satellites: List[Satellite],
                               save_path: str = None):
    """
    堆叠柱状图：各卫星各类任务（SEEK / IDENTIFY / TRACK）完成数量及占比
    """
    task_types = list(TaskType)
    type_colors = {
        TaskType.SEEK:     '#FF6B6B',
        TaskType.IDENTIFY: '#4ECDC4',
        TaskType.TRACK:    '#55CB92',
    }
    type_labels = {
        TaskType.SEEK:     'SEEK 搜索',
        TaskType.IDENTIFY: 'IDENTIFY 识别',
        TaskType.TRACK:    'TRACK 跟踪',
    }

    labels = []
    counts: Dict[TaskType, List[int]] = {t: [] for t in task_types}

    for sat in satellites:
        tasks = solution.satellite_schedules.get(sat.sat_id, [])
        labels.append(f"卫星{sat.sat_id}")
        tcount = {t: 0 for t in task_types}
        for st in tasks:
            tcount[st.demand_task.task_type] += 1
        for t in task_types:
            counts[t].append(tcount[t])

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(14, 6))

    bottoms = np.zeros(len(labels))
    bars_list = []
    for t in task_types:
        vals = np.array(counts[t], dtype=float)
        b = ax.bar(x, vals, bottom=bottoms, label=type_labels[t],
                   color=type_colors[t], alpha=0.85, width=0.55,
                   edgecolor='white', linewidth=0.8)
        bars_list.append((b, vals))
        # 在每段中间标注数量（值>0时才显示）
        for i, (bar, v) in enumerate(zip(b, vals)):
            if v > 0:
                mid = bottoms[i] + v / 2
                ax.text(bar.get_x() + bar.get_width() / 2, mid,
                        str(int(v)), ha='center', va='center',
                        fontsize=8, color='white', fontweight='bold')
        bottoms += vals

    # 柱顶标注总数
    for i, total in enumerate(bottoms):
        ax.text(x[i], total + 0.3, str(int(total)),
                ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
    ax.set_ylabel("任务数量", fontsize=11, fontweight='bold')
    ax.set_title("各卫星各类任务完成数量（堆叠柱状图）", fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  → 已保存: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_task_type_pie(solution: Solution, satellites: List[Satellite],
                       save_path: str = None):
    """
    饼图：全局各类任务完成占比 + 每颗卫星各类任务占比子图
    布局：左侧大饼图为全局，右侧若干小饼图为各卫星
    """
    task_types = list(TaskType)
    type_colors = ['#FF6B6B', '#4ECDC4', '#55CB92']
    type_labels_short = [t.value for t in task_types]

    # ── 汇总全局数据 ──
    global_counts = {t: 0 for t in task_types}
    sat_data = []  # list of (sat_id, {TaskType: count})
    for sat in satellites:
        tasks = solution.satellite_schedules.get(sat.sat_id, [])
        tcount = {t: 0 for t in task_types}
        for st in tasks:
            tcount[st.demand_task.task_type] += 1
            global_counts[st.demand_task.task_type] += 1
        sat_data.append((sat.sat_id, tcount))

    n_sats = len(satellites)
    # 布局：1 列大饼 + ceil(n_sats/2) 行 × 2 列小饼
    cols = 3
    rows = max(1, _math.ceil(n_sats / cols))
    fig = plt.figure(figsize=(6 + cols * 3.5, max(4, rows * 3)))
    # 左半：全局大饼
    ax_global = fig.add_subplot(rows, cols + 1, (1, rows * (cols + 1) - cols))

    g_vals = [global_counts[t] for t in task_types]
    g_total = sum(g_vals)
    if g_total > 0:
        wedges, texts, autotexts = ax_global.pie(
            g_vals,
            labels=type_labels_short,
            colors=type_colors,
            autopct=lambda p: f"{p:.1f}%\n({int(round(p * g_total / 100))}个)",
            startangle=90,
            pctdistance=0.72,
            wedgeprops=dict(edgecolor='white', linewidth=1.5)
        )
        for at in autotexts:
            at.set_fontsize(9)
    else:
        ax_global.text(0, 0, "无数据", ha='center', va='center', fontsize=12, color='gray')
    ax_global.set_title(f"全局任务类型占比\n（总计 {g_total} 个）",
                        fontsize=12, fontweight='bold')

    # 右侧：各卫星小饼
    for idx, (sat_id, tcount) in enumerate(sat_data):
        row_i = idx // cols
        col_i = idx % cols
        subplot_idx = row_i * (cols + 1) + col_i + 2   # 偏移 1 列留给大饼
        ax_s = fig.add_subplot(rows, cols + 1, subplot_idx)

        vals = [tcount[t] for t in task_types]
        total = sum(vals)
        if total > 0:
            ax_s.pie(
                vals,
                colors=type_colors,
                autopct=lambda p: f"{p:.0f}%" if p > 5 else "",
                startangle=90,
                pctdistance=0.75,
                wedgeprops=dict(edgecolor='white', linewidth=1)
            )
        else:
            ax_s.text(0, 0, "无任务", ha='center', va='center', fontsize=8, color='gray')
        ax_s.set_title(f"卫星{sat_id}\n({total}个)", fontsize=9)

    # 图例放底部
    legend_handles = [
        mpatches.Patch(facecolor=type_colors[i], edgecolor='white',
                       label=type_labels_short[i])
        for i in range(len(task_types))
    ]
    fig.legend(handles=legend_handles,
               loc='lower center', ncol=len(task_types),
               fontsize=10, frameon=True,
               bbox_to_anchor=(0.5, 0.01))

    fig.suptitle("各类任务完成占比（饼图）", fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  → 已保存: {save_path}")
    else:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# ALNS 迭代曲线：目标函数收益
# ─────────────────────────────────────────────────────────────────────────────
def plot_iteration_profit(history: dict, output_dir: str = None, save_path: str = None):
    """
    绘制 ALNS 迭代过程中目标函数（best_obj）随迭代次数的变化曲线。

    参数:
        history   : run() 返回的 dict，含 'iter'、'obj'、'coverage' 键
        output_dir: 若指定则自动构建保存路径（文件名 alns_iteration_profit.png）
        save_path : 直接指定完整保存路径，优先级高于 output_dir
    """
    import os
    iters = history["iter"]
    objs  = history["obj"]

    fig, ax = plt.subplots(figsize=(10, 5))

    # 绘制目标值曲线（半透明细线 + 滑动平均粗线）
    ax.plot(iters, objs, color='#5B9BD5', linewidth=0.8, alpha=0.5, label='每轮最优目标值')

    # 滑动平均（窗口 50），平滑显示趋势
    window = min(50, len(objs))
    if window > 1:
        smoothed = np.convolve(objs, np.ones(window) / window, mode='valid')
        smooth_x = iters[window - 1:]
        ax.plot(smooth_x, smoothed, color='#ED7D31', linewidth=2.0,
                label=f'滑动平均（窗口={window}）')

    # 标记全局最优点
    best_val = max(objs)
    best_idx = objs.index(best_val)
    ax.scatter([iters[best_idx]], [best_val], color='#FF0000', zorder=5,
               s=60, label=f'全局最优 = {best_val:.2f}')
    ax.annotate(f'{best_val:.2f}',
                xy=(iters[best_idx], best_val),
                xytext=(10, -18), textcoords='offset points',
                fontsize=9, color='#FF0000',
                arrowprops=dict(arrowstyle='->', color='#FF0000', lw=1.2))

    ax.set_xlabel('迭代次数', fontsize=12)
    ax.set_ylabel('目标函数值（收益 - 惩罚）', fontsize=12)
    ax.set_title('ALNS 迭代收敛曲线 —— 目标函数收益', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    if save_path is None and output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, "alns_iteration_profit.png")
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  → 已保存迭代收益图: {save_path}")
    else:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# ALNS 迭代曲线：任务覆盖率
# ─────────────────────────────────────────────────────────────────────────────
def plot_iteration_coverage(history: dict, output_dir: str = None, save_path: str = None):
    """
    绘制 ALNS 迭代过程中任务调度覆盖率（%）随迭代次数的变化曲线。

    参数:
        history   : run() 返回的 dict，含 'iter'、'obj'、'coverage' 键
        output_dir: 若指定则自动构建保存路径（文件名 alns_iteration_coverage.png）
        save_path : 直接指定完整保存路径，优先级高于 output_dir
    """
    import os
    iters    = history["iter"]
    coverage = history["coverage"]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(iters, coverage, color='#70AD47', linewidth=0.8, alpha=0.5, label='每轮覆盖率')

    # 滑动平均
    window = min(50, len(coverage))
    if window > 1:
        smoothed = np.convolve(coverage, np.ones(window) / window, mode='valid')
        smooth_x = iters[window - 1:]
        ax.plot(smooth_x, smoothed, color='#264E36', linewidth=2.0,
                label=f'滑动平均（窗口={window}）')

    # 标记最高覆盖率点
    best_cov = max(coverage)
    best_idx = coverage.index(best_cov)
    ax.scatter([iters[best_idx]], [best_cov], color='#FF0000', zorder=5,
               s=60, label=f'最高覆盖率 = {best_cov:.2f}%')
    ax.annotate(f'{best_cov:.2f}%',
                xy=(iters[best_idx], best_cov),
                xytext=(10, -18), textcoords='offset points',
                fontsize=9, color='#FF0000',
                arrowprops=dict(arrowstyle='->', color='#FF0000', lw=1.2))

    ax.set_xlabel('迭代次数', fontsize=12)
    ax.set_ylabel('任务覆盖率（%）', fontsize=12)
    ax.set_title('ALNS 迭代收敛曲线 —— 任务覆盖率', fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(105, best_cov + 5))
    ax.legend(fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    if save_path is None and output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, "alns_iteration_coverage.png")
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  → 已保存迭代覆盖率图: {save_path}")
    else:
        plt.show()
    plt.close()
