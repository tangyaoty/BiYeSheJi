"""
output_stats.py
==============
统计输出模块：
  1. print_stats()         —— 纯文字输出卫星统计信息（执行时间占比、能量使用占比、各类任务完成占比）
  2. plot_stats()          —— 调用 visualization.py 中的统计图函数，绘制柱状图 + 饼图
  3. report_all()          —— 一键调用上面两个函数（推荐在 Main.py 中使用这个入口）

在 Main.py 中的用法示例：
    from output_stats import report_all
    report_all(solution=best_solution, satellites=satellites,
               plan_duration=86400, output_dir=r"D:\desktop\毕设\results")
"""

import math
from typing import List, Optional, Dict

from Model import Solution, Satellite, TaskType

# ──────────────────────────────────────────────
# 内部辅助：计算单颗卫星的各项统计数据
# ──────────────────────────────────────────────

def _compute_sat_stats(
    sat: Satellite,
    solution: Solution,
    plan_duration: float
) -> Dict:
    """
    返回一个字典，包含单颗卫星的统计指标：
      - tasks            : ScheduledTask 列表（本卫星的调度任务）
      - total_busy_time  : 总执行时间（秒）
      - time_ratio       : 执行时间 / 规划周期
      - energy_used      : 已使用能量（焦耳 = 功率 × 执行时间）
      - energy_capacity  : 规划周期内最大可用能量（功率 × 每圈最大成像时间 × 圈数）
      - energy_ratio     : energy_used / energy_capacity
      - type_count       : {TaskType: 已调度数量}
      - type_ratio       : {TaskType: 完成数量 / 该卫星调度总任务数}（仅本卫星内部占比）
    """
    tasks = solution.satellite_schedules.get(sat.sat_id, [])

    # ── 执行时间 ──
    total_busy = sum(st.end_time - st.start_time for st in tasks)
    time_ratio = total_busy / plan_duration if plan_duration > 0 else 0.0

    # ── 能量 ──
    # 能量 = SAR 功率 × 成像时间
    power = sat.sar_power_watts                     # 单位：W
    energy_used = power * total_busy                # 单位：J

    # 最大可用能量 = 功率 × 每圈最大成像时间 × 规划周期内圈数
    num_orbits = math.ceil(plan_duration / sat.orbit_period_minutes)
    energy_capacity = power * sat.max_imaging_time_per_orbit * num_orbits
    energy_ratio = energy_used / energy_capacity if energy_capacity > 0 else 0.0

    # ── 各类任务数量 ──
    type_count: Dict[TaskType, int] = {t: 0 for t in TaskType}
    for st in tasks:
        type_count[st.demand_task.task_type] += 1

    total_count = len(tasks)
    type_ratio: Dict[TaskType, float] = {}
    for t in TaskType:
        type_ratio[t] = type_count[t] / total_count if total_count > 0 else 0.0

    return {
        "tasks": tasks,
        "total_busy_time": total_busy,
        "time_ratio": time_ratio,
        "energy_used": energy_used,
        "energy_capacity": energy_capacity,
        "energy_ratio": energy_ratio,
        "type_count": type_count,
        "type_ratio": type_ratio,
    }


# ──────────────────────────────────────────────
# 公开函数 1：文字输出
# ──────────────────────────────────────────────

def print_stats(
    solution: Solution,
    satellites: List[Satellite],
    plan_duration: float = 86400
) -> None:
    """
    在终端打印每颗卫星的：
      · 执行任务时间占比
      · 能量使用占比
      · 各类任务（SEEK / IDENTIFY / TRACK）完成数量及占比
    以及全局汇总数据。
    """
    sep = "=" * 72
    print(f"\n{sep}")
    print("  卫星任务执行统计报告")
    print(sep)

    global_busy = 0.0
    global_energy_used = 0.0
    global_energy_cap = 0.0
    global_type_count: Dict[TaskType, int] = {t: 0 for t in TaskType}
    global_total_tasks = 0

    all_stats = []
    for sat in satellites:
        s = _compute_sat_stats(sat, solution, plan_duration)
        all_stats.append((sat, s))

        global_busy += s["total_busy_time"]
        global_energy_used += s["energy_used"]
        global_energy_cap += s["energy_capacity"]
        for t in TaskType:
            global_type_count[t] += s["type_count"][t]
        global_total_tasks += len(s["tasks"])

    # ── 逐颗卫星详细输出 ──
    for sat, s in all_stats:
        print(f"\n┌─ 卫星 {sat.sat_id:>2d} "
              f"（共调度 {len(s['tasks'])} 个任务）")
        print(f"│  执行时间占比 : {s['total_busy_time']:>9.1f} s / "
              f"{plan_duration:.0f} s  =  {s['time_ratio'] * 100:>6.2f}%")
        print(f"│  能量使用占比 : {s['energy_used'] / 1e6:>9.3f} MJ / "
              f"{s['energy_capacity'] / 1e6:.3f} MJ  =  {s['energy_ratio'] * 100:>6.2f}%")
        print(f"│  各类任务完成情况：")
        for t in TaskType:
            cnt = s["type_count"][t]
            pct = s["type_ratio"][t] * 100
            bar_len = int(pct / 5)          # 每格 5%，最多 20 格
            bar = "█" * bar_len + "░" * (20 - bar_len)
            print(f"│    {t.value:<8s}: {cnt:>4d} 个  [{bar}] {pct:>6.2f}%")
        print(f"└{'─' * 60}")

    # ── 全局汇总 ──
    g_time_ratio = global_busy / (plan_duration * len(satellites)) if satellites else 0
    g_energy_ratio = global_energy_used / global_energy_cap if global_energy_cap > 0 else 0
    print(f"\n{'─' * 72}")
    print("  ★ 全局汇总")
    print(f"{'─' * 72}")
    print(f"  总调度任务数     : {global_total_tasks}")
    print(f"  平均执行时间占比 : {g_time_ratio * 100:.2f}%")
    print(f"  整体能量使用占比 : {g_energy_ratio * 100:.2f}%")
    print(f"  各类任务总量：")
    for t in TaskType:
        cnt = global_type_count[t]
        pct = cnt / global_total_tasks * 100 if global_total_tasks > 0 else 0.0
        print(f"    {t.value:<8s}: {cnt:>4d} 个  ({pct:.2f}%)")
    print(sep)


# ──────────────────────────────────────────────
# 公开函数 2：调用 visualization.py 绘制图表
# ──────────────────────────────────────────────

def plot_stats(
    solution: Solution,
    satellites: List[Satellite],
    plan_duration: float = 86400,
    output_dir: Optional[str] = None
) -> None:
    """
    调用 visualization.py 中的统计图函数，绘制：
      · 各卫星执行时间占比柱状图
      · 各卫星能量使用占比柱状图
      · 各卫星各类任务完成数量堆叠柱状图
      · 全局各类任务完成占比饼图
    output_dir 为 None 时直接弹窗显示，否则保存到该目录。
    """
    from visualization import (
        plot_time_ratio_bar,
        plot_energy_ratio_bar,
        plot_task_type_stacked_bar,
        plot_task_type_pie,
    )
    import os

    save_paths = {}
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_paths = {
            "time":    os.path.join(output_dir, "stats_time_ratio.png"),
            "energy":  os.path.join(output_dir, "stats_energy_ratio.png"),
            "stacked": os.path.join(output_dir, "stats_task_type_stacked.png"),
            "pie":     os.path.join(output_dir, "stats_task_type_pie.png"),
        }

    print("\n[图表] 正在绘制执行时间占比柱状图...")
    plot_time_ratio_bar(solution, satellites, plan_duration,
                        save_path=save_paths.get("time"))

    print("[图表] 正在绘制能量使用占比柱状图...")
    plot_energy_ratio_bar(solution, satellites, plan_duration,
                          save_path=save_paths.get("energy"))

    print("[图表] 正在绘制各类任务完成数量堆叠柱状图...")
    plot_task_type_stacked_bar(solution, satellites,
                               save_path=save_paths.get("stacked"))

    print("[图表] 正在绘制全局任务类型完成占比饼图...")
    plot_task_type_pie(solution, satellites,
                       save_path=save_paths.get("pie"))

    print("[图表] 所有统计图表已生成完毕。\n")


# ──────────────────────────────────────────────
# 公开函数 3：一键报告（文字 + 图表）
# ──────────────────────────────────────────────

def report_all(
    solution: Solution,
    satellites: List[Satellite],
    plan_duration: float = 86400,
    output_dir: Optional[str] = None
) -> None:
    """
    一键生成完整统计报告：
      1. 终端文字输出
      2. 四张统计图表（柱状图 + 饼图）

    参数：
        solution    : 优化后的 Solution 对象
        satellites  : 卫星列表
        plan_duration: 规划周期（秒），默认 86400（24小时）
        output_dir  : 图表保存目录；为 None 时弹窗显示
    """
    print_stats(solution, satellites, plan_duration)
    plot_stats(solution, satellites, plan_duration, output_dir)
