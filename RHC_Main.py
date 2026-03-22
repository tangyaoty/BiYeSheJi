"""
RHC_Main.py — 滚动时域控制（Receding Horizon Control）主入口

设计思路：
  - 全局规划周期 T = 86400 s（24 小时）
  - 规划窗口长度 H = 10800 s（3 小时）
  - 执行步长    Δ = 3600 s（1 小时）
  
每个时域步骤：
  1. 从全局时间窗中截取 [t_current, t_current + H) 范围内的窗口片段
     - 完全在范围内的窗口直接保留
     - 跨越边界的窗口截断到 [t_current, t_current + H)
  2. 筛选当前时域内可调度的任务（依赖已满足 + 时间窗有交叠）
  3. 将已锁定的前序任务作为"虚拟已完成"注入到 Solution 中
  4. 运行 MOALNS 优化当前时域
  5. 只锁定前 Δ 秒 [t_current, t_current + Δ) 内开始的任务
  6. 滑动时间轴 t_current += Δ，重复
"""

import sys
sys.path.append(r"D:\desktop\毕设\pythonProject\Sea")

import copy
import math
import random
import os
from typing import List, Dict, Tuple, Optional, Set

from Model import (
    Ship, Satellite, Task, TaskType, TimeWindow,
    ScheduledTask, Solution, ConstraintChecker
)
from 算子 import (
    DestroyHeu, RandomDestroy, ProfitDestroy, TimeWindowDestroy, ShipClusterDestroy,
    RepairHeu, GreedyProfitRepair, RegretRepair
)
from 船和任务 import generate_ships_and_tasks
from 卫星和窗口 import generate_satellites
from Main import (
    insert_task_to_window, compute_objective, compute_objectives_mo,
    compute_load_std, MOALNSOptimizer, ParetoArchive,
    print_solution_summary, plot_pareto_front, plot_moalns_history,
)


# ══════════════════════════════════════════════════════════════
#  工具函数
# ══════════════════════════════════════════════════════════════

def clip_windows_to_horizon(
    global_satellites: List[Satellite],
    horizon_start: float,
    horizon_end: float,
) -> List[Satellite]:
    """
    从全局卫星列表中截取 [horizon_start, horizon_end) 范围内的窗口片段，
    生成一组"本时域专用"的 Satellite 对象（窗口被截断/过滤）。

    规则：
      - 完全在 [horizon_start, horizon_end) 内的窗口 → 原样复制
      - 部分重叠的窗口 → 截断到 [max(ws, horizon_start), min(we, horizon_end))
      - 完全不在范围内的窗口 → 丢弃
    
    返回的卫星对象是浅拷贝（共享 scheduled_tasks 等），
    但 windows 列表和其中的 TimeWindow 对象都是新建的，
    防止截断操作污染全局数据。
    """
    horizon_satellites: List[Satellite] = []

    for g_sat in global_satellites:
        clipped_windows: List[TimeWindow] = []

        for w in g_sat.windows:
            # 窗口完全在范围之外 → 跳过
            if w.end_time <= horizon_start or w.start_time >= horizon_end:
                continue

            # 截断
            new_start = max(w.start_time, horizon_start)
            new_end   = min(w.end_time,   horizon_end)

            if new_end - new_start < 1.0:  # 太短的片段无意义（<1s）
                continue

            tw = TimeWindow(
                satellite_id=w.satellite_id,
                ship_id=w.ship_id,
                start_time=new_start,
                end_time=new_end,
                win_type=w.win_type,
            )
            clipped_windows.append(tw)

        # 创建本时域的卫星对象
        h_sat = Satellite(sat_id=g_sat.sat_id, windows=clipped_windows)
        # 复制轨道参数（保持一致）
        h_sat.sar_power_watts          = g_sat.sar_power_watts
        h_sat.orbit_period_minutes     = g_sat.orbit_period_minutes
        h_sat.max_imaging_time_per_orbit = g_sat.max_imaging_time_per_orbit
        horizon_satellites.append(h_sat)

    return horizon_satellites


def get_eligible_tasks_for_horizon(
    all_ships: List[Ship],
    horizon_start: float,
    horizon_end: float,
    committed_task_ids: Set[int],
    committed_solution: Solution,
) -> List[Task]:
    """
    筛选当前时域 [horizon_start, horizon_end) 内可参与调度的任务。

    任务入选条件（全部满足）：
      1. 任务尚未被锁定（不在 committed_task_ids 中）
      2. 任务的前序依赖要么已锁定，要么本身也在候选列表中
      3. 任务有可能在 [horizon_start, horizon_end) 内完成

    采用两轮筛选：
      第1轮：宽松筛选（仅排除已锁定 + 时间范围不可能的）
      第2轮：检查每个候选任务的未锁定前驱是否在候选集中
    """
    # ── 第1轮：宽松筛选 ──────────────────────────
    candidate_ids: Set[int] = set()
    candidates: List[Task] = []

    for ship in all_ships:
        for task in ship.tasks:
            if task.task_id in committed_task_ids:
                continue  # 已锁定

            # 计算依赖驱动的最早可开始时间
            earliest = horizon_start
            deps_possible = True
            for dep in task.dependency_list:
                if dep.task_id in committed_task_ids:
                    dep_st = committed_solution.task_id_to_scheduled.get(dep.task_id)
                    if dep_st:
                        earliest = max(earliest, dep_st.end_time)
                    else:
                        # 已在 committed_task_ids 但找不到 ScheduledTask —— 数据异常
                        deps_possible = False
                        break
                # 未锁定前驱 → 第1轮暂时允许（第2轮再收紧）

            if not deps_possible:
                continue

            # 任务必须能在 horizon_end 之前完成
            # 注意：此处 earliest 仅包含已锁定前驱的贡献；
            # 未锁定前驱的贡献在第2轮后、build_horizon_initial_solution 里计算
            if earliest + task.duration > horizon_end:
                continue

            candidates.append(task)
            candidate_ids.add(task.task_id)

    # ── 第2轮：收紧——未锁定前驱必须在候选集中 ──────
    # 迭代过滤直到稳定（每轮用新的 candidate_ids 替换旧的，再次扫描）
    changed = True
    while changed:
        changed = False
        new_candidates = []
        new_ids = set()
        for task in candidates:
            keep = True
            for dep in task.dependency_list:
                # 前驱未锁定且不在当前候选集中 → 不可能满足依赖，剔除
                if dep.task_id not in committed_task_ids and dep.task_id not in candidate_ids:
                    keep = False
                    break
            if keep:
                new_candidates.append(task)
                new_ids.add(task.task_id)
            else:
                changed = True

        candidates = new_candidates
        candidate_ids = new_ids  # ← 关键：用新集合替换，下一轮基于收紧后的集合再次检查

    return candidates


def build_horizon_initial_solution(
    eligible_tasks: List[Task],
    horizon_satellites: List[Satellite],
    committed_solution: Solution,
    horizon_start: float,
    horizon_end: float,
    committed_task_ids: Set[int],
) -> Solution:
    """
    为当前时域构造初始可行解（贪心）。
    
    已锁定任务（committed_solution 中的）不参与本次调度，
    但它们的信息（结束时间等）用于依赖检查。

    同时，已锁定任务在全局卫星上的时间占用需要反映到本时域卫星的
    occupied_intervals 中（如果时间段与本时域有交叠）。
    """
    plan_end = horizon_end  # 本时域的截止时间

    # 创建新解（包含已锁定任务的虚拟记录，供依赖检查用）
    solution = Solution()

    # 注入已锁定任务到 solution 的 task_id_to_scheduled 中
    # （只用于依赖检查，不影响本时域的 satellite_schedules）
    for tid, st in committed_solution.task_id_to_scheduled.items():
        solution.task_id_to_scheduled[tid] = st

    # 将已锁定任务标记为冻结，防止 MOALNS 破坏算子删除
    solution.frozen_task_ids = set(committed_task_ids)

    # 在本时域卫星上标记已锁定任务的窗口占用
    _mark_committed_occupations(horizon_satellites, committed_solution,
                                 horizon_start, horizon_end)

    # 三阶段贪心调度（先按类型分组，再在每组内做拓扑排序）
    # 每个阶段按 (ship_id, freq) 排序就已保证同船依赖链按正确顺序处理；
    # 但跨阶段的 IDENTIFY 依赖 SEEK、TRACK 依赖 IDENTIFY，
    # 所以先处理 SEEK 再 IDENTIFY 再 TRACK 是正确的拓扑顺序。
    for phase_type in (TaskType.SEEK, TaskType.IDENTIFY, TaskType.TRACK):
        phase_tasks = [t for t in eligible_tasks if t.task_type == phase_type]
        # 按 (ship_id, freq) 排序：同一船的任务按频次（即链序）正序排列
        phase_tasks.sort(key=lambda t: (t.ship_id, t.freq))

        for task in phase_tasks:
            # 依赖检查：所有前序依赖必须已在 solution 中（已安排或已锁定注入）
            deps_ok = all(
                dep.task_id in solution.task_id_to_scheduled
                for dep in task.dependency_list
            )
            if not deps_ok:
                continue

            # 计算最早/最晚开始时间
            earliest = horizon_start
            latest = plan_end - task.duration
            L = None

            for dep in task.dependency_list:
                dep_st = solution.task_id_to_scheduled.get(dep.task_id)
                if dep_st:
                    # 必须在前序结束之后才能开始（C3 硬约束）
                    earliest = max(earliest, dep_st.end_time)

            if task.task_type == TaskType.TRACK and task.prev_track_task:
                prev_st = solution.task_id_to_scheduled.get(
                    task.prev_track_task.task_id)
                if prev_st:
                    L = prev_st.start_time + task.min_interval
                    # 必须在前序 TRACK 结束之后开始（C1 硬约束）
                    earliest = max(earliest, prev_st.end_time)

            # earliest 不能低于规划窗口起点（防止任务被安排到窗口数据之前的虚空时间）
            earliest = max(earliest, horizon_start)
            if earliest > latest:
                continue

            task.earliest_start = earliest  # 供修复算子的 _compute_time_window 继承
            task.latest_start = latest

            # 在所有卫星中寻找最早可用窗口
            best_start = float('inf')
            best_sat_window = None

            for sat in horizon_satellites:
                candidate_windows = ConstraintChecker.filter_by_window_type(
                    task, sat.windows)

                for window in candidate_windows:
                    free_intervals = window.get_free_intervals(
                        query_start=earliest,
                        query_end=min(window.end_time, latest + task.duration)
                    )
                    for free_s, free_e in free_intervals:
                        if free_e - free_s < task.duration:
                            continue
                        proposed_start = max(free_s, earliest)
                        if proposed_start + task.duration > free_e:
                            continue
                        if proposed_start > latest:
                            continue
                        if not ConstraintChecker.check_c3_dependency(
                                task, proposed_start, solution):
                            continue
                        if not ConstraintChecker.check_c1_track_window(
                                task, proposed_start, solution):
                            continue
                        if not ConstraintChecker.check_c5_no_overlap(
                                sat, proposed_start,
                                proposed_start + task.duration):
                            continue
                        if not ConstraintChecker.check_c2_orbit_energy(
                                sat, task, proposed_start):
                            continue
                        if proposed_start < best_start:
                            best_start = proposed_start
                            best_sat_window = (sat, window)
                        break

            if best_sat_window is not None:
                sat, window = best_sat_window
                st = insert_task_to_window(
                    task, window,
                    confirmed_start=best_start, L=L)
                sat.add_scheduled_task(st)
                solution.add_task(sat.sat_id, st)

    return solution


def _mark_committed_occupations(
    horizon_satellites: List[Satellite],
    committed_solution: Solution,
    horizon_start: float,
    horizon_end: float,
):
    """
    将已锁定任务在全局卫星上的时间占用反映到本时域卫星上。
    
    如果一个已锁定任务的执行时段 [start, end) 与本时域 [horizon_start, horizon_end) 
    有交叠，则在对应卫星的所有窗口中查找匹配的窗口并标记占用。
    同时将已锁定任务加入卫星的 scheduled_tasks 中，以便 C5/C2 检查。
    """
    for sat_id, tasks in committed_solution.satellite_schedules.items():
        if sat_id >= len(horizon_satellites):
            continue
        h_sat = horizon_satellites[sat_id]

        for st in tasks:
            # 检查与本时域的时间交叠
            overlap_start = max(st.start_time, horizon_start)
            overlap_end   = min(st.end_time,   horizon_end)
            if overlap_start >= overlap_end:
                continue  # 无交叠

            # 将锁定任务加入卫星的 scheduled_tasks（供 C5 检查）
            h_sat.add_scheduled_task(st)

            # 在匹配的窗口上标记占用
            for w in h_sat.windows:
                if w.ship_id == st.demand_task.ship_id:
                    w_overlap_s = max(overlap_start, w.start_time)
                    w_overlap_e = min(overlap_end, w.end_time)
                    if w_overlap_s < w_overlap_e:
                        w.occupy(w_overlap_s, w_overlap_e)


def commit_tasks_in_execution_window(
    solution: Solution,
    execution_start: float,
    execution_end: float,
    committed_solution: Solution,
    committed_task_ids: Set[int],
    global_satellites: List[Satellite],
):
    """
    锁定执行窗口 [execution_start, execution_end) 内开始的任务。

    核心约束：只锁定那些**所有前序依赖任务均已锁定**的任务。
    这是防止 C3/C1 违反的关键：若前序任务尚未锁定，说明它可能在
    后续时域被安排到更晚的时间，届时就会出现"前序结束时间 > 后继开始时间"。

    - 将这些任务加入 committed_solution（全局已锁定解）
    - 将任务ID加入 committed_task_ids
    - 在全局卫星上标记窗口占用

    返回本次新锁定的任务数。
    """
    # 先收集本执行窗口内所有候选（按 start_time 排序，保证依赖链前驱先处理）
    candidates: List = []
    for sat_id, tasks in solution.satellite_schedules.items():
        for st in tasks:
            if st.task_id in committed_task_ids:
                continue
            if execution_start <= st.start_time < execution_end:
                candidates.append(st)

    # 按 start_time 升序排序，让时间早的（通常是前驱）先被锁定
    candidates.sort(key=lambda x: x.start_time)

    newly_committed = 0

    for st in candidates:
        task = st.demand_task

        # ── 依赖检查：所有前序任务必须已在 committed_solution 中且已结束 ──
        # 注：TRACK 任务的 prev_track_task 就是 dependency_list[0]，无需单独检查
        deps_satisfied = True
        for dep in task.dependency_list:
            if dep.task_id not in committed_task_ids:
                # 前序尚未锁定 → 不能锁定本任务，否则将来可能产生 C3/C1 违反
                deps_satisfied = False
                break
            # 前序已锁定，校验其结束时间 ≤ 本任务开始时间
            dep_st = committed_solution.task_id_to_scheduled.get(dep.task_id)
            if dep_st and dep_st.end_time > st.start_time:
                # 时间顺序错误：前序比本任务结束得更晚
                deps_satisfied = False
                break

        if not deps_satisfied:
            continue

        # ── 通过所有检查，锁定此任务 ──
        committed_task_ids.add(st.task_id)
        committed_solution.add_task(st.satellite_id, st)

        # 在全局卫星上标记占用
        g_sat = global_satellites[st.satellite_id]
        for gw in g_sat.windows:
            if (gw.ship_id == st.demand_task.ship_id
                    and gw.start_time <= st.start_time
                    and gw.end_time >= st.end_time):
                if gw.is_available(st.start_time, st.end_time):
                    gw.occupy(st.start_time, st.end_time)
                break

        # 将锁定任务加入全局卫星的 scheduled_tasks
        if not any(x.task_id == st.task_id for x in g_sat.scheduled_tasks):
            g_sat.add_scheduled_task(st)

        newly_committed += 1

    return newly_committed


# ══════════════════════════════════════════════════════════════
#  RHC 主循环
# ══════════════════════════════════════════════════════════════

class RHCController:
    """
    滚动时域控制器
    
    参数：
      total_duration:   全局规划周期（秒），默认 86400（24h）
      horizon_length:   规划窗口长度（秒），默认 10800（3h）
      execution_step:   执行步长（秒），默认 3600（1h）
      moalns_iterations: 每个时域步的 MOALNS 迭代次数
    """

    def __init__(
        self,
        time_offset: float = 86400.0,
        total_duration: float = 86400.0,
        horizon_length: float = 10800.0,
        execution_step: float = 3600.0,
        moalns_iterations: int = 2000,
        num_ships: int = 100,
        num_satellites: int = 12,
        csv_path: str = r"D:\desktop\data\全球\100艘船的航迹\ShipTraj.csv",
        random_seed: int = 42,
        output_dir: str = r"D:\desktop\毕设\pythonProject\Sea\results_rhc",
    ):
        self.time_offset = time_offset        # 规划起始时间（与窗口数据的时间基准对齐）
        self.total_duration = total_duration
        self.horizon_length = horizon_length
        self.execution_step = execution_step
        self.moalns_iterations = moalns_iterations
        self.num_ships = num_ships
        self.num_satellites = num_satellites
        self.csv_path = csv_path
        self.random_seed = random_seed
        self.output_dir = output_dir

        # 全局数据（在 run() 中初始化）
        self.all_ships: List[Ship] = []
        self.global_satellites: List[Satellite] = []
        self.all_tasks: List[Task] = []
        self.successor_map: Dict[int, List[int]] = {}

        # 已锁定的全局解
        self.committed_solution = Solution()
        self.committed_task_ids: Set[int] = set()

        # 统计
        self.step_stats: List[Dict] = []

    def run(self) -> Solution:
        """执行 RHC 滚动时域调度，返回全局最终解（committed_solution）。"""

        print("=" * 70)
        print("  滚动时域控制（RHC）启动")
        print("=" * 70)
        print(f"  全局规划周期    : {self.total_duration/3600:.1f} 小时 ({self.total_duration:.0f} s)")
        print(f"  规划窗口长度 H  : {self.horizon_length/3600:.1f} 小时 ({self.horizon_length:.0f} s)")
        print(f"  执行步长 Δ      : {self.execution_step/3600:.1f} 小时 ({self.execution_step:.0f} s)")
        print(f"  每步MOALNS迭代  : {self.moalns_iterations}")
        print("=" * 70)

        # ── 1. 初始化全局数据 ──────────────────────────────────
        print("\n[初始化] 生成船舶与任务...")
        # plan_duration 传入完整时间范围上限，使任务的 latest_start 计算正确
        self.all_ships = generate_ships_and_tasks(
            csv_path=self.csv_path,
            num_ships=self.num_ships,
            plan_duration=self.time_offset + self.total_duration,
            seed=self.random_seed,
        )

        print("[初始化] 生成卫星与全局时间窗...")
        self.global_satellites = generate_satellites(self.num_satellites)

        # 构建任务列表和后继映射
        self.all_tasks = [task for ship in self.all_ships for task in ship.tasks]
        self.successor_map = {task.task_id: [] for task in self.all_tasks}
        for task in self.all_tasks:
            for dep in task.dependency_list:
                self.successor_map[dep.task_id].append(task.task_id)

        total_tasks = len(self.all_tasks)
        print(f"[初始化] 总任务数: {total_tasks}")
        type_counts = {}
        for t in self.all_tasks:
            type_counts[t.task_type.value] = type_counts.get(t.task_type.value, 0) + 1
        for tt, cnt in type_counts.items():
            print(f"  {tt}: {cnt}")

        # ── 2. 滚动时域主循环 ─────────────────────────────────
        # t_current 从 time_offset 开始，到 time_offset+total_duration 结束
        t_current = self.time_offset
        t_end = self.time_offset + self.total_duration
        step_num = 0

        while t_current < t_end:
            step_num += 1
            horizon_start = t_current
            horizon_end = min(t_current + self.horizon_length, t_end)
            execution_end = min(t_current + self.execution_step, t_end)

            print(f"\n{'─' * 70}")
            rel_start = (t_current - self.time_offset) / 3600
            rel_end_h = (horizon_end - self.time_offset) / 3600
            rel_exec_end = (execution_end - self.time_offset) / 3600
            print(f"  RHC 步骤 {step_num}: 规划 [+{rel_start:.1f}h, +{rel_end_h:.1f}h)  "
                  f"执行 [+{rel_start:.1f}h, +{rel_exec_end:.1f}h)  "
                  f"(绝对时间 {horizon_start:.0f}s ~ {horizon_end:.0f}s)")
            print(f"  已锁定任务数: {len(self.committed_task_ids)}")
            print(f"{'─' * 70}")

            # 2a. 截取本时域的窗口
            horizon_satellites = clip_windows_to_horizon(
                self.global_satellites, horizon_start, horizon_end)

            total_windows = sum(len(s.windows) for s in horizon_satellites)
            print(f"  本时域窗口总数: {total_windows}")

            # 2b. 筛选可参与调度的任务
            eligible_tasks = get_eligible_tasks_for_horizon(
                self.all_ships, horizon_start, horizon_end,
                self.committed_task_ids, self.committed_solution)
            print(f"  本时域候选任务数: {len(eligible_tasks)}")

            if not eligible_tasks:
                print("  无可调度任务，跳过本步骤。")
                t_current += self.execution_step
                continue

            # 2c. 构造本时域初始解
            print("  构造初始解...")
            horizon_sol = build_horizon_initial_solution(
                eligible_tasks, horizon_satellites,
                self.committed_solution,
                horizon_start, horizon_end,
                self.committed_task_ids)

            # 统计本时域初始解
            horizon_scheduled = sum(
                len(tasks) for _, tasks in horizon_sol.satellite_schedules.items()
            )
            # 更精确地计算：排除从 committed 注入的任务
            new_scheduled_count = sum(
                1 for tid in horizon_sol.task_id_to_scheduled
                if tid not in self.committed_task_ids
            )
            print(f"  初始解新调度任务数: {new_scheduled_count}")
            print(f"  初始解收益: {horizon_sol.total_profit:.2f}")

            # 2d. 运行 MOALNS（如果有足够任务值得优化）
            if new_scheduled_count > 0:
                # 为本时域构建局部后继映射
                eligible_ids = {t.task_id for t in eligible_tasks}
                local_successor_map = {}
                for t in eligible_tasks:
                    local_successor_map[t.task_id] = [
                        s for s in self.successor_map.get(t.task_id, [])
                        if s in eligible_ids
                    ]
                # 已锁定任务也需要在后继映射中（因为它们可能是候选任务的前驱）
                for tid in self.committed_task_ids:
                    if tid not in local_successor_map:
                        local_successor_map[tid] = [
                            s for s in self.successor_map.get(tid, [])
                            if s in eligible_ids
                        ]

                # 收集本时域中属于已锁定任务的 ScheduledTask 列表
                # （用于 MOALNS 恢复窗口/卫星状态时保护）
                frozen_tasks_in_horizon = []
                for sat in horizon_satellites:
                    for st in sat.scheduled_tasks:
                        if st.task_id in self.committed_task_ids:
                            frozen_tasks_in_horizon.append(st)

                print("  运行 MOALNS 优化...")
                optimizer = MOALNSOptimizer(
                    satellites=horizon_satellites,
                    successor_map=local_successor_map,
                    all_ships=self.all_ships,
                    plan_duration=horizon_end,  # 绝对时间截止
                    archive_max_size=50,
                    random_seed=self.random_seed + step_num,
                    frozen_tasks=frozen_tasks_in_horizon,
                )
                archive, history = optimizer.run(
                    initial_sol=horizon_sol,
                    max_iterations=self.moalns_iterations,
                    initial_segment_size=30,
                    min_remove=2,
                    max_remove=min(10, max(2, new_scheduled_count // 3)),
                    init_temperature=30.0,
                    cooling_rate=0.997,
                    weight_decay=0.8,
                    no_improve_threshold=300,
                    max_restarts=3,
                    archive_refresh_interval=30,
                )

                # 取收益最大的解
                best_sol, best_objs = archive.best_by_obj1()
                print(f"  MOALNS 优化后收益: {-best_objs[0]:.2f}  "
                      f"负载标准差: {best_objs[1]:.2f}")
                horizon_sol = best_sol
                # 同步卫星状态
                for sat in horizon_satellites:
                    sat.scheduled_tasks = list(
                        horizon_sol.satellite_schedules.get(sat.sat_id, []))
                    sat.invalidate_cache()

            # 2e. 锁定执行窗口内的任务
            newly_committed = commit_tasks_in_execution_window(
                horizon_sol, horizon_start, execution_end,
                self.committed_solution, self.committed_task_ids,
                self.global_satellites)

            print(f"  ★ 本步新锁定任务: {newly_committed}")
            print(f"  ★ 累计锁定任务: {len(self.committed_task_ids)}/{total_tasks}")
            # 计算含奖励的完整收益（与MOALNS优化目标一致）
            from Main import compute_objective
            full_obj, raw_p, bonus = compute_objective(
                self.committed_solution, self.all_ships, self.global_satellites)
            print(f"  ★ 累计原始收益: {self.committed_solution.total_profit:.2f}  "
                  f"奖励: {bonus:.2f}  含奖励总收益: {full_obj:.2f}")

            # 统计
            self.step_stats.append({
                "step": step_num,
                "horizon_start": horizon_start,
                "horizon_end": horizon_end,
                "execution_end": execution_end,
                "eligible_tasks": len(eligible_tasks),
                "new_scheduled": new_scheduled_count,
                "newly_committed": newly_committed,
                "total_committed": len(self.committed_task_ids),
                "total_profit": self.committed_solution.total_profit,
            })

            # 2f. 滑动时间轴
            t_current += self.execution_step

        # ── 3. 完成 ──────────────────────────────────────────
        print("\n" + "=" * 70)
        print("  RHC 滚动时域调度完成！")
        print("=" * 70)
        print(f"  总步数          : {step_num}")
        print(f"  锁定任务总数    : {len(self.committed_task_ids)}/{total_tasks}")
        from Main import compute_objective
        final_obj, final_raw, final_bonus = compute_objective(
            self.committed_solution, self.all_ships, self.global_satellites)
        print(f"  原始任务收益    : {final_raw:.2f}")
        print(f"  组合/覆盖奖励   : {final_bonus:.2f}")
        print(f"  总收益（含奖励）: {final_obj:.2f}")
        coverage = len(self.committed_task_ids) / total_tasks * 100
        print(f"  任务覆盖率      : {coverage:.2f}%")

        # 按类型统计
        type_scheduled = {}
        for tid in self.committed_task_ids:
            st = self.committed_solution.task_id_to_scheduled[tid]
            tt = st.demand_task.task_type.value
            type_scheduled[tt] = type_scheduled.get(tt, 0) + 1
        for tt, cnt in type_scheduled.items():
            total_of_type = type_counts.get(tt, 0)
            print(f"  {tt}: {cnt}/{total_of_type} "
                  f"({cnt/total_of_type*100:.1f}%)" if total_of_type > 0 else f"  {tt}: {cnt}")

        print("=" * 70)

        return self.committed_solution

    def print_step_summary(self):
        """打印每一步的汇总表"""
        print("\n" + "=" * 90)
        print("  RHC 各步骤汇总")
        print("=" * 90)
        print(f"{'步骤':<6}{'规划窗口':>22}{'执行窗口':>14}"
              f"{'候选':>7}{'新调度':>7}{'新锁定':>7}{'累计锁定':>9}{'累计收益':>10}")
        print("-" * 90)
        for s in self.step_stats:
            hs = s['horizon_start'] / 3600
            he = s['horizon_end'] / 3600
            ee = s['execution_end'] / 3600
            print(f"{s['step']:<6}"
                  f"[{hs:5.1f}h, {he:5.1f}h)"
                  f"  → {ee:5.1f}h"
                  f"{s['eligible_tasks']:>7}"
                  f"{s['new_scheduled']:>7}"
                  f"{s['newly_committed']:>7}"
                  f"{s['total_committed']:>9}"
                  f"{s['total_profit']:>10.2f}")
        print("=" * 90)

    def save_results(self):
        """保存结果图表和报告"""
        os.makedirs(self.output_dir, exist_ok=True)

        # 保存步骤统计到CSV
        import csv
        csv_path = os.path.join(self.output_dir, "rhc_step_stats.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.step_stats[0].keys())
            writer.writeheader()
            writer.writerows(self.step_stats)
        print(f"步骤统计已保存至: {csv_path}")

        # 尝试生成可视化
        try:
            from visualization import visualize_solution
            from output_stats import report_all
            print("\n生成最终调度甘特图...")
            visualize_solution(
                solution=self.committed_solution,
                satellites=self.global_satellites,
                plan_duration=self.total_duration,
                output_dir=self.output_dir,
            )
            print("生成统计报告...")
            report_all(
                solution=self.committed_solution,
                satellites=self.global_satellites,
                plan_duration=self.total_duration,
                output_dir=self.output_dir,
            )
        except ImportError as e:
            print(f"可视化模块导入失败: {e}")

        # 绘制 RHC 进度曲线
        self._plot_rhc_progress()

    def _plot_rhc_progress(self):
        """绘制 RHC 各步累计收益和覆盖率变化曲线"""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            steps = [s['step'] for s in self.step_stats]
            profits = [s['total_profit'] for s in self.step_stats]
            committed = [s['total_committed'] for s in self.step_stats]
            total_tasks = len(self.all_tasks)
            coverage = [c / total_tasks * 100 for c in committed]

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

            ax1.plot(steps, profits, "o-", color="steelblue", linewidth=2, markersize=4)
            ax1.set_ylabel("Cumulative Profit", fontsize=12)
            ax1.set_title("RHC - Rolling Horizon Control Progress", fontsize=14)
            ax1.grid(True, linestyle="--", alpha=0.4)

            ax2.plot(steps, coverage, "s-", color="darkorange", linewidth=2, markersize=4)
            ax2.set_xlabel("RHC Step", fontsize=12)
            ax2.set_ylabel("Task Coverage (%)", fontsize=12)
            ax2.grid(True, linestyle="--", alpha=0.4)

            plt.tight_layout()
            path = os.path.join(self.output_dir, "rhc_progress.png")
            fig.savefig(path, dpi=150)
            print(f"RHC 进度曲线已保存至: {path}")
            plt.close(fig)
        except ImportError:
            print("matplotlib 不可用，跳过绘图。")


# ══════════════════════════════════════════════════════════════
#  验证工具
# ══════════════════════════════════════════════════════════════

def verify_rhc_solution(
    committed_solution: Solution,
    global_satellites: List[Satellite],
    all_ships: List[Ship],
) -> Tuple[bool, List[str]]:
    """
    对 RHC 最终的全局已锁定解进行完整约束验证。
    """
    violations = []
    scheduled_ids = set(committed_solution.task_id_to_scheduled.keys())

    for sat_id, tasks in committed_solution.satellite_schedules.items():
        if sat_id >= len(global_satellites):
            violations.append(f"卫星ID {sat_id} 超出范围")
            continue
        sat = global_satellites[sat_id]
        sorted_tasks = sorted(tasks, key=lambda x: x.start_time)

        for i, st in enumerate(sorted_tasks):
            task = st.demand_task

            # C3: 依赖
            for dep in task.dependency_list:
                if dep.task_id not in scheduled_ids:
                    violations.append(
                        f"任务{task.task_id}(船{task.ship_id}): "
                        f"C3违反 - 依赖{dep.task_id}未调度")
                else:
                    dep_st = committed_solution.task_id_to_scheduled[dep.task_id]
                    if dep_st.end_time > st.start_time:
                        violations.append(
                            f"任务{task.task_id}(船{task.ship_id}): "
                            f"C3违反 - 依赖{dep.task_id}结束{dep_st.end_time:.1f}"
                            f" > 开始{st.start_time:.1f}")

            # C1: TRACK前序
            if (task.task_type == TaskType.TRACK
                    and task.prev_track_task
                    and task.prev_track_task.task_id in scheduled_ids):
                prev_st = committed_solution.task_id_to_scheduled[
                    task.prev_track_task.task_id]
                if st.start_time < prev_st.end_time:
                    violations.append(
                        f"任务{task.task_id}(船{task.ship_id}): "
                        f"C1违反 - 前序{prev_st.task_id}结束"
                        f"{prev_st.end_time:.1f} > 开始{st.start_time:.1f}")

            # C5: 同卫星无重叠
            for j in range(i):
                prev = sorted_tasks[j]
                if not (st.start_time >= prev.end_time
                        or st.end_time <= prev.start_time):
                    violations.append(
                        f"卫星{sat_id}: C5违反 - "
                        f"任务{st.task_id}[{st.start_time:.1f},{st.end_time:.1f})"
                        f" 与 任务{prev.task_id}"
                        f"[{prev.start_time:.1f},{prev.end_time:.1f}) 重叠")

    return len(violations) == 0, violations


# ══════════════════════════════════════════════════════════════
#  主程序入口
# ══════════════════════════════════════════════════════════════

def run_rhc():
    """执行 RHC 滚动时域调度"""
    # 注意：窗口数据从 86400s（第24h）开始，持续到约172800s（第48h）
    # 因此规划区间为 [86400, 172800)，时长仍为 86400s（24h）
    controller = RHCController(
        time_offset=86400.0,      # 窗口数据起始时间偏移（秒）
        total_duration=86400.0,   # 规划总时长 24小时（验证用，原24h=86400.0）
        horizon_length=10800.0,   # 规划窗口 3小时
        execution_step=3600.0,    # 执行步长 1小时
        moalns_iterations=2000,    # 每步MOALNS迭代数（验证用，原2000）
        num_ships=100,
        num_satellites=12,
        csv_path=r"D:\desktop\data\全球\100艘船的航迹\ShipTraj.csv",
        random_seed=42,
        output_dir=r"D:\desktop\毕设\pythonProject\Sea\results_rhc",
    )

    # 运行 RHC
    final_solution = controller.run()

    # 打印步骤汇总
    controller.print_step_summary()

    # 验证最终解
    print("\n[验证] 对最终全局解进行约束检查...")
    ok, violations = verify_rhc_solution(
        final_solution, controller.global_satellites, controller.all_ships)
    if ok:
        print("[验证] ✓ 所有约束均满足！")
    else:
        print(f"[验证] ✗ 发现 {len(violations)} 个约束违反：")
        for v in violations[:20]:
            print(f"  - {v}")
        if len(violations) > 20:
            print(f"  ... 还有 {len(violations)-20} 个违反未显示")

    # 保存结果
    controller.save_results()

    return controller


if __name__ == "__main__":
    run_rhc()
