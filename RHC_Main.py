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

事件驱动即时重规划（Event-Driven Replanning）：
  - 在随机时刻触发突发事件（如火灾），需要执行 180 s 的紧急任务
  - 触发时三阶段决策：
    【挂起】距当前步骤结束 < 10min → 推迟到下一 RHC 步骤，收益=20
    【阶段1】快速插入：在 [trigger, trigger+10min] 内找最早空闲窗口 → 收益=20
    【阶段2】重规划原滚动周期：
        安排成功，延迟 d 对应收益 = 20 - (20-5)*d/3600（触发后 1h 线性衰减到 5）
    【阶段3】全局兜底：整个剩余规划周期搜索，只要安排了 → 收益=5
  - 突发任务的可见窗口数据来自 fixed_access_windows.txt

船突然转向事件（Ship Turn Event）处理逻辑：
  - 事件触发后，在 [trigger_time, trigger_time+10min] 内搜索该船的任意可用窗口
  - 窗口无类型区别（不按 win_type 过滤），只要该船有空闲时隙即可插入
  - 【阶段1】10min 内找到空闲窗口 → 立即插入，收益=20
  - 【推迟】10min 内无可用窗口 → 推迟到下一个 RHC 步骤起点作为最高优先级任务，收益=10
  - 后续 TRACK 任务链收益不变
"""

import sys
sys.path.append(r"D:\desktop\毕设\pythonProject\Sea")

import copy
import math
import random
import os
import re
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set

from Model import (
    Ship, Satellite, Task, TaskType, ShipType, TimeWindow,
    ScheduledTask, Solution, ConstraintChecker
)
from 算子 import (
    DestroyHeu, RandomDestroy, ProfitDestroy, TimeWindowDestroy, ShipClusterDestroy,
    LoadBalanceDestroy, IntervalDestroy, TailDestroy,
    OrbitPressureDestroy, BoundaryDestroy, ConflictNeighborhoodDestroy,
    RepairHeu, GreedyProfitRepair, RegretRepair,
    EarliestCompletionRepair, LoadAwareRepair,
    BonusAwareRepair, ExecutionFirstRepair,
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
#  突发事件与固定窗口解析
# ══════════════════════════════════════════════════════════════

def parse_emergency_windows(filepath: str) -> Dict[str, Dict[int, List[Tuple[float, float]]]]:
    """
    解析 fixed_access_windows.txt，返回每个目标对每颗卫星的可见时间窗列表。

    返回结构：
      {
        "目标名称": {
          1: [(start1, end1), (start2, end2), ...],   # SAT-01
          2: [...],                                    # SAT-02
          ...
        },
        ...
      }

    文件格式（UTF-8）：
      目标N：名称（纬度 X°，经度 Y°）
        SAT-01：
          (93270.00 - 99360.00)
          ...
        SAT-02：
          ...
    """
    result: Dict[str, Dict[int, List[Tuple[float, float]]]] = {}

    with open(filepath, encoding="utf-8") as f:
        lines = f.readlines()

    current_target: Optional[str] = None
    current_sat_id: Optional[int] = None

    target_pat = re.compile(r"^目标\d+")
    sat_pat    = re.compile(r"SAT-(\d+)")
    win_pat    = re.compile(r"\(\s*([\d.]+)\s*-\s*([\d.]+)\s*\)")

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        m_target = target_pat.match(stripped)
        if m_target:
            # 取冒号前的目标编号+名称作为键（去掉经纬度信息以缩短长度）
            # 格式：目标N：名称（纬度...）→ 取 "目标N：名称" 部分
            colon_pos = stripped.find("：")
            if colon_pos == -1:
                colon_pos = stripped.find(":")
            paren_pos = stripped.find("（")
            if paren_pos == -1:
                paren_pos = stripped.find("(")
            if paren_pos > colon_pos > 0:
                current_target = stripped[:paren_pos].strip()
            else:
                current_target = stripped
            result[current_target] = {}
            current_sat_id = None
            continue

        m_sat = sat_pat.search(stripped)
        if m_sat and current_target is not None:
            current_sat_id = int(m_sat.group(1))
            result[current_target][current_sat_id] = []
            continue

        m_win = win_pat.search(stripped)
        if m_win and current_target is not None and current_sat_id is not None:
            s = float(m_win.group(1))
            e = float(m_win.group(2))
            result[current_target][current_sat_id].append((s, e))

    return result


@dataclass
class EmergencyEvent:
    """
    固定地点突发任务事件（火灾、溢油等）。
    事件发生时通过事件触发机制（Event-Triggered）立即响应。
    """
    event_id: int
    trigger_time: float          # 触发时刻（绝对时间，秒）
    target_name: str = ""        # 目标地点名称（对应 fixed_access_windows.txt 中的键）
    duration: float = 180.0      # SEEK 任务持续时间（秒），默认 180 s
    emergency_task_id: int = -1  # 分配的任务ID（运行时赋值）
    scheduled_time: float = -1.0 # 实际安排的开始时间（运行时赋值）
    scheduled_sat: int = -1      # 实际安排的卫星（运行时赋值）
    response_delay: float = -1.0 # 响应延迟（秒）：scheduled_time - trigger_time
    actual_profit: float = 0.0   # 实际获得收益（随延迟线性衰减）
    is_handled: bool = False     # 是否已处理（找到可用窗口）
    replan_triggered: bool = False  # 是否触发了完整 MOALNS 重规划


def generate_fixed_location_events(
    emergency_windows: Dict[str, Dict[int, List[Tuple[float, float]]]],
    seed: Optional[int] = None,
    num_events: int = 10,
    t_start: float = 0.0,
    t_stop: float = 86100.0,
    start_id: int = 1,
) -> List[EmergencyEvent]:
    """
    在 [t_start, t_stop) 内均匀生成固定地点突发任务事件。

    从 emergency_windows 的所有目标名称中轮流选取，
    等分成 num_events 段，每段内随机取一个触发时刻。

    参数：
      emergency_windows: parse_emergency_windows() 返回的字典（10个目标）
      seed:        随机种子
      num_events:  生成的事件数量（默认10，对应10个目标各一个）
      t_start:     触发范围起始时刻（秒）
      t_stop:      触发范围截止时刻（秒）
      start_id:    event_id 起始值

    返回：按 trigger_time 严格升序排列的 EmergencyEvent 列表
    """
    rng = random.Random(seed)
    target_names = list(emergency_windows.keys())
    if not target_names:
        return []
    # 打乱目标顺序后轮流分配
    shuffled_targets = list(target_names)
    rng.shuffle(shuffled_targets)

    span    = t_stop - t_start
    segment = span / num_events
    events: List[EmergencyEvent] = []
    for i in range(num_events):
        seg_lo  = t_start + i * segment
        seg_hi  = t_start + (i + 1) * segment
        trigger = rng.uniform(seg_lo, seg_hi)
        tname   = shuffled_targets[i % len(shuffled_targets)]
        events.append(EmergencyEvent(
            event_id=start_id + i,
            trigger_time=trigger,
            target_name=tname,
        ))
    events.sort(key=lambda e: e.trigger_time)
    return events


# ══════════════════════════════════════════════════════════════
#  船突然转向事件
# ══════════════════════════════════════════════════════════════

@dataclass
class ShipTurnEvent:
    """
    船突然转向事件。
    发生时不重新计算轨迹（仍按原轨迹运行），但需要在原任务链中
    强制插入一个新 SEEK 任务，之后再继续原 TRACK 链。
    完成该突发 SEEK 任务收益固定为 10。
    """
    event_id: int
    trigger_time: float          # 触发时刻（绝对时间，秒）
    ship_id: int                 # 发生转向的船舶 ID
    seek_task_id: int = -1       # 插入的新 SEEK 任务 ID（运行时赋值）
    scheduled_time: float = -1.0 # 实际安排的开始时间
    scheduled_sat: int = -1      # 实际安排的卫星
    response_delay: float = -1.0 # 响应延迟（秒）
    actual_profit: float = 0.0   # 实际获得收益
    is_handled: bool = False     # 是否成功安排


def generate_ship_turn_events(
    all_ships: List['Ship'],
    seed: Optional[int] = None,
    num_events: int = 10,
    t_start: float = 0.0,
    t_stop: float = 86100.0,
    start_id: int = 1001,
) -> List[ShipTurnEvent]:
    """
    随机生成船突然转向事件。

    从所有船中随机抽取 num_events 艘，在 [t_start, t_stop) 内均匀分段
    各触发一次转向事件（每艘船最多触发一次）。

    参数：
      all_ships:   全部船舶列表
      seed:        随机种子
      num_events:  事件数量，默认 10
      t_start:     触发范围起始时刻（秒）
      t_stop:      触发范围截止时刻（秒）
      start_id:    event_id 起始值（与 EmergencyEvent 错开）

    返回：按 trigger_time 严格升序排列的 ShipTurnEvent 列表
    """
    rng = random.Random(seed)
    ship_pool = list(all_ships)
    rng.shuffle(ship_pool)
    # 每艘船最多一次，取前 num_events 艘
    chosen_ships = ship_pool[:num_events]

    span    = t_stop - t_start
    segment = span / num_events
    events: List[ShipTurnEvent] = []
    for i, ship in enumerate(chosen_ships):
        seg_lo  = t_start + i * segment
        seg_hi  = t_start + (i + 1) * segment
        trigger = rng.uniform(seg_lo, seg_hi)
        events.append(ShipTurnEvent(
            event_id=start_id + i,
            trigger_time=trigger,
            ship_id=ship.ship_id,
        ))
    events.sort(key=lambda e: e.trigger_time)
    return events


# ══════════════════════════════════════════════════════════════
#  RHC 主循环
# ══════════════════════════════════════════════════════════════

class RHCController:
    """
    滚动时域控制器（含事件触发即时重规划）

    参数：
      total_duration:   全局规划周期（秒），默认 86400（24h）
      horizon_length:   规划窗口长度（秒），默认 10800（3h）
      execution_step:   执行步长（秒），默认 3600（1h）
      moalns_iterations: 每个时域步的 MOALNS 迭代次数
      emergency_windows_file: fixed_access_windows.txt 的路径
      num_emergency_events: 固定地点突发事件数量，默认 10
    """

    def __init__(
        self,
        time_offset: float = 0.0,
        total_duration: float = 86400.0,
        horizon_length: float = 10800.0,
        execution_step: float = 3600.0,
        moalns_iterations: int = 2000,
        num_ships: int = 100,
        num_satellites: int = 12,
        csv_path: str = r"D:\desktop\data\全球\100艘船的航迹\ShipTraj.csv",
        random_seed: int = 42,
        output_dir: str = r"D:\desktop\毕设\pythonProject\Sea\results_rhc",
        emergency_windows_file: str = r"D:\desktop\data\fixed_access_windows.txt",
        num_emergency_events: int = 10,
        num_ship_turn_events: int = 10,
        destroy_cls=None,
        repair_cls=None,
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
        # 算子测试模式：若不为 None 则仅使用该一对算子
        self.destroy_cls = destroy_cls
        self.repair_cls  = repair_cls

        # 事件驱动重规划参数
        self.emergency_windows_file = emergency_windows_file
        self.num_emergency_events = num_emergency_events
        self.num_ship_turn_events = num_ship_turn_events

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
        # 突发事件统计
        self.emergency_events: List[EmergencyEvent] = []
        # 船转向事件统计
        self.ship_turn_events: List[ShipTurnEvent] = []
        # 用于分配唯一任务ID（从负数避开与正常任务冲突）
        self._next_emergency_task_id: int = -10000

        # 全局算子统计（跨所有 RHC 步骤累计）
        # 名称列表在第一次 MOALNS 后初始化
        self._op_destroy_names: List[str] = []
        self._op_repair_names:  List[str] = []
        self._op_destroy_calls:  List[int]   = []
        self._op_destroy_scores: List[float] = []
        self._op_repair_calls:   List[int]   = []
        self._op_repair_scores:  List[float] = []
        # 权重历史：每段 {iter_global, d_weights, r_weights}
        self._weight_history_global: List[Dict] = []
        self._weight_history_iter_offset: int = 0   # 各步迭代偏移量

    def run(self) -> Solution:
        """执行 RHC 滚动时域调度，返回全局最终解（committed_solution）。"""

        print("=" * 70)
        print("  滚动时域控制（RHC）启动")
        print("=" * 70)
        print(f"  全局规划周期    : {self.total_duration/3600:.1f} 小时 ({self.total_duration:.0f} s)")
        print(f"  规划窗口长度 H  : {self.horizon_length/3600:.1f} 小时 ({self.horizon_length:.0f} s)")
        print(f"  执行步长 Δ      : {self.execution_step/3600:.1f} 小时 ({self.execution_step:.0f} s)")
        print(f"  每步MOALNS迭代  : {self.moalns_iterations}")
        print(f"  突发事件数量    : 固定地点 {self.num_emergency_events} 个，船转向 {self.num_ship_turn_events} 个")
        print(f"  事件响应模式    : 事件触发（Event-Triggered），监听线程实时检测")
        print(f"  收益规则        : 固定地点阶段1(10min内)=20；阶段2(重规划,1h衰减20→5)；阶段3(兜底)=5")
        print(f"                    船转向阶段1(10min内)=20；推迟到下一步=10（原TRACK链收益不变）")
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

        # ── 1b. 解析固定地点窗口 & 生成双类型突发事件（共20个） ─────────
        emergency_windows: Dict = {}
        pending_events: List[EmergencyEvent] = []
        if self.num_emergency_events > 0:
            # 1) 解析固定地点窗口文件
            try:
                emergency_windows = parse_emergency_windows(self.emergency_windows_file)
                print(f"\n[初始化] 解析固定地点窗口文件: {len(emergency_windows)} 个目标")
            except Exception as ex:
                print(f"\n[初始化] 警告: 无法解析固定地点窗口文件: {ex}")
                emergency_windows = {}

            # 2) 生成固定地点突发事件（仅固定地点类型）
            pending_events = generate_fixed_location_events(
                emergency_windows=emergency_windows,
                seed=self.random_seed + 1111,
                num_events=self.num_emergency_events,
                t_start=0.0,
                t_stop=21600.0,
                start_id=1,
            )

            print(f"[初始化] 固定地点突发事件共 {len(pending_events)} 个"
                  f"，均匀分布在 0s~21600s:")
            for ev in pending_events:
                rel_t = (ev.trigger_time - self.time_offset) / 3600
                print(f"  事件#{ev.event_id:02d} +{rel_t:.2f}h"
                      f" ({ev.trigger_time:.1f}s) → {ev.target_name}")
            self.emergency_events = list(pending_events)

        # ── 1c. 生成船突然转向事件 ──────────────────────────────
        ship_turn_pending: List[ShipTurnEvent] = []
        if self.num_ship_turn_events > 0:
            ship_turn_pending = generate_ship_turn_events(
                all_ships=self.all_ships,
                seed=self.random_seed + 2222,
                num_events=self.num_ship_turn_events,
                t_start=0.0,
                t_stop=21600.0,
                start_id=1001,
            )
            print(f"\n[初始化] 船突然转向事件共 {len(ship_turn_pending)} 个"
                  f"，均匀分布在 0s~21600s:")
            for ev in ship_turn_pending:
                rel_t = (ev.trigger_time - self.time_offset) / 3600
                print(f"  转向事件#{ev.event_id:04d} +{rel_t:.2f}h"
                      f" ({ev.trigger_time:.1f}s) → 船{ev.ship_id}")
            self.ship_turn_events = list(ship_turn_pending)

        # ── 2. 滚动时域主循环（事件触发机制） ──────────────────
        # 在每步推进前同步检查是否有突发事件落入 [prev_t, t_current] 内
        t_current = self.time_offset
        t_end = self.time_offset + self.total_duration
        step_num = 0

        # 事件队列：合并固定地点突发事件 + 船转向事件，按 trigger_time 升序
        # 使用 (trigger_time, event_type, event_obj) 三元组统一排序
        #   event_type: "emergency" 或 "ship_turn"
        combined_queue: List[Tuple[float, str, object]] = []
        for ev in pending_events:
            combined_queue.append((ev.trigger_time, "emergency", ev))
        for ev in ship_turn_pending:
            combined_queue.append((ev.trigger_time, "ship_turn", ev))
        combined_queue.sort(key=lambda x: x[0])

        while t_current < t_end:

            # ── 2.0 事件触发检查（同步，无线程）─────────────────
            # 检查队列头部是否有事件触发时刻 ≤ 当前仿真时刻
            while combined_queue and combined_queue[0][0] <= t_current:
                trig_time, ev_type, triggered_event = combined_queue.pop(0)
                step_num += 1
                if ev_type == "emergency":
                    result = self._handle_emergency_event(
                        triggered_event, t_current, t_end,
                        emergency_windows, step_num, total_tasks, type_counts,
                        combined_queue
                    )
                else:  # "ship_turn"
                    result = self._handle_ship_turn_event(
                        triggered_event, t_current, t_end,
                        step_num, total_tasks, type_counts,
                        combined_queue,
                    )
                if result < 0:   # -1.0 表示挂起，回滚 step_num
                    step_num -= 1
                else:
                    t_current = result
                # 处理完后再检查队列头，可能有多个事件堆积
            if t_current >= t_end:
                break

            # ── 正常滚动时域步骤 ──────────────────────────────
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
                    destroy_cls=self.destroy_cls,
                    repair_cls=self.repair_cls,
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

                # 将本步算子统计并入全局容器
                self._merge_operator_stats(history, tag="normal")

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
                "step_type": "normal",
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

        # ── 3. 完成 ────────────────────────────────────────────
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

        # 突发事件汇总
        if self.emergency_events:
            n_ok       = sum(1 for e in self.emergency_events if e.is_handled)
            n_replan   = sum(1 for e in self.emergency_events if e.replan_triggered)
            print(f"\n  固定地点突发事件汇总 ({len(self.emergency_events)} 个，成功安排 {n_ok} 个，"
                  f"其中触发完整重规划 {n_replan} 个):")
            for ev in self.emergency_events:
                rel_trigger = (ev.trigger_time - self.time_offset) / 3600
                if ev.is_handled:
                    rel_sched = (ev.scheduled_time - self.time_offset) / 3600
                    delay_min = ev.response_delay / 60
                    replan_tag = " [重规划]" if ev.replan_triggered else ""
                    print(f"    事件#{ev.event_id:02d} {ev.target_name} "
                          f"触发+{rel_trigger:.2f}h → "
                          f"SAT-{ev.scheduled_sat+1:02d} +{rel_sched:.3f}h "
                          f"延迟={delay_min:.1f}min 收益={ev.actual_profit:.1f}{replan_tag}")
                else:
                    print(f"    事件#{ev.event_id:02d} {ev.target_name} "
                          f"触发+{rel_trigger:.2f}h → ✗ 30min 内无可用窗口，且重规划未能安排")

        # 船转向事件汇总
        if self.ship_turn_events:
            n_turn_ok = sum(1 for e in self.ship_turn_events if e.is_handled)
            n_deferred = sum(1 for e in self.ship_turn_events if getattr(e, '_deferred', False))
            print(f"\n  船突然转向事件汇总 ({len(self.ship_turn_events)} 个，"
                  f"成功安排突发 SEEK {n_turn_ok} 个，其中 {n_deferred} 个经推迟处理):")
            print(f"  收益规则：10min内插入=20；推迟到下一步=10；最终失败=0")
            for ev in self.ship_turn_events:
                orig_trigger = getattr(ev, '_original_trigger', ev.trigger_time)
                rel_trigger = (orig_trigger - self.time_offset) / 3600
                deferred_tag = "（已推迟）" if getattr(ev, '_deferred', False) else ""
                if ev.is_handled:
                    rel_sched = (ev.scheduled_time - self.time_offset) / 3600
                    delay_min = ev.response_delay / 60
                    print(f"    转向事件#{ev.event_id:04d} 船{ev.ship_id} "
                          f"触发+{rel_trigger:.2f}h{deferred_tag} → "
                          f"SAT-{ev.scheduled_sat+1:02d} +{rel_sched:.3f}h "
                          f"延迟={delay_min:.1f}min 收益={ev.actual_profit:.1f}")
                else:
                    print(f"    转向事件#{ev.event_id:04d} 船{ev.ship_id} "
                          f"触发+{rel_trigger:.2f}h → ✗ 未找到可用窗口（任务未安排）")

        print("=" * 70)

        # ── 全局算子汇报 ────────────────────────────────────
        if self._op_destroy_names:
            print("\n" + "─" * 75)
            print("  全局算子打分汇报（所有 RHC 步骤累计）")
            print("─" * 75)
            print(f"  {'算子名称':<28} {'调用次数':>8} {'总得分':>10} {'平均得分':>10} {'最终权重':>10}")
            print(f"  {'─'*28} {'─'*8} {'─'*10} {'─'*10} {'─'*10}")
            for i, name in enumerate(self._op_destroy_names):
                calls  = self._op_destroy_calls[i]
                total_s = self._op_destroy_scores[i]
                avg_s  = total_s / calls if calls > 0 else 0.0
                # 最终权重取最后一次历史记录
                final_dw = self._weight_history_global[-1]["d_weights"][i] if self._weight_history_global else 0.0
                print(f"  [破坏] {name:<22} {calls:>8d} {total_s:>10.2f} {avg_s:>10.4f} {final_dw:>10.4f}")
            for i, name in enumerate(self._op_repair_names):
                calls  = self._op_repair_calls[i]
                total_s = self._op_repair_scores[i]
                avg_s  = total_s / calls if calls > 0 else 0.0
                final_rw = self._weight_history_global[-1]["r_weights"][i] if self._weight_history_global else 0.0
                print(f"  [修复] {name:<22} {calls:>8d} {total_s:>10.2f} {avg_s:>10.4f} {final_rw:>10.4f}")
            print("─" * 75)

        return self.committed_solution

    def _handle_emergency_event(
        self,
        event: EmergencyEvent,
        t_current: float,
        t_end: float,
        emergency_windows: Dict,
        step_num: int,
        total_tasks: int,
        type_counts: Dict,
        event_queue: List,
    ) -> float:
        """
        事件触发模式处理固定地点突发任务。

        三阶段决策逻辑：

          【挂起】距当前 RHC 执行步骤边界不足 10min：
            将触发时刻推迟到下一个 RHC 步骤起点，由该步骤以最高优先级处理。
            只要成功安排，收益固定为 20。

          【阶段1】快速插入（距步骤边界 ≥ 10min）：
            在 [trigger_time, trigger_time + 10min] 内查找最早可用窗口。
            找到则立即锁定，收益 = 20。不修改任何已有锁定任务。

          【阶段2】重规划原滚动周期（阶段1失败）：
            以 [t_current, t_current + horizon_length) 为窗口重新规划，
            突发任务具有最高优先级。
            - 若安排在 [trigger_time, next_exec_end]（即本执行步长内）：收益 20（满）
            - 若安排在 (next_exec_end, replan_horizon_end]：
                收益在 [trigger_time, trigger_time + 3600s] 内线性从 20 衰减到 5
            - 超出 replan_horizon_end 但在本步骤结束前仍未安排 → 进入阶段3

          【阶段3】全局兜底（阶段2仍失败）：
            突发任务作为无前后序最高优先级任务，
            在整个剩余规划周期内继续搜索最早可用窗口。
            只要安排了，收益固定为 5。

        返回：新的 t_current
        """
        trigger_time = event.trigger_time

        # ── 计算关键时间边界 ──────────────────────────────────────
        step_exec_end = min(t_current + self.execution_step, t_end)   # 当前执行步骤终点
        time_to_step_end = step_exec_end - trigger_time               # 距步骤边界时长

        # 阶段1快速插入窗口：trigger ~ trigger+10min
        phase1_window_end = min(trigger_time + 600.0, t_end)

        # 阶段2重规划窗口：当前 RHC 步骤的完整规划窗口
        replan_horizon_end = min(t_current + self.horizon_length, t_end)
        replan_exec_end    = step_exec_end

        # 阶段2收益衰减参考：trigger_time 起 3600s 内从 20 线性衰减到 5
        PHASE2_DECAY_DURATION = 3600.0   # 1 小时内线性衰减
        PHASE2_PROFIT_MAX     = 20.0
        PHASE2_PROFIT_MIN     = 5.0

        rel_t = (trigger_time - self.time_offset) / 3600
        print(f"\n{'★' * 70}")
        print(f"  ★ 固定地点突发事件！事件#{event.event_id}: {event.target_name}")
        print(f"  ★ 触发时刻: +{rel_t:.3f}h ({trigger_time:.1f}s)")
        print(f"  ★ 当前步骤: [{(t_current-self.time_offset)/3600:.2f}h, "
              f"{(step_exec_end-self.time_offset)/3600:.2f}h)  "
              f"距步骤结束: {time_to_step_end/60:.1f}min")
        print(f"{'★' * 70}")

        # ── 构建突发 SEEK 任务（虚拟船对象，负ID）────────────────
        em_task_id = self._next_emergency_task_id
        self._next_emergency_task_id -= 1
        virtual_ship = Ship(
            ship_id=em_task_id,
            ship_type=ShipType.TYPE_A,
            latitude=0.0,
            longitude=0.0,
        )
        em_task = Task(
            task_id=em_task_id,
            freq=0,
            ship=virtual_ship,
            duration=event.duration,
            min_interval=0.0,
            task_type=TaskType.SEEK,
            dependency_list=[],
        )

        # ── 挂起：距步骤边界不足 10min ───────────────────────────
        if time_to_step_end < 600.0:
            print(f"  [挂起] 距步骤结束仅 {time_to_step_end/60:.1f}min（< 10min），"
                  f"挂起到下一 RHC 步骤以最高收益=20 处理")
            # 将触发时刻推迟到下一步骤起点（由该步骤以阶段1重新尝试）
            event.trigger_time  = step_exec_end
            event.actual_profit = 20.0
            event_queue.insert(0, (step_exec_end, "emergency", event))
            print(f"  ★ 事件#{event.event_id} 将在 "
                  f"+{(step_exec_end-self.time_offset)/3600:.2f}h 步骤开始时处理")
            print(f"{'★' * 70}")
            return -1.0   # 挂起标记：不推进时钟

        # ── 阶段1：trigger+10min 内快速插入 ─────────────────────
        print(f"\n  [阶段1] 尝试在 trigger+10min 内快速插入 "
              f"[{trigger_time:.0f}s, {phase1_window_end:.0f}s]...")

        em_task.earliest_start = trigger_time
        em_task.latest_start   = phase1_window_end - event.duration

        em_st = self._try_insert_fixed_location(
            event=event,
            em_task=em_task,
            trigger_time=trigger_time,
            window_end=phase1_window_end,
            emergency_windows=emergency_windows,
        )

        if em_st is not None:
            # 阶段1成功：收益固定为 20
            em_st.profit   = 20.0
            em_task.profit = 20.0
            event.emergency_task_id = em_st.task_id
            event.scheduled_time    = em_st.start_time
            event.scheduled_sat     = em_st.satellite_id
            event.response_delay    = em_st.start_time - trigger_time
            event.actual_profit     = 20.0
            event.is_handled        = True
            event.replan_triggered  = False

            rel_sched = (em_st.start_time - self.time_offset) / 3600
            print(f"  ★ [阶段1成功] SAT-{em_st.satellite_id+1:02d} "
                  f"[{em_st.start_time:.0f}s, {em_st.end_time:.0f}s] "
                  f"+{rel_sched:.3f}h  延迟={event.response_delay/60:.1f}min  "
                  f"收益=20.0")
            print(f"  ★ 不修改已有锁定任务，继续正常 RHC 步骤")
            print(f"{'★' * 70}")

            self.step_stats.append({
                "step": step_num,
                "step_type": f"emergency#{event.event_id}(快速插入)",
                "horizon_start": trigger_time,
                "horizon_end": phase1_window_end,
                "execution_end": t_current,
                "eligible_tasks": 0,
                "new_scheduled": 1,
                "newly_committed": 1,
                "total_committed": len(self.committed_task_ids),
                "total_profit": self.committed_solution.total_profit,
            })
            return t_current   # t_current 不变，正常 RHC 步骤继续

        # ── 阶段2：重新规划原滚动周期 ───────────────────────────
        print(f"  [阶段1失败] trigger+10min 内无可用窗口！")
        print(f"\n  [阶段2] 对原滚动周期 "
              f"[+{(t_current-self.time_offset)/3600:.2f}h, "
              f"+{(replan_horizon_end-self.time_offset)/3600:.1f}h) 重新规划，"
              f"突发任务最高优先级...")
        event.replan_triggered = True

        newly_committed = 0   # 统计本次重规划新锁定数量（提前初始化）
        replan_eligible = []  # 提前初始化防止阶段3引用错误

        # 解锁 [trigger_time, replan_exec_end) 内尚未物理执行的任务
        tasks_to_uncommit = [
            tid for tid, st in self.committed_solution.task_id_to_scheduled.items()
            if st.start_time >= trigger_time and st.start_time < replan_exec_end
        ]
        for tid in tasks_to_uncommit:
            self.committed_task_ids.discard(tid)
            self.committed_solution.task_id_to_scheduled.pop(tid, None)
            for sat_id_key in list(self.committed_solution.satellite_schedules.keys()):
                self.committed_solution.satellite_schedules[sat_id_key] = [
                    st for st in self.committed_solution.satellite_schedules[sat_id_key]
                    if st.task_id != tid
                ]
            for g_sat in self.global_satellites:
                old_len = len(g_sat.scheduled_tasks)
                g_sat.scheduled_tasks = [
                    st for st in g_sat.scheduled_tasks if st.task_id != tid
                ]
                if len(g_sat.scheduled_tasks) < old_len:
                    g_sat.invalidate_cache()
        print(f"  解锁 {len(tasks_to_uncommit)} 个未开始任务（trigger_time 之后）")

        # 突发任务时间范围：从 trigger_time 到 replan_horizon_end，给予最高优先级
        em_task.earliest_start = trigger_time
        em_task.latest_start   = replan_horizon_end - event.duration
        em_task.profit         = PHASE2_PROFIT_MAX   # 初始收益设为最高

        replan_sats = clip_windows_to_horizon(
            self.global_satellites, trigger_time, replan_horizon_end)
        replan_eligible = get_eligible_tasks_for_horizon(
            self.all_ships, trigger_time, replan_horizon_end,
            self.committed_task_ids, self.committed_solution)

        replan_eligible.append(em_task)
        self.successor_map[em_task_id] = []
        print(f"  重规划候选任务数: {len(replan_eligible)}（含突发 SEEK）")

        phase2_success = False
        replan_new_count = 0

        if replan_eligible:
            replan_init_sol = build_horizon_initial_solution(
                replan_eligible, replan_sats,
                self.committed_solution,
                trigger_time, replan_horizon_end,
                self.committed_task_ids)
            replan_new_count = sum(
                1 for tid in replan_init_sol.task_id_to_scheduled
                if tid not in self.committed_task_ids
            )

            if replan_new_count > 0:
                replan_eligible_ids = {t.task_id for t in replan_eligible}
                replan_succ_map = {}
                for t in replan_eligible:
                    replan_succ_map[t.task_id] = [
                        s for s in self.successor_map.get(t.task_id, [])
                        if s in replan_eligible_ids
                    ]
                for tid in self.committed_task_ids:
                    if tid not in replan_succ_map:
                        replan_succ_map[tid] = [
                            s for s in self.successor_map.get(tid, [])
                            if s in replan_eligible_ids
                        ]
                frozen = [st for sat in replan_sats
                          for st in sat.scheduled_tasks
                          if st.task_id in self.committed_task_ids]

                print("  运行紧急 MOALNS 优化（突发任务带入初始解）...")
                replan_optimizer = MOALNSOptimizer(
                    satellites=replan_sats,
                    successor_map=replan_succ_map,
                    all_ships=self.all_ships,
                    plan_duration=replan_horizon_end,
                    archive_max_size=30,
                    random_seed=self.random_seed + step_num + 9999,
                    frozen_tasks=frozen,
                    destroy_cls=self.destroy_cls,
                    repair_cls=self.repair_cls,
                )
                replan_archive, replan_history = replan_optimizer.run(
                    initial_sol=replan_init_sol,
                    max_iterations=max(500, self.moalns_iterations // 3),
                    initial_segment_size=20,
                    min_remove=2,
                    max_remove=min(8, max(2, replan_new_count // 3)),
                    init_temperature=30.0,
                    cooling_rate=0.997,
                    weight_decay=0.8,
                    no_improve_threshold=200,
                    max_restarts=2,
                    archive_refresh_interval=20,
                )
                # 将重规划算子统计并入全局容器
                self._merge_operator_stats(replan_history, tag="replan")
                best_replan_sol, best_obj = replan_archive.best_by_obj1()
                print(f"  重规划 MOALNS 完成，收益: {-best_obj[0]:.2f}")
                replan_init_sol = best_replan_sol
                for sat in replan_sats:
                    sat.scheduled_tasks = list(
                        replan_init_sol.satellite_schedules.get(sat.sat_id, []))
                    sat.invalidate_cache()

            # 锁定执行窗口内任务
            newly_committed = commit_tasks_in_execution_window(
                replan_init_sol, trigger_time, replan_exec_end,
                self.committed_solution, self.committed_task_ids,
                self.global_satellites)
            print(f"  ★ 重规划后新锁定任务: {newly_committed}")

            # 检查突发任务是否在重规划中成功安排
            if em_task_id in self.committed_solution.task_id_to_scheduled:
                em_st_p2 = self.committed_solution.task_id_to_scheduled[em_task_id]
                delay = em_st_p2.start_time - trigger_time
                # 收益：trigger ~ trigger+3600s 内线性从 20 衰减到 5
                if delay <= 0.0:
                    profit = PHASE2_PROFIT_MAX
                elif delay < PHASE2_DECAY_DURATION:
                    ratio  = delay / PHASE2_DECAY_DURATION
                    profit = PHASE2_PROFIT_MAX - (PHASE2_PROFIT_MAX - PHASE2_PROFIT_MIN) * ratio
                else:
                    profit = PHASE2_PROFIT_MIN
                em_st_p2.profit  = profit
                em_task.profit   = profit

                event.emergency_task_id = em_task_id
                event.scheduled_time    = em_st_p2.start_time
                event.scheduled_sat     = em_st_p2.satellite_id
                event.response_delay    = delay
                event.actual_profit     = profit
                event.is_handled        = True
                phase2_success          = True

                rel_sched = (em_st_p2.start_time - self.time_offset) / 3600
                print(f"  ★ [阶段2成功] SAT-{em_st_p2.satellite_id+1:02d} "
                      f"+{rel_sched:.3f}h  延迟={delay/60:.1f}min  收益={profit:.1f}")
            else:
                print(f"  [阶段2未安排] 重规划范围内仍无可用窗口，进入阶段3全局兜底...")
        else:
            print("  重规划时域内无候选任务，直接进入阶段3。")
            newly_committed = 0

        if not phase2_success:
            # ── 阶段3：全局兜底，收益固定为 5 ──────────────────
            print(f"\n  [阶段3] 全局兜底搜索：在剩余规划周期内安排突发任务（收益=5）...")
            # 搜索范围扩展到整个剩余规划周期（replan_horizon_end ~ t_end）
            fallback_window_end = t_end
            em_task.earliest_start = replan_horizon_end   # 从重规划窗口之后开始搜索
            em_task.latest_start   = fallback_window_end - event.duration
            em_task.profit         = PHASE2_PROFIT_MIN    # 收益设为最低值 5

            fallback_st = self._try_insert_fixed_location(
                event=event,
                em_task=em_task,
                trigger_time=replan_horizon_end,   # 从重规划结束处往后找
                window_end=fallback_window_end,
                emergency_windows=emergency_windows,
            )

            if fallback_st is not None:
                fallback_st.profit  = PHASE2_PROFIT_MIN
                em_task.profit      = PHASE2_PROFIT_MIN
                delay = fallback_st.start_time - trigger_time
                event.emergency_task_id = em_task_id
                event.scheduled_time    = fallback_st.start_time
                event.scheduled_sat     = fallback_st.satellite_id
                event.response_delay    = delay
                event.actual_profit     = PHASE2_PROFIT_MIN
                event.is_handled        = True
                rel_sched = (fallback_st.start_time - self.time_offset) / 3600
                print(f"  ★ [阶段3成功] SAT-{fallback_st.satellite_id+1:02d} "
                      f"+{rel_sched:.3f}h  延迟={delay/60:.1f}min  收益={PHASE2_PROFIT_MIN:.1f}")
            else:
                print(f"  ★ [阶段3失败] 整个剩余周期内无可用窗口，突发任务未能安排")
                event.is_handled = False

        from Main import compute_objective
        full_obj, raw_p, bonus = compute_objective(
            self.committed_solution, self.all_ships, self.global_satellites)
        print(f"  ★ 累计锁定任务: {len(self.committed_task_ids)}/{total_tasks}")
        print(f"  ★ 累计收益: {self.committed_solution.total_profit:.2f}  "
              f"含奖励: {full_obj:.2f}")

        self.step_stats.append({
            "step": step_num,
            "step_type": f"emergency#{event.event_id}(重规划)",
            "horizon_start": trigger_time,
            "horizon_end": replan_horizon_end,
            "execution_end": replan_exec_end,
            "eligible_tasks": len(replan_eligible) if replan_eligible else 0,
            "new_scheduled": replan_new_count,
            "newly_committed": newly_committed,
            "total_committed": len(self.committed_task_ids),
            "total_profit": self.committed_solution.total_profit,
        })
        print(f"{'★' * 70}")
        return replan_exec_end

    def _handle_ship_turn_event(
        self,
        event: ShipTurnEvent,
        t_current: float,
        t_end: float,
        step_num: int,
        total_tasks: int,
        type_counts: Dict,
        event_queue: List,
    ) -> float:
        """
        处理船突然转向事件。

        逻辑：
          - 不重新计算轨迹，仍按原轨迹的可见时间窗调度
          - 窗口无类型区别，在触发后 10min 内搜索该船的任意可用窗口

          【阶段1】trigger_time + 10min 内快速插入：
            找到空闲时隙 → 立即锁定，收益=20。

          【推迟】10min 内无可用窗口：
            将此 SEEK 任务推迟到下一个 RHC 步骤起点，以最高优先级（profit=10）
            重新进入事件队列，由下一步正常 RHC 窗口插入流程处理。

          插入成功后继续原有 TRACK 任务链（收益不变）。

        返回：
          t_current     ── 不推进时钟，继续正常 RHC 步骤
          -1.0          ── 推迟标记（与 emergency 挂起对齐，回滚 step_num）
        """
        trigger_time = event.trigger_time
        rel_t = (trigger_time - self.time_offset) / 3600

        # 当前执行步骤终点
        step_exec_end = min(t_current + self.execution_step, t_end)

        print(f"\n{'◆' * 70}")
        print(f"  ◆ 船突然转向事件！事件#{event.event_id}: 船{event.ship_id}")
        print(f"  ◆ 触发时刻: +{rel_t:.3f}h ({trigger_time:.1f}s)")
        print(f"  ◆ 说明：在触发后 10min 内搜索可用窗口插入 SEEK 任务")
        print(f"  ◆ 阶段1成功=收益20；10min内无窗口则推迟到下一RHC步骤=收益10")
        print(f"{'◆' * 70}")

        SEEK_DURATION = 60.0   # 与正常 SEEK 时长一致

        # ── 判断是否为推迟后重触发 ─────────────────────────────
        is_deferred = getattr(event, '_deferred', False)

        if is_deferred:
            # 推迟后重触发：复用已保存的任务，搜索范围扩展到完整 horizon
            turn_seek_task = event._deferred_task
            turn_task_id   = turn_seek_task.task_id
            search_end = min(trigger_time + self.horizon_length, t_end)
            turn_seek_task.profit          = 10.0
            turn_seek_task.earliest_start  = trigger_time
            turn_seek_task.latest_start    = search_end - SEEK_DURATION
            print(f"  ◆ [推迟后处理] 搜索范围扩展至完整 horizon "
                  f"[{trigger_time:.0f}s, {search_end:.0f}s]，目标收益=10")
        else:
            # 首次触发：仅搜索 trigger + 10min，尝试收益=20 的快速插入
            search_end = min(trigger_time + 600.0, t_end)
            # 构建突发 SEEK 任务（关联到目标船，负 task_id）
            turn_task_id = self._next_emergency_task_id
            self._next_emergency_task_id -= 1

            # 找到对应的船对象
            target_ship = next(
                (s for s in self.all_ships if s.ship_id == event.ship_id), None)
            if target_ship is None:
                print(f"  ◆ [错误] 找不到船ID={event.ship_id}，跳过")
                event.is_handled = False
                return t_current

            turn_seek_task = Task(
                task_id=turn_task_id,
                freq=0,
                ship=target_ship,
                duration=SEEK_DURATION,
                min_interval=0.0,
                task_type=TaskType.SEEK,
                dependency_list=[],
            )
            turn_seek_task.profit_scale    = 1.0
            turn_seek_task.profit          = 20.0
            turn_seek_task.earliest_start  = trigger_time
            turn_seek_task.latest_start    = search_end - SEEK_DURATION

        phase1_end = search_end   # 统一变量名，供后续逻辑引用

        # ── 搜索可用窗口 ────────────────────────────────────────
        if is_deferred:
            print(f"  ◆ [推迟搜索] [{trigger_time:.0f}s, {search_end:.0f}s]...")
        else:
            print(f"  ◆ [阶段1] 搜索 [{trigger_time:.0f}s, {phase1_end:.0f}s]"
                  f"（触发后 {(phase1_end-trigger_time)/60:.0f}min）...")

        best_start  = float("inf")
        best_sat_id = -1
        best_window = None

        for g_sat in self.global_satellites:
            # 不过滤 win_type，搜索该船的所有窗口
            cand_wins = [w for w in g_sat.windows
                         if w.ship_id == event.ship_id
                         and w.end_time > trigger_time
                         and w.start_time < phase1_end]
            for w in cand_wins:
                for free_s, free_e in w.get_free_intervals(trigger_time, phase1_end):
                    if free_e - free_s < SEEK_DURATION:
                        continue
                    cand_start = max(free_s, trigger_time)
                    if cand_start + SEEK_DURATION > free_e or cand_start > phase1_end - SEEK_DURATION:
                        continue
                    # C5：确认卫星无时间重叠
                    if not ConstraintChecker.check_c5_no_overlap(
                            g_sat, cand_start, cand_start + SEEK_DURATION):
                        continue
                    # C2：能耗检查
                    if not ConstraintChecker.check_c2_orbit_energy(
                            g_sat, turn_seek_task, cand_start):
                        continue
                    if cand_start < best_start:
                        best_start  = cand_start
                        best_sat_id = g_sat.sat_id
                        best_window = w

        # ── 插入成功：收益根据是否推迟决定 ──────────────────────
        if best_sat_id != -1:
            SEEK_PROFIT = 10.0 if is_deferred else 20.0
            end_time = best_start + SEEK_DURATION
            turn_seek_task.profit = SEEK_PROFIT
            st = ScheduledTask(
                demand_task=turn_seek_task,
                satellite_id=best_sat_id,
                start_time=best_start,
                end_time=end_time,
            )
            st.profit = SEEK_PROFIT

            g_sat = self.global_satellites[best_sat_id]
            # 标记窗口占用（找匹配窗口，无 win_type 过滤）
            for w in g_sat.windows:
                if (w.ship_id == event.ship_id
                        and w.start_time <= best_start
                        and w.end_time >= end_time):
                    if w.is_available(best_start, end_time):
                        w.occupy(best_start, end_time)
                    break
            g_sat.add_scheduled_task(st)
            self.committed_solution.add_task(best_sat_id, st)
            self.committed_task_ids.add(st.task_id)
            self.successor_map[turn_task_id] = []

            orig_trigger = getattr(event, '_original_trigger', trigger_time)
            delay = best_start - orig_trigger
            event.seek_task_id   = turn_task_id
            event.scheduled_time = best_start
            event.scheduled_sat  = best_sat_id
            event.response_delay = delay
            event.actual_profit  = SEEK_PROFIT
            event.is_handled     = True

            rel_sched = (best_start - self.time_offset) / 3600
            stage_tag = "推迟后成功" if is_deferred else "阶段1成功"
            print(f"  ◆ [{stage_tag}] SAT-{best_sat_id+1:02d} "
                  f"[{best_start:.0f}s, {end_time:.0f}s] "
                  f"+{rel_sched:.3f}h  延迟={delay/60:.1f}min  收益={SEEK_PROFIT:.1f}")
            print(f"  ◆ 原 TRACK 任务链不受影响，依赖关系保持不变")

            from Main import compute_objective
            full_obj, raw_p, bonus = compute_objective(
                self.committed_solution, self.all_ships, self.global_satellites)
            print(f"  ◆ 累计锁定任务: {len(self.committed_task_ids)}/{total_tasks}")
            print(f"  ◆ 累计收益: {self.committed_solution.total_profit:.2f}  "
                  f"含奖励: {full_obj:.2f}")

            self.step_stats.append({
                "step": step_num,
                "step_type": f"ship_turn#{event.event_id}({stage_tag},收益{SEEK_PROFIT:.0f})",
                "horizon_start": trigger_time,
                "horizon_end": phase1_end,
                "execution_end": t_current,
                "eligible_tasks": 1,
                "new_scheduled": 1,
                "newly_committed": 1,
                "total_committed": len(self.committed_task_ids),
                "total_profit": self.committed_solution.total_profit,
            })
            print(f"{'◆' * 70}")
            return t_current   # 时钟不推进，继续正常 RHC 步骤

        # ── 失败分支 ────────────────────────────────────────────
        if is_deferred:
            # 已经是推迟后再次搜索，整个 horizon 内仍无窗口 → 最终失败
            print(f"  ◆ [推迟后仍失败] 完整 horizon 内仍无可用窗口，任务最终未安排")
            event.is_handled = False
            self.step_stats.append({
                "step": step_num,
                "step_type": f"ship_turn#{event.event_id}(推迟后失败)",
                "horizon_start": trigger_time,
                "horizon_end": phase1_end,
                "execution_end": t_current,
                "eligible_tasks": 0,
                "new_scheduled": 0,
                "newly_committed": 0,
                "total_committed": len(self.committed_task_ids),
                "total_profit": self.committed_solution.total_profit,
            })
            print(f"{'◆' * 70}")
            return t_current

        # 首次触发阶段1失败：推迟到下一个 RHC 步骤
        print(f"  ◆ [阶段1失败] 触发后 10min 内未找到可用窗口")
        print(f"  ◆ [推迟] 将 SEEK 任务推迟到下一 RHC 步骤起点"
              f"（+{(step_exec_end-self.time_offset)/3600:.2f}h），收益降为=10")
        print(f"  ◆ 下一步骤将在完整 horizon 内以最高优先级将其纳入 RHC 规划")

        # 保存原始触发时刻以便计算总延迟
        if not hasattr(event, '_original_trigger'):
            event._original_trigger = trigger_time
        # 修改触发时刻为下一步骤起点，收益降为10，重新入队
        event.trigger_time  = step_exec_end
        event.actual_profit = 10.0
        event._deferred     = True
        turn_seek_task.profit = 10.0
        event.seek_task_id    = turn_task_id   # 提前绑定，下次处理复用
        event._deferred_task  = turn_seek_task  # 保存任务本体
        event_queue.insert(0, (step_exec_end, "ship_turn", event))

        print(f"  ◆ 事件#{event.event_id} 将在 "
              f"+{(step_exec_end-self.time_offset)/3600:.2f}h 步骤起点时以收益=10 处理")

        self.step_stats.append({
            "step": step_num,
            "step_type": f"ship_turn#{event.event_id}(阶段1失败推迟,收益10)",
            "horizon_start": trigger_time,
            "horizon_end": phase1_end,
            "execution_end": t_current,
            "eligible_tasks": 0,
            "new_scheduled": 0,
            "newly_committed": 0,
            "total_committed": len(self.committed_task_ids),
            "total_profit": self.committed_solution.total_profit,
        })
        print(f"{'◆' * 70}")
        return -1.0   # 推迟标记，与 emergency 挂起对齐，外层回滚 step_num

    def _try_insert_fixed_location(
        self,
        event: EmergencyEvent,
        em_task: Task,
        trigger_time: float,
        window_end: float,
        emergency_windows: Dict,
    ) -> Optional[ScheduledTask]:
        """
        尝试在 [trigger_time, window_end) 内将固定地点突发任务插入最早可用时隙。
        插入成功则锁定并返回 ScheduledTask，否则返回 None。
        """
        target_wins = emergency_windows.get(event.target_name, {})
        duration    = em_task.duration
        best_start  = float("inf")
        best_sat_id = -1

        for sat_id_1based, win_list in target_wins.items():
            sat_idx = sat_id_1based - 1
            if sat_idx < 0 or sat_idx >= len(self.global_satellites):
                continue
            g_sat = self.global_satellites[sat_idx]
            for ws, we in win_list:
                if we <= trigger_time or ws >= window_end:
                    continue
                effective_start = max(ws, trigger_time)
                effective_end   = min(we, window_end)
                if effective_end - effective_start < duration:
                    continue
                occupied = sorted(
                    [(st.start_time, st.end_time) for st in g_sat.scheduled_tasks
                     if not (st.end_time <= effective_start or st.start_time >= effective_end)],
                    key=lambda x: x[0]
                )
                merged: List[Tuple[float, float]] = []
                for os_, oe in occupied:
                    cs, ce = max(os_, effective_start), min(oe, effective_end)
                    if cs >= ce:
                        continue
                    if merged and cs <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], ce))
                    else:
                        merged.append((cs, ce))
                cursor = effective_start
                cand   = None
                for occ_s, occ_e in merged:
                    if cursor < occ_s and occ_s - cursor >= duration:
                        cand = cursor
                        break
                    cursor = max(cursor, occ_e)
                if cand is None and effective_end - cursor >= duration:
                    cand = cursor
                if cand is not None and cand < best_start:
                    best_start  = cand
                    best_sat_id = sat_idx

        if best_sat_id == -1:
            return None

        end_time = best_start + duration
        st = ScheduledTask(
            demand_task=em_task,
            satellite_id=best_sat_id,
            start_time=best_start,
            end_time=end_time,
        )
        g_sat = self.global_satellites[best_sat_id]
        g_sat.add_scheduled_task(st)
        self.committed_solution.add_task(best_sat_id, st)
        self.committed_task_ids.add(st.task_id)
        return st

    def _merge_operator_stats(self, history: Dict, tag: str = ""):
        """
        将单步 MOALNS 返回的 history 中算子统计并入全局容器。
        同时保存该步的权重历史，迭代编号加上全局偏移以平滑连接。
        """
        if "destroy_names" not in history:
            return

        d_names = history["destroy_names"]
        r_names = history["repair_names"]

        # 第一次调用时初始化容器
        if not self._op_destroy_names:
            self._op_destroy_names  = d_names
            self._op_repair_names   = r_names
            self._op_destroy_calls  = [0] * len(d_names)
            self._op_destroy_scores = [0.0] * len(d_names)
            self._op_repair_calls   = [0] * len(r_names)
            self._op_repair_scores  = [0.0] * len(r_names)

        for i in range(len(d_names)):
            self._op_destroy_calls[i]  += history["destroy_calls"][i]
            self._op_destroy_scores[i] += history["destroy_scores"][i]
        for i in range(len(r_names)):
            self._op_repair_calls[i]  += history["repair_calls"][i]
            self._op_repair_scores[i] += history["repair_scores"][i]

        # 平移权重历史的迭代编号，并写入全局列表
        for entry in history.get("weight_history", []):
            self._weight_history_global.append({
                "iter": entry["iter"] + self._weight_history_iter_offset,
                "d_weights": entry["d_weights"],
                "r_weights": entry["r_weights"],
                "tag": tag,
            })
        # 更新偏移量：加上本步总迭代数
        if history.get("iter"):
            self._weight_history_iter_offset += history["iter"][-1]

    def print_step_summary(self):
        """打印每一步的汇总表"""
        print("\n" + "=" * 95)
        print("  RHC 各步骤汇总")
        print("=" * 95)
        print(f"{'步骤':<6}{'类型':<12}{'规划窗口':>22}{'执行窗口':>14}"
              f"{'候选':>7}{'新调度':>7}{'新锁定':>7}{'累计锁定':>9}{'累计收益':>10}")
        print("-" * 95)
        for s in self.step_stats:
            hs = s['horizon_start'] / 3600
            he = s['horizon_end'] / 3600
            ee = s['execution_end'] / 3600
            step_type = s.get('step_type', 'normal')
            type_label = "【紧急】" if step_type.startswith("emergency") else "正常"
            print(f"{s['step']:<6}"
                  f"{type_label:<12}"
                  f"[{hs:5.1f}h, {he:5.1f}h)"
                  f"  → {ee:5.1f}h"
                  f"{s['eligible_tasks']:>7}"
                  f"{s['new_scheduled']:>7}"
                  f"{s['newly_committed']:>7}"
                  f"{s['total_committed']:>9}"
                  f"{s['total_profit']:>10.2f}")
        print("=" * 95)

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

        # 绘制 RHC 进度曲线
        self._plot_rhc_progress()

        # 绘制算子权重演化曲线
        self._plot_operator_weights()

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

    def _plot_operator_weights(self):
        """绘制算子权重随迭代次数的演化曲线，并输出平均得分柱状图"""
        if not self._weight_history_global or not self._op_destroy_names:
            return
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import numpy as np

            iters    = [e["iter"] for e in self._weight_history_global]
            d_names  = self._op_destroy_names
            r_names  = self._op_repair_names
            n_d      = len(d_names)
            n_r      = len(r_names)

            # ── 图1：算子权重演化曲线 ────────────────────────────────────
            fig1, (ax_d, ax_r) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
            d_colors = plt.cm.tab10(np.linspace(0, 0.4, n_d))
            r_colors = plt.cm.tab10(np.linspace(0.5, 0.9, n_r))

            for i, name in enumerate(d_names):
                yw = [e["d_weights"][i] for e in self._weight_history_global]
                ax_d.plot(iters, yw, "-", color=d_colors[i], linewidth=1.8,
                          label=name)
            ax_d.set_ylabel("破坏算子权重", fontsize=11)
            ax_d.set_title("ALNS 算子选择概率演化（权重随迭代变化）", fontsize=13)
            ax_d.legend(fontsize=9, loc="upper right")
            ax_d.grid(True, linestyle="--", alpha=0.4)

            for i, name in enumerate(r_names):
                yw = [e["r_weights"][i] for e in self._weight_history_global]
                ax_r.plot(iters, yw, "-", color=r_colors[i], linewidth=1.8,
                          label=name)
            ax_r.set_ylabel("修复算子权重", fontsize=11)
            ax_r.set_xlabel("全局迭代次数", fontsize=11)
            ax_r.legend(fontsize=9, loc="upper right")
            ax_r.grid(True, linestyle="--", alpha=0.4)

            plt.tight_layout()
            path1 = os.path.join(self.output_dir, "operator_weight_evolution.png")
            fig1.savefig(path1, dpi=150)
            print(f"算子权重演化曲线已保存至: {path1}")
            plt.close(fig1)

            # ── 图2：平均得分柱状图 ──────────────────────────────────────
            fig2, (ax_db, ax_rb) = plt.subplots(1, 2, figsize=(12, 5))

            d_avg = [
                self._op_destroy_scores[i] / self._op_destroy_calls[i]
                if self._op_destroy_calls[i] > 0 else 0.0
                for i in range(n_d)
            ]
            bars_d = ax_db.bar(d_names, d_avg,
                               color=[matplotlib.colors.to_hex(c) for c in d_colors])
            for bar, val in zip(bars_d, d_avg):
                ax_db.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0005,
                           f"{val:.3f}", ha="center", va="bottom", fontsize=9)
            ax_db.set_title("破坏算子平均得分", fontsize=12)
            ax_db.set_ylabel("平均得分（总得分 / 调用次数）", fontsize=10)
            ax_db.tick_params(axis="x", rotation=15)
            ax_db.grid(True, axis="y", linestyle="--", alpha=0.4)

            r_avg = [
                self._op_repair_scores[i] / self._op_repair_calls[i]
                if self._op_repair_calls[i] > 0 else 0.0
                for i in range(n_r)
            ]
            bars_r = ax_rb.bar(r_names, r_avg,
                               color=[matplotlib.colors.to_hex(c) for c in r_colors])
            for bar, val in zip(bars_r, r_avg):
                ax_rb.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0005,
                           f"{val:.3f}", ha="center", va="bottom", fontsize=9)
            ax_rb.set_title("修复算子平均得分", fontsize=12)
            ax_rb.set_ylabel("平均得分（总得分 / 调用次数）", fontsize=10)
            ax_rb.tick_params(axis="x", rotation=15)
            ax_rb.grid(True, axis="y", linestyle="--", alpha=0.4)

            plt.suptitle("ALNS 算子平均得分比较", fontsize=13, y=1.01)
            plt.tight_layout()
            path2 = os.path.join(self.output_dir, "operator_avg_score.png")
            fig2.savefig(path2, dpi=150, bbox_inches="tight")
            print(f"算子平均得分柱状图已保存至: {path2}")
            plt.close(fig2)

        except ImportError:
            print("matplotlib/numpy 不可用，跳过算子权重绘图。")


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

# ── 随机种子（手动设置 1-10，控制破坏/修复算子及事件生成的随机性）──
RANDOM_SEED = 9   # ← 在此修改，取值范围建议 1~10

# ── 训练/测试模式开关 ──────────────────────────────────────────────────
#   IF_TRAINING = 0：单次运行，使用完整算子池（默认正常模式）
#   IF_TRAINING = 1：算子性能批量测试（13组配置 × 1场景 × 10种子，结果写入 docx）
IF_TRAINING = 1  # ← 在此修改


# ══════════════════════════════════════════════════════════════
#  写入 Word 报告
# ══════════════════════════════════════════════════════════════

def write_benchmark_to_docx(results: List[Dict], output_path: str):
    """
    将批量测试结果写入 Word 文档。

    results 中每条记录格式：
      {
        "mode": "destroy" | "repair",   # 测试类型
        "op_name": str,                  # 被测算子名称
        "fixed_op": str,                 # 固定搭配算子名称
        "scenario": str,                 # 场景名称
        "seed": int,
        "profit": float,
        "load_std": float,
        "op_calls": int,
        "op_total_score": float,
        "op_avg_score": float,
      }

    最终 docx 结构：
      - 破坏算子测试结果（每个算子一张汇总表）
      - 修复算子测试结果（同上）
    """
    try:
        from docx import Document
        from docx.shared import Pt, Inches
        from docx.enum.text import WD_ALIGN_PARAGRAPH
    except ImportError:
        print("[警告] python-docx 未安装，跳过 docx 写入。请运行: pip install python-docx")
        return

    doc = Document()
    doc.add_heading("算子性能配对测试报告（所有场景）", level=0)

    import datetime
    doc.add_paragraph(f"生成时间：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    doc.add_paragraph(
        "测试方案：破坏算子测试固定 RegretRepair；修复算子测试固定 ShipClusterDestroy。\n"
        "每组配置在 1 个场景 × 10 个种子（0-9）上各运行一次，共 10 次。"
    )

    # ── 辅助函数：汇总同一算子+场景的统计 ──────────────────────────
    def summarize(records):
        """返回 {scenario: {mean_profit, std_profit, mean_load_std, mean_avg_score}}"""
        from collections import defaultdict
        import statistics
        by_scene = defaultdict(list)
        for r in records:
            by_scene[r["scenario"]].append(r)
        summary = {}
        for scene, recs in by_scene.items():
            profits    = [r["profit"]    for r in recs]
            load_stds  = [r["load_std"]  for r in recs]
            avg_scores = [r["op_avg_score"] for r in recs]
            summary[scene] = {
                "n":            len(profits),
                "mean_profit":  sum(profits)   / len(profits),
                "std_profit":   statistics.stdev(profits)   if len(profits) > 1 else 0.0,
                "mean_load_std":sum(load_stds) / len(load_stds),
                "mean_avg_score": sum(avg_scores) / len(avg_scores),
            }
        return summary

    SCENE_ORDER = ["全球"]
    metrics = [
        ("平均收益（含奖励）",  "mean_profit",    ".2f"),
        ("收益标准差（跨种子）", "std_profit",     ".2f"),
        ("平均负载标准差",      "mean_load_std", ".2f"),
        ("算子平均得分",        "mean_avg_score",".4f"),
    ]

    # ── 破坏算子结果 ────────────────────────────────────────────────
    doc.add_heading("一、破坏算子测试结果（固定修复：RegretRepair）", level=1)
    destroy_ops_names = sorted(
        set(r["op_name"] for r in results if r["mode"] == "destroy")
    )
    for op_name in destroy_ops_names:
        doc.add_heading(f"破坏算子：{op_name}", level=2)
        recs = [r for r in results if r["mode"] == "destroy" and r["op_name"] == op_name]
        summary = summarize(recs)

        # 汇总表：列 = 场景，行 = 指标
        table = doc.add_table(rows=1 + 4, cols=1 + len(SCENE_ORDER))
        table.style = "Table Grid"
        hdr_cells = table.rows[0].cells
        hdr_cells[0].text = "指标"
        for j, sc in enumerate(SCENE_ORDER):
            hdr_cells[j + 1].text = sc
        for i, (label, key, fmt) in enumerate(metrics):
            row_cells = table.rows[i + 1].cells
            row_cells[0].text = label
            for j, sc in enumerate(SCENE_ORDER):
                val = summary.get(sc, {}).get(key, float("nan"))
                row_cells[j + 1].text = format(val, fmt) if val == val else "N/A"
        doc.add_paragraph()

        # 明细表（含每次种子结果）
        doc.add_paragraph("▶ 明细（每次运行）：")
        detail_table = doc.add_table(rows=1, cols=5)
        detail_table.style = "Table Grid"
        for idx, hdr in enumerate(["场景", "种子", "收益", "负载标准差", "算子平均得分"]):
            detail_table.rows[0].cells[idx].text = hdr
        for r in sorted(recs, key=lambda x: (x["scenario"], x["seed"])):
            row = detail_table.add_row().cells
            row[0].text = r["scenario"]
            row[1].text = str(r["seed"])
            row[2].text = f"{r['profit']:.2f}"
            row[3].text = f"{r['load_std']:.2f}"
            row[4].text = f"{r['op_avg_score']:.4f}"
        doc.add_paragraph()

    # ── 修复算子结果 ────────────────────────────────────────────────
    doc.add_heading("二、修复算子测试结果（固定破坏：ShipClusterDestroy）", level=1)
    repair_ops_names = sorted(
        set(r["op_name"] for r in results if r["mode"] == "repair")
    )
    for op_name in repair_ops_names:
        doc.add_heading(f"修复算子：{op_name}", level=2)
        recs = [r for r in results if r["mode"] == "repair" and r["op_name"] == op_name]
        summary = summarize(recs)

        table = doc.add_table(rows=1 + 4, cols=1 + len(SCENE_ORDER))
        table.style = "Table Grid"
        hdr_cells = table.rows[0].cells
        hdr_cells[0].text = "指标"
        for j, sc in enumerate(SCENE_ORDER):
            hdr_cells[j + 1].text = sc
        for i, (label, key, fmt) in enumerate(metrics):
            row_cells = table.rows[i + 1].cells
            row_cells[0].text = label
            for j, sc in enumerate(SCENE_ORDER):
                val = summary.get(sc, {}).get(key, float("nan"))
                row_cells[j + 1].text = format(val, fmt) if val == val else "N/A"
        doc.add_paragraph()

        doc.add_paragraph("▶ 明细（每次运行）：")
        detail_table = doc.add_table(rows=1, cols=5)
        detail_table.style = "Table Grid"
        for idx, hdr in enumerate(["场景", "种子", "收益", "负载标准差", "算子平均得分"]):
            detail_table.rows[0].cells[idx].text = hdr
        for r in sorted(recs, key=lambda x: (x["scenario"], x["seed"])):
            row = detail_table.add_row().cells
            row[0].text = r["scenario"]
            row[1].text = str(r["seed"])
            row[2].text = f"{r['profit']:.2f}"
            row[3].text = f"{r['load_std']:.2f}"
            row[4].text = f"{r['op_avg_score']:.4f}"
        doc.add_paragraph()

    doc.save(output_path)
    print(f"\n[完成] 测试报告已保存至: {output_path}")


# ══════════════════════════════════════════════════════════════
#  算子性能批量测试
# ══════════════════════════════════════════════════════════════

def run_operator_benchmark():
    """
    算子性能批量测试主函数（IF_TRAINING=1 时调用）。

    测试方案：
      - 破坏算子测试（8个）：固定修复算子 = RegretRepair
      - 修复算子测试（5个）：固定破坏算子 = ShipClusterDestroy
    每组 × 1个场景 × 10个种子 = 13 × 10 = 130 次运行

    场景文件路径：
      全球       : D:/desktop/data/全球/100艘船的航迹/ShipTraj.csv
      太平洋     : D:/desktop/data/太平洋/100艘船的航迹/ShipTraj.csv
      中国海岸线 : D:/desktop/data/中国海岸线/100艘船的航迹/ShipTraj.csv
    """

    # ── 实验配置 ──────────────────────────────────────────────────
    SCENARIOS = {
        "全球":        r"D:\desktop\data\全球\100艘船的航迹\ShipTraj.csv",
    }
    SEEDS = list(range(10))  # 0-9

    # 破坏算子列表（固定搭配 RegretRepair）
    DESTROY_OPS = [
        ("ShipClusterDestroy",          ShipClusterDestroy),
        ("ConflictNeighborhoodDestroy", ConflictNeighborhoodDestroy),
        ("RandomDestroy",               RandomDestroy),
        ("TimeWindowDestroy",           TimeWindowDestroy),
        ("TailDestroy",                 TailDestroy),
        ("LoadBalanceDestroy",          LoadBalanceDestroy),
        ("IntervalDestroy",             IntervalDestroy),
        ("OrbitPressureDestroy",        OrbitPressureDestroy),
    ]
    FIXED_REPAIR_CLS = RegretRepair

    # 修复算子列表（固定搭配 ShipClusterDestroy）
    REPAIR_OPS = [
        ("RegretRepair",              RegretRepair),
        ("EarliestCompletionRepair",  EarliestCompletionRepair),
        ("BonusAwareRepair",          BonusAwareRepair),
        ("LoadAwareRepair",           LoadAwareRepair),
        ("GreedyProfitRepair",        GreedyProfitRepair),
    ]
    FIXED_DESTROY_CLS = ShipClusterDestroy

    DOCX_OUTPUT = r"D:\desktop\配对算子-所有场景.docx"
    OUTPUT_BASE  = r"D:\desktop\毕设\pythonProject\Sea\results_benchmark"

    total_runs = (len(DESTROY_OPS) + len(REPAIR_OPS)) * len(SCENARIOS) * len(SEEDS)
    print("=" * 70)
    print(f"  算子性能批量测试启动")
    print(f"  破坏算子数: {len(DESTROY_OPS)}  修复算子数: {len(REPAIR_OPS)}")
    print(f"  场景数: {len(SCENARIOS)}  种子数: {len(SEEDS)}")
    print(f"  总运行次数: {total_runs}")
    print("=" * 70)

    all_results: List[Dict] = []
    run_idx = 0

    def _single_run(mode, op_name, fixed_name, d_cls, r_cls,
                    scenario_name, csv_path, seed):
        """执行单次 RHC 并返回结果字典"""
        run_output = os.path.join(OUTPUT_BASE, f"{mode}_{op_name}_{scenario_name}_s{seed}")
        controller = RHCController(
            time_offset=0.0,
            total_duration=21600.0,
            horizon_length=10800.0,
            execution_step=3600.0,
            moalns_iterations=2000,
            num_ships=100,
            num_satellites=12,
            csv_path=csv_path,
            random_seed=seed,
            output_dir=run_output,
            emergency_windows_file=r"D:\desktop\data\fixed_access_windows.txt",
            num_emergency_events=3,
            num_ship_turn_events=3,
            destroy_cls=d_cls,
            repair_cls=r_cls,
        )
        final_sol = controller.run()

        from Main import compute_objective, compute_load_std
        profit, _, _ = compute_objective(
            final_sol, controller.all_ships, controller.global_satellites)
        load_std = compute_load_std(final_sol, controller.global_satellites)

        # 获取被测算子的统计数据
        # 测试模式下只有一个破坏和一个修复算子
        if mode == "destroy":
            calls      = controller._op_destroy_calls[0]  if controller._op_destroy_calls  else 0
            total_sc   = controller._op_destroy_scores[0] if controller._op_destroy_scores else 0.0
        else:
            calls      = controller._op_repair_calls[0]   if controller._op_repair_calls   else 0
            total_sc   = controller._op_repair_scores[0]  if controller._op_repair_scores  else 0.0
        avg_sc = total_sc / calls if calls > 0 else 0.0

        return {
            "mode":          mode,
            "op_name":       op_name,
            "fixed_op":      fixed_name,
            "scenario":      scenario_name,
            "seed":          seed,
            "profit":        profit,
            "load_std":      load_std,
            "op_calls":      calls,
            "op_total_score":total_sc,
            "op_avg_score":  avg_sc,
        }

    # ── 统计辅助函数 ────────────────────────────────────────────
    def _print_scene_summary(op_name, mode, scenario_name, recs):
        """打印某算子在某场景下 10 个种子的统计摘要"""
        import math
        profits   = [r['profit']       for r in recs if not math.isnan(r['profit'])]
        load_stds = [r['load_std']      for r in recs if not math.isnan(r['load_std'])]
        avg_scores= [r['op_avg_score']  for r in recs]
        tag = "破坏" if mode == "destroy" else "修复"
        n = len(profits)
        if n == 0:
            print(f"  ┌── [{tag}={op_name}  场景={scenario_name}] 10 种子全部出错，无统计数据")
            return
        mean_p   = sum(profits) / n
        std_p    = (sum((x - mean_p)**2 for x in profits) / n) ** 0.5
        mean_ls  = sum(load_stds) / len(load_stds) if load_stds else float('nan')
        mean_sc  = sum(avg_scores) / len(avg_scores) if avg_scores else 0.0
        print(f"  ┌── [{tag}={op_name}  场景={scenario_name}  {n}/{len(recs)} 成功]")
        print(f"  │   收益：均值={mean_p:.2f}  标准差={std_p:.2f}")
        print(f"  │   负载标准差均值={mean_ls:.2f}  算子平均得分={mean_sc:.4f}")
        print(f"  └──")

    def _print_op_summary(op_name, mode, all_scenarios, recs):
        """打印某算子在全部场景（共 30 个实验）的统计摘要"""
        import math
        tag = "破坏" if mode == "destroy" else "修复"
        profits_all   = [r['profit']      for r in recs if not math.isnan(r['profit'])]
        load_stds_all = [r['load_std']    for r in recs if not math.isnan(r['load_std'])]
        scores_all    = [r['op_avg_score']for r in recs]
        n_all = len(profits_all)
        if n_all == 0:
            print(f"  ═══ [{tag}={op_name}] 全部场景 {len(recs)} 次实验全部出错 ═══")
            return
        mean_p  = sum(profits_all) / n_all
        std_p   = (sum((x - mean_p)**2 for x in profits_all) / n_all) ** 0.5
        mean_ls = sum(load_stds_all) / len(load_stds_all) if load_stds_all else float('nan')
        mean_sc = sum(scores_all) / len(scores_all) if scores_all else 0.0
        print(f"  ╔══ [{tag}={op_name}] 全 {len(recs)} 次实验汇总（{n_all}/{len(recs)} 成功）")
        print(f"  ║   全局收益：均值={mean_p:.2f}  标准差={std_p:.2f}")
        print(f"  ║   全局负载标准差均值={mean_ls:.2f}  全局算子平均得分={mean_sc:.4f}")
        # 按场景分组打印
        for sc_name in all_scenarios:
            sc_recs = [r for r in recs if r.get('scenario') == sc_name]
            ps = [r['profit'] for r in sc_recs if not math.isnan(r['profit'])]
            if ps:
                m = sum(ps)/len(ps)
                s = (sum((x-m)**2 for x in ps)/len(ps))**0.5
                print(f"  ║     {sc_name}: n={len(ps)} 均值={m:.2f} σ={s:.2f}")
            else:
                print(f"  ║     {sc_name}: 全部失败")
        print(f"  ╚══")

    # ── 破坏算子测试 ─────────────────────────────────────────────
    print("\n【第一阶段】破坏算子测试（固定修复：RegretRepair）")
    for op_name, d_cls in DESTROY_OPS:
        op_scene_recs = []   # 该算子所有场景、所有种子的记录
        for scenario_name, csv_path in SCENARIOS.items():
            scene_recs = []  # 当前算子 × 当前场景的 10 条记录
            for seed in SEEDS:
                run_idx += 1
                print(f"\n  [{run_idx}/{total_runs}] 破坏={op_name} | "
                      f"场景={scenario_name} | 种子={seed}")
                try:
                    rec = _single_run(
                        mode="destroy",
                        op_name=op_name,
                        fixed_name="RegretRepair",
                        d_cls=d_cls,
                        r_cls=FIXED_REPAIR_CLS,
                        scenario_name=scenario_name,
                        csv_path=csv_path,
                        seed=seed,
                    )
                    all_results.append(rec)
                    scene_recs.append(rec)
                    print(f"    → 收益={rec['profit']:.2f}  "
                          f"负载标准差={rec['load_std']:.2f}  "
                          f"算子平均得分={rec['op_avg_score']:.4f}")
                except Exception as ex:
                    print(f"    [错误] {ex}")
                    err_rec = {
                        "mode": "destroy", "op_name": op_name,
                        "fixed_op": "RegretRepair",
                        "scenario": scenario_name, "seed": seed,
                        "profit": float("nan"), "load_std": float("nan"),
                        "op_calls": 0, "op_total_score": 0.0, "op_avg_score": 0.0,
                    }
                    all_results.append(err_rec)
                    scene_recs.append(err_rec)
            # ── 场景小结（10 个种子完成）───────────────────────────
            _print_scene_summary(
                op_name=op_name, mode="destroy",
                scenario_name=scenario_name, recs=scene_recs,
            )
            op_scene_recs.extend(scene_recs)
        # ── 算子全局小结（所有场景 30 次完成）────────────────────
        _print_op_summary(
            op_name=op_name, mode="destroy",
            all_scenarios=list(SCENARIOS.keys()), recs=op_scene_recs,
        )

    # ── 修复算子测试 ─────────────────────────────────────────────
    print("\n【第二阶段】修复算子测试（固定破坏：ShipClusterDestroy）")
    for op_name, r_cls in REPAIR_OPS:
        op_scene_recs = []
        for scenario_name, csv_path in SCENARIOS.items():
            scene_recs = []
            for seed in SEEDS:
                run_idx += 1
                print(f"\n  [{run_idx}/{total_runs}] 修复={op_name} | "
                      f"场景={scenario_name} | 种子={seed}")
                try:
                    rec = _single_run(
                        mode="repair",
                        op_name=op_name,
                        fixed_name="ShipClusterDestroy",
                        d_cls=FIXED_DESTROY_CLS,
                        r_cls=r_cls,
                        scenario_name=scenario_name,
                        csv_path=csv_path,
                        seed=seed,
                    )
                    all_results.append(rec)
                    scene_recs.append(rec)
                    print(f"    → 收益={rec['profit']:.2f}  "
                          f"负载标准差={rec['load_std']:.2f}  "
                          f"算子平均得分={rec['op_avg_score']:.4f}")
                except Exception as ex:
                    print(f"    [错误] {ex}")
                    err_rec = {
                        "mode": "repair", "op_name": op_name,
                        "fixed_op": "ShipClusterDestroy",
                        "scenario": scenario_name, "seed": seed,
                        "profit": float("nan"), "load_std": float("nan"),
                        "op_calls": 0, "op_total_score": 0.0, "op_avg_score": 0.0,
                    }
                    all_results.append(err_rec)
                    scene_recs.append(err_rec)
            # ── 场景小结（10 个种子完成）───────────────────────────
            _print_scene_summary(
                op_name=op_name, mode="repair",
                scenario_name=scenario_name, recs=scene_recs,
            )
            op_scene_recs.extend(scene_recs)
        # ── 算子全局小结（所有场景 30 次完成）────────────────────
        _print_op_summary(
            op_name=op_name, mode="repair",
            all_scenarios=list(SCENARIOS.keys()), recs=op_scene_recs,
        )

    # ── 写入 Word 报告 ────────────────────────────────────────────
    print(f"\n[汇总] 全部 {run_idx} 次运行完成，正在写入 Word 报告...")
    write_benchmark_to_docx(all_results, DOCX_OUTPUT)
    return all_results

def run_rhc():
    """执行 RHC 滚动时域调度（含事件驱动即时重规划）
    若 IF_TRAINING == 1，则改为运行算子性能批量测试。
    """
    # ── IF_TRAINING 开关 ────────────────────────────────────────
    if IF_TRAINING == 1:
        print("IF_TRAINING=1：进入算子性能批量测试模式")
        run_operator_benchmark()
        return None

    # ── 以下为正常单次运行（IF_TRAINING=0）─────────────────────
    # 注意：窗口数据从 0s 开始，持续到约 86100s
    # 因此规划区间为 [0, 86400)，时长仍为 86400s（24h）
    controller = RHCController(
        time_offset=0.0,           # 窗口数据起始时间偏移（秒）
        total_duration=21600.0,    # 规划总时长 6小时
        horizon_length=10800.0,    # 规划窗口 3小时
        execution_step=3600.0,     # 执行步长 1小时
        moalns_iterations=2000,    # 每步MOALNS迭代数
        num_ships=100,
        num_satellites=12,
        csv_path=r"D:\desktop\data\全球\100艘船的航迹\ShipTraj.csv",
        random_seed=RANDOM_SEED,
        output_dir=r"D:\desktop\毕设\pythonProject\Sea\results_rhc",
        # ── 事件驱动参数 ──────────────────────────────
        emergency_windows_file=r"D:\desktop\data\fixed_access_windows.txt",
        num_emergency_events=3,    # 固定地点突发事件数量
        num_ship_turn_events=3,    # 船突然转向事件数量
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
