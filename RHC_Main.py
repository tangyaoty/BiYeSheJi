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
  - 触发时：暂停当前滚动周期，未完成任务标记为未完成
  - 以触发时刻为起点，立即重规划 1800 s（30 min）
  - 突发任务具有最高优先级，安排在所有可见窗口的最前面
  - 执行完 30 min 后，继续正常 3h/1h 滚动规划
  - 突发任务的可见窗口数据来自 fixed_access_windows.txt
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
    突发紧急事件。两种类型：
      event_type="ship_turn"       : 某艘船突然转向，需立即 SEEK（使用真实卫星窗口）
      event_type="fixed_location"  : 固定地点突发（火灾等），使用 fixed_access_windows.txt 窗口
    """
    event_id: int
    trigger_time: float          # 触发时刻（绝对时间，秒）
    event_type: str = "ship_turn"  # "ship_turn" 或 "fixed_location"
    ship_id: int = -1            # 船转向事件：船舶ID；固定地点事件：-1
    target_name: str = ""        # 固定地点名称（"fixed_location"）或描述（"ship_turn"）
    duration: float = 180.0      # SEEK 任务持续时间（秒），默认 180 s
    emergency_task_id: int = -1  # 分配的任务ID（运行时赋值）
    scheduled_time: float = -1.0 # 实际安排的开始时间（运行时赋值）
    scheduled_sat: int = -1      # 实际安排的卫星（运行时赋值）
    is_handled: bool = False     # 是否已处理


def generate_fixed_location_events(
    emergency_windows: Dict[str, Dict[int, List[Tuple[float, float]]]],
    seed: Optional[int] = None,
    num_events: int = 10,
    t_start: float = 86400.0,
    t_stop: float = 172200.0,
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
            event_type="fixed_location",
            ship_id=-1,
            target_name=tname,
        ))
    events.sort(key=lambda e: e.trigger_time)
    return events


def generate_random_emergency(
    all_ships: List[Ship],
    seed: Optional[int] = None,
    num_events: int = 1,
    t_start: float = 86400.0,
    t_stop:  float = 172200.0,
    start_id: int = 1,
    # 以下参数保留以兼容旧调用签名，但不再使用
    time_offset: float = 86400.0,
    total_duration: float = 86400.0,
    emergency_windows: Optional[Dict] = None,
) -> List[EmergencyEvent]:
    """
    在 [t_start, t_stop) 内均匀生成"船突然转向"突发事件（event_type="ship_turn"）。

    算法：将 [t_start, t_stop) 等分成 num_events 段，每段内随机取一个时刻，
    船舶从 all_ships 中洗牌后轮流选取（确保均匀覆盖），
    事件按 trigger_time 严格升序排列。

    参数：
      all_ships:   全部船舶对象列表（从中随机选突发转向的船）
      seed:        随机种子
      num_events:  生成的事件数量
      t_start:     触发范围起始时刻（秒，默认 86400）
      t_stop:      触发范围截止时刻（秒，默认 172200）
      start_id:    event_id 起始值

    返回：按 trigger_time 严格升序排列的 EmergencyEvent 列表
    """
    rng = random.Random(seed)
    shuffled_ships = list(all_ships)
    rng.shuffle(shuffled_ships)
    span = t_stop - t_start
    segment = span / num_events
    events: List[EmergencyEvent] = []
    for i in range(num_events):
        seg_lo = t_start + i * segment
        seg_hi = t_start + (i + 1) * segment
        trigger = rng.uniform(seg_lo, seg_hi)
        ship = shuffled_ships[i % len(shuffled_ships)]
        events.append(EmergencyEvent(
            event_id=start_id + i,
            trigger_time=trigger,
            event_type="ship_turn",
            ship_id=ship.ship_id,
            target_name=f"船{ship.ship_id}突然转向",
        ))
    events.sort(key=lambda e: e.trigger_time)
    return events


def schedule_emergency_task(
    event: EmergencyEvent,
    trigger_time: float,
    replan_end: float,
    emergency_task: Task,           # 已构建好的突发 SEEK 任务对象
    global_satellites: List[Satellite],
    committed_solution: Solution,
    committed_task_ids: Set[int],
    next_task_id: int,
) -> Tuple[Optional[ScheduledTask], int]:
    """
    为突发转向事件安排紧急 SEEK 任务（最高优先级）。

    使用该船在全局卫星上的真实可见窗口（ship_id 匹配），
    在 [trigger_time, replan_end) 内找最早的空闲 duration 秒时隙。

    参数：
      event:           突发事件对象（含 ship_id）
      trigger_time:    事件触发时刻
      replan_end:      紧急重规划截止时间
      emergency_task:  已构建的突发 SEEK Task 对象
      global_satellites: 全局卫星列表（窗口含 ship_id）
      committed_solution / committed_task_ids: 已锁定解
      next_task_id:    传入仅为兼容，本函数不分配新ID

    返回：(ScheduledTask | None, next_task_id 不变)
    """
    duration    = event.duration
    ship_id     = event.ship_id

    best_start  = float("inf")
    best_sat_id = -1
    best_gw     = None

    for sat_idx, g_sat in enumerate(global_satellites):
        for gw in g_sat.windows:
            if gw.ship_id != ship_id:
                continue
            if gw.end_time <= trigger_time or gw.start_time >= replan_end:
                continue

            effective_start = max(gw.start_time, trigger_time)
            effective_end   = min(gw.end_time,   replan_end)
            if effective_end - effective_start < duration:
                continue

            # C5：用全局卫星已调度任务枚举占用区间
            occupied = sorted(
                [(st.start_time, st.end_time) for st in g_sat.scheduled_tasks
                 if not (st.end_time <= effective_start
                         or st.start_time >= effective_end)],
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
                best_gw     = gw

    if best_sat_id == -1:
        return None, next_task_id

    end_time = best_start + duration
    st = ScheduledTask(
        demand_task=emergency_task,
        satellite_id=best_sat_id,
        start_time=best_start,
        end_time=end_time,
    )
    st.profit = emergency_task.profit

    # 更新全局卫星占用与调度状态
    g_sat = global_satellites[best_sat_id]
    g_sat.add_scheduled_task(st)
    if best_gw and best_gw.is_available(best_start, end_time):
        best_gw.occupy(best_start, end_time)

    # 锁定到已提交解
    committed_solution.add_task(best_sat_id, st)
    committed_task_ids.add(st.task_id)

    event.emergency_task_id = st.task_id
    event.scheduled_time    = best_start
    event.scheduled_sat     = best_sat_id
    event.is_handled        = True

    return st, next_task_id


def schedule_fixed_location_task(
    event: "EmergencyEvent",
    trigger_time: float,
    replan_end: float,
    emergency_task: Task,
    emergency_windows: Dict[str, Dict[int, List[Tuple[float, float]]]],
    global_satellites: List[Satellite],
    committed_solution: Solution,
    committed_task_ids: Set[int],
    next_task_id: int,
) -> Tuple[Optional[ScheduledTask], int]:
    """
    为固定地点突发任务安排紧急时隙（最高优先级）。

    使用 emergency_windows[event.target_name] 中的卫星可见窗口，
    在 [trigger_time, replan_end) 内找最早的空闲 duration 秒时隙。

    返回：(ScheduledTask | None, next_task_id 不变)
    """
    target_wins = emergency_windows.get(event.target_name, {})
    duration    = event.duration

    best_start  = float("inf")
    best_sat_id = -1

    for sat_id_1based, win_list in target_wins.items():
        sat_idx = sat_id_1based - 1
        if sat_idx < 0 or sat_idx >= len(global_satellites):
            continue
        g_sat = global_satellites[sat_idx]

        for ws, we in win_list:
            if we <= trigger_time or ws >= replan_end:
                continue
            effective_start = max(ws, trigger_time)
            effective_end   = min(we, replan_end)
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
        return None, next_task_id

    end_time = best_start + duration
    st = ScheduledTask(
        demand_task=emergency_task,
        satellite_id=best_sat_id,
        start_time=best_start,
        end_time=end_time,
    )
    st.profit = emergency_task.profit

    g_sat = global_satellites[best_sat_id]
    g_sat.add_scheduled_task(st)
    committed_solution.add_task(best_sat_id, st)
    committed_task_ids.add(st.task_id)

    event.emergency_task_id = st.task_id
    event.scheduled_time    = best_start
    event.scheduled_sat     = best_sat_id
    event.is_handled        = True

    return st, next_task_id


# ══════════════════════════════════════════════════════════════
#  RHC 主循环
# ══════════════════════════════════════════════════════════════

class RHCController:
    """
    滚动时域控制器（含事件驱动即时重规划）
    
    参数：
      total_duration:   全局规划周期（秒），默认 86400（24h）
      horizon_length:   规划窗口长度（秒），默认 10800（3h）
      execution_step:   执行步长（秒），默认 3600（1h）
      moalns_iterations: 每个时域步的 MOALNS 迭代次数
      emergency_horizon: 突发事件触发后的紧急重规划窗口长度（秒），默认 1800（30min）
      emergency_execution: 紧急重规划后的执行步长（秒），默认 1800（30min，全部执行完）
      emergency_windows_file: fixed_access_windows.txt 的路径
      num_emergency_events: 每类突发事件数量（固定地点 + 船转向各此数），默认 10，共 20 个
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
        emergency_horizon: float = 1800.0,
        emergency_execution: float = 1800.0,
        emergency_windows_file: str = r"D:\desktop\data\fixed_access_windows.txt",
        num_emergency_events: int = 10,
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

        # 事件驱动重规划参数
        self.emergency_horizon    = emergency_horizon
        self.emergency_execution  = emergency_execution
        self.emergency_windows_file = emergency_windows_file
        self.num_emergency_events = num_emergency_events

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
        # 用于分配唯一任务ID（从负数避开与正常任务冲突）
        self._next_emergency_task_id: int = -10000

    def run(self) -> Solution:
        """执行 RHC 滚动时域调度，返回全局最终解（committed_solution）。"""

        print("=" * 70)
        print("  滚动时域控制（RHC）启动")
        print("=" * 70)
        print(f"  全局规划周期    : {self.total_duration/3600:.1f} 小时 ({self.total_duration:.0f} s)")
        print(f"  规划窗口长度 H  : {self.horizon_length/3600:.1f} 小时 ({self.horizon_length:.0f} s)")
        print(f"  执行步长 Δ      : {self.execution_step/3600:.1f} 小时 ({self.execution_step:.0f} s)")
        print(f"  每步MOALNS迭代  : {self.moalns_iterations}")
        print(f"  突发事件数量    : 固定地点 {self.num_emergency_events} + 船转向 {self.num_emergency_events} = {self.num_emergency_events*2} 个")
        print(f"  紧急重规划窗口  : {self.emergency_horizon/60:.0f} 分钟")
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

            # 2) 生成 10 个固定地点突发事件（event_id 1..10）
            num_fixed = self.num_emergency_events
            fixed_events = generate_fixed_location_events(
                emergency_windows=emergency_windows,
                seed=self.random_seed + 1111,
                num_events=num_fixed,
                t_start=86400.0,
                t_stop=172200.0,
                start_id=1,
            )

            # 3) 生成 10 个船转向突发事件（event_id 11..20）
            ship_events = generate_random_emergency(
                all_ships=self.all_ships,
                seed=self.random_seed + 9999,
                num_events=num_fixed,
                t_start=86400.0,
                t_stop=172200.0,
                start_id=num_fixed + 1,
            )

            # 4) 合并并按触发时刻排序，重新分配连续 event_id
            all_events = sorted(fixed_events + ship_events, key=lambda e: e.trigger_time)
            for idx, ev in enumerate(all_events):
                ev.event_id = idx + 1
            pending_events = all_events

            print(f"[初始化] 突发事件共 {len(pending_events)} 个"
                  f"（{num_fixed} 固定地点 + {num_fixed} 船转向）"
                  f"，均匀分布在 86400s~172200s:")
            for ev in pending_events:
                rel_t  = (ev.trigger_time - self.time_offset) / 3600
                e_type = "固定地点" if ev.event_type == "fixed_location" else "船转向 "
                print(f"  事件#{ev.event_id:02d} [{e_type}] +{rel_t:.2f}h"
                      f" ({ev.trigger_time:.1f}s) → {ev.target_name}")
            self.emergency_events = list(pending_events)

        # ── 2. 滚动时域主循环 ─────────────────────────────────
        # t_current 从 time_offset 开始，到 time_offset+total_duration 结束
        t_current = self.time_offset
        t_end = self.time_offset + self.total_duration
        step_num = 0
        # 待处理事件队列（按触发时刻升序，已在 generate_random_emergency 中排序）
        event_queue: List[EmergencyEvent] = list(pending_events)

        while t_current < t_end:
            # ── 2.0 检查是否有突发事件已到达触发时刻（trigger_time <= t_current）──
            # 事件队列已按 trigger_time 升序，每次进入循环只取最早的一个
            triggered_event: Optional[EmergencyEvent] = None
            for ev in event_queue:
                if ev.trigger_time <= t_current:
                    triggered_event = ev
                    break  # 每次只处理最早的一个事件

            if triggered_event is not None:
                event_queue.remove(triggered_event)
                step_num += 1  # 紧急重规划算作一步
                t_current = self._handle_emergency_event(
                    triggered_event, t_current, t_end,
                    emergency_windows, step_num, total_tasks, type_counts
                )
                continue       # 重新检查是否还有事件，或继续正常循环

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

        # 突发事件汇总
        if self.emergency_events:
            n_fixed = sum(1 for e in self.emergency_events if e.event_type == "fixed_location")
            n_ship  = sum(1 for e in self.emergency_events if e.event_type == "ship_turn")
            n_ok    = sum(1 for e in self.emergency_events if e.is_handled)
            print(f"\n  突发事件处理汇总 ({len(self.emergency_events)} 个:"
                  f" {n_fixed} 固定地点 + {n_ship} 船转向，成功安排 {n_ok} 个):")
            for ev in self.emergency_events:
                rel_trigger = (ev.trigger_time - self.time_offset) / 3600
                e_type_lbl  = "固定" if ev.event_type == "fixed_location" else "转向"
                if ev.is_handled:
                    rel_sched = (ev.scheduled_time - self.time_offset) / 3600
                    print(f"    事件#{ev.event_id:02d} [{e_type_lbl}] {ev.target_name} "
                          f"触发+{rel_trigger:.2f}h → "
                          f"SAT-{ev.scheduled_sat+1:02d} +{rel_sched:.3f}h "
                          f"(任务ID={ev.emergency_task_id})")
                else:
                    print(f"    事件#{ev.event_id:02d} [{e_type_lbl}] {ev.target_name} "
                          f"触发+{rel_trigger:.2f}h → ✗ 未找到可用窗口（无法安排）")

        print("=" * 70)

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
    ) -> float:
        """
        处理突发事件，执行紧急即时重规划（30 min 窗口）。

        支持两种事件类型：
          event_type="ship_turn"      : 船突然转向，使用真实卫星窗口（ship_id 匹配）
          event_type="fixed_location" : 固定地点突发，使用 emergency_windows 字典窗口

        流程：
          1. 以事件触发时刻为新 t_current
          2. 构建紧急 SEEK 任务并安排（最高优先级）
          3. 以 [trigger_time, trigger_time + emergency_horizon) 为规划窗口运行 MOALNS
          4. 锁定 [trigger_time, trigger_time + emergency_execution) 内的任务
          5. 返回 trigger_time + emergency_execution（新的 t_current）

        返回：新的 t_current
        """
        trigger_time  = event.trigger_time
        e_horizon_end = min(trigger_time + self.emergency_horizon, t_end)
        e_exec_end    = min(trigger_time + self.emergency_execution, t_end)

        rel_t  = (trigger_time - self.time_offset) / 3600
        e_type_label = "固定地点突发" if event.event_type == "fixed_location" else "船转向突发"
        print(f"\n{'★' * 70}")
        print(f"  ★ [{e_type_label}] 事件#{event.event_id}: {event.target_name}")
        print(f"  ★ 触发时刻: +{rel_t:.3f}h ({trigger_time:.1f}s)")
        print(f"  ★ 紧急重规划窗口: [{trigger_time:.0f}s, {e_horizon_end:.0f}s) "
              f"(+{(e_horizon_end-trigger_time)/60:.0f} min)")
        print(f"{'★' * 70}")

        # ── 构建紧急 SEEK 任务 ─────────────────────────────────
        em_task_id = self._next_emergency_task_id
        self._next_emergency_task_id -= 1

        if event.event_type == "ship_turn":
            # 船转向：使用真实船对象，注入其任务池
            event_ship = next(
                (s for s in self.all_ships if s.ship_id == event.ship_id), None)
            if event_ship is None:
                print(f"  ★ 警告: 找不到船ID={event.ship_id}，跳过本次事件！")
                return e_exec_end
            em_task = Task(
                task_id=em_task_id,
                freq=0,
                ship=event_ship,
                duration=event.duration,
                min_interval=0.0,
                task_type=TaskType.SEEK,
                dependency_list=[],
            )
            em_task.profit         = 10.0
            em_task.earliest_start = trigger_time
            em_task.latest_start   = e_horizon_end - event.duration
            # 注入任务池和后继映射（让普通 MOALNS 也能调度它）
            event_ship.tasks.append(em_task)
            self.all_tasks.append(em_task)
            self.successor_map[em_task_id] = []
            print(f"  ★ 突发 SEEK 任务已创建: task_id={em_task_id}"
                  f" 船{event.ship_id} duration={event.duration}s profit=10.0")

            # 安排紧急时隙（使用 schedule_emergency_task，按 ship_id 匹配窗口）
            em_st, _ = schedule_emergency_task(
                event=event,
                trigger_time=trigger_time,
                replan_end=e_horizon_end,
                emergency_task=em_task,
                global_satellites=self.global_satellites,
                committed_solution=self.committed_solution,
                committed_task_ids=self.committed_task_ids,
                next_task_id=self._next_emergency_task_id,
            )

        else:  # event_type == "fixed_location"
            # 固定地点：构造虚拟船对象（负ID），不注入全局任务池（不影响正常调度）
            virtual_ship = Ship(
                ship_id=em_task_id,   # 负ID，标识虚拟目标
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
            em_task.profit         = 10.0
            em_task.earliest_start = trigger_time
            em_task.latest_start   = e_horizon_end - event.duration
            print(f"  ★ 固定地点 SEEK 任务已创建: task_id={em_task_id}"
                  f" 目标={event.target_name} duration={event.duration}s profit=10.0")

            # 安排紧急时隙（使用 schedule_fixed_location_task，按目标名称查窗口）
            em_st, _ = schedule_fixed_location_task(
                event=event,
                trigger_time=trigger_time,
                replan_end=e_horizon_end,
                emergency_task=em_task,
                emergency_windows=emergency_windows,
                global_satellites=self.global_satellites,
                committed_solution=self.committed_solution,
                committed_task_ids=self.committed_task_ids,
                next_task_id=self._next_emergency_task_id,
            )

        if em_st is not None:
            rel_sched = (em_st.start_time - self.time_offset) / 3600
            print(f"  ★ 紧急 SEEK 已安排: SAT-{em_st.satellite_id+1:02d} "
                  f"[{em_st.start_time:.0f}s, {em_st.end_time:.0f}s] "
                  f"(+{rel_sched:.3f}h) 收益={em_st.profit:.1f}")
        else:
            print(f"  ★ 警告: 紧急窗口内未找到可用时隙，紧急 SEEK 无法立即安排！")

        # ── E3. 在紧急窗口内运行普通 RHC 逻辑（含 MOALNS 优化） ──
        # 截取本紧急时域的窗口
        e_horizon_sats = clip_windows_to_horizon(
            self.global_satellites, trigger_time, e_horizon_end)
        total_e_windows = sum(len(s.windows) for s in e_horizon_sats)
        print(f"  本紧急时域窗口总数: {total_e_windows}")

        # 筛选候选任务（突发 SEEK 已被锁定，此处调度其余普通任务）
        e_eligible = get_eligible_tasks_for_horizon(
            self.all_ships, trigger_time, e_horizon_end,
            self.committed_task_ids, self.committed_solution)
        print(f"  本紧急时域候选任务数: {len(e_eligible)}")
        e_new_count = 0  # 默认值，有任务时会被覆盖

        if e_eligible:
            # 构造初始解
            e_horizon_sol = build_horizon_initial_solution(
                e_eligible, e_horizon_sats,
                self.committed_solution,
                trigger_time, e_horizon_end,
                self.committed_task_ids)

            e_new_count = sum(
                1 for tid in e_horizon_sol.task_id_to_scheduled
                if tid not in self.committed_task_ids
            )
            print(f"  紧急初始解新调度任务数: {e_new_count}  "
                  f"收益: {e_horizon_sol.total_profit:.2f}")

            # MOALNS 优化（迭代次数减半，紧急情况下快速响应）
            if e_new_count > 0:
                e_eligible_ids = {t.task_id for t in e_eligible}
                e_local_succ_map = {}
                for t in e_eligible:
                    e_local_succ_map[t.task_id] = [
                        s for s in self.successor_map.get(t.task_id, [])
                        if s in e_eligible_ids
                    ]
                for tid in self.committed_task_ids:
                    if tid not in e_local_succ_map:
                        e_local_succ_map[tid] = [
                            s for s in self.successor_map.get(tid, [])
                            if s in e_eligible_ids
                        ]
                e_frozen = []
                for sat in e_horizon_sats:
                    for st in sat.scheduled_tasks:
                        if st.task_id in self.committed_task_ids:
                            e_frozen.append(st)

                print("  运行紧急 MOALNS 优化...")
                e_optimizer = MOALNSOptimizer(
                    satellites=e_horizon_sats,
                    successor_map=e_local_succ_map,
                    all_ships=self.all_ships,
                    plan_duration=e_horizon_end,
                    archive_max_size=30,
                    random_seed=self.random_seed + step_num + 7777,
                    frozen_tasks=e_frozen,
                )
                e_archive, _ = e_optimizer.run(
                    initial_sol=e_horizon_sol,
                    max_iterations=max(500, self.moalns_iterations // 4),
                    initial_segment_size=20,
                    min_remove=2,
                    max_remove=min(8, max(2, e_new_count // 3)),
                    init_temperature=30.0,
                    cooling_rate=0.997,
                    weight_decay=0.8,
                    no_improve_threshold=200,
                    max_restarts=2,
                    archive_refresh_interval=20,
                )
                best_e_sol, best_e_objs = e_archive.best_by_obj1()
                print(f"  紧急 MOALNS 优化后收益: {-best_e_objs[0]:.2f}")
                e_horizon_sol = best_e_sol
                for sat in e_horizon_sats:
                    sat.scheduled_tasks = list(
                        e_horizon_sol.satellite_schedules.get(sat.sat_id, []))
                    sat.invalidate_cache()

            # 锁定执行窗口内的任务
            e_newly_committed = commit_tasks_in_execution_window(
                e_horizon_sol, trigger_time, e_exec_end,
                self.committed_solution, self.committed_task_ids,
                self.global_satellites)
            print(f"  ★ 紧急重规划新锁定任务: {e_newly_committed}")
        else:
            print("  紧急时域内无可调度任务。")
            e_newly_committed = 0

        from Main import compute_objective
        full_obj, raw_p, bonus = compute_objective(
            self.committed_solution, self.all_ships, self.global_satellites)
        print(f"  ★ 累计锁定任务: {len(self.committed_task_ids)}/{total_tasks}")
        print(f"  ★ 累计收益: {self.committed_solution.total_profit:.2f}  "
              f"含奖励: {full_obj:.2f}")

        # 记录统计
        self.step_stats.append({
            "step": step_num,          # 已在调用方递增
            "step_type": f"emergency#{event.event_id}",
            "horizon_start": trigger_time,
            "horizon_end": e_horizon_end,
            "execution_end": e_exec_end,
            "eligible_tasks": len(e_eligible) if e_eligible else 0,
            "new_scheduled": e_new_count if e_eligible else 0,
            "newly_committed": e_newly_committed,
            "total_committed": len(self.committed_task_ids),
            "total_profit": self.committed_solution.total_profit,
        })

        print(f"{'★' * 70}")
        # 紧急执行完毕后，新的 t_current = trigger_time + emergency_execution
        return e_exec_end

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
    """执行 RHC 滚动时域调度（含事件驱动即时重规划）"""
    # 注意：窗口数据从 86400s（第24h）开始，持续到约172800s（第48h）
    # 因此规划区间为 [86400, 172800)，时长仍为 86400s（24h）
    controller = RHCController(
        time_offset=86400.0,       # 窗口数据起始时间偏移（秒）
        total_duration=86400.0,    # 规划总时长 24小时
        horizon_length=10800.0,    # 规划窗口 3小时
        execution_step=3600.0,     # 执行步长 1小时
        moalns_iterations=2000,    # 每步MOALNS迭代数
        num_ships=100,
        num_satellites=12,
        csv_path=r"D:\desktop\data\全球\100艘船的航迹\ShipTraj.csv",
        random_seed=42,
        output_dir=r"D:\desktop\毕设\pythonProject\Sea\results_rhc",
        # ── 事件驱动参数 ──────────────────────────────
        emergency_horizon=1800.0,  # 紧急重规划窗口 30 分钟
        emergency_execution=1800.0, # 紧急执行步长 30 分钟（全部锁定）
        emergency_windows_file=r"D:\desktop\data\fixed_access_windows.txt",
        num_emergency_events=10,   # 随机触发的突发事件数量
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
