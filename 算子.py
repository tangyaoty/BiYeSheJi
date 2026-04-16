import random
from abc import ABC, abstractmethod
from typing import List, Set,Dict, Tuple, Optional
from Model import Satellite,Solution,ScheduledTask,Task,ConstraintChecker,compute_track_profit

#--------------------------破坏算子--------------------
#dd
class DestroyHeu(ABC):
    def __init__(self, heur_id: int):
        self.Heur_Id = heur_id
        self.CalledTimes = 0
        self.score = 0
        self.type = "Destroy"

    @abstractmethod
    def destroy(self, solution: Solution, size_of_bank: int,
                successor_map: Dict[int, List[int]], rng: random.Random) -> List[int]:
        """返回要删除的任务ID列表"""
        pass

class RepairHeu(ABC):
    def __init__(self, heur_id: int):
        self.Heur_Id = heur_id
        self.CalledTimes = 0
        self.score = 0
        self.type = "Repair"

    @abstractmethod
    def repair(self, solution: Solution, bank: List[Task],satellites:List[Satellite],
               successor_map: Dict[int, List[int]], rng: random.Random) -> float:
        """
        将bank中的任务插入到solution中，返回本次插入新增的总收益
        注意：插入成功后，应从bank中移除该任务（或在外部由调用者处理）
        这里我们约定，repair方法会修改bank（移除已插入的任务），并修改solution
        """
        pass

class GreedyProfitRepair(RepairHeu):
    """按收益降序贪心插入，实时检查窗口、能源和冲突"""
    def __init__(self, satellites: List[Satellite], plan_duration: float = 86400.0):
        super().__init__(0)
        self.plan_duration = plan_duration

    def repair(self, solution: Solution, bank: List[Task],satellites:List[Satellite],
               successor_map: Dict[int, List[int]], rng: random.Random) -> float:
        # 按收益降序排序（TRACK 任务用预估最大收益 3 参与排序）
        bank.sort(key=lambda t: 3.0 * t.profit_scale if t.task_type.value == "Track" else t.profit, reverse=True)
        added_profit = 0.0
        i = 0
        while i < len(bank):
            task = bank[i]

            # 依赖检查：所有直接前驱必须在解中
            deps_ok = all(dep.task_id in solution.task_id_to_scheduled
                          for dep in task.dependency_list)
            if not deps_ok:
                i += 1
                continue

            # 计算任务的最早和最晚开始时间（基于依赖和跟踪约束）
            earliest, latest = self._compute_time_window(task, solution)
            task.earliest_start = earliest
            task.latest_start = latest
            # 尝试所有卫星的对应窗口
            best_sat = None
            best_window = None
            best_start = None

            for sat in satellites:
                # 统一使用 sat.windows
                windows = sat.windows

                candidate_windows = ConstraintChecker.filter_by_window_type(task, windows)

                for window in candidate_windows:
                    # 枚举窗口内所有空闲区间（限制在任务时间约束范围内）
                    free_intervals = window.get_free_intervals(
                        query_start=earliest,
                        query_end=min(window.end_time, latest + task.duration)
                    )
                    for free_s, free_e in free_intervals:
                        # 空闲区间需能容纳完整任务
                        if free_e - free_s < task.duration:
                            continue
                        # 在空闲区间内，取最早可行开始时间
                        cand_start = max(free_s, earliest)
                        if cand_start + task.duration > free_e:
                            continue
                        # latest 约束
                        if cand_start > latest:
                            continue

                        # C3：依赖任务必须在当前任务开始前完成
                        if not ConstraintChecker.check_c3_dependency(
                                task, cand_start, solution):
                            continue
                        # C1：跨踪任务前序顺序检查
                        if not ConstraintChecker.check_c1_track_window(
                                task, cand_start, solution):
                            continue
                        # 检查卫星任务冲突 (C5)
                        if not ConstraintChecker.check_c5_no_overlap(
                                sat, cand_start, cand_start + task.duration):
                            continue

                        # 检查能源约束 (C2)
                        if not ConstraintChecker.check_c2_orbit_energy(
                                sat, task, cand_start):
                            continue

                        # 选择最早开始时间对应的窗口
                        if best_start is None or cand_start < best_start:
                            best_start = cand_start
                            best_sat = sat
                            best_window = window
                        break  # 当前窗口已找到最早可行点，不再遍历后续空闲区间

            if best_sat is not None:
                # 执行插入（再次确认窗口空闲，防御性检查）
                end_time = best_start + task.duration
                if not best_window.is_available(best_start, end_time):
                    i += 1
                    continue
                # TRACK 任务：计算时变收益并更新 task.profit
                if task.task_type.value == "Track":
                    if task.prev_track_task and task.prev_track_task.task_id in solution.task_id_to_scheduled:
                        prev_st = solution.task_id_to_scheduled[task.prev_track_task.task_id]
                        L = prev_st.start_time + task.min_interval
                    elif task.dependency_list and task.dependency_list[0].task_id in solution.task_id_to_scheduled:
                        dep_st = solution.task_id_to_scheduled[task.dependency_list[0].task_id]
                        L = dep_st.start_time + task.min_interval
                    else:
                        L = best_start
                    task.profit = compute_track_profit(best_start, L) * task.profit_scale
                best_window.occupy(best_start, end_time)          # 占用窗口时间段
                st = ScheduledTask(
                    demand_task=task,
                    satellite_id=best_sat.sat_id,
                    start_time=best_start,
                    end_time=end_time
                )
                st.window = best_window                           # 记录窗口引用
                best_sat.add_scheduled_task(st)                   # 更新卫星任务列表
                solution.add_task(best_sat.sat_id, st)            # 加入解
                added_profit += st.profit
                # 从 bank 中移除
                bank.pop(i)
                # 继续检查下一个（i 不变，因为 pop 后索引前移）
            else:
                i += 1
        return added_profit

    def _compute_time_window(self, task: Task, solution: Solution) -> Tuple[float, float]:
        """
        计算任务允许的开始时间范围 [earliest, latest]。
        earliest 继承 task.earliest_start（由调用方根据规划窗口/依赖设置），
        确保不早于规划窗口起点，避免 RHC 模式下任务被安排到窗口之前的时间。
        """
        plan_duration = self.plan_duration
        # 继承调用方已算好的 earliest_start；未设置（=-1）时默认 0
        earliest = task.earliest_start if task.earliest_start >= 0 else 0.0
        latest = plan_duration - task.duration

        # 依赖约束：必须在所有依赖结束后才能开始
        for dep in task.dependency_list:
            dep_st = solution.task_id_to_scheduled.get(dep.task_id)
            if dep_st:
                earliest = max(earliest, dep_st.end_time)

        # 跟踪任务前序约束（只要求在前序结束后开始，收益函数负责软惩罚时间偏差）
        if task.task_type.value == "Track" and task.prev_track_task:
            prev_st = solution.task_id_to_scheduled.get(task.prev_track_task.task_id)
            if prev_st:
                earliest = max(earliest, prev_st.end_time)

        return earliest, latest



# ============================================================
# 新增破坏算子2：ShipClusterDestroy（船舶链路破坏）
# ============================================================
class ShipClusterDestroy(DestroyHeu):
    """
    随机选一艘或多艘船，将其所有已调度任务（含后继链路）整体删除。
    为整条任务链重新规划提供机会，有效探索大幅变化的解空间。
    """
    def __init__(self):
        super().__init__(3)

    def destroy(self, solution: Solution, size_of_bank: int,
                successor_map: Dict[int, List[int]], rng: random.Random) -> List[int]:
        # 排除冻结任务
        all_scheduled = [st for st in solution.task_id_to_scheduled.values()
                         if st.task_id not in solution.frozen_task_ids]
        if not all_scheduled:
            return []

        # 收集已调度任务中涉及的船舶ID
        ship_ids = list({st.demand_task.ship_id for st in all_scheduled})
        if not ship_ids:
            return []

        rng.shuffle(ship_ids)
        to_remove = set()

        for ship_id in ship_ids:
            if len(to_remove) >= size_of_bank:
                break
            # 找出该船的所有已调度任务
            ship_tasks = [st for st in all_scheduled
                          if st.demand_task.ship_id == ship_id
                          and st.task_id not in to_remove]
            for st in ship_tasks:
                cluster = self._collect_successors(st.task_id, successor_map, solution)
                to_remove.update(cluster)

        return list(to_remove)[:size_of_bank]

    def _collect_successors(self, start_tid: int, successor_map: Dict[int, List[int]],
                            solution: Solution) -> Set[int]:
        visited = set()
        stack = [start_tid]
        while stack:
            tid = stack.pop()
            if tid in visited:
                continue
            visited.add(tid)
            for succ in successor_map.get(tid, []):
                if succ in solution.task_id_to_scheduled:
                    stack.append(succ)
        return visited


# ============================================================
# 新增修复算子：RegretRepair（遗憾值修复）
# ============================================================
class RegretRepair(RepairHeu):
    """
    遗憾值修复算子：
    对bank中每个可安排的任务，计算其在所有可行位置中
    最优与次优插入收益之差（遗憾值）。
    优先插入遗憾值最大的任务，避免贪心策略的局部最优。
    """
    def __init__(self, satellites: List[Satellite], k: int = 2, plan_duration: float = 86400.0):
        super().__init__(1)
        self.k = k  # 考虑前k优位置
        self.plan_duration = plan_duration

    def repair(self, solution: Solution, bank: List[Task], satellites: List[Satellite],
               successor_map: Dict[int, List[int]], rng: random.Random) -> float:
        added_profit = 0.0

        while bank:
            best_task_idx = None
            best_task_regret = -float('inf')
            best_task_insertion = None  # (sat, window, start, profit)

            scheduled_any = False

            for i, task in enumerate(bank):
                # 依赖检查
                deps_ok = all(dep.task_id in solution.task_id_to_scheduled
                              for dep in task.dependency_list)
                if not deps_ok:
                    continue

                # 计算时间窗
                earliest, latest = self._compute_time_window(task, solution)
                if earliest > latest:
                    continue

                # 更新 task 的 earliest/latest 以便 filter_by_window_type 使用
                task.earliest_start = earliest
                task.latest_start = latest

                # 枚举所有可行插入位置，按 profit/duration 降序取前 k 个
                candidates = []
                for sat in satellites:
                    windows = sat.windows

                    candidate_windows = ConstraintChecker.filter_by_window_type(task, windows)

                    for window in candidate_windows:
                        # 枚举空闲区间，找所有可行开始时间
                        free_intervals = window.get_free_intervals(
                            query_start=earliest,
                            query_end=min(window.end_time, latest + task.duration)
                        )
                        for free_s, free_e in free_intervals:
                            if free_e - free_s < task.duration:
                                continue
                            cand_start = max(free_s, earliest)
                            if cand_start + task.duration > free_e:
                                continue
                            if cand_start > latest:
                                continue
                            if not ConstraintChecker.check_c3_dependency(
                                    task, cand_start, solution):
                                continue
                            if not ConstraintChecker.check_c1_track_window(
                                    task, cand_start, solution):
                                continue
                            if not ConstraintChecker.check_c5_no_overlap(
                                    sat, cand_start, cand_start + task.duration):
                                continue
                            if not ConstraintChecker.check_c2_orbit_energy(
                                    sat, task, cand_start):
                                continue
                            # TRACK 任务计算实际时变收益
                            if task.task_type.value == "Track":
                                if task.prev_track_task and task.prev_track_task.task_id in solution.task_id_to_scheduled:
                                    prev_st_t = solution.task_id_to_scheduled[task.prev_track_task.task_id]
                                    L_cand = prev_st_t.start_time + task.min_interval
                                elif task.dependency_list and task.dependency_list[0].task_id in solution.task_id_to_scheduled:
                                    dep_st_t = solution.task_id_to_scheduled[task.dependency_list[0].task_id]
                                    L_cand = dep_st_t.start_time + task.min_interval
                                else:
                                    L_cand = cand_start
                                cand_profit = compute_track_profit(cand_start, L_cand)
                            else:
                                cand_profit = task.profit
                            candidates.append((cand_profit, sat, window, cand_start))
                            break  # 每个窗口取最早可行点即可

                if not candidates:
                    continue

                scheduled_any = True
                # 按 profit 降序排序（同profit时取更早）
                candidates.sort(key=lambda x: (-x[0], x[3]))

                best_profit_val = candidates[0][0]
                # 次优：第 k 个（若不足则为0）
                kth_profit_val = candidates[min(self.k - 1, len(candidates) - 1)][0] \
                    if len(candidates) >= 2 else 0

                regret = best_profit_val - kth_profit_val

                if regret > best_task_regret:
                    best_task_regret = regret
                    best_task_idx = i
                    _, b_sat, b_win, b_start = candidates[0]
                    best_task_insertion = (b_sat, b_win, b_start)

            if best_task_idx is None or best_task_insertion is None:
                # 没有任何可安排的任务
                break

            # 执行插入
            task = bank[best_task_idx]
            b_sat, b_win, b_start = best_task_insertion
            end_time = b_start + task.duration
            # 安全验证：再次确认窗口空闲（防御性检查）
            if not b_win.is_available(b_start, end_time):
                bank.pop(best_task_idx)
                continue
            # TRACK 任务：插入前计算并更新 task.profit
            if task.task_type.value == "Track":
                if task.prev_track_task and task.prev_track_task.task_id in solution.task_id_to_scheduled:
                    prev_st_r = solution.task_id_to_scheduled[task.prev_track_task.task_id]
                    L_ins = prev_st_r.start_time + task.min_interval
                elif task.dependency_list and task.dependency_list[0].task_id in solution.task_id_to_scheduled:
                    dep_st_r = solution.task_id_to_scheduled[task.dependency_list[0].task_id]
                    L_ins = dep_st_r.start_time + task.min_interval
                else:
                    L_ins = b_start
                task.profit = compute_track_profit(b_start, L_ins)
            b_win.occupy(b_start, end_time)
            st = ScheduledTask(
                demand_task=task,
                satellite_id=b_sat.sat_id,
                start_time=b_start,
                end_time=end_time
            )
            st.window = b_win                   # 记录窗口引用
            b_sat.add_scheduled_task(st)
            solution.add_task(b_sat.sat_id, st)
            added_profit += st.profit
            bank.pop(best_task_idx)

        return added_profit

    def _compute_time_window(self, task: Task, solution: Solution) -> Tuple[float, float]:
        """
        计算任务允许的开始时间范围 [earliest, latest]。
        earliest 继承 task.earliest_start（由调用方根据规划窗口/依赖设置），
        确保不早于规划窗口起点。
        """
        plan_duration = self.plan_duration
        earliest = task.earliest_start if task.earliest_start >= 0 else 0.0
        latest = plan_duration - task.duration

        for dep in task.dependency_list:
            dep_st = solution.task_id_to_scheduled.get(dep.task_id)
            if dep_st:
                earliest = max(earliest, dep_st.end_time)

        if task.task_type.value == "Track" and task.prev_track_task:
            prev_st = solution.task_id_to_scheduled.get(task.prev_track_task.task_id)
            if prev_st:
                earliest = max(earliest, prev_st.end_time)

        return earliest, latest


# ============================================================
# LoadBalanceDestroy（负载均衡破坏）
# ============================================================
class LoadBalanceDestroy(DestroyHeu):
    """
    找出当前调度时长最长（负载最高）的卫星，
    删除其上收益最低的若干任务（含后继），
    释放该卫星压力，促进多目标中的负载均衡目标。
    """
    def __init__(self):
        super().__init__(4)

    def destroy(self, solution: Solution, size_of_bank: int,
                successor_map: Dict[int, List[int]], rng: random.Random) -> List[int]:
        all_scheduled = [st for st in solution.task_id_to_scheduled.values()
                         if st.task_id not in solution.frozen_task_ids]
        if not all_scheduled:
            return []

        # 统计各卫星总调度时长（负载）
        sat_load: Dict[int, float] = {}
        sat_tasks_map: Dict[int, List] = {}
        for st in all_scheduled:
            sid = st.satellite_id
            sat_load[sid] = sat_load.get(sid, 0.0) + (st.end_time - st.start_time)
            sat_tasks_map.setdefault(sid, []).append(st)

        if not sat_load:
            return []

        # 按负载降序加权轮盘选择目标卫星（偏向最重卫星但保留随机性）
        sat_ids = list(sat_load.keys())
        loads   = [sat_load[s] for s in sat_ids]
        max_load = max(loads)
        weights = [(l / max_load) ** 2 for l in loads]
        total_w = sum(weights)
        r = rng.random() * total_w
        cum = 0.0
        target_sid = sat_ids[-1]
        for sid, w in zip(sat_ids, weights):
            cum += w
            if r <= cum:
                target_sid = sid
                break

        # 对目标卫星上的任务按收益升序排列（加 10% 随机扰动，优先删低收益）
        tasks_on_sat = sat_tasks_map[target_sid]
        tasks_on_sat.sort(key=lambda x: x.profit * (1 + 0.1 * rng.random()))

        to_remove: Set[int] = set()
        for st in tasks_on_sat:
            if len(to_remove) >= size_of_bank:
                break
            if st.task_id in to_remove:
                continue
            cluster = self._collect_successors(st.task_id, successor_map, solution)
            to_remove.update(cluster)

        return list(to_remove)[:size_of_bank]

    def _collect_successors(self, start_tid: int, successor_map: Dict[int, List[int]],
                            solution: Solution) -> Set[int]:
        visited: Set[int] = set()
        stack = [start_tid]
        while stack:
            tid = stack.pop()
            if tid in visited:
                continue
            visited.add(tid)
            for succ in successor_map.get(tid, []):
                if succ in solution.task_id_to_scheduled:
                    stack.append(succ)
        return visited


# ============================================================
# IntervalDestroy（时间区间破坏）
# ============================================================
class IntervalDestroy(DestroyHeu):
    """
    随机选取一段时间区间（默认 1~3 小时），
    删除所有开始时间落在此区间内的任务（含后继），
    强制 ALNS 对该时段进行全面重规划，有效跳出局部最优。
    """
    def __init__(self, min_interval_s: float = 3600.0, max_interval_s: float = 10800.0):
        super().__init__(5)
        self.min_interval_s = min_interval_s
        self.max_interval_s = max_interval_s

    def destroy(self, solution: Solution, size_of_bank: int,
                successor_map: Dict[int, List[int]], rng: random.Random) -> List[int]:
        all_scheduled = [st for st in solution.task_id_to_scheduled.values()
                         if st.task_id not in solution.frozen_task_ids]
        if not all_scheduled:
            return []

        t_min = min(st.start_time for st in all_scheduled)
        t_max = max(st.start_time for st in all_scheduled)
        if t_max <= t_min:
            rng.shuffle(all_scheduled)
            return [st.task_id for st in all_scheduled[:size_of_bank]]

        interval_len = rng.uniform(self.min_interval_s, self.max_interval_s)
        interval_len = min(interval_len, t_max - t_min)
        interval_start = rng.uniform(t_min, t_max - interval_len)
        interval_end   = interval_start + interval_len

        in_interval = [st for st in all_scheduled
                       if interval_start <= st.start_time < interval_end]

        to_remove: Set[int] = set()
        for st in in_interval:
            if len(to_remove) >= size_of_bank:
                break
            if st.task_id in to_remove:
                continue
            cluster = self._collect_successors(st.task_id, successor_map, solution)
            to_remove.update(cluster)

        # 若区间内任务不足，随机补充
        if len(to_remove) < size_of_bank:
            outside = [st for st in all_scheduled if st.task_id not in to_remove]
            rng.shuffle(outside)
            for st in outside:
                if len(to_remove) >= size_of_bank:
                    break
                cluster = self._collect_successors(st.task_id, successor_map, solution)
                to_remove.update(cluster)

        return list(to_remove)[:size_of_bank]

    def _collect_successors(self, start_tid: int, successor_map: Dict[int, List[int]],
                            solution: Solution) -> Set[int]:
        visited: Set[int] = set()
        stack = [start_tid]
        while stack:
            tid = stack.pop()
            if tid in visited:
                continue
            visited.add(tid)
            for succ in successor_map.get(tid, []):
                if succ in solution.task_id_to_scheduled:
                    stack.append(succ)
        return visited


# ============================================================
# 新增修复算子3：EarliestCompletionRepair（最早完成时间优先修复）
# ============================================================
class EarliestCompletionRepair(RepairHeu):
    """
    最早完成时间优先修复：
    对所有可行插入位置，选择 end_time（= start + duration）最小的位置，
    尽早完成任务以为后续任务释放窗口资源。
    适合 RHC "规划3h执行1h" 模式下窗口紧张的场景。
    """
    def __init__(self, satellites: List[Satellite], plan_duration: float = 86400.0):
        super().__init__(2)
        self.plan_duration = plan_duration

    def repair(self, solution: Solution, bank: List[Task], satellites: List[Satellite],
               successor_map: Dict[int, List[int]], rng: random.Random) -> float:
        # 拓扑优先：未满足依赖的任务排后面
        bank.sort(key=lambda t: (
            sum(1 for dep in t.dependency_list
                if dep.task_id not in solution.task_id_to_scheduled),
            t.task_type.value
        ))

        added_profit = 0.0
        i = 0
        while i < len(bank):
            task = bank[i]

            deps_ok = all(dep.task_id in solution.task_id_to_scheduled
                          for dep in task.dependency_list)
            if not deps_ok:
                i += 1
                continue

            earliest, latest = self._compute_time_window(task, solution)
            task.earliest_start = earliest
            task.latest_start   = latest

            best_end    = float('inf')
            best_sat    = None
            best_window = None
            best_start  = None

            for sat in satellites:
                candidate_windows = ConstraintChecker.filter_by_window_type(task, sat.windows)
                for window in candidate_windows:
                    free_intervals = window.get_free_intervals(
                        query_start=earliest,
                        query_end=min(window.end_time, latest + task.duration)
                    )
                    for free_s, free_e in free_intervals:
                        if free_e - free_s < task.duration:
                            continue
                        cand_start = max(free_s, earliest)
                        if cand_start + task.duration > free_e:
                            continue
                        if cand_start > latest:
                            continue
                        if not ConstraintChecker.check_c3_dependency(task, cand_start, solution):
                            continue
                        if not ConstraintChecker.check_c1_track_window(task, cand_start, solution):
                            continue
                        if not ConstraintChecker.check_c5_no_overlap(sat, cand_start, cand_start + task.duration):
                            continue
                        if not ConstraintChecker.check_c2_orbit_energy(sat, task, cand_start):
                            continue
                        cand_end = cand_start + task.duration
                        if cand_end < best_end:
                            best_end    = cand_end
                            best_start  = cand_start
                            best_sat    = sat
                            best_window = window
                        break

            if best_sat is not None:
                end_time = best_start + task.duration
                if not best_window.is_available(best_start, end_time):
                    i += 1
                    continue
                if task.task_type.value == "Track":
                    if task.prev_track_task and task.prev_track_task.task_id in solution.task_id_to_scheduled:
                        prev_st = solution.task_id_to_scheduled[task.prev_track_task.task_id]
                        L = prev_st.start_time + task.min_interval
                    elif task.dependency_list and task.dependency_list[0].task_id in solution.task_id_to_scheduled:
                        dep_st = solution.task_id_to_scheduled[task.dependency_list[0].task_id]
                        L = dep_st.start_time + task.min_interval
                    else:
                        L = best_start
                    task.profit = compute_track_profit(best_start, L) * task.profit_scale
                best_window.occupy(best_start, end_time)
                st = ScheduledTask(
                    demand_task=task,
                    satellite_id=best_sat.sat_id,
                    start_time=best_start,
                    end_time=end_time,
                )
                st.window = best_window
                best_sat.add_scheduled_task(st)
                solution.add_task(best_sat.sat_id, st)
                added_profit += st.profit
                bank.pop(i)
            else:
                i += 1
        return added_profit

    def _compute_time_window(self, task: Task, solution: Solution) -> Tuple[float, float]:
        earliest = task.earliest_start if task.earliest_start >= 0 else 0.0
        latest   = self.plan_duration - task.duration
        for dep in task.dependency_list:
            dep_st = solution.task_id_to_scheduled.get(dep.task_id)
            if dep_st:
                earliest = max(earliest, dep_st.end_time)
        if task.task_type.value == "Track" and task.prev_track_task:
            prev_st = solution.task_id_to_scheduled.get(task.prev_track_task.task_id)
            if prev_st:
                earliest = max(earliest, prev_st.end_time)
        return earliest, latest


