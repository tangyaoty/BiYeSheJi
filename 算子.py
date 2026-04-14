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
#随机
class RandomDestroy(DestroyHeu):
    def __init__(self):
        super().__init__(0)

    def destroy(self, solution: Solution, size_of_bank: int,#想要删除的任务数量
                successor_map: Dict[int, List[int]], rng: random.Random) -> List[int]:
        # 获取所有已调度任务ID（排除冻结任务）
        all_task_ids = [tid for tid in solution.task_id_to_scheduled.keys()
                        if tid not in solution.frozen_task_ids]
        if not all_task_ids:
            return []

        # 随机打乱
        rng.shuffle(all_task_ids)
        to_remove = set()
        for tid in all_task_ids:
            if tid in to_remove:
                continue
            # 收集该任务及其所有后继
            cluster = self._collect_successors(tid, successor_map, solution) #后继映射表
            # 将cluster加入to_remove
            to_remove.update(cluster)
            if len(to_remove) >= size_of_bank:
                break
        # 如果还不够，继续从剩余任务中随机补充
        return list(to_remove)[:size_of_bank]

    def _collect_successors(self, start_tid: int, successor_map: Dict[int, List[int]],
                            solution: Solution) -> Set[int]:
        """递归收集所有后继（包括自身）""" #DFS（深度优先搜索） 找所有后继
        visited = set()
        stack = [start_tid] #栈
        while stack:
            tid = stack.pop()
            if tid in visited:
                continue
            visited.add(tid)
            for succ in successor_map.get(tid, []):
                if succ in solution.task_id_to_scheduled:  # 只考虑已调度的后继
                    stack.append(succ)
        return visited
'''
    前驱映射：predecessor_map: Dict[int, List[int]]
    后继映射：successor_map: Dict[int, List[int]]
    这个是由于我的任务具有这个特点，所以需要构建的东西
'''
#收益
class ProfitDestroy(DestroyHeu):
    def __init__(self):
        super().__init__(1)

    def destroy(self, solution: Solution, size_of_bank: int,
                successor_map: Dict[int, List[int]], rng: random.Random) -> List[int]:
        # 计算每个任务的收益，并加入随机扰动（排除冻结任务）
        task_profits = []
        for tid, st in solution.task_id_to_scheduled.items():
            if tid in solution.frozen_task_ids:
                continue
            # 收益加随机扰动
            perturbed = st.profit * (1 + 0.1 * rng.random())  # 10%扰动
            task_profits.append((tid, perturbed))

        # 按扰动后收益升序排序（优先删收益低的）
        task_profits.sort(key=lambda x: x[1])

        to_remove = set()
        for tid, _ in task_profits:
            if tid in to_remove:
                continue
            cluster = self._collect_successors(tid, successor_map, solution)
            to_remove.update(cluster)
            if len(to_remove) >= size_of_bank:
                break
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
# 新增破坏算儇1：TimeWindowDestroy
# ============================================================
class TimeWindowDestroy(DestroyHeu):
    """
    选取某颗卫星上任务最密集的时间区段，集中删除其中的任务。
    释放连续的窗口空间，为收益更高的任务批量插入创造机会。
    """
    def __init__(self):
        super().__init__(2)

    def destroy(self, solution: Solution, size_of_bank: int,
                successor_map: Dict[int, List[int]], rng: random.Random) -> List[int]:
        # 排除冻结任务
        all_scheduled = [st for st in solution.task_id_to_scheduled.values()
                         if st.task_id not in solution.frozen_task_ids]
        if not all_scheduled:
            return []

        # 按卫星分组任务
        sat_tasks: Dict[int, List] = {}
        for st in all_scheduled:
            sat_tasks.setdefault(st.satellite_id, []).append(st)

        # 找出任务数最多的卫星（目标卫星随机加权选择）
        sat_ids = list(sat_tasks.keys())
        weights = [len(sat_tasks[s]) for s in sat_ids]
        total_w = sum(weights)
        r = rng.random() * total_w
        cum = 0.0
        target_sat_id = sat_ids[-1]
        for sid, w in zip(sat_ids, weights):
            cum += w
            if r <= cum:
                target_sat_id = sid
                break

        tasks_on_sat = sorted(sat_tasks[target_sat_id], key=lambda x: x.start_time)
        if not tasks_on_sat:
            return []

        # 随机选一个任务作为中心，扩展到指定数量
        center_idx = rng.randint(0, len(tasks_on_sat) - 1)
        center_time = tasks_on_sat[center_idx].start_time

        # 按距离中心时间排序，选最近的 size_of_bank 个
        sorted_by_dist = sorted(tasks_on_sat,
                                key=lambda x: abs(x.start_time - center_time))
        to_remove = set()
        for st in sorted_by_dist:
            if len(to_remove) >= size_of_bank:
                break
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
# 新增破坏算子3：LoadBalanceDestroy（负载均衡破坏）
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
# 新增破坏算子4：IntervalDestroy（时间区间破坏）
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
# 新增破坏算子5：TailDestroy（依赖链尾部破坏）
# ============================================================
class TailDestroy(DestroyHeu):
    """
    在已调度的依赖链中，随机选取若干可切割节点，
    删除该节点的所有已调度后继任务，
    为整条链的后半段重新寻找更优调度时机。
    针对 SEEK→IDENTIFY→TRACK 强依赖链结构设计。
    """
    def __init__(self):
        super().__init__(6)

    def destroy(self, solution: Solution, size_of_bank: int,
                successor_map: Dict[int, List[int]], rng: random.Random) -> List[int]:
        all_scheduled = [st for st in solution.task_id_to_scheduled.values()
                         if st.task_id not in solution.frozen_task_ids]
        if not all_scheduled:
            return []

        # 找出有已调度后继的节点（可切割点）
        cuttable = [
            st for st in all_scheduled
            if any(succ in solution.task_id_to_scheduled
                   for succ in successor_map.get(st.task_id, []))
        ]

        if not cuttable:
            # 无可切割点，退化为随机删除
            rng.shuffle(all_scheduled)
            to_remove: Set[int] = set()
            for st in all_scheduled:
                if len(to_remove) >= size_of_bank:
                    break
                cluster = self._collect_successors(st.task_id, successor_map, solution)
                to_remove.update(cluster)
            return list(to_remove)[:size_of_bank]

        rng.shuffle(cuttable)
        to_remove = set()
        for cut_st in cuttable:
            if len(to_remove) >= size_of_bank:
                break
            # 只删后继，保留切割点本身
            for succ_id in successor_map.get(cut_st.task_id, []):
                if succ_id in solution.task_id_to_scheduled and succ_id not in to_remove:
                    cluster = self._collect_successors(succ_id, successor_map, solution)
                    to_remove.update(cluster)

        # 仍不足则把切割点本身也纳入
        if len(to_remove) < size_of_bank:
            for cut_st in cuttable:
                if cut_st.task_id not in to_remove:
                    cluster = self._collect_successors(cut_st.task_id, successor_map, solution)
                    to_remove.update(cluster)
                if len(to_remove) >= size_of_bank:
                    break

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


# ============================================================
# 新增修复算子4：LoadAwareRepair（负载均衡感知修复）
# ============================================================
class LoadAwareRepair(RepairHeu):
    """
    负载均衡感知修复：
    插入候选位置的评分 = profit - λ * Δstd，
    其中 Δstd 为插入后目标卫星负载增加引起的标准差变化量（近似估算）。
    λ 控制均衡惩罚强度，默认 0.5。
    直接将负载均衡目标内化到修复过程，与多目标函数保持一致。
    """
    def __init__(self, satellites: List[Satellite],
                 plan_duration: float = 86400.0,
                 load_lambda: float = 0.5):
        super().__init__(3)
        self.plan_duration = plan_duration
        self.load_lambda   = load_lambda

    def repair(self, solution: Solution, bank: List[Task], satellites: List[Satellite],
               successor_map: Dict[int, List[int]], rng: random.Random) -> float:
        bank.sort(
            key=lambda t: 3.0 * t.profit_scale if t.task_type.value == "Track" else t.profit,
            reverse=True
        )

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

            # 预计算当前各卫星负载，用于 Δstd 近似
            sat_loads = self._compute_sat_loads(solution, satellites)
            current_std = self._load_std(sat_loads)

            best_score      = -float('inf')
            best_sat        = None
            best_window     = None
            best_start      = None
            best_profit_val = 0.0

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

                        if task.task_type.value == "Track":
                            if task.prev_track_task and task.prev_track_task.task_id in solution.task_id_to_scheduled:
                                prev_st = solution.task_id_to_scheduled[task.prev_track_task.task_id]
                                L = prev_st.start_time + task.min_interval
                            elif task.dependency_list and task.dependency_list[0].task_id in solution.task_id_to_scheduled:
                                dep_st = solution.task_id_to_scheduled[task.dependency_list[0].task_id]
                                L = dep_st.start_time + task.min_interval
                            else:
                                L = cand_start
                            cand_profit = compute_track_profit(cand_start, L) * task.profit_scale
                        else:
                            cand_profit = task.profit

                        # 近似 Δstd：只更新目标卫星负载
                        new_loads = dict(sat_loads)
                        new_loads[sat.sat_id] = new_loads.get(sat.sat_id, 0.0) + task.duration
                        new_std = self._load_std(new_loads)
                        delta_std = new_std - current_std

                        score = cand_profit - self.load_lambda * delta_std
                        if score > best_score:
                            best_score      = score
                            best_start      = cand_start
                            best_sat        = sat
                            best_window     = window
                            best_profit_val = cand_profit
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

    @staticmethod
    def _compute_sat_loads(solution: Solution, satellites: List[Satellite]) -> Dict[int, float]:
        """计算当前解中每颗卫星的总调度时长（负载）"""
        loads: Dict[int, float] = {sat.sat_id: 0.0 for sat in satellites}
        for sat_id, tasks in solution.satellite_schedules.items():
            loads[sat_id] = sum(st.end_time - st.start_time for st in tasks)
        return loads

    @staticmethod
    def _load_std(loads: Dict[int, float]) -> float:
        """计算负载标准差"""
        if not loads:
            return 0.0
        vals = list(loads.values())
        mean = sum(vals) / len(vals)
        variance = sum((v - mean) ** 2 for v in vals) / len(vals)
        return variance ** 0.5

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


# ============================================================
# 新增破坏算子7：OrbitPressureDestroy（轨道能耗压力破坏）
# ============================================================
class OrbitPressureDestroy(DestroyHeu):
    """
    找出 C2 约束最紧张的轨道圈（12 h 为一轨道周期），
    删除该圈内收益最低的若干任务（含后继），
    直接释放轨道能耗配额，为高价值任务的后续插入腾出空间。

    动机：很多任务无法插入并非"没有可见窗口"，而是目标轨道的
    成像时间配额已被低收益任务占满（C2 能耗约束触发），
    这个算子直接针对该瓶颈发力。
    """
    def __init__(self, orbit_period: float = 43200.0):
        super().__init__(7)
        self.orbit_period = orbit_period  # 12 h = 43200 s

    def destroy(self, solution: Solution, size_of_bank: int,
                successor_map: Dict[int, List[int]], rng: random.Random) -> List[int]:
        all_scheduled = [st for st in solution.task_id_to_scheduled.values()
                         if st.task_id not in solution.frozen_task_ids]
        if not all_scheduled:
            return []

        # 统计每颗卫星各轨道圈的已用成像时长
        # key: (sat_id, orbit_index)  value: 已用时长(s)
        orbit_usage: Dict[Tuple[int, int], float] = {}
        orbit_tasks_map: Dict[Tuple[int, int], List] = {}
        for st in all_scheduled:
            orbit_idx = int(st.start_time / self.orbit_period)
            key = (st.satellite_id, orbit_idx)
            orbit_usage[key] = orbit_usage.get(key, 0.0) + (st.end_time - st.start_time)
            orbit_tasks_map.setdefault(key, []).append(st)

        if not orbit_usage:
            return []

        # 按使用率降序加权轮盘选最紧张的轨道圈
        keys   = list(orbit_usage.keys())
        usages = [orbit_usage[k] for k in keys]
        max_u  = max(usages)
        weights = [(u / max_u) ** 2 for u in usages]
        total_w = sum(weights)
        r = rng.random() * total_w
        cum = 0.0
        target_key = keys[-1]
        for k, w in zip(keys, weights):
            cum += w
            if r <= cum:
                target_key = k
                break

        # 对该轨道圈内任务按收益升序（加扰动），优先删低收益
        tasks_in_orbit = orbit_tasks_map[target_key]
        tasks_in_orbit.sort(key=lambda x: x.profit * (1 + 0.1 * rng.random()))

        to_remove: Set[int] = set()
        for st in tasks_in_orbit:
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
# 新增破坏算子8：BoundaryDestroy（边界破坏）
# ============================================================
class BoundaryDestroy(DestroyHeu):
    """
    专门删除接近 execution_end 或 horizon_end 附近的任务。

    RHC 场景中，边界附近的任务最容易形成"局部好、全局差"的锁定决策：
    一旦这些任务被提交执行，后续窗口就再也无法重新利用。
    该算子通过主动破坏边界区域，给 ALNS 机会寻找更优的全局安排。

    boundary_ratio 控制"边界区域"的宽度比例（相对规划时长），默认 0.15（约 15%）。
    """
    def __init__(self, boundary_ratio: float = 0.15):
        super().__init__(8)
        self.boundary_ratio = boundary_ratio

    def destroy(self, solution: Solution, size_of_bank: int,
                successor_map: Dict[int, List[int]], rng: random.Random) -> List[int]:
        all_scheduled = [st for st in solution.task_id_to_scheduled.values()
                         if st.task_id not in solution.frozen_task_ids]
        if not all_scheduled:
            return []

        # 推断规划时长范围
        t_max = max(st.end_time for st in all_scheduled)
        t_min = min(st.start_time for st in all_scheduled)
        plan_len = t_max - t_min
        if plan_len <= 0:
            rng.shuffle(all_scheduled)
            return [st.task_id for st in all_scheduled[:size_of_bank]]

        boundary_width = plan_len * self.boundary_ratio

        # 使用 execution_end（solution 属性，若不存在则用 horizon_end，再不存在用 t_max）
        exec_end    = getattr(solution, 'execution_end',    None)
        horizon_end = getattr(solution, 'horizon_end',      None)

        boundary_points = []
        if exec_end is not None:
            boundary_points.append(exec_end)
        if horizon_end is not None:
            boundary_points.append(horizon_end)
        if not boundary_points:
            boundary_points.append(t_max)

        # 找出落在任意边界附近的任务
        def near_any_boundary(st) -> bool:
            for bp in boundary_points:
                if abs(st.start_time - bp) <= boundary_width:
                    return True
            return False

        boundary_tasks = [st for st in all_scheduled if near_any_boundary(st)]

        # 若边界任务不足，按距最近边界距离升序补全
        if len(boundary_tasks) < size_of_bank:
            non_boundary = [st for st in all_scheduled if st not in boundary_tasks]
            non_boundary.sort(
                key=lambda s: min(abs(s.start_time - bp) for bp in boundary_points)
            )
            boundary_tasks = boundary_tasks + non_boundary

        to_remove: Set[int] = set()
        for st in boundary_tasks:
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
# 新增破坏算子9：ConflictNeighborhoodDestroy（冲突邻域破坏）
# ============================================================
class ConflictNeighborhoodDestroy(DestroyHeu):
    """
    "给高价值未调度任务腾位置"式的破坏算子：
    1. 从 solution.unscheduled_tasks 中挑选高价值/高奖励潜力的目标任务；
    2. 确定该任务的可行时间范围 [earliest, latest + duration]；
    3. 删除正占据该时间范围的冲突任务（含其后继链路）。

    相比盲目删除，该算子目的性更强——专门为特定高价值任务清理障碍，
    从而提升它在下一轮修复中被成功插入的概率。

    top_k: 从未调度任务中选取的候选数，越大越精准但略慢，默认 5。
    """
    def __init__(self, top_k: int = 5):
        super().__init__(9)
        self.top_k = top_k

    def destroy(self, solution: Solution, size_of_bank: int,
                successor_map: Dict[int, List[int]], rng: random.Random) -> List[int]:
        all_scheduled = [st for st in solution.task_id_to_scheduled.values()
                         if st.task_id not in solution.frozen_task_ids]
        if not all_scheduled:
            return []

        # 获取未调度的高价值候选任务
        unscheduled: List[Task] = getattr(solution, 'unscheduled_tasks', [])
        if not unscheduled:
            # 降级：随机删除
            rng.shuffle(all_scheduled)
            to_remove: Set[int] = set()
            for st in all_scheduled:
                if len(to_remove) >= size_of_bank:
                    break
                cluster = self._collect_successors(st.task_id, successor_map, solution)
                to_remove.update(cluster)
            return list(to_remove)[:size_of_bank]

        # 按收益降序（Track 按 profit_scale * 3 估算）取高价值候选
        def task_priority(t: Task) -> float:
            if t.task_type.value == "Track":
                return 3.0 * t.profit_scale
            return t.profit

        candidates = sorted(unscheduled, key=task_priority, reverse=True)
        candidates = candidates[:max(self.top_k, 1)]
        # 从中随机选一个目标任务
        target_task: Task = rng.choice(candidates)

        # 利用目标任务的 earliest/latest 范围定义"需要腾空"的时间范围
        t_earliest = target_task.earliest_start if target_task.earliest_start >= 0 else 0.0
        t_latest   = getattr(target_task, 'latest_start', None)
        if t_latest is None or t_latest < t_earliest:
            t_latest = t_earliest + 7200.0  # 默认 2h 范围
        t_end_range = t_latest + target_task.duration

        # 找出与目标任务时间范围重叠的已调度任务（排除冻结）
        overlap_tasks = [
            st for st in all_scheduled
            if st.start_time < t_end_range and st.end_time > t_earliest
        ]

        # 按收益升序（含扰动），优先删低收益冲突任务
        overlap_tasks.sort(key=lambda x: x.profit * (1 + 0.1 * rng.random()))

        to_remove: Set[int] = set()
        for st in overlap_tasks:
            if len(to_remove) >= size_of_bank:
                break
            if st.task_id in to_remove:
                continue
            cluster = self._collect_successors(st.task_id, successor_map, solution)
            to_remove.update(cluster)

        # 若仍不足，随机补充
        if len(to_remove) < size_of_bank:
            others = [st for st in all_scheduled if st.task_id not in to_remove]
            rng.shuffle(others)
            for st in others:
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
# 新增修复算子5：BonusAwareRepair（完成奖励感知修复）
# ============================================================
class BonusAwareRepair(RepairHeu):
    """
    完成奖励感知修复：
    插入候选位置的评分 = task_profit + α * bonus_gain，
    其中 bonus_gain 为插入该任务后该船新增的完成奖励（0 或 20）。

    直接对齐 compute_objective() 里的船级奖励机制（+20/船），
    优先选择"插完后最接近/能触发整船完成奖励"的任务，
    而非仅追求当前任务的原始收益最大化。

    alpha: 奖励增益权重，默认 1.0（与收益同量纲）。
    """
    def __init__(self, satellites: List[Satellite],
                 plan_duration: float = 86400.0,
                 alpha: float = 1.0):
        super().__init__(4)
        self.plan_duration = plan_duration
        self.alpha = alpha

    def repair(self, solution: Solution, bank: List[Task], satellites: List[Satellite],
               successor_map: Dict[int, List[int]], rng: random.Random) -> float:
        added_profit = 0.0
        i = 0
        while i < len(bank):
            task = bank[i]

            # 依赖检查
            deps_ok = all(dep.task_id in solution.task_id_to_scheduled
                          for dep in task.dependency_list)
            if not deps_ok:
                i += 1
                continue

            earliest, latest = self._compute_time_window(task, solution)
            task.earliest_start = earliest
            task.latest_start   = latest

            # 预判插入此任务后的奖励增量
            bonus_gain = self._estimate_bonus_gain(task, solution)

            best_score      = -float('inf')
            best_sat        = None
            best_window     = None
            best_start      = None
            best_profit_val = 0.0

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

                        # 计算实际收益
                        if task.task_type.value == "Track":
                            if task.prev_track_task and task.prev_track_task.task_id in solution.task_id_to_scheduled:
                                prev_st = solution.task_id_to_scheduled[task.prev_track_task.task_id]
                                L = prev_st.start_time + task.min_interval
                            elif task.dependency_list and task.dependency_list[0].task_id in solution.task_id_to_scheduled:
                                dep_st = solution.task_id_to_scheduled[task.dependency_list[0].task_id]
                                L = dep_st.start_time + task.min_interval
                            else:
                                L = cand_start
                            cand_profit = compute_track_profit(cand_start, L) * task.profit_scale
                        else:
                            cand_profit = task.profit

                        # 评分：收益 + α * 奖励增量
                        score = cand_profit + self.alpha * bonus_gain
                        if score > best_score:
                            best_score      = score
                            best_start      = cand_start
                            best_sat        = sat
                            best_window     = window
                            best_profit_val = cand_profit
                        break  # 每个窗口取最早可行点

            if best_sat is not None:
                end_time = best_start + task.duration
                if not best_window.is_available(best_start, end_time):
                    i += 1
                    continue
                # TRACK 任务更新收益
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
                added_profit += task.profit
                bank.pop(i)
            else:
                i += 1
        return added_profit

    def _estimate_bonus_gain(self, task: Task, solution: Solution) -> float:
        """
        估算插入 task 后该船能新增的完成奖励（0 或 20）。
        若插入后该船恰好凑齐 SEEK + IDENTIFY + ≥1 TRACK，则奖励增量 = 20，否则 = 0。
        """
        ship_id = task.ship_id

        # 检查该船当前已调度任务类型
        has_seek     = False
        has_identify = False
        has_track    = False
        for tid, st in solution.task_id_to_scheduled.items():
            if st.demand_task.ship_id == ship_id:
                t_type = st.demand_task.task_type.value
                if t_type == "Seek":
                    has_seek = True
                elif t_type == "Identify":
                    has_identify = True
                elif t_type == "Track":
                    has_track = True

        # 如果已经满足奖励条件，无新增
        if has_seek and has_identify and has_track:
            return 0.0

        # 模拟插入 task 后的变化
        t_type = task.task_type.value
        new_has_seek     = has_seek     or (t_type == "Seek")
        new_has_identify = has_identify or (t_type == "Identify")
        new_has_track    = has_track    or (t_type == "Track")

        if new_has_seek and new_has_identify and new_has_track:
            return 20.0
        return 0.0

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


# ============================================================
# 新增修复算子6：ExecutionFirstRepair（执行窗口优先修复）
# ============================================================
class ExecutionFirstRepair(RepairHeu):
    """
    执行窗口优先修复（RHC 专用）：
    在 RHC 滚动规划中，只有落在当前 execution_step 内开始的任务才会被真正"锁定执行"。
    该算子优先安排能在 execution_end 之前开始的任务，
    最大化每个 RHC 步骤的"有效落地"数量，避免高价值任务被推迟到下一轮。

    若 solution 中不存在 execution_end 属性（非 RHC 场景），
    则自动降级为 GreedyProfitRepair 行为（按收益降序插入）。

    exec_bonus: 落在执行窗口内的任务额外评分奖励（默认 100，远大于单任务收益）。
    """
    def __init__(self, satellites: List[Satellite],
                 plan_duration: float = 86400.0,
                 exec_bonus: float = 100.0):
        super().__init__(5)
        self.plan_duration = plan_duration
        self.exec_bonus    = exec_bonus

    def repair(self, solution: Solution, bank: List[Task], satellites: List[Satellite],
               successor_map: Dict[int, List[int]], rng: random.Random) -> float:
        # 获取 RHC 执行边界（若不存在则为 None，降级为贪心）
        execution_end: Optional[float] = getattr(solution, 'execution_end', None)

        def sort_key(t: Task) -> float:
            base = 3.0 * t.profit_scale if t.task_type.value == "Track" else t.profit
            # 若任务能在执行窗口内开始，给予额外奖励
            if execution_end is not None:
                earliest = t.earliest_start if t.earliest_start >= 0 else 0.0
                if earliest <= execution_end:
                    return base + self.exec_bonus
            return base

        # 按执行窗口优先 + 收益降序排列
        bank.sort(key=sort_key, reverse=True)

        added_profit = 0.0
        i = 0
        while i < len(bank):
            task = bank[i]

            # 依赖检查
            deps_ok = all(dep.task_id in solution.task_id_to_scheduled
                          for dep in task.dependency_list)
            if not deps_ok:
                i += 1
                continue

            earliest, latest = self._compute_time_window(task, solution)
            task.earliest_start = earliest
            task.latest_start   = latest

            best_sat    = None
            best_window = None
            best_start  = None
            best_score  = -float('inf')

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

                        # 评分：优先选执行窗口内的最早开始时间
                        in_exec = (execution_end is not None and
                                   cand_start <= execution_end)
                        score = self.exec_bonus if in_exec else 0.0
                        # 次要排序：开始时间越早越好
                        score -= cand_start / (self.plan_duration + 1.0)

                        if score > best_score:
                            best_score  = score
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
                added_profit += task.profit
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