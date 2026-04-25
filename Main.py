import sys
sys.path.append(r"D:\desktop\毕设\pythonProject\Sea")
import random
import copy
from Model import (
    Ship, Satellite, Task, TaskType, TimeWindow,
    ScheduledTask, Solution, ConstraintChecker
)
from 算子 import (DestroyHeu, ShipClusterDestroy, LoadBalanceDestroy, IntervalDestroy,
                   RepairHeu, GreedyProfitRepair, RegretRepair, EarliestCompletionRepair)
import math
from typing import List, Dict, Tuple, Optional


def insert_task_to_window(task: Task, window: TimeWindow,
                          confirmed_start: float,
                          L: float = None) -> ScheduledTask:
    """
    将任务插入窗口，使用已经经过全部约束检查的 confirmed_start。
    对 TRACK 任务，需传入期望开始时间 L，以计算时变收益。
    """
    from Model import compute_track_profit
    real_start = confirmed_start
    real_end   = real_start + task.duration

    # 安全共守：插入前再次确认窗口空闲（防止错误调用）
    if not window.is_available(real_start, real_end):
        raise ValueError(
            f"插入冲突！任务{task.task_id} 窗口[{window.start_time},{window.end_time}) "
            f"已占用区间{window.occupied_intervals} 与 [{real_start},{real_end}) 重叠"
        )

    # 对 TRACK 任务：根据实际开始时间计算时变收益
    if task.task_type == TaskType.TRACK and L is not None:
        task.profit = compute_track_profit(real_start, L)

    window.occupy(real_start, real_end)
    task.real_end   = real_end
    task.if_scheduled = True

    st = ScheduledTask(
        demand_task=task,
        satellite_id=window.satellite_id,
        start_time=real_start,
        end_time=real_end
    )
    st.window = window
    return st

from 船和任务 import generate_ships_and_tasks   # 假设修正后的生成函数
from 卫星和窗口 import generate_satellites   # 假设卫星生成函数已定义

def initial_solution(
    csv_path = r"D:\desktop\data\全球\100艘船的航迹\ShipTraj.csv",
    num_ships: int = 100,
    plan_duration: float = 36000,  # 规划周期（秒），默认10小时
    num_satellites: int = 12
) -> Tuple[Solution, List[Satellite]]:
    """
    贪心构造初始可行解：
    - 按照船舶逐一处理，每艘船的任务按依赖顺序（SEEK → IDENTIFY → TRACK1 → TRACK2 …）处理
    - 对于每个任务，计算其可行时间窗口（依赖约束 + 跟踪约束）
    - 在所有卫星中寻找满足窗口类型、船舶ID、空闲区间、圈能耗约束的最早可用窗口
    - 若找到则调用 insert_task_to_window 插入，否则跳过该任务
    """
    # 1. 生成船舶及其任务
    ships = generate_ships_and_tasks(
        csv_path=csv_path,
        num_ships=num_ships,
        plan_duration=plan_duration,
        seed=42
    )

    # 2. 生成卫星
    satellites = generate_satellites(num_satellites)

    # 3. 创建空解
    solution = Solution()
    sat_dict = {sat.sat_id: sat for sat in satellites}

    # 4. 三阶段调度：先 SEEK → 再 IDENTIFY → 再 TRACK
    #    每阶段遍历所有船舶，只处理对应类型的任务
    for phase_type in (TaskType.SEEK, TaskType.IDENTIFY, TaskType.TRACK):
        for ship in ships:
            for task in ship.tasks:
                if task.task_type != phase_type:
                    continue

                # ---- 依赖检查 ----
                deps_scheduled = all(
                    dep.task_id in solution.task_id_to_scheduled
                    for dep in task.dependency_list
                )
                if not deps_scheduled:
                    continue  # 依赖未完成，当前任务无法安排

                # ---- 计算任务的最早/最晚开始时间 ----
                earliest = 0.0
                latest = plan_duration - task.duration
                L = None  # TRACK 任务的期望开始时间

                if task.task_type == TaskType.SEEK:
                    pass  # SEEK 无特殊约束
                elif task.task_type == TaskType.IDENTIFY:
                    dep = task.dependency_list[0]
                    dep_end = solution.task_id_to_scheduled[dep.task_id].end_time
                    earliest = max(earliest, dep_end)
                else:  # TRACK
                    dep = task.dependency_list[0]
                    dep_st = solution.task_id_to_scheduled[dep.task_id]
                    prev_start = dep_st.start_time
                    L = prev_start + task.min_interval  # 期望开始时间
                    earliest = max(earliest, dep_st.end_time)  # 只限制在前序结束后开始

                # 若时间窗已无可能，跳过
                if earliest > latest:
                    continue
                task.earliest_start = earliest
                task.latest_start = latest

                # ---- 在所有卫星中寻找可用窗口 ----
                best_start = float('inf')
                best_sat_window = None  # 存储 (sat, window)

                for sat in satellites:
                    windows = sat.windows

                    candidate_windows = ConstraintChecker.filter_by_window_type(task, windows)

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
                            # C3：依赖任务必须在当前任务开始前完成
                            if not ConstraintChecker.check_c3_dependency(
                                    task, proposed_start, solution):
                                continue
                            # C1：跨踪任务前序顺序检查
                            if not ConstraintChecker.check_c1_track_window(
                                    task, proposed_start, solution):
                                continue
                            if not ConstraintChecker.check_c5_no_overlap(
                                    sat, proposed_start, proposed_start + task.duration):
                                continue
                            if not ConstraintChecker.check_c2_orbit_energy(
                                    sat, task, proposed_start):
                                continue
                            if proposed_start < best_start:
                                best_start = proposed_start
                                best_sat_window = (sat, window)
                            break  # 当前窗口已找到最早可行点

                # ---- 若找到可行窗口，插入 ----
                if best_sat_window is not None:
                    sat, window = best_sat_window
                    st = insert_task_to_window(task, window, confirmed_start=best_start, L=L)
                    sat.add_scheduled_task(st)
                    solution.add_task(sat.sat_id, st)

    return solution, satellites


def compute_objective(solution: Solution, ships: list, satellites: list = None) -> Tuple[float, float, float]:
    """
    计算目标函数值 = 原始收益 + 组合奖励 + 卫星全覆盖奖励。

    奖励规则：
      - 每艘船的 SEEK、IDENTIFY 均已调度且至少有一个 TRACK 已调度：+20
      - 某颗卫星负责的所有任务均已调度（需传入 satellites）：+100

    返回 (objective, raw_profit, bonus)
    """
    scheduled_ids = set(solution.task_id_to_scheduled.keys())
    raw_profit = solution.total_profit

    bonus = 0.0
    # ---- 船级奖励：Seek + Identify + ≥1 Track 全部完成 ----
    for ship in ships:
        has_seek = False
        has_identify = False
        has_track = False
        for task in ship.tasks:
            if task.task_id in scheduled_ids:
                if task.task_type == TaskType.SEEK:
                    has_seek = True
                elif task.task_type == TaskType.IDENTIFY:
                    has_identify = True
                elif task.task_type == TaskType.TRACK:
                    has_track = True
        if has_seek and has_identify and has_track:
            bonus += 20.0

    # ---- 卫星全覆盖奖励：某卫星所有已分配任务均完成 ----
    if satellites is not None:
        for sat in satellites:
            sat_task_ids = [st.task_id for st in sat.scheduled_tasks]
            if sat_task_ids and all(tid in scheduled_ids for tid in sat_task_ids):
                bonus += 100.0

    objective = raw_profit + bonus
    return objective, raw_profit, bonus


def compute_load_std(solution: Solution, satellites: List[Satellite]) -> float:
    """
    计算负载均衡目标：12 颗卫星任务总时长的标准差（秒）。

    每颗卫星的"负载"定义为其所有已调度任务的持续时间之和。
    标准差越小表示负载越均衡（目标：最小化）。
    """
    loads = []
    for sat in satellites:
        # 取 solution 中该卫星的调度任务（与 sat.scheduled_tasks 同步）
        tasks = solution.satellite_schedules.get(sat.sat_id, [])
        total_duration = sum(st.end_time - st.start_time for st in tasks)
        loads.append(total_duration)
    if not loads:
        return 0.0
    mean_load = sum(loads) / len(loads)
    variance = sum((l - mean_load) ** 2 for l in loads) / len(loads)
    return math.sqrt(variance)


def compute_objectives_mo(solution: Solution, ships: list,
                           satellites: List[Satellite]) -> Tuple[float, float]:
    """
    计算多目标向量：
      obj1 = -(原始收益 + 组合奖励 + 卫星全覆盖奖励)  → 最小化（即最大化收益）
      obj2 = 负载标准差                                → 最小化

    返回 (obj1, obj2)，两个目标均为越小越好。
    """
    objective, _, _ = compute_objective(solution, ships, satellites)
    obj1 = -objective   # 取负，统一为最小化
    obj2 = compute_load_std(solution, satellites)
    return obj1, obj2


# ──────────────────────────────────────────────────────────────
#  Pareto 支配与档案管理
# ──────────────────────────────────────────────────────────────

def dominates(obj_a: Tuple[float, float], obj_b: Tuple[float, float]) -> bool:
    """
    判断 obj_a 是否支配 obj_b（加权词典序，收益绝对优先）。

    目标：obj1 = -收益，obj2 = 负载标准差（均最小化）。

    支配规则（收益绝对优先）：
      1. 若收益差距 ≥ 3：收益更优（obj_a[0] < obj_b[0] - 3）则支配，否则不支配。
         → 只要收益差距明显，无需看负载。
      2. 若收益差距 < 3：进入"收益接近"阶段，转而看负载标准差。
         - 负载差距 ≥ 10：负载明显更优（obj_a[1] < obj_b[1] - 10）则支配，否则不支配。
           → 负载有明显优势且收益接近，以负载打破平局。
         - 负载差距 < 10：进入"都接近"阶段，再看收益。
           若收益严格更优（obj_a[0] < obj_b[0]）则支配，否则不支配。
           → 都不明显时，任何收益提升都算支配。

    效果：
      - 收益优先级绝对（差 3+ 即可确定）
      - 收益接近时（< 3），负载若差 10+ 可逆转
      - 都接近时（收益 < 3，负载 < 10），收益胜出
    """
    revenue_diff = obj_b[0] - obj_a[0]   # > 0 表示 a 收益更优
    load_diff    = obj_b[1] - obj_a[1]   # > 0 表示 a 负载更优

    # 规则 1：收益差距 ≥ 3，收益优先
    if revenue_diff >= 3:
        return True   # a 收益明显更优，支配
    # 收益相等或更差，但差距 >= 3，则不支配
    if revenue_diff <= -3:
        return False  # a 收益更差，绝不支配

    # 收益差距 < 3，进入规则 2：看负载
    if load_diff >= 30:
        return True   # a 负载明显更优，支配
    if load_diff <= -30:
        return False  # a 负载明显更差，不支配

    # 负载差距也 < 10，进入规则 3：再看收益
    if revenue_diff > 0:
        return True   # a 收益仍更优（即使只差一点），支配
    else:
        return False  # a 收益相等或更差，不支配


class ParetoArchive:
    """
    Pareto 外部档案：存储当前非支配解集合。
    超出容量时按拥挤距离裁剪（目标空间中最拥挤的解被删除）。
    """

    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        # 每条记录：(solution_clone, (obj1, obj2))
        self.entries: List[Tuple[Solution, Tuple[float, float]]] = []

    def try_add(self, sol: Solution, objs: Tuple[float, float]) -> bool:
        """
        尝试将解加入档案。
        - 若档案中有解支配 sol，则不加入，返回 False。
        - 否则移除被 sol 支配的解，加入 sol，并在超容时裁剪，返回 True。
        """
        # 检查是否被档案中某解支配
        for _, arch_objs in self.entries:
            if dominates(arch_objs, objs):
                return False  # 被支配，不加入

        # 移除档案中被 sol 支配的解
        self.entries = [(s, o) for s, o in self.entries if not dominates(objs, o)]

        # 加入新解（深拷贝，避免后续修改污染档案）
        self.entries.append((copy.deepcopy(sol), objs))

        # 超容裁剪：删除拥挤距离最小的解
        if len(self.entries) > self.max_size:
            self._trim_by_crowding()

        return True

    def _crowding_distances(self) -> List[float]:
        """计算档案中每个解的拥挤距离（两目标维度）。"""
        n = len(self.entries)
        if n <= 2:
            return [float('inf')] * n

        distances = [0.0] * n

        for dim in range(2):  # obj1, obj2
            vals = [self.entries[i][1][dim] for i in range(n)]
            order = sorted(range(n), key=lambda i: vals[i])
            # 边界解拥挤距离设为无穷大
            distances[order[0]] = float('inf')
            distances[order[-1]] = float('inf')
            range_val = vals[order[-1]] - vals[order[0]]
            if range_val < 1e-12:
                continue
            for k in range(1, n - 1):
                distances[order[k]] += (vals[order[k + 1]] - vals[order[k - 1]]) / range_val

        return distances

    def _trim_by_crowding(self):
        """删除拥挤距离最小的解，直到档案大小满足上限。"""
        while len(self.entries) > self.max_size:
            dists = self._crowding_distances()
            # 找拥挤距离最小的索引（若有平局，随机打破）
            min_dist = min(dists)
            candidates = [i for i, d in enumerate(dists) if d == min_dist]
            remove_idx = candidates[0]
            self.entries.pop(remove_idx)

    def random_solution(self, rng: random.Random) -> Tuple[Solution, Tuple[float, float]]:
        """从档案中随机选取一个解。"""
        idx = rng.randint(0, len(self.entries) - 1)
        return self.entries[idx]

    def best_by_obj1(self) -> Tuple[Solution, Tuple[float, float]]:
        """返回 obj1（负收益）最小的解，即收益最大的解。"""
        return min(self.entries, key=lambda e: e[1][0])

    def size(self) -> int:
        return len(self.entries)

    def pareto_objs(self) -> List[Tuple[float, float]]:
        """返回档案中所有解的目标值列表 [(obj1, obj2), ...]。"""
        return [objs for _, objs in self.entries]

def print_solution_summary(solution: Solution, satellites: list, plan_duration: float = 86400):
    """
    打印解的摘要：总收益、各卫星任务数及任务明细（包含船舶ID），
    并统计每个卫星在各轨道周期内的占用时间。
    """
    print("\n" + "=" * 70)
    print("初始解生成完成！")
    print(f"总收益 (Total Profit): {solution.total_profit:.2f}")
    print("=" * 70)

    total_tasks = 0
    for sat_id, tasks in solution.satellite_schedules.items():
        print(f"\n卫星 {sat_id}  (共 {len(tasks)} 个任务):")
        # 表头增加"船ID"列
        print(f"{'任务ID':<8}{'船ID':<6}{'类型':<10}{'开始时间(s)':<15}{'结束时间(s)':<15}{'收益':<6}")
        print("-" * 70)
        for st in tasks:
            task_type = st.demand_task.task_type.value
            ship_id = st.demand_task.ship.ship_id   # 从任务关联的船舶对象获取ID
            print(f"{st.task_id:<8}{ship_id:<6}{task_type:<10}{st.start_time:<15.2f}{st.end_time:<15.2f}{st.profit:<6}")
        total_tasks += len(tasks)

        # ---- 统计该卫星在各轨道圈次的占用时间 ----
        sat = satellites[sat_id]
        orbit_period = sat.orbit_period_minutes      # 轨道周期（秒），实际为43200秒
        max_per_orbit = sat.max_imaging_time_per_orbit  # 每圈最大成像时间（秒）

        # 计算规划周期内需要显示的圈次数量（向上取整）
        num_orbits = int(math.ceil(plan_duration / orbit_period))
        print(f"\n  卫星 {sat_id} 各圈占用时间（周期={orbit_period/3600:.1f}小时，最大{max_per_orbit/60:.1f}分钟/圈）：")
        print(f"  {'圈次':<6}{'占用时间(秒)':<15}{'占用率(%)':<10}{'剩余可用(秒)':<15}")
        for orbit_idx in range(num_orbits):
            orbit_start = orbit_idx * orbit_period
            if orbit_start >= plan_duration:
                break   # 超出规划周期范围，不再显示
            used = sat.get_used_time_in_orbit(orbit_idx)
            ratio = used / max_per_orbit * 100 if max_per_orbit > 0 else 0
            remaining = max_per_orbit - used
            print(f"  {orbit_idx:<6}{used:<15.2f}{ratio:<10.1f}{remaining:<15.2f}")

    print("\n" + "=" * 70)
    print(f"总计调度任务数: {total_tasks}")
    print("=" * 70)


# ---------- MOALNS 主类（多目标自适应大邻域搜索）----------
class MOALNSOptimizer:
    """
    多目标 ALNS（MOALNS）：
      目标1：最大化收益（含奖励）
      目标2：最小化卫星负载标准差（均衡性）

    核心数据结构：
      - archive（ParetoArchive）：存储非支配解集（近似 Pareto 前沿）
      - current_sol：当前迭代解，从档案随机选取或沿用
    """

    def __init__(self,
                 satellites: List[Satellite],
                 successor_map: Dict[int, List[int]],
                 all_ships: list,
                 plan_duration: float = 86100,
                 archive_max_size: int = 100,
                 random_seed: int = 42,
                 frozen_tasks: List[ScheduledTask] = None,
                 destroy_cls=None,
                 repair_cls=None,
                 disabled_destroy_indices=None,
                 disabled_repair_indices=None):
        """
        destroy_cls: 若不为 None，则使用指定的单个破坏算子类（class），
                     并将其与指定的 repair_cls 单独配对（用于算子性能测试）。
                     若为 None，则使用完整算子池（正常模式）。
        repair_cls:  同上，修复算子类。
        """
        self.satellites = satellites
        self.successor_map = successor_map
        self.all_ships = all_ships
        self.plan_duration = plan_duration
        self.rng = random.Random(random_seed)
        # RHC模式下的冻结任务（已锁定任务，不可被破坏，恢复时需保留）
        self.frozen_tasks: List[ScheduledTask] = frozen_tasks or []

        # 初始化算子池
        if destroy_cls is not None and repair_cls is not None:
            # 单算子测试模式：仅使用指定的一对算子
            self.destroy_ops = [destroy_cls()]
            self.repair_ops  = [repair_cls(self.satellites, plan_duration=self.plan_duration)]
            self._d_orig_map = [0]
            self._r_orig_map = [0]
        else:
            _dis_d = set(disabled_destroy_indices or [])
            _dis_r = set(disabled_repair_indices  or [])
            _all_d = [
                IntervalDestroy(),
                LoadBalanceDestroy(),
                ShipClusterDestroy(),
            ]
            _all_r = [
                GreedyProfitRepair(self.satellites, plan_duration=self.plan_duration),
                RegretRepair(self.satellites, plan_duration=self.plan_duration),
                EarliestCompletionRepair(self.satellites, plan_duration=self.plan_duration),
            ]
            self.destroy_ops = [op for i, op in enumerate(_all_d) if i not in _dis_d]
            self.repair_ops  = [op for i, op in enumerate(_all_r) if i not in _dis_r]
            # 记录 local→original 索引映射，供 get_state_vector 填充固定 3×3 槽
            self._d_orig_map = [i for i in range(len(_all_d)) if i not in _dis_d]
            self._r_orig_map = [i for i in range(len(_all_r)) if i not in _dis_r]

        # 算子权重和分数
        self.destroy_weights = [1.0] * len(self.destroy_ops)
        self.repair_weights  = [1.0] * len(self.repair_ops)

        # Pareto 档案
        self.archive = ParetoArchive(max_size=archive_max_size)

        # 温度参数（SA 接受准则，用于互不支配时的随机接受）
        self.temperature = 1.0

        # 全局算子统计（跨所有段累计，供结束后汇报）
        self._global_destroy_calls  = [0]   * len(self.destroy_ops)
        self._global_destroy_scores = [0.0] * len(self.destroy_ops)
        self._global_repair_calls   = [0]   * len(self.repair_ops)
        self._global_repair_scores  = [0.0] * len(self.repair_ops)
        # 权重历史：每段结束后记录一次 {iter: int, d_weights: list, r_weights: list}
        self._weight_history: List[Dict] = []

    # ── DRL 接口：外部策略直接指定算子对 ───────────────────────
    def set_operator_pair(self, destroy_idx: int, repair_idx: int):
        """由 DRL agent 在每步开始前调用，强制指定本步使用的算子对索引。"""
        self._forced_destroy_idx = destroy_idx
        self._forced_repair_idx  = repair_idx

    def clear_forced_pair(self):
        """清除强制算子对，恢复轮盘赌选择。"""
        self._forced_destroy_idx = None
        self._forced_repair_idx  = None

    def get_state_vector(self) -> List[float]:
        """
        构造供 DRL 使用的状态向量（固定维度）。
        调用方应在每次 step 前调用此方法获取当前状态。
        依赖 self._step_context 中由 step_once() 维护的运行时状态。
        """
        ctx = getattr(self, '_step_context', None)
        if ctx is None:
            return [0.0] * self.STATE_DIM

        current_sol  = ctx['current_sol']
        current_objs = ctx['current_objs']
        total_iter   = ctx['total_iter']
        max_iter     = ctx['max_iterations']
        temperature  = ctx['temperature']

        # ── 当前解质量 ──────────────────────────────────────
        cur_profit  = -current_objs[0]
        best_entry  = self.archive.best_by_obj1()
        best_profit = -best_entry[1][0]
        init_profit = max(ctx.get('init_profit', 1.0), 1.0)

        profit_norm      = cur_profit  / init_profit
        best_profit_norm = best_profit / init_profit

        # 最近 k 步收益变化
        k = 10
        hist = ctx.get('profit_history', [])
        if len(hist) >= 2:
            recent = hist[-k:]
            delta_recent = (recent[-1] - recent[0]) / (init_profit * max(len(recent) - 1, 1))
        else:
            delta_recent = 0.0

        archive_fill = self.archive.size() / max(self.archive.max_size, 1)

        # ── 卫星负载 ─────────────────────────────────────────
        loads = []
        for sat in self.satellites:
            total_t = sum(st.end_time - st.start_time
                          for st in sat.scheduled_tasks)
            loads.append(total_t)
        if loads:
            mean_load = sum(loads) / len(loads)
            max_load  = max(loads)
            load_std  = (sum((l - mean_load) ** 2 for l in loads) / len(loads)) ** 0.5
            load_cv   = load_std / (mean_load + 1e-6)
            plan_t    = max(ctx.get('plan_duration', 86400.0), 1.0)
            load_std_norm = load_std / plan_t
        else:
            mean_load = max_load = load_std = load_cv = load_std_norm = 0.0

        # ── 调度进度 ──────────────────────────────────────────
        all_ships = self.all_ships
        total_ships = max(len(all_ships), 1)
        scheduled_ids = set(current_sol.task_id_to_scheduled.keys())
        all_task_ids  = {t.task_id for ship in all_ships for t in ship.tasks}
        scheduled_ratio = len(scheduled_ids) / max(len(all_task_ids), 1)

        seek_done = identify_done = track_done = bonus_done = 0
        for ship in all_ships:
            has_s = has_i = has_t = False
            for task in ship.tasks:
                if task.task_id not in scheduled_ids:
                    continue
                tv = task.task_type.value
                if tv == "Seek":     has_s = True
                elif tv == "Identify": has_i = True
                elif tv == "Track":  has_t = True
            if has_s: seek_done     += 1
            if has_i: identify_done += 1
            if has_t: track_done    += 1
            if has_s and has_i and has_t: bonus_done += 1

        seek_ratio    = seek_done     / total_ships
        identify_ratio= identify_done / total_ships
        track_ratio   = track_done    / total_ships
        bonus_ratio   = bonus_done    / total_ships

        # ── 搜索进度 ──────────────────────────────────────────
        iter_progress = total_iter / max(max_iter, 1)
        temp_norm     = min(temperature / max(ctx.get('init_temperature', 50.0), 1.0), 1.0)
        seg_progress  = (total_iter % max(ctx.get('segment_size', 50), 1)) \
                        / max(ctx.get('segment_size', 50), 1)

        # ── 算子历史表现（固定 3×3=9 对，消融实验中被去除的算子填 0）──────
        n_d = len(self.destroy_ops)
        n_r = len(self.repair_ops)
        seg_scores = ctx.get('seg_op_scores', [[0.0] * n_r for _ in range(n_d)])
        seg_counts = ctx.get('seg_op_counts', [[0]   * n_r for _ in range(n_d)])
        seg_freq   = ctx.get('seg_op_freq',   [[0]   * n_r for _ in range(n_d)])
        total_calls = max(sum(seg_freq[d][r] for d in range(n_d) for r in range(n_r)), 1)

        # 原始 3×3 网格；被禁用的算子对应格子保持 0
        # self._d_index_map[local_idx] = original_idx（在 __init__ 中构建）
        d_orig_map = getattr(self, '_d_orig_map', list(range(n_d)))
        r_orig_map = getattr(self, '_r_orig_map', list(range(n_r)))

        op_avg_scores = [0.0] * 9   # 固定 9 个槽（3破坏 × 3修复）
        op_freq_norm  = [0.0] * 9
        for local_d, orig_d in enumerate(d_orig_map):
            for local_r, orig_r in enumerate(r_orig_map):
                slot = orig_d * 3 + orig_r
                c = seg_counts[local_d][local_r]
                op_avg_scores[slot] = seg_scores[local_d][local_r] / c if c > 0 else 0.0
                op_freq_norm[slot]  = seg_freq[local_d][local_r] / total_calls

        # ── 拼接状态向量 ──────────────────────────────────────
        state = [
            profit_norm,          # 0
            best_profit_norm,     # 1
            delta_recent,         # 2
            archive_fill,         # 3
            load_std_norm,        # 4
            max_load / (ctx.get('plan_duration', 86400.0) + 1e-6),  # 5
            load_cv,              # 6
            scheduled_ratio,      # 7
            seek_ratio,           # 8
            identify_ratio,       # 9
            track_ratio,          # 10
            bonus_ratio,          # 11
            iter_progress,        # 12
            temp_norm,            # 13
            seg_progress,         # 14
        ]
        state.extend(op_avg_scores)   # 15~23  (9 个)
        state.extend(op_freq_norm)    # 24~32  (9 个)
        # 总维度 = 15 + 9 + 9 = 33
        return state

    # 状态维度常量
    STATE_DIM = 33

    def step_once(self,
                  destroy_idx: int,
                  repair_idx: int,
                  min_remove: int = 3,
                  max_remove: int = 15,
                  score_s1: float = 10.0,
                  score_s2: float = 6.0,
                  score_s3: float = 2.0,
                  cooling_rate: float = 0.998,
                  weight_decay: float = 0.8,
                  ) -> Tuple[float, bool]:
        """
        执行 ALNS 的单步迭代（供 DRL 环境调用）。

        Parameters
        ----------
        destroy_idx : int  破坏算子索引 (0~n_destroy-1)
        repair_idx  : int  修复算子索引 (0~n_repair-1)

        Returns
        -------
        reward : float   本步的即时奖励
        done   : bool    episode 是否结束
        """
        ctx = self._step_context
        current_sol   = ctx['current_sol']
        current_objs  = ctx['current_objs']
        temperature   = ctx['temperature']
        total_iter    = ctx['total_iter']
        max_iterations= ctx['max_iterations']
        segment_size  = ctx['segment_size']

        di = destroy_idx
        ri = repair_idx

        # 快照
        snap_windows   = self._snapshot_windows()
        snap_sol       = current_sol.clone()
        snap_sat_tasks = {sat.sat_id: list(sat.scheduled_tasks)
                          for sat in self.satellites}

        # 破坏
        remove_count = self.rng.randint(min_remove, max_remove)
        to_remove = self.destroy_ops[di].destroy(
            current_sol, remove_count, self.successor_map, self.rng)

        bank: List[Task] = []
        for tid in to_remove:
            st = current_sol.remove_task(tid)
            if st is None:
                continue
            self.satellites[st.satellite_id].remove_scheduled_task(tid)
            interval = (st.start_time, st.end_time)
            released = False
            for w in self.satellites[st.satellite_id].windows:
                if (w.ship_id == st.demand_task.ship_id
                        and w.start_time <= st.start_time
                        and w.end_time >= st.end_time
                        and interval in w.occupied_intervals):
                    w.occupied_intervals.remove(interval)
                    st.window = w
                    released = True
                    break
            if not released and st.window is not None:
                if interval in st.window.occupied_intervals:
                    st.window.occupied_intervals.remove(interval)
            bank.append(st.demand_task)

        # 若 bank 为空（初始解为空或破坏算子未找到任何任务），
        # 从所有未调度任务中随机选取一批加入 bank，
        # 否则修复算子永远无事可做，收益永远为 0。
        if not bank:
            all_tasks_flat = [task for ship in self.all_ships for task in ship.tasks]
            scheduled_ids  = set(current_sol.task_id_to_scheduled.keys())
            unscheduled    = [t for t in all_tasks_flat if t.task_id not in scheduled_ids]
            if unscheduled:
                fill_count = self.rng.randint(min_remove, min(max_remove, len(unscheduled)))
                bank = self.rng.sample(unscheduled, fill_count)

        # 修复
        self.repair_ops[ri].repair(
            current_sol, bank, self.satellites, self.successor_map, self.rng)

        new_objs = compute_objectives_mo(current_sol, self.all_ships, self.satellites)

        # 更新档案
        added_to_archive = self.archive.try_add(current_sol, new_objs)

        # 接受准则
        reward = 0.0
        new_dom_cur = dominates(new_objs, current_objs)
        cur_dom_new = dominates(current_objs, new_objs)

        if new_dom_cur:
            ctx['current_objs'] = new_objs
            reward = score_s1 if added_to_archive else score_s2
        elif cur_dom_new:
            self._restore_windows(snap_windows)
            ctx['current_sol'] = snap_sol
            for sat in self.satellites:
                sat.scheduled_tasks = list(snap_sat_tasks[sat.sat_id])
                sat.invalidate_cache()
            if added_to_archive:
                reward = score_s2
        else:
            delta = -(new_objs[0] - current_objs[0])
            if temperature > 1e-10:
                accept_prob = math.exp(delta / temperature) if delta < 0 else 1.0
            else:
                accept_prob = 1.0 if delta >= 0 else 0.0
            if self.rng.random() < accept_prob:
                ctx['current_objs'] = new_objs
                reward = score_s3 if added_to_archive else 0.0
            else:
                self._restore_windows(snap_windows)
                ctx['current_sol'] = snap_sol
                for sat in self.satellites:
                    sat.scheduled_tasks = list(snap_sat_tasks[sat.sat_id])
                    sat.invalidate_cache()
                if added_to_archive:
                    reward = score_s2

        # 帕累托改进奖励（额外加分）
        if added_to_archive:
            reward += 2.0

        # 更新统计
        n_d = len(self.destroy_ops)
        n_r = len(self.repair_ops)
        ctx['seg_op_scores'][di][ri] += reward
        ctx['seg_op_counts'][di][ri] += 1
        ctx['seg_op_freq'][di][ri]   += 1
        ctx['profit_history'].append(-ctx['current_objs'][0])

        # 降温 & 计数
        ctx['temperature'] = temperature * cooling_rate
        ctx['total_iter']  = total_iter + 1

        # 周期刷新当前解
        if ctx['total_iter'] % 50 == 0 and self.archive.size() > 0:
            arch_sol, arch_objs = self.archive.random_solution(self.rng)
            ctx['current_sol']  = copy.deepcopy(arch_sol)
            ctx['current_objs'] = arch_objs
            self._restore_windows_from_sol(ctx['current_sol'])
            self._sync_satellites(ctx['current_sol'])

        # 段末更新权重（按 segment_size 触发）
        if ctx['total_iter'] % segment_size == 0:
            for d in range(n_d):
                for r in range(n_r):
                    c = ctx['seg_op_counts'][d][r]
                    avg = ctx['seg_op_scores'][d][r] / c if c > 0 else 0.0
                    self.destroy_weights[d] = max(
                        0.01, weight_decay * self.destroy_weights[d] + (1 - weight_decay) * avg)
                    self.repair_weights[r]  = max(
                        0.01, weight_decay * self.repair_weights[r]  + (1 - weight_decay) * avg)
            ctx['seg_op_scores'] = [[0.0] * n_r for _ in range(n_d)]
            ctx['seg_op_counts'] = [[0]   * n_r for _ in range(n_d)]

        done = ctx['total_iter'] >= max_iterations
        return reward, done

    def init_step_context(self,
                          initial_sol: Solution,
                          max_iterations: int = 2000,
                          init_temperature: float = 50.0,
                          segment_size: int = 50,
                          plan_duration: float = 86400.0):
        """
        初始化单步执行所需的运行时上下文，episode 开始前调用一次。
        """
        self._sync_satellites(initial_sol)
        self._restore_windows_from_sol(initial_sol)
        init_objs = compute_objectives_mo(initial_sol, self.all_ships, self.satellites)
        self.archive.entries.clear()
        self.archive.try_add(initial_sol, init_objs)

        n_d = len(self.destroy_ops)
        n_r = len(self.repair_ops)
        self._step_context = {
            'current_sol':    copy.deepcopy(initial_sol),
            'current_objs':   init_objs,
            'temperature':    init_temperature,
            'total_iter':     0,
            'max_iterations': max_iterations,
            'segment_size':   segment_size,
            'init_profit':    max(-init_objs[0], 1.0),
            'init_temperature': init_temperature,
            'plan_duration':  plan_duration,
            'profit_history': [-init_objs[0]],
            'seg_op_scores':  [[0.0] * n_r for _ in range(n_d)],
            'seg_op_counts':  [[0]   * n_r for _ in range(n_d)],
            'seg_op_freq':    [[0]   * n_r for _ in range(n_d)],
        }
        self.destroy_weights = [1.0] * n_d
        self.repair_weights  = [1.0] * n_r
        self._forced_destroy_idx = None
        self._forced_repair_idx  = None

    def _select_operator(self, weights: List[float]) -> int:
        """轮盘赌选择算子索引"""
        total = sum(weights)
        if total <= 0:
            return self.rng.randint(0, len(weights) - 1)
        r = self.rng.random() * total
        cum = 0.0
        for i, w in enumerate(weights):
            cum += w
            if r <= cum:
                return i
        return len(weights) - 1

    def _update_weights(self, weights: List[float], scores: List[float],
                        counts: List[int], decay: float = 0.8):
        """更新算子权重（反应式机制）"""
        for i in range(len(weights)):
            if counts[i] > 0:
                weights[i] = weights[i] * decay + (1 - decay) * (scores[i] / counts[i])
            else:
                weights[i] = weights[i] * decay
            scores[i] = 0.0
            counts[i] = 0

    def run(self,
            initial_sol: Solution,
            max_iterations: int = 5000,
            initial_segment_size: int = 50,
            min_remove: int = 3,
            max_remove: int = 15,
            init_temperature: float = 50.0,
            cooling_rate: float = 0.998,
            weight_decay: float = 0.8,
            score_s1: float = 10.0,   # 新解加入档案且支配当前解（当前解被更新）
            score_s2: float = 6.0,    # 新解加入档案（但当前解未被替换）
            score_s3: float = 2.0,    # SA 概率接受（互不支配）
            no_improve_threshold: int = 500,
            max_restarts: int = 5,
            archive_refresh_interval: int = 50,   # 每隔多少次迭代从档案重新选当前解
            ) -> Tuple['ParetoArchive', dict]:
        """
        MOALNS 主循环：
          1. 选择破坏/修复算子（轮盘赌）
          2. 破坏当前解 → 修复 → 得到邻域解
          3. 计算新解双目标值 (obj1, obj2)
          4. 更新 Pareto 档案
          5. 决定是否接受新解为当前解：
             - 新解支配当前解 → 接受
             - 当前解支配新解 → 拒绝
             - 互不支配       → SA 概率接受
          6. 按段更新算子权重
          7. 终止：最大迭代次数 / 无档案更新重启耗尽
        """
        # ── 初始化 ──────────────────────────────────────────────
        self._sync_satellites(initial_sol)
        self._restore_windows_from_sol(initial_sol)

        init_objs = compute_objectives_mo(initial_sol, self.all_ships, self.satellites)
        self.archive.try_add(initial_sol, init_objs)

        current_sol = copy.deepcopy(initial_sol)
        current_objs = init_objs

        self.destroy_weights = [1.0] * len(self.destroy_ops)
        self.repair_weights  = [1.0] * len(self.repair_ops)

        temperature = init_temperature
        no_improve  = 0    # 档案自上次更新后的迭代次数
        restart_count = 0
        total_iter  = 0

        # 动态段长
        seg_size_min = max(20, initial_segment_size // 2)
        seg_size_max = initial_segment_size * 4
        segment_size = initial_segment_size

        destroy_names = [type(op).__name__ for op in self.destroy_ops]
        repair_names  = [type(op).__name__ for op in self.repair_ops]

        # 历史记录（绘图用）
        history_iter: List[int]   = []
        history_obj1: List[float] = []   # 档案中最大收益（-obj1）
        history_obj2: List[float] = []   # 档案中最小标准差（obj2）
        history_archive_size: List[int] = []

        # 总任务数（覆盖率统计用）
        _all_task_ids = {t.task_id for ship in self.all_ships for t in ship.tasks}
        _total_tasks  = max(len(_all_task_ids), 1)

        print("\n" + "=" * 70)
        print("  MOALNS 多目标自适应大邻域搜索 启动")
        print("=" * 70)
        print(f"  初始解收益目标  : {-init_objs[0]:.2f}")
        print(f"  初始负载标准差  : {init_objs[1]:.2f}")
        print(f"  档案容量上限    : {self.archive.max_size}")
        print(f"  最大迭代次数    : {max_iterations}")
        print(f"  初始段长        : {initial_segment_size}")
        print(f"  初始温度/冷却   : {init_temperature} / {cooling_rate}")
        print(f"  无改进上限/重启 : {no_improve_threshold} / {max_restarts}")
        print(f"  破坏算子        : {destroy_names}")
        print(f"  修复算子        : {repair_names}")
        print("-" * 70)

        while restart_count <= max_restarts:
            seg_destroy_scores = [0.0] * len(self.destroy_ops)
            seg_repair_scores  = [0.0] * len(self.repair_ops)
            seg_destroy_counts = [0]   * len(self.destroy_ops)
            seg_repair_counts  = [0]   * len(self.repair_ops)
            seg_accepted = seg_rejected = seg_metropolis = 0
            archive_updated_in_seg = False
            seg_no = total_iter // max(segment_size, 1) + 1

            for _ in range(segment_size):
                total_iter += 1

                # ─ 1. 快照（回滚用）────────────────────────────
                snap_windows   = self._snapshot_windows()
                snap_sol       = current_sol.clone()
                snap_sat_tasks = {sat.sat_id: list(sat.scheduled_tasks)
                                  for sat in self.satellites}

                # ─ 2. 选择算子 ───────────────────────────────
                di = self._select_operator(self.destroy_weights)
                ri = self._select_operator(self.repair_weights)
                seg_destroy_counts[di] += 1
                seg_repair_counts[ri]  += 1
                self._global_destroy_calls[di] += 1
                self._global_repair_calls[ri]  += 1

                # ─ 3. 破坏 ───────────────────────────────────
                remove_count = self.rng.randint(min_remove, max_remove)
                to_remove = self.destroy_ops[di].destroy(
                    current_sol, remove_count, self.successor_map, self.rng)

                bank: List[Task] = []
                for tid in to_remove:
                    st = current_sol.remove_task(tid)
                    if st is None:
                        continue
                    self.satellites[st.satellite_id].remove_scheduled_task(tid)
                    # 释放窗口占用：重新在当前卫星的窗口列表中匹配，
                    # 不依赖 st.window（RHC 跨步后该引用可能指向已失效的旧时域窗口对象）
                    interval = (st.start_time, st.end_time)
                    released = False
                    for w in self.satellites[st.satellite_id].windows:
                        if (w.ship_id == st.demand_task.ship_id
                                and w.start_time <= st.start_time
                                and w.end_time >= st.end_time
                                and interval in w.occupied_intervals):
                            w.occupied_intervals.remove(interval)
                            st.window = w
                            released = True
                            break
                    if not released and st.window is not None:
                        # 兜底：尝试原 window 引用
                        if interval in st.window.occupied_intervals:
                            st.window.occupied_intervals.remove(interval)
                    bank.append(st.demand_task)

                # ─ 4. 修复 ───────────────────────────────────
                self.repair_ops[ri].repair(
                    current_sol, bank, self.satellites, self.successor_map, self.rng)

                new_objs = compute_objectives_mo(current_sol, self.all_ships, self.satellites)

                # ─ 5. 更新 Pareto 档案 ───────────────────────
                added_to_archive = self.archive.try_add(current_sol, new_objs)
                if added_to_archive:
                    no_improve = 0
                    archive_updated_in_seg = True

                # ─ 6. 决定是否接受新解为当前解 ───────────────
                reward = 0.0
                new_dom_cur = dominates(new_objs, current_objs)
                cur_dom_new = dominates(current_objs, new_objs)

                if new_dom_cur:
                    # 新解支配当前解 → 直接接受
                    current_objs = new_objs
                    seg_accepted += 1
                    reward = score_s1 if added_to_archive else score_s2
                    print(f"    [iter={total_iter:>4} | 段{seg_no}] "
                          f"★ 支配接受: obj1={-new_objs[0]:.2f}  obj2={new_objs[1]:.2f}  "
                          f"档案={self.archive.size()}  "
                          f"(D={destroy_names[di]:<22} R={repair_names[ri]})")
                elif cur_dom_new:
                    # 当前解支配新解 → 拒绝，回滚
                    self._restore_windows(snap_windows)
                    current_sol  = snap_sol
                    for sat in self.satellites:
                        sat.scheduled_tasks = list(snap_sat_tasks[sat.sat_id])
                        sat.invalidate_cache()
                    no_improve += 1
                    seg_rejected += 1
                    if added_to_archive:
                        reward = score_s2
                else:
                    # 互不支配 → SA 概率接受
                    # 用 obj1 差值作为 SA 判据（以收益目标为主驱动力）
                    delta = -(new_objs[0] - current_objs[0])   # 正值=收益提升
                    if temperature > 1e-10:
                        accept_prob = math.exp(delta / temperature) if delta < 0 else 1.0
                    else:
                        accept_prob = 1.0 if delta >= 0 else 0.0

                    if self.rng.random() < accept_prob:
                        current_objs = new_objs
                        seg_accepted += 1
                        seg_metropolis += 1
                        reward = score_s3 if added_to_archive else 0.0
                    else:
                        self._restore_windows(snap_windows)
                        current_sol  = snap_sol
                        for sat in self.satellites:
                            sat.scheduled_tasks = list(snap_sat_tasks[sat.sat_id])
                            sat.invalidate_cache()
                        no_improve += 1
                        seg_rejected += 1
                        if added_to_archive:
                            reward = score_s2

                # ─ 7. 累积算子分数 ────────────────────────────
                if reward > 0:
                    seg_destroy_scores[di] += reward
                    seg_repair_scores[ri]  += reward
                    self._global_destroy_scores[di] += reward
                    self._global_repair_scores[ri]  += reward

                # ─ 8. 降温 ────────────────────────────────────
                temperature *= cooling_rate

                # ─ 9. 定期从档案重新选当前解（增加多样性）─────
                if total_iter % archive_refresh_interval == 0 and self.archive.size() > 0:
                    arch_sol, arch_objs = self.archive.random_solution(self.rng)
                    current_sol  = copy.deepcopy(arch_sol)
                    current_objs = arch_objs
                    self._restore_windows_from_sol(current_sol)
                    self._sync_satellites(current_sol)

                # ─ 10. 记录历史 ──────────────────────────────
                history_iter.append(total_iter)
                best_entry = self.archive.best_by_obj1()
                history_obj1.append(-best_entry[1][0])   # 最大收益
                history_obj2.append(best_entry[1][1])     # 最小标准差对应的解
                history_archive_size.append(self.archive.size())

            # ── 段末：更新算子权重 ───────────────────────────────
            for i in range(len(self.destroy_ops)):
                avg = seg_destroy_scores[i] / seg_destroy_counts[i] if seg_destroy_counts[i] > 0 else 0.0
                self.destroy_weights[i] = max(0.01,
                    weight_decay * self.destroy_weights[i] + (1 - weight_decay) * avg)
            for i in range(len(self.repair_ops)):
                avg = seg_repair_scores[i] / seg_repair_counts[i] if seg_repair_counts[i] > 0 else 0.0
                self.repair_weights[i] = max(0.01,
                    weight_decay * self.repair_weights[i] + (1 - weight_decay) * avg)

            # ── 记录权重历史 ─────────────────────────────────────
            self._weight_history.append({
                "iter": total_iter,
                "d_weights": list(self.destroy_weights),
                "r_weights": list(self.repair_weights),
            })

            # ── 动态段长调整 ────────────────────────────────────
            progress = total_iter / max_iterations
            segment_size = int(seg_size_min + (seg_size_max - seg_size_min) * progress)
            segment_size = max(seg_size_min, min(seg_size_max, segment_size))

            # ── 段摘要 ──────────────────────────────────────────
            best_entry = self.archive.best_by_obj1()
            d_w = "  ".join(f"{destroy_names[i][:12]}:{self.destroy_weights[i]:.3f}"
                            for i in range(len(self.destroy_ops)))
            r_w = "  ".join(f"{repair_names[i][:12]}:{self.repair_weights[i]:.3f}"
                            for i in range(len(self.repair_ops)))
            print(f"  [段{seg_no:>3} 完成] iter={total_iter:>4} | "
                  f"档案={self.archive.size()}  "
                  f"最优收益={-best_entry[1][0]:.2f}  最小标准差={best_entry[1][1]:.2f}  "
                  f"T={temperature:.4f}  无档案更新={no_improve}")
            print(f"           破坏权重: {d_w}")
            print(f"           修复权重: {r_w}")

            # ── 无改进重启 ──────────────────────────────────────
            if no_improve >= no_improve_threshold:
                restart_count += 1
                if restart_count > max_restarts:
                    print(f"  [重启{restart_count - 1}] 档案无更新次数耗尽，退出。")
                    break

                base_t = init_temperature * (0.5 ** restart_count)
                perturb = 1.0 + self.rng.uniform(-0.3, 0.3)
                temperature = base_t * perturb

                print(f"\n" + "-" * 70)
                print(f"  [重启 {restart_count}/{max_restarts}] "
                      f"连续 {no_improve} 次档案未更新，从档案随机解重启")
                print(f"  重置温度 → {temperature:.4f}")
                print("-" * 70)

                if self.archive.size() > 0:
                    arch_sol, arch_objs = self.archive.random_solution(self.rng)
                    current_sol  = copy.deepcopy(arch_sol)
                    current_objs = arch_objs
                    self._restore_windows_from_sol(current_sol)
                    self._sync_satellites(current_sol)
                no_improve = 0

            # ── 最大迭代终止 ────────────────────────────────────
            if total_iter >= max_iterations:
                print(f"  达到最大迭代次数 {max_iterations}，退出。")
                break

        # ── 结束 ────────────────────────────────────────────────
        print("\n" + "=" * 70)
        print("  MOALNS 优化完成")
        print("=" * 70)
        print(f"  总迭代次数    : {total_iter}")
        print(f"  重启次数      : {restart_count}")
        print(f"  最终档案大小  : {self.archive.size()}")
        best_entry = self.archive.best_by_obj1()
        print(f"  档案中最大收益: {-best_entry[1][0]:.2f}")
        print(f"  (对应负载标准差: {best_entry[1][1]:.2f})")
        # 找最小标准差解
        best_std_entry = min(self.archive.entries, key=lambda e: e[1][1])
        print(f"  档案中最小标准差: {best_std_entry[1][1]:.2f}")
        print(f"  (对应收益: {-best_std_entry[1][0]:.2f})")
        print("=" * 70)

        # ── 算子得分汇报 ─────────────────────────────────────
        print("\n" + "─" * 70)
        print("  算子打分汇报")
        print("─" * 70)
        print(f"  {'算子':<28} {'调用次数':>8} {'总得分':>10} {'平均得分':>10} {'最终权重':>10}")
        print(f"  {'─'*28} {'─'*8} {'─'*10} {'─'*10} {'─'*10}")
        for i, op in enumerate(self.destroy_ops):
            calls  = self._global_destroy_calls[i]
            total_s = self._global_destroy_scores[i]
            avg_s  = total_s / calls if calls > 0 else 0.0
            print(f"  [破坏] {type(op).__name__:<22} {calls:>8d} {total_s:>10.2f} {avg_s:>10.4f} {self.destroy_weights[i]:>10.4f}")
        for i, op in enumerate(self.repair_ops):
            calls  = self._global_repair_calls[i]
            total_s = self._global_repair_scores[i]
            avg_s  = total_s / calls if calls > 0 else 0.0
            print(f"  [修复] {type(op).__name__:<22} {calls:>8d} {total_s:>10.2f} {avg_s:>10.4f} {self.repair_weights[i]:>10.4f}")
        print("─" * 70)

        history = {
            "iter": history_iter,
            "obj1": history_obj1,          # 最优收益变化
            "obj2": history_obj2,          # 最优收益解对应标准差变化
            "archive_size": history_archive_size,
            "pareto_front": [(e[1][0], e[1][1]) for e in self.archive.entries],
            # 算子统计
            "destroy_names":  [type(op).__name__ for op in self.destroy_ops],
            "repair_names":   [type(op).__name__ for op in self.repair_ops],
            "destroy_calls":  list(self._global_destroy_calls),
            "destroy_scores": list(self._global_destroy_scores),
            "repair_calls":   list(self._global_repair_calls),
            "repair_scores":  list(self._global_repair_scores),
            "destroy_final_weights": list(self.destroy_weights),
            "repair_final_weights":  list(self.repair_weights),
            "weight_history": self._weight_history,   # 每段权重快照
        }
        return self.archive, history

    # ── 辅助方法 ─────────────────────────────────────────────────

    def _snapshot_windows(self) -> Dict[int, List]:
        """对所有卫星的所有窗口拍占用快照，返回 {id(window): [占用列表副本]}"""
        snap = {}
        for sat in self.satellites:
            for w in sat.windows:
                snap[id(w)] = list(w.occupied_intervals)
        return snap

    def _restore_windows(self, snapshot: Dict[int, List]) -> None:
        """用快照还原所有窗口的占用状态"""
        for sat in self.satellites:
            for w in sat.windows:
                wid = id(w)
                if wid in snapshot:
                    w.occupied_intervals = list(snapshot[wid])

    def _restore_windows_from_sol(self, sol: Solution) -> None:
        """根据 sol 中的已调度任务，重建所有窗口的 occupied_intervals。
        不依赖 st.window 引用（RHC 模式下引用可能失效），
        改为遍历卫星的窗口列表匹配。"""
        for sat in self.satellites:
            for w in sat.windows:
                w.occupied_intervals = []

        # 恢复 sol.satellite_schedules 中任务的窗口占用
        for sat_id, tasks in sol.satellite_schedules.items():
            if sat_id >= len(self.satellites):
                continue
            sat = self.satellites[sat_id]
            for st in tasks:
                # 在当前卫星的窗口中匹配（按 ship_id + 时间范围，允许边界相等）
                matched = False
                for w in sat.windows:
                    if (w.ship_id == st.demand_task.ship_id
                            and w.start_time <= st.start_time
                            and w.end_time >= st.end_time):
                        if w.is_available(st.start_time, st.end_time):
                            w.occupied_intervals.append((st.start_time, st.end_time))
                            w.occupied_intervals.sort()
                        st.window = w
                        matched = True
                        break
                if not matched:
                    # 找不到精确包含的窗口时，找 ship_id 相同且时间最接近的窗口
                    candidates = [w for w in sat.windows
                                  if w.ship_id == st.demand_task.ship_id
                                  and w.start_time <= st.start_time + 1
                                  and w.end_time >= st.end_time - 1]
                    if candidates:
                        w = min(candidates, key=lambda x: abs(x.start_time - st.start_time))
                        if w.is_available(st.start_time, st.end_time):
                            w.occupied_intervals.append((st.start_time, st.end_time))
                            w.occupied_intervals.sort()
                        st.window = w

        # RHC: 恢复冻结任务的窗口占用
        for fst in self.frozen_tasks:
            sat_id = fst.satellite_id
            if sat_id < len(self.satellites):
                for w in self.satellites[sat_id].windows:
                    if w.ship_id == fst.demand_task.ship_id:
                        w_s = max(fst.start_time, w.start_time)
                        w_e = min(fst.end_time, w.end_time)
                        if w_s < w_e and w.is_available(w_s, w_e):
                            w.occupy(w_s, w_e)

    def _sync_satellites(self, sol: Solution):
        """将卫星的 scheduled_tasks 与 sol 同步。
        RHC模式下额外保留冻结任务。"""
        for sat in self.satellites:
            sat.scheduled_tasks = list(sol.satellite_schedules.get(sat.sat_id, []))
            # RHC: 加回冻结任务
            frozen_on_sat = [fst for fst in self.frozen_tasks
                            if fst.satellite_id == sat.sat_id]
            for fst in frozen_on_sat:
                if not any(x.task_id == fst.task_id for x in sat.scheduled_tasks):
                    sat.scheduled_tasks.append(fst)
            sat.scheduled_tasks.sort(key=lambda x: x.start_time)
            sat.invalidate_cache()


# ──────────────────────────────────────────────────────────────
#  Pareto 前沿可视化
# ──────────────────────────────────────────────────────────────

def plot_pareto_front(archive: ParetoArchive, output_dir: str = None):
    """
    绘制 Pareto 前沿散点图：
      x 轴 = 收益（目标1，取负使其变为最大化表示）
      y 轴 = 负载标准差（目标2，越小越均衡）
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import os

    if not archive.entries:
        print("档案为空，无法绘制 Pareto 前沿。")
        return

    xs = [-obj1 for obj1, obj2 in archive.pareto_objs()]   # 收益（正值）
    ys = [obj2  for obj1, obj2 in archive.pareto_objs()]   # 标准差

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(xs, ys, c="steelblue", edgecolors="navy", s=60, alpha=0.8, zorder=3)

    # 标注最优点
    best_x = max(xs)
    best_y = min(ys)
    ax.axvline(best_x, color="red",   linestyle="--", linewidth=0.8, label=f"最大收益 = {best_x:.1f}")
    ax.axhline(best_y, color="green", linestyle="--", linewidth=0.8, label=f"最小标准差 = {best_y:.1f}")

    ax.set_xlabel("收益（含奖励）", fontsize=12)
    ax.set_ylabel("卫星负载标准差（秒）", fontsize=12)
    ax.set_title("MOALNS — 近似 Pareto 前沿", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "pareto_front.png")
        fig.savefig(path, dpi=150)
        print(f"Pareto 前沿图已保存至: {path}")
    else:
        plt.show()
    plt.close(fig)


def plot_moalns_history(history: dict, output_dir: str = None):
    """
    绘制 MOALNS 迭代历史：
      上图：档案中最优收益随迭代变化
      下图：档案大小随迭代变化
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import os

    iters    = history.get("iter", [])
    obj1_hist = history.get("obj1", [])
    arch_size = history.get("archive_size", [])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax1.plot(iters, obj1_hist, color="steelblue", linewidth=1.2)
    ax1.set_ylabel("档案最大收益", fontsize=11)
    ax1.set_title("MOALNS 迭代收敛曲线", fontsize=13)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.plot(iters, arch_size, color="darkorange", linewidth=1.2)
    ax2.set_xlabel("迭代次数", fontsize=11)
    ax2.set_ylabel("档案大小", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "moalns_history.png")
        fig.savefig(path, dpi=150)
        print(f"迭代历史图已保存至: {path}")
    else:
        plt.show()
    plt.close(fig)


# ---------- 使用示例 ----------
def run_alns_example():
    csv_path = r"D:\desktop\data\全球\100艘船的航迹\ShipTraj.csv"

    num_ships      = 100
    plan_duration  = 86400   # 24 小时（秒）
    num_satellites = 12
    output_dir     = r"D:\desktop\毕设\pythonProject\Sea\results"

    print("正在生成初始解，请稍候...")
    init_sol, satellites = initial_solution(
        csv_path=csv_path,
        num_ships=num_ships,
        plan_duration=plan_duration,
        num_satellites=num_satellites
    )
    print(f"初始解收益: {init_sol.total_profit:.2f}，"
          f"调度任务数: {sum(len(v) for v in init_sol.satellite_schedules.values())}")

    # 生成 ships 用于目标计算
    ships_for_obj = generate_ships_and_tasks(
        csv_path=csv_path,
        num_ships=num_ships,
        plan_duration=plan_duration,
        seed=42
    )

    # 初始解双目标值
    init_obj1, init_obj2 = compute_objectives_mo(init_sol, ships_for_obj, satellites)
    print(f"初始解 收益目标 = {-init_obj1:.2f}，负载标准差 = {init_obj2:.2f} 秒")

    # 按任务类型统计
    type_counts = {t: 0 for t in TaskType}
    scheduled_ids = set()
    for tasks in init_sol.satellite_schedules.values():
        for st in tasks:
            type_counts[st.demand_task.task_type] += 1
            scheduled_ids.add(st.task_id)
    print("\n按任务类型统计调度数量：")
    for tt, cnt in type_counts.items():
        print(f"  {tt.value}: {cnt}")

    # 统计总任务需求数
    ships = generate_ships_and_tasks(
        csv_path=csv_path, num_ships=num_ships,
        plan_duration=plan_duration, seed=42
    )
    total_all_tasks = sum(len(ship.tasks) for ship in ships)
    print(f"\n总任务需求数: {total_all_tasks}")
    print(f"调度覆盖率: {len(scheduled_ids) / total_all_tasks * 100:.2f}%")

    # 构建后继映射
    all_tasks = [task for ship in ships for task in ship.tasks]
    successor_map = {task.task_id: [] for task in all_tasks}
    for task in all_tasks:
        for dep in task.dependency_list:
            successor_map[dep.task_id].append(task.task_id)

    # 创建 MOALNS 优化器
    optimizer = MOALNSOptimizer(
        satellites=satellites,
        successor_map=successor_map,
        all_ships=ships_for_obj,
        plan_duration=plan_duration,
        archive_max_size=100,
        random_seed=42
    )

    # 运行 MOALNS
    archive, moalns_history = optimizer.run(
        initial_sol=init_sol,
        max_iterations=5000,
        initial_segment_size=50,
        min_remove=3,
        max_remove=15,
        init_temperature=50.0,
        cooling_rate=0.998,
        weight_decay=0.8,
        score_s1=10.0,
        score_s2=6.0,
        score_s3=2.0,
        no_improve_threshold=500,
        max_restarts=5,
        archive_refresh_interval=50,
    )

    # ── 选取收益最大的解作为"最优解"进行可视化 ──
    best_entry = archive.best_by_obj1()
    best_solution, best_objs = best_entry
    print(f"\n最优收益解: 收益={-best_objs[0]:.2f}，负载标准差={best_objs[1]:.2f} 秒")

    # ── Pareto 前沿散点图 ──
    plot_pareto_front(archive, output_dir=output_dir)
    plot_moalns_history(moalns_history, output_dir=output_dir)

    # ── 原有甘特图与统计报告（使用收益最大解）──
    from visualization import visualize_solution
    from output_stats import report_all
    import os
    os.makedirs(output_dir, exist_ok=True)

    print("\n开始生成甘特图...")
    visualize_solution(
        solution=best_solution,
        satellites=satellites,
        plan_duration=plan_duration,
        output_dir=output_dir
    )

    print("\n开始生成统计报告...")
    report_all(
        solution=best_solution,
        satellites=satellites,
        plan_duration=plan_duration,
        output_dir=output_dir
    )

    # ── 打印 Pareto 前沿所有解 ──
    print(f"\n近似 Pareto 前沿（共 {archive.size()} 个非支配解）：")
    print(f"{'序号':<5}{'收益':>12}{'负载标准差(s)':>16}")
    print("-" * 35)
    sorted_entries = sorted(archive.entries, key=lambda e: e[1][0])  # 按收益升序
    for idx, (_, objs) in enumerate(sorted_entries):
        print(f"{idx+1:<5}{-objs[0]:>12.2f}{objs[1]:>16.2f}")

    return archive, best_solution

if __name__ == "__main__":
    run_alns_example()