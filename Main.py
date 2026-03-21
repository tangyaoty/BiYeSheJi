import sys
sys.path.append(r"D:\desktop\毕设\pythonProject\Sea")
import random
import copy
from Model import (
    Ship, Satellite, Task, TaskType, TimeWindow,
    ScheduledTask, Solution, ConstraintChecker
)
from 算子 import (DestroyHeu, RandomDestroy, ProfitDestroy, TimeWindowDestroy, ShipClusterDestroy,
                   RepairHeu, GreedyProfitRepair, RegretRepair)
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


# ---------- ALNS 主类 ----------
class ALNSOptimizer:
    def __init__(self,
                 satellites: List[Satellite],
                 successor_map: Dict[int, List[int]],
                 all_ships: list,
                 plan_duration: float =86100,
                 random_seed: int = 42):
        self.satellites = satellites
        self.successor_map = successor_map
        self.all_ships = all_ships  # 用于计算惩罚项
        self.plan_duration = plan_duration
        self.rng = random.Random(random_seed)

        # 初始化算子池（破坏：随机 / 低收益 / 时间窗集中 / 船链路；修复：贪心 / 遗憾值）
        self.destroy_ops = [
            RandomDestroy(),
            ProfitDestroy(),
            TimeWindowDestroy(),
            ShipClusterDestroy(),
        ]
        self.repair_ops = [
            GreedyProfitRepair(self.satellites),
            RegretRepair(self.satellites),
        ]

        # 算子权重和分数
        self.destroy_weights = [1.0] * len(self.destroy_ops)
        self.repair_weights = [1.0] * len(self.repair_ops)
        self.destroy_scores = [0.0] * len(self.destroy_ops)
        self.repair_scores = [0.0] * len(self.repair_ops)
        self.destroy_counts = [0] * len(self.destroy_ops)
        self.repair_counts = [0] * len(self.repair_ops)

        # 温度参数
        self.temperature = 1.0

    def _select_operator(self, weights: List[float]) -> int: #输出算子的标号
        """轮盘赌选择算子索引"""
        total = sum(weights)
        if total <= 0:
            return self.rng.randint(0, len(weights)-1)
        r = self.rng.random() * total
        cum = 0.0
        for i, w in enumerate(weights):
            cum += w
            if r <= cum:
                return i
        return len(weights)-1

    def _update_weights(self, weights: List[float], scores: List[float],
                         counts: List[int], decay: float = 0.8):
        """更新算子权重（使用反应式机制）"""
        for i in range(len(weights)):
            if counts[i] > 0:
                # 使用平均分数更新
                weights[i] = weights[i] * decay + (1 - decay) * (scores[i] / counts[i])
            else:
                weights[i] = weights[i] * decay
            # 重置分数和计数
            scores[i] = 0.0
            counts[i] = 0

    def run(self,
            initial_sol: Solution,
            max_iterations: int = 3000,
            initial_segment_size: int = 50,
            min_remove: int = 3,
            max_remove: int = 15,
            init_temperature: float = 50.0,
            cooling_rate: float = 0.998,
            weight_decay: float = 0.8,
            score_s1: float = 10.0,   # 找到新全局最优
            score_s2: float = 5.0,    # 接受改进解（未更新全局最优）
            score_s3: float = 2.0,    # Metropolis准则接受劣解
            no_improve_threshold: int = 1000,
            max_restarts: int = 5,
            convergence_window: int = 500,   # 收敛检测：连续多少次无全局最优更新才触发检测
            convergence_tol: float = 1e-4,   # 收敛检测：目标值相对改善低于此阈值认为已收敛
            target_accept_rate: float = 0.20, # 自适应温度目标接受率
            max_iter_extension: int = 8000,   # 解持续改进时允许延伸的最大迭代次数总量
            iter_extend_step: int = 500,      # 每次触发延伸时增加的迭代次数
            ) -> Solution:
        """
        ALNS 主循环（增强版）：
          - 轮盘赌选算子
          - Metropolis SA 接受准则 + 自适应温度调节（根据接受率自动调整降温速率）
          - 重启时引入随机扰动而非简单重置温度
          - 按段更新算子权重：w_i ← λ * w_i + (1-λ) * score_i/count_i
          - 动态段长：前期短段快速适应，后期长段稳定收敛；并根据接受率实时微调
          - 终止条件：最大迭代次数 / 无改进重启次数耗尽 / 目标值收敛（仅在有持续改善时不提前终止）
          - 每次迭代前拍窗口快照，拒绝时精确回滚
        """
        # ── 初始化 ──────────────────────────────────────────────
        current_sol = copy.deepcopy(initial_sol)
        best_sol    = copy.deepcopy(initial_sol)

        # 卫星状态同步到 current_sol
        self._sync_satellites(current_sol)
        self._restore_windows_from_sol(current_sol)

        # 用目标函数（收益 + 奖励）作为优化目标
        init_obj, _, _  = compute_objective(current_sol, self.all_ships, self.satellites)
        current_obj     = init_obj
        best_obj        = init_obj

        temperature    = init_temperature
        current_cooling_rate = cooling_rate  # 自适应降温速率（可动态调整）
        no_improve     = 0
        restart_count  = 0
        iteration      = 0
        total_iter     = 0

        # ── 动态段长相关 ─────────────────────────────────────────
        segment_size   = initial_segment_size          # 当前段长
        seg_size_min   = max(20, initial_segment_size // 2)
        seg_size_max   = initial_segment_size * 4

        # ── 收敛检测相关 ─────────────────────────────────────────
        best_obj_history: List[float] = []   # 记录每段结束时的 best_obj
        converged      = False

        # ── 动态迭代延伸相关 ──────────────────────────────────────
        extended_iters = 0          # 已累计延伸的迭代次数
        last_best_at_iter_check = best_obj  # 上次迭代上限检查时的最优值

        # 重置权重
        self.destroy_weights = [1.0] * len(self.destroy_ops)
        self.repair_weights  = [1.0] * len(self.repair_ops)

        destroy_names = [type(op).__name__ for op in self.destroy_ops]
        repair_names  = [type(op).__name__ for op in self.repair_ops]

        # 迭代历史记录（用于绘图）
        history_iter: List[int]   = []   # 迭代编号
        history_obj:  List[float] = []   # 每次迭代的当前 best_obj
        history_cov:  List[float] = []   # 每次迭代的任务覆盖率
        # 计算总任务数（不含重复）
        _all_task_ids = set()
        for ship in self.all_ships:
            for task in ship.tasks:
                _all_task_ids.add(task.task_id)
        _total_tasks = max(len(_all_task_ids), 1)  # 防止除以0

        print("\n" + "=" * 65)
        print("  ALNS 自适应大邻域搜索 启动（增强版）")
        print("=" * 65)
        print(f"  初始目标函数值 : {best_obj:.2f}")
        print(f"  最大迭代次数   : {max_iterations}")
        print(f"  初始段长       : {initial_segment_size}（动态范围 [{seg_size_min}, {seg_size_max}]）")
        print(f"  破坏规模       : [{min_remove}, {max_remove}]")
        print(f"  初始温度/冷却  : {init_temperature} / {cooling_rate}")
        print(f"  无改进上限     : {no_improve_threshold}  最大重启: {max_restarts}")
        print(f"  收敛检测窗口   : {convergence_window} 次，容差: {convergence_tol}")
        print(f"  目标接受率     : {target_accept_rate:.0%}")
        print(f"  迭代延伸上限   : +{max_iter_extension}（步长 {iter_extend_step} 次/次）")
        print(f"  破坏算子       : {destroy_names}")
        print(f"  修复算子       : {repair_names}")
        print("-" * 65)

        while restart_count <= max_restarts:
            # ── 重置本段计数 ──
            seg_destroy_scores = [0.0] * len(self.destroy_ops)
            seg_repair_scores  = [0.0] * len(self.repair_ops)
            seg_destroy_counts = [0]   * len(self.destroy_ops)
            seg_repair_counts  = [0]   * len(self.repair_ops)
            seg_accepted   = 0
            seg_rejected   = 0
            seg_metropolis = 0
            seg_no = total_iter // max(segment_size, 1) + 1  # 当前段号
            seg_best_obj_at_start = best_obj  # 记录本段开始时的最优目标展

            for _ in range(segment_size):
                iteration  += 1
                total_iter += 1

                # ─ 1. 拍快照（用于回滚）──────────────────────
                snap_windows = self._snapshot_windows()
                snap_sol     = current_sol.clone()
                # 同步卫星快照（拷贝 scheduled_tasks 列表）
                snap_sat_tasks = {sat.sat_id: list(sat.scheduled_tasks)
                                  for sat in self.satellites}

                # ─ 2. 选择算子 ───────────────────────────────
                di = self._select_operator(self.destroy_weights)
                ri = self._select_operator(self.repair_weights)
                seg_destroy_counts[di] += 1
                seg_repair_counts[ri]  += 1

                # ─ 3. 确定破坏规模（随迭代轻微随机化）────────
                remove_count = self.rng.randint(min_remove, max_remove)

                # ─ 4. 破坏 ───────────────────────────────────
                to_remove = self.destroy_ops[di].destroy(
                    current_sol, remove_count, self.successor_map, self.rng)

                bank: List[Task] = []
                for tid in to_remove:
                    st = current_sol.remove_task(tid)
                    if st is None:
                        continue
                    self.satellites[st.satellite_id].remove_scheduled_task(tid)
                    if st.window is not None:
                        interval = (st.start_time, st.end_time)
                        if interval in st.window.occupied_intervals:
                            st.window.occupied_intervals.remove(interval)
                    bank.append(st.demand_task)

                # ─ 5. 修复 ───────────────────────────────────
                self.repair_ops[ri].repair(
                    current_sol, bank, self.satellites, self.successor_map, self.rng)

                new_obj, new_raw, new_bonus = compute_objective(current_sol, self.all_ships, self.satellites)

                # ─ 6. Metropolis 接受准则 ─────────────────────
                delta = new_obj - current_obj
                reward = 0.0

                if new_obj > best_obj:
                    # 新全局最优
                    best_obj  = new_obj
                    best_sol  = copy.deepcopy(current_sol)
                    # 同步最优解的卫星状态快照（用于重启恢复）
                    self._sync_satellites(current_sol)
                    current_obj = new_obj
                    no_improve  = 0
                    reward      = score_s1
                    seg_accepted += 1
                    print(f"    [iter={total_iter:>4} | 段{seg_no}] "
                          f"★ 新全局最优: {best_obj:.2f}  (收益={new_raw:.2f}  奖励={new_bonus:.2f})  "
                          f"(D={destroy_names[di]:<22} R={repair_names[ri]})")

                elif delta > 0:
                    # 接受改进解
                    current_obj = new_obj
                    no_improve += 1
                    reward      = score_s2
                    seg_accepted += 1

                else:
                    # Metropolis：以一定概率接受劣解
                    if temperature > 1e-10:
                        accept_prob = math.exp(delta / temperature)
                    else:
                        accept_prob = 0.0

                    if self.rng.random() < accept_prob:
                        # 接受劣解
                        current_obj = new_obj
                        no_improve += 1
                        reward      = score_s3
                        seg_metropolis += 1
                    else:
                        # 拒绝，精确回滚
                        self._restore_windows(snap_windows)
                        current_sol = snap_sol
                        for sat in self.satellites:
                            sat.scheduled_tasks = list(snap_sat_tasks[sat.sat_id])
                            sat.invalidate_cache()
                        no_improve += 1
                        seg_rejected += 1

                # ─ 7. 累积算子分数 ───────────────────────────
                if reward > 0:
                    seg_destroy_scores[di] += reward
                    seg_repair_scores[ri]  += reward

                # ─ 8. 降温 ───────────────────────────────────
                temperature *= current_cooling_rate

                # ─ 9. 记录迭代历史 ────────────────────────────────
                history_iter.append(total_iter)
                history_obj.append(best_obj)
                _best_sched_ids = set(best_sol.task_id_to_scheduled.keys())
                history_cov.append(len(_best_sched_ids) / _total_tasks * 100.0)

            # ── 段末：更新算子权重 ─────────────────────────────
            for i in range(len(self.destroy_ops)):
                if seg_destroy_counts[i] > 0:
                    avg = seg_destroy_scores[i] / seg_destroy_counts[i]
                else:
                    avg = 0.0
                self.destroy_weights[i] = (weight_decay * self.destroy_weights[i]
                                           + (1 - weight_decay) * avg)
                # 权重不低于0.01，防止某算子永远被排除
                self.destroy_weights[i] = max(self.destroy_weights[i], 0.01)

            for i in range(len(self.repair_ops)):
                if seg_repair_counts[i] > 0:
                    avg = seg_repair_scores[i] / seg_repair_counts[i]
                else:
                    avg = 0.0
                self.repair_weights[i] = (weight_decay * self.repair_weights[i]
                                          + (1 - weight_decay) * avg)
                self.repair_weights[i] = max(self.repair_weights[i], 0.01)

            # ── 自适应温度调节（根据段内接受率调整降温速率）────
            seg_total_evals = seg_accepted + seg_rejected
            if seg_total_evals > 0:
                actual_accept_rate = seg_accepted / seg_total_evals
                # 若接受率过高（搜索太随机），加速降温；过低（搜索太贪婪），减缓降温
                if actual_accept_rate > target_accept_rate * 1.5:
                    current_cooling_rate = min(0.9999, current_cooling_rate * 1.002)
                elif actual_accept_rate < target_accept_rate * 0.5:
                    current_cooling_rate = max(0.990, current_cooling_rate * 0.998)
                else:
                    # 缓慢向基准冷却速率靠拢
                    current_cooling_rate = 0.9 * current_cooling_rate + 0.1 * cooling_rate
            else:
                actual_accept_rate = 0.0

            # ── 动态段长调整 ──────────────────────────────────────
            # 前期（总进度 < 30%）：短段快速适应；后期：长段稳定收敛
            progress = total_iter / max_iterations  # 搜索进度 [0,1]
            # 基础段长随进度线性增长（前期短、后期长）
            base_seg_size = int(seg_size_min + (seg_size_max - seg_size_min) * progress)
            # 根据接受率微调：接受率低说明探索不足，缩短段长加快反应
            if seg_total_evals > 0:
                if actual_accept_rate < target_accept_rate * 0.4:
                    # 接受率极低，缩短段长更频繁更新权重
                    segment_size = max(seg_size_min, int(base_seg_size * 0.7))
                elif actual_accept_rate > target_accept_rate * 2.0:
                    # 接受率极高，延长段长减少权重更新噪声
                    segment_size = min(seg_size_max, int(base_seg_size * 1.3))
                else:
                    segment_size = base_seg_size
            else:
                segment_size = base_seg_size

            # ── 收敛检测（目标值收敛）────────────────────────────
            best_obj_history.append(best_obj)
            if len(best_obj_history) >= convergence_window:
                # 取最近 convergence_window 段的首尾最优值对比
                window_start_obj = best_obj_history[-convergence_window]
                relative_improvement = (best_obj - window_start_obj) / (abs(window_start_obj) + 1e-9)
                if relative_improvement < convergence_tol:
                    converged = True
                else:
                    converged = False  # 仍有改善，不终止

            # ── 段摘要输出 ─────────────────────────────────────
            d_weight_str = "  ".join(
                f"{destroy_names[i][:12]}:{self.destroy_weights[i]:.3f}"
                for i in range(len(self.destroy_ops))
            )
            r_weight_str = "  ".join(
                f"{repair_names[i][:12]}:{self.repair_weights[i]:.3f}"
                for i in range(len(self.repair_ops))
            )
            print(f"  [段{seg_no:>3} 完成] iter={total_iter:>4} | "
                  f"当前目标={current_obj:.2f}  最优目标={best_obj:.2f}  "
                  f"T={temperature:.4f}  冷却率={current_cooling_rate:.5f}  无改进={no_improve}")
            print(f"下段段长={segment_size}")
            print(f"           破坏权重: {d_weight_str}")
            print(f"           修复权重: {r_weight_str}")

            # ── 检查收敛终止条件（仅在无持续改善时触发）─────────
            if converged and no_improve >= convergence_window:
                print(f"  [收敛终止] 连续 {convergence_window} 段目标值相对改善 < {convergence_tol:.1e}，"
                      f"且已连续 {no_improve} 次无改进，终止搜索。")
                break

            # ── 检查无改进终止条件 ─────────────────────────────
            if no_improve >= no_improve_threshold:
                restart_count += 1
                if restart_count > max_restarts:
                    print(f"  [重启{restart_count-1}] 无改进上限触发，重启次数耗尽，退出。")
                    break

                # 重启温度：基础指数衰减 + 随机扰动（在 ±30% 范围内随机化，避免每次陷入相同局部最优）
                base_restart_temp = init_temperature * (0.5 ** restart_count)
                perturb_factor = 1.0 + self.rng.uniform(-0.3, 0.3)
                restart_temp = base_restart_temp * perturb_factor
                # 同时重置降温速率为接近基准值（加入小随机扰动）
                cooling_perturb = 1.0 + self.rng.uniform(-0.001, 0.001)
                current_cooling_rate = cooling_rate * cooling_perturb

                print(f"\n" + "-" * 65)
                print(f"  [重启 {restart_count}/{max_restarts}] "
                      f"连续 {no_improve} 次无改进，从最优解重启")
                print(f"  当前最优目标函数是  {best_obj:.2f}  "
                      f"重置温度 → {restart_temp:.4f}  "
                      f"（基础={base_restart_temp:.4f}，扰动因子={perturb_factor:.3f}）")
                print("-" * 65)

                # 从全局最优解重启
                current_sol = copy.deepcopy(best_sol)
                current_obj = best_obj
                no_improve  = 0
                converged   = False   # 重启后重置收敛标志
                best_obj_history.clear()  # 清空收敛历史，重新计数

                # 重建窗口占用状态
                self._restore_windows_from_sol(current_sol)
                self._sync_satellites(current_sol)

                # 应用随机扰动温度
                temperature = restart_temp

            # ── 检查最大总迭代次数（支持动态延伸）─────────────
            if total_iter >= max_iterations + extended_iters:
                # 本段内有新全局最优更新，且延伸总量未耗尽，则自动延伸
                if best_obj > seg_best_obj_at_start and extended_iters < max_iter_extension:
                    extend_amount = min(iter_extend_step,
                                       max_iter_extension - extended_iters)
                    extended_iters += extend_amount
                    print(f"  [迭代延伸] 本段最优目标改善: {seg_best_obj_at_start:.2f} → {best_obj:.2f}，"
                          f"延伸 {extend_amount} 次 "
                          f"（已延伸总量 {extended_iters}/{max_iter_extension}，"
                          f"新上限 {max_iterations + extended_iters}）")
                else:
                    if extended_iters > 0:
                        print(f"  达到最大迭代次数 {max_iterations}（+延伸 {extended_iters}），退出。")
                    else:
                        print(f"  达到最大迭代次数 {max_iterations}，退出。")
                    break

        print("\n" + "=" * 65)
        print("  ALNS 优化完成")
        print("=" * 65)
        print(f"  总迭代次数   : {total_iter}")
        print(f"  重启次数     : {restart_count}")
        print(f"  最终温度     : {temperature:.6f}")
        print(f"  最终冷却速率 : {current_cooling_rate:.6f}")
        init_obj_val, init_raw_val, init_bon_val = compute_objective(initial_sol, self.all_ships, self.satellites)
        print(f"  初始目标函数 : {init_obj_val:.2f}  (收益={init_raw_val:.2f}  奖励={init_bon_val:.2f})")
        print(f"  最优目标函数 : {best_obj:.2f}  "
              f"(提升 {best_obj - init_obj_val:.2f})")
        d_weight_str = "  ".join(
            f"{destroy_names[i][:14]}:{self.destroy_weights[i]:.3f}"
            for i in range(len(self.destroy_ops))
        )
        r_weight_str = "  ".join(
            f"{repair_names[i][:14]}:{self.repair_weights[i]:.3f}"
            for i in range(len(self.repair_ops))
        )
        print(f"  最终破坏权重 : {d_weight_str}")
        print(f"  最终修复权重 : {r_weight_str}")
        print("=" * 65)
        return best_sol, {"iter": history_iter, "obj": history_obj, "coverage": history_cov}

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
        """
        重启时使用：根据 sol 中的已调度任务，重建所有窗口的 occupied_intervals。
        先清空所有窗口，再根据 ScheduledTask.window 重新占用。
        """
        # 清空
        for sat in self.satellites:
            for w in sat.windows:
                w.occupied_intervals = []
        # 重建
        for sat_id, tasks in sol.satellite_schedules.items():
            for st in tasks:
                if st.window is not None:
                    st.window.occupied_intervals.append((st.start_time, st.end_time))
                    st.window.occupied_intervals.sort()

    def _apply_destroy_repair(self, sol: Solution,
                               remove_count: int, di: int, ri: int) -> None:
        """重启时执行一次破坏+修复，直接修改 sol（不回滚）"""
        to_remove = self.destroy_ops[di].destroy(
            sol, remove_count, self.successor_map, self.rng)
        bank = []
        for tid in to_remove:
            st = sol.remove_task(tid)
            if st:
                self.satellites[st.satellite_id].remove_scheduled_task(tid)
                if st.window is not None:
                    interval = (st.start_time, st.end_time)
                    if interval in st.window.occupied_intervals:
                        st.window.occupied_intervals.remove(interval)
                bank.append(st.demand_task)
        if bank:
            self.repair_ops[ri].repair(
                sol, bank, self.satellites, self.successor_map, self.rng)

    def _sync_satellites(self, sol: Solution):
        """将卫星的 scheduled_tasks 与 sol 同步（用于回滚后恢复卫星状态）"""
        for sat in self.satellites:
            # 深拷贝列表，避免与 sol 共享同一列表对象导致互相污染
            sat.scheduled_tasks = list(sol.satellite_schedules.get(sat.sat_id, []))
            sat.invalidate_cache()

# ---------- 使用示例 ----------
def run_alns_example():
    # 假设已经生成 initial_solution 和 satellites
    # 这里只是示例框架

    csv_path = r"D:\desktop\data\全球\100艘船的航迹\ShipTraj.csv"  # 船舶轨迹文件
    # 卫星数据存放目录（generate_satellites 内部会拼接具体文件名）

    # 参数设置
    num_ships = 100
    plan_duration = 86400  # 24小时（秒）
    num_satellites = 12

    print("正在生成初始解，请稍候...")
    init_sol, satellites = initial_solution(
        csv_path=csv_path,
        num_ships=num_ships,
        plan_duration=plan_duration,
        num_satellites=num_satellites
    )
    print(f"初始解收益: {init_sol.total_profit:.2f}，调度任务数: {sum(len(v) for v in init_sol.satellite_schedules.values())}")

    # 计算初始解目标函数值
    ships_for_obj = generate_ships_and_tasks(
        csv_path=csv_path,
        num_ships=num_ships,
        plan_duration=plan_duration,
        seed=42
    )
    init_obj, init_raw, init_bonus = compute_objective(init_sol, ships_for_obj, satellites)
    print(f"初始解 目标函数 = {init_obj:.2f}  (收益={init_raw:.2f}  奖励={init_bonus:.2f})")
    # print_solution_summary(solution, satellites)
    # 可选：按船舶类型统计调度情况
    type_counts = {t: 0 for t in TaskType}
    scheduled_ids = set()
    for tasks in init_sol.satellite_schedules.values():
        for st in tasks:
            type_counts[st.demand_task.task_type] += 1
            scheduled_ids.add(st.task_id)

    print("\n按任务类型统计调度数量：")
    for tt, cnt in type_counts.items():
        print(f"  {tt.value}: {cnt}")

    # 统计总任务数（来自生成的所有船舶任务）
    ships = generate_ships_and_tasks(
        csv_path=csv_path,
        num_ships=num_ships,
        plan_duration=plan_duration,
        seed=42
    )
    total_all_tasks = sum(len(ship.tasks) for ship in ships)
    print(f"\n总任务需求数: {total_all_tasks}")
    print(f"调度覆盖率: {len(scheduled_ids) / total_all_tasks * 100:.2f}%")

    # 构建后继映射（任务依赖关系）
    all_tasks = [task for ship in ships for task in ship.tasks]  # ships 需要从生成函数返回
    all = [t.task_id for t in all_tasks]
    successor_map = {task.task_id: [] for task in all_tasks}
    for task in all_tasks:
        for dep in task.dependency_list:
            successor_map[dep.task_id].append(task.task_id)
    # 创建优化器
    optimizer = ALNSOptimizer(
        satellites=satellites,
        successor_map=successor_map,
        all_ships=ships_for_obj,
        plan_duration=plan_duration,
        random_seed=42
    )
    # 运行优化
    best_solution, alns_history = optimizer.run(
        initial_sol=init_sol,
        max_iterations=3000, #改了一下（3000）
        initial_segment_size=50,    # 动态段长起点，会随进度自动扩大
        min_remove=3,
        max_remove=15,
        init_temperature=50.0,
        cooling_rate=0.998,
        weight_decay=0.8,
        score_s1=10.0,
        score_s2=5.0,
        score_s3=2.0,
        no_improve_threshold=500,
        max_restarts=5,
        convergence_window=500,     # 连续 500 段无相对改善才触发收敛检测
        convergence_tol=1e-4,       # 相对改善阈值
        target_accept_rate=0.20,    # 目标接受率 20%
        max_iter_extension=8000,    # 持续改进时最多额外延伸 5000 次迭代
        iter_extend_step=500        # 每次触发延伸增加 500 次
    )
    print(f"优化完成，最优收益: {best_solution.total_profit:.2f}")
    best_obj, best_raw, best_bonus = compute_objective(best_solution, ships_for_obj, satellites)
    print(f"最优解 目标函数 = {best_obj:.2f}  (收益={best_raw:.2f}  奖励={best_bonus:.2f})")
    
    # ========== 可视化结果 ==========
    from visualization import visualize_solution, plot_iteration_profit, plot_iteration_coverage
    print("\n开始生成可视化图表...")
    visualize_solution(
        solution=best_solution,
        satellites=satellites,
        plan_duration=plan_duration,
        output_dir=r"D:\desktop\毕设\pythonProject\Sea\results"
    )
    plot_iteration_profit(
        history=alns_history,
        output_dir=r"D:\desktop\毕设\pythonProject\Sea\results"
    )
    plot_iteration_coverage(
        history=alns_history,
        output_dir=r"D:\desktop\毕设\pythonProject\Sea\results"
    )

    # ========== 统计报告（文字输出 + 统计图表）==========
    from output_stats import report_all
    print("\n开始生成统计报告...")
    report_all(
        solution=best_solution,
        satellites=satellites,
        plan_duration=plan_duration,
        output_dir=r"D:\desktop\毕设\pythonProject\Sea\results"
    )

    return best_solution

if __name__ == "__main__":
    run_alns_example()