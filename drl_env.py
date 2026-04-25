"""
drl_env.py — ALNSEnv（RHC 版本）：将滚动时域 ALNS 包装为 Gymnasium 环境

Episode 结构
------------
  每个 episode = 一次完整的 RHC 运行（24 小时规划）
    - 规划窗口 H = 10800 s（3 小时）
    - 执行步长 Δ = 3600 s（1 小时）
    - 共 24 个时域步骤

  每个 DRL step = 当前时域内的一次 ALNS 迭代
    - PPO 选择算子对（破坏 × 修复）
    - optimizer.step_once() 执行

时域边界行为
-----------
  当 horizon_iters >= iters_per_horizon 时：
    1. 取档案最优解提交到 committed_solution（复用 commit_tasks_in_execution_window）
    2. 处理该执行窗口 [t_current, exec_end) 内触发的突发事件（阶段1快速插入）
    3. t_current += Δ
    4. 若 t_current < total_duration：调用 _setup_horizon() 初始化下一个时域
    5. 否则：episode done

事件处理
--------
  复用 RHC_Main 的工具函数（clip_windows_to_horizon 等）及事件数据结构。
  在每个执行窗口结束时统一检查事件，执行阶段1快速插入（10 min 内最早空闲窗口）。
"""

import os
import random
from typing import List, Optional, Tuple, Set, Dict

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# ── 场景与数据路径 ────────────────────────────────────────────
SCENE_BASE   = r"D:\desktop\data\多场景数据"
TRAIN_SCENES = [f"场景{i}" for i in range(1, 4)]    # 场景1、2、3，每 episode 随机抽取
TEST_SCENES  = [f"场景{i}" for i in range(1, 4)]     # 场景1、2、3
TEST_SEEDS   = list(range(0, 10001))                  # 0~10000 随机种子池
SHIP_CSV     = r"D:\desktop\data\全球\100艘船的航迹\ShipTraj.csv"
EMERGENCY_WINDOWS_FILE = r"D:\desktop\data\fixed_access_windows.txt"

# ── RHC 参数 ─────────────────────────────────────────────────
RHC_TOTAL_DURATION = 86400.0   # 24 小时
RHC_HORIZON_LEN    = 10800.0   # 规划窗口 3 小时
RHC_EXEC_STEP      = 3600.0    # 执行步长 1 小时

# ── 动作映射：action_idx → (destroy_idx, repair_idx) ─────────
# destroy: 0=IntervalDestroy, 1=LoadBalanceDestroy, 2=ShipClusterDestroy
# repair:  0=GreedyProfitRepair, 1=RegretRepair, 2=EarliestCompletionRepair
N_DESTROY = 3
N_REPAIR  = 3
N_ACTIONS = N_DESTROY * N_REPAIR   # 9

ACTION_MAP: List[Tuple[int, int]] = [
    (d, r) for d in range(N_DESTROY) for r in range(N_REPAIR)
]


# ─────────────────────────────────────────────────────────────
class ALNSEnv(gym.Env):
    """
    Gymnasium 环境：每个 episode 对应一次完整的 RHC（滚动时域控制）求解。

    Parameters
    ----------
    mode : str
        'train' 从 TRAIN_SCENES 随机抽取场景；
        'test'  使用 TEST_SCENES（由外部 reset(options) 指定）。
    iters_per_horizon : int
        每个时域步骤内 PPO 可执行的最大 ALNS 迭代次数。
    reward_weights : dict
        奖励函数权重：w_profit, w_load, w_terminal。
    num_emergency_events : int
        每个 episode 生成的固定地点突发事件数量。
    num_ship_turn_events : int
        每个 episode 生成的船突然转向事件数量。
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        mode: str = "train",
        iters_per_horizon: int = 300,
        horizon_len: float = 10800.0,   # 滚动时域长度（秒），默认 3h
        reward_weights: Optional[dict] = None,
        num_emergency_events: int = 10,
        num_ship_turn_events: int = 10,
        disabled_destroy_idx: Optional[int] = None,   # 消融实验：要禁用的破坏算子原始索引
        disabled_repair_idx:  Optional[int] = None,   # 消融实验：要禁用的修复算子原始索引
    ):
        super().__init__()
        self.mode                 = mode
        self.iters_per_horizon    = iters_per_horizon
        # 用传入的 horizon_len 覆盖全局常量，以支持多时域长度实验
        global RHC_HORIZON_LEN
        RHC_HORIZON_LEN = float(horizon_len)
        self.num_emergency_events = num_emergency_events
        self.num_ship_turn_events = num_ship_turn_events

        # 消融实验：记录要禁用的算子原始索引
        self._disabled_destroy_idx = disabled_destroy_idx
        self._disabled_repair_idx  = disabled_repair_idx

        # 构建本实例的动作映射（去除被禁用算子后的连续重映射）
        # _d_map / _r_map：local_idx → original_idx（供 get_state_vector 填槽用）
        # _instance_action_map：action → (local_d, local_r)，即缩短后列表的下标，
        #   直接传给 step_once(destroy_idx, repair_idx) 以索引 destroy_ops/repair_ops
        self._d_map = [i for i in range(N_DESTROY) if i != disabled_destroy_idx]
        self._r_map = [i for i in range(N_REPAIR)  if i != disabled_repair_idx]
        n_d_local = len(self._d_map)
        n_r_local = len(self._r_map)
        # 使用 LOCAL 索引（0..n_d_local-1 × 0..n_r_local-1），不使用原始索引
        self._instance_action_map: List[Tuple[int, int]] = [
            (d, r) for d in range(n_d_local) for r in range(n_r_local)
        ]
        _n_actions = len(self._instance_action_map)

        rw = reward_weights or {}
        self.w_profit   = rw.get("w_profit",   1.0)
        self.w_load     = rw.get("w_load",     0.3)
        self.w_terminal = rw.get("w_terminal", 10.0)

        self.STATE_DIM = 33  # MOALNSOptimizer.STATE_DIM（直接写死，避免 import 时序问题）

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.STATE_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(_n_actions)

        # 运行时对象（在 reset() 中初始化）
        self._optimizer        = None
        self._prev_objs        = None
        self._prev_load_std    = 0.0
        self._init_profit      = 100.0
        self._init_load_std    = 0.0
        self._horizon_start_profit = 100.0
        self._scene_name: Optional[str] = None

        # RHC 状态
        self.t_current             = 0.0
        self.committed_solution    = None
        self.committed_task_ids: Set[int] = set()
        self.global_satellites: List   = []
        self.all_ships: List           = []
        self._horizon_iters            = 0
        self._horizon_sats: List       = []
        self._pending_events: List     = []       # 未触发事件队列（已排序）
        self._emergency_windows: Dict  = {}       # 固定地点窗口
        self._successor_map: Dict      = {}
        self._total_tasks              = 0
        self._episode_event_profit     = 0.0

    # ── reset ────────────────────────────────────────────
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        np_rng  = np.random.default_rng(seed)
        # 训练时 seed=None，从 0~10000 中随机选取以保持可复现性范围
        py_seed = int(np_rng.integers(0, 10001)) if seed is None else int(np_rng.integers(0, 2**31))

        from 卫星和窗口 import generate_satellites
        from 船和任务 import generate_ships_and_tasks
        from Model import Solution
        from RHC_Main import (
            parse_emergency_windows, generate_fixed_location_events,
            generate_ship_turn_events,
        )

        # ── 选择场景 ──────────────────────────────────────────
        if options and "scene_name" in options:
            scene_name = options["scene_name"]
        else:
            scene_name = random.choice(
                TRAIN_SCENES if self.mode == "train" else TEST_SCENES
            )
        self._scene_name = scene_name
        scene_dir = os.path.join(SCENE_BASE, scene_name)

        # ── 生成全局数据（完整 86400s，不截取） ───────────────
        self.all_ships = generate_ships_and_tasks(
            csv_path=SHIP_CSV,
            num_ships=100,
            plan_duration=RHC_TOTAL_DURATION,
            seed=py_seed,
        )
        self.global_satellites = generate_satellites(12, base_dir=scene_dir)

        all_tasks = [t for ship in self.all_ships for t in ship.tasks]
        self._total_tasks   = len(all_tasks)
        self._successor_map = {t.task_id: [] for t in all_tasks}
        for task in all_tasks:
            for dep in task.dependency_list:
                self._successor_map[dep.task_id].append(task.task_id)

        # ── 初始化 RHC 状态 ───────────────────────────────────
        # t_current 从 24 个时域起点中随机采样，使智能体训练覆盖全天各时段；
        # 若 options["t_current"] 已指定（如有序评估），则直接使用。
        n_horizons = int(RHC_TOTAL_DURATION / RHC_EXEC_STEP)   # 24
        if options and "t_current" in options:
            self.t_current = float(options["t_current"])
        else:
            horizon_idx    = int(np_rng.integers(0, n_horizons))
            self.t_current = horizon_idx * RHC_EXEC_STEP
        self.committed_solution = Solution()
        self.committed_task_ids = set()
        self._episode_event_profit = 0.0

        # ── 生成突发事件 ──────────────────────────────────────
        self._emergency_windows = {}
        combined = []

        if self.num_emergency_events > 0:
            try:
                self._emergency_windows = parse_emergency_windows(
                    EMERGENCY_WINDOWS_FILE)
                if not self._emergency_windows:
                    print(f"[WARN] 突发事件窗口文件为空：{EMERGENCY_WINDOWS_FILE}")
            except Exception as e:
                print(f"[WARN] 突发事件窗口读取失败（将跳过）：{e}")
                self._emergency_windows = {}
            if self._emergency_windows:
                for ev in generate_fixed_location_events(
                    emergency_windows=self._emergency_windows,
                    seed=py_seed + 1111,
                    num_events=self.num_emergency_events,
                    t_start=0.0, t_stop=RHC_TOTAL_DURATION, start_id=1,
                ):
                    combined.append(("emergency", ev))

        if self.num_ship_turn_events > 0:
            for ev in generate_ship_turn_events(
                all_ships=self.all_ships,
                seed=py_seed + 2222,
                num_events=self.num_ship_turn_events,
                t_start=0.0, t_stop=RHC_TOTAL_DURATION, start_id=1001,
            ):
                combined.append(("ship_turn", ev))

        combined.sort(key=lambda x: x[1].trigger_time)
        self._pending_events = combined

        # ── 初始化第一个时域 ──────────────────────────────────
        self._setup_horizon(py_seed)
        # episode 初始参考收益（只设置一次，后续各时域不再覆盖）
        self._init_profit   = max(-self._optimizer._step_context["current_objs"][0], 100.0)
        self._init_load_std = self._load_std()   # 记录初始负载标准差供奖励参考
        # 第一个时域的起始收益（_setup_horizon 内已设置，此处同步）
        self._horizon_start_profit = self._init_profit

        state = np.array(self._optimizer.get_state_vector(), dtype=np.float32)
        n_emerg = sum(1 for t, _ in self._pending_events if t == "emergency")
        n_turn  = sum(1 for t, _ in self._pending_events if t == "ship_turn")
        info = {
            "scene":            scene_name,
            "seed":             py_seed,
            "t_current":        self.t_current,
            "horizon_idx":      int(self.t_current / RHC_EXEC_STEP),
            "horizon_step":     0,
            "total_tasks":      self._total_tasks,
            "committed":        0,
            "emergency_events": n_emerg,
            "ship_turn_events": n_turn,
        }
        return state, info

    # ── _setup_horizon：裁剪窗口 → 筛选任务 → 初始解 → 创优化器 ──
    def _setup_horizon(self, seed: int = 0):
        from RHC_Main import (
            clip_windows_to_horizon,
            get_eligible_tasks_for_horizon,
            build_horizon_initial_solution,
        )
        from Main import MOALNSOptimizer

        h_start = self.t_current
        h_end   = min(h_start + RHC_HORIZON_LEN, RHC_TOTAL_DURATION)

        # 1. 裁剪窗口到本时域
        self._horizon_sats = clip_windows_to_horizon(
            self.global_satellites, h_start, h_end
        )

        # 2. 筛选本时域可调度任务
        eligible = get_eligible_tasks_for_horizon(
            self.all_ships, h_start, h_end,
            self.committed_task_ids, self.committed_solution,
        )

        # 3. 构建初始可行解
        h_sol = build_horizon_initial_solution(
            eligible, self._horizon_sats,
            self.committed_solution,
            h_start, h_end,
            self.committed_task_ids,
        )

        # 4. 构建本时域后继映射
        eligible_ids = {t.task_id for t in eligible}
        local_succ: Dict[int, List[int]] = {}
        for t in eligible:
            local_succ[t.task_id] = [
                s for s in self._successor_map.get(t.task_id, [])
                if s in eligible_ids
            ]
        for tid in self.committed_task_ids:
            if tid not in local_succ:
                local_succ[tid] = [
                    s for s in self._successor_map.get(tid, [])
                    if s in eligible_ids
                ]

        # 5. 收集已锁定任务（frozen_tasks 保护）
        frozen = [
            st
            for sat in self._horizon_sats
            for st in sat.scheduled_tasks
            if st.task_id in self.committed_task_ids
        ]

        # 6. 创建优化器
        self._optimizer = MOALNSOptimizer(
            satellites=self._horizon_sats,
            all_ships=self.all_ships,
            successor_map=local_succ,
            plan_duration=h_end,          # 本时域截止时间（绝对秒）
            archive_max_size=50,
            random_seed=seed + int(self.t_current),
            frozen_tasks=frozen,
            disabled_destroy_indices=(
                [self._disabled_destroy_idx] if self._disabled_destroy_idx is not None else None
            ),
            disabled_repair_indices=(
                [self._disabled_repair_idx]  if self._disabled_repair_idx  is not None else None
            ),
        )
        self._optimizer.init_step_context(
            initial_sol=h_sol,
            max_iterations=self.iters_per_horizon,
            plan_duration=h_end,
        )

        ctx = self._optimizer._step_context
        self._prev_objs     = list(ctx["current_objs"])
        self._prev_load_std = self._load_std()
        # 记录本时域起始收益，用于时域总提升奖励
        self._horizon_start_profit = max(-ctx["current_objs"][0], 1.0)
        # 注意：_init_profit 是 episode 级别变量，仅在 reset() 中设置，此处不覆盖
        self._horizon_iters = 0
        # intermediate_profits：记录本时域内每 50 次迭代后档案最优收益（用于改进速率图）
        self._intermediate_profits: list = []

    # ── step ─────────────────────────────────────────────────
    def step(self, action: int):
        di, ri = self._instance_action_map[action]

        # 执行一次 ALNS 迭代
        step_reward, _ = self._optimizer.step_once(
            destroy_idx=di, repair_idx=ri
        )
        self._horizon_iters += 1

        # 每 50 次迭代记录一次当前档案最优收益（用于改进速率图）
        if self._horizon_iters % 50 == 0:
            _snap = self._optimizer.archive.best_by_obj1()
            _snap_p = (-_snap[1][0]) if _snap else (-self._optimizer._step_context["current_objs"][0])
            self._intermediate_profits.append(round(_snap_p, 4))

        ctx         = self._optimizer._step_context
        cur_objs    = ctx["current_objs"]
        cur_profit  = -cur_objs[0]
        prev_profit = -self._prev_objs[0]

        # ── 每步即时小奖励：复用 step_once 返回的 ALNS 改进得分 ──────
        # step_reward 值域：0（无改进）/ 2（SA接受）/ 6（入档案）/ 8（入档案+SA）
        #                  / 10（支配当前解+入档案）/ 12（支配+帕累托加分）
        # 缩放因子 0.02：使单步累计量级远小于时域边界主奖励，但为 PPO 提供可见梯度
        cur_load_std  = self._load_std()
        reward = step_reward * 0.02
        self._prev_objs     = list(cur_objs)
        self._prev_load_std = cur_load_std

        done = False

        # ── 时域边界：提交任务 + 事件处理 → episode 结束 ─────────
        if self._horizon_iters >= self.iters_per_horizon:
            # 时域总提升奖励：本时域档案最优收益 - 本时域起始收益
            # ep_rew_mean = 所有时域提升之和，与 profit 提升强相关
            best_entry_now = self._optimizer.archive.best_by_obj1()
            horizon_best_p = (-best_entry_now[1][0]) if best_entry_now else cur_profit
            horizon_gain = (horizon_best_p - self._horizon_start_profit) / max(1.0, self._horizon_start_profit)
            reward += self.w_profit * horizon_gain * 10.0   # 注意改为 +=，保留本步小奖励
            # 负载改善额外加成（相对量）
            load_gain = (self._init_load_std - cur_load_std) / max(1.0, self._init_load_std)
            reward += self.w_load * load_gain
            from RHC_Main import commit_tasks_in_execution_window

            exec_end = min(self.t_current + RHC_EXEC_STEP, RHC_TOTAL_DURATION)

            # 取档案最优解并同步卫星状态
            best_entry = self._optimizer.archive.best_by_obj1()
            if best_entry:
                best_sol = best_entry[0]
                for sat in self._horizon_sats:
                    sat.scheduled_tasks = list(
                        best_sol.satellite_schedules.get(sat.sat_id, [])
                    )
                    sat.invalidate_cache()
                horizon_sol = best_sol
            else:
                horizon_sol = ctx["current_sol"]

            # 提交执行窗口 [t_current, exec_end) 内的任务
            commit_tasks_in_execution_window(
                horizon_sol,
                self.t_current, exec_end,
                self.committed_solution, self.committed_task_ids,
                self.global_satellites,
            )

            # 处理本执行窗口内触发的突发事件
            event_bonus = self._handle_pending_events(self.t_current, exec_end)
            self._episode_event_profit += event_bonus
            reward += event_bonus * 0.02   # 事件奖励小权重，不干扰主奖励

            # 单时域 episode：提交完成即结束
            done = True
            final_p = self.committed_solution.total_profit
            if final_p > 0:
                terminal_gain = (final_p - self._init_profit) / max(1.0, self._init_profit)
                reward += self.w_terminal * terminal_gain * 0.3
            else:
                reward += -5.0

        state = np.array(self._optimizer.get_state_vector(), dtype=np.float32)
        # done=True 即时域边界（episode 结束）
        _horizon_ended = done
        best_entry_info = self._optimizer.archive.best_by_obj1()
        _horizon_best   = (-best_entry_info[1][0]) if best_entry_info else cur_profit
        _h_iter_snap = self.iters_per_horizon if _horizon_ended else self._horizon_iters
        info  = {
            "iter":               ctx["total_iter"],
            "profit":             cur_profit,
            "load_std":           cur_load_std,
            "archive_size":       self._optimizer.archive.size(),
            "t_current":          self.t_current,
            "committed":          len(self.committed_task_ids),
            "event_profit":       self._episode_event_profit,
            "horizon_end":        done,
            "horizon_best_profit": _horizon_best,
            "horizon_idx":        int(self.t_current / RHC_EXEC_STEP),
            "horizon_iter":       _h_iter_snap,
            "intermediate_profits": list(self._intermediate_profits),
            "horizon_start_profit": self._horizon_start_profit,
            "scene":              self._scene_name,
        }
        if done:
            # final_profit = 本时域执行步长内提交任务的累积收益（执行步长累积收益）
            info["final_profit"] = self.committed_solution.total_profit
            info["committed_profit"] = self.committed_solution.total_profit
            info["load_std"]     = cur_load_std
        return state, float(reward), done, False, info

    # ── _handle_pending_events ────────────────────────────────
    def _handle_pending_events(
        self, window_start: float, window_end: float
    ) -> float:
        """
        处理 [window_start, window_end) 内触发的突发事件。
        复用 RHC_Main 的窗口搜索思路，执行阶段1快速插入（10 min 内最早空闲窗口）。
        返回本次所有事件获得的总收益。
        """
        total_bonus   = 0.0
        still_pending = []

        for ev_type, ev in self._pending_events:
            if ev.trigger_time >= window_end:
                still_pending.append((ev_type, ev))
                continue
            if ev.trigger_time < window_start:
                continue   # 已过期，丢弃

            phase1_end = min(ev.trigger_time + 600.0, RHC_TOTAL_DURATION)

            if ev_type == "emergency":
                total_bonus += self._insert_emergency(ev, ev.trigger_time, phase1_end)
            else:
                total_bonus += self._insert_ship_turn(ev, ev.trigger_time, phase1_end)

        self._pending_events = still_pending
        return total_bonus

    def _insert_emergency(self, event, earliest: float, phase1_end: float) -> float:
        """
        固定地点突发事件三阶段处理（对齐 RHC_Main._handle_emergency_event）：
          阶段1：trigger+10min 内快速插入，成功收益=20
          阶段2：对当前时域重规划（MOALNS），收益 20→5 线性衰减
          阶段3：全局兜底，收益=5
        """
        target_name = event.target_name
        duration    = getattr(event, "duration", 180.0)
        trigger     = event.trigger_time

        # ── 阶段1：trigger+10min 内快速插入 ─────────────────────
        def _try_fixed_location_insert(win_start: float, win_end: float):
            """在 fixed_access_windows 中搜索 [win_start, win_end] 最早空闲时隙。"""
            if target_name not in self._emergency_windows:
                return None, None, None
            best_start, best_sat, best_win = float("inf"), None, None
            for sat_id_1based, intervals in self._emergency_windows[target_name].items():
                sat_idx = sat_id_1based - 1
                if sat_idx < 0 or sat_idx >= len(self.global_satellites):
                    continue
                g_sat = self.global_satellites[sat_idx]
                for (ws, we) in intervals:
                    if we <= win_start or ws >= win_end:
                        continue
                    q_s = max(ws, win_start)
                    q_e = min(we, win_end)
                    if q_e - q_s < duration:
                        continue
                    for gw in g_sat.windows:
                        if gw.is_available(q_s, q_s + duration):
                            if q_s < best_start:
                                best_start, best_sat, best_win = q_s, g_sat, gw
                            break
            if best_sat is None:
                return None, None, None
            return best_start, best_sat, best_win

        p1_start, p1_sat, p1_win = _try_fixed_location_insert(earliest, phase1_end)
        if p1_sat is not None:
            p1_win.occupy(p1_start, p1_start + duration)
            event.is_handled     = True
            event.scheduled_time = p1_start
            event.scheduled_sat  = p1_sat.sat_id
            event.response_delay = p1_start - trigger
            event.actual_profit  = 20.0
            return 20.0

        # ── 阶段2：对当前时域（horizon_sats）重规划 ──────────────
        from RHC_Main import (
            clip_windows_to_horizon, get_eligible_tasks_for_horizon,
            build_horizon_initial_solution, commit_tasks_in_execution_window,
            EmergencyEvent as RHCEmergencyEvent,
        )
        from Model import Task, TaskType, Ship, ShipType, ScheduledTask, Solution
        from Main import MOALNSOptimizer, compute_objective

        PHASE2_DECAY  = 3600.0
        PHASE2_MAX    = 20.0
        PHASE2_MIN    = 5.0

        replan_end = min(self.t_current + RHC_HORIZON_LEN, RHC_TOTAL_DURATION)
        exec_end   = min(self.t_current + RHC_EXEC_STEP, RHC_TOTAL_DURATION)

        # 构建突发虚拟任务
        em_id = -(abs(getattr(event, "event_id", 1)) + 10000)
        vship = Ship(ship_id=em_id, ship_type=ShipType.TYPE_A, latitude=0.0, longitude=0.0)
        em_task = Task(
            task_id=em_id, freq=0, ship=vship, duration=duration,
            min_interval=0.0, task_type=TaskType.SEEK, dependency_list=[],
        )
        em_task.earliest_start = trigger
        em_task.latest_start   = replan_end - duration
        em_task.profit         = PHASE2_MAX

        # 解锁 [trigger, exec_end) 内未物理执行的任务
        to_uncommit = [
            tid for tid, st in self.committed_solution.task_id_to_scheduled.items()
            if trigger <= st.start_time < exec_end
        ]
        for tid in to_uncommit:
            self.committed_task_ids.discard(tid)
            self.committed_solution.task_id_to_scheduled.pop(tid, None)
            for sat_id_key in list(self.committed_solution.satellite_schedules.keys()):
                self.committed_solution.satellite_schedules[sat_id_key] = [
                    s for s in self.committed_solution.satellite_schedules[sat_id_key]
                    if s.task_id != tid
                ]
            for g_sat in self.global_satellites:
                old = len(g_sat.scheduled_tasks)
                g_sat.scheduled_tasks = [s for s in g_sat.scheduled_tasks if s.task_id != tid]
                if len(g_sat.scheduled_tasks) < old:
                    g_sat.invalidate_cache()

        replan_sats     = clip_windows_to_horizon(self.global_satellites, trigger, replan_end)
        replan_eligible = get_eligible_tasks_for_horizon(
            self.all_ships, trigger, replan_end,
            self.committed_task_ids, self.committed_solution,
        )
        replan_eligible.append(em_task)
        succ_map = {t.task_id: [] for t in replan_eligible}
        for t in replan_eligible:
            succ_map[t.task_id] = [
                s for s in self._successor_map.get(t.task_id, [])
                if s in succ_map
            ]
        for tid in self.committed_task_ids:
            if tid not in succ_map:
                succ_map[tid] = []

        frozen = [st for sat in replan_sats
                  for st in sat.scheduled_tasks
                  if st.task_id in self.committed_task_ids]

        init_sol = build_horizon_initial_solution(
            replan_eligible, replan_sats,
            self.committed_solution, trigger, replan_end,
            self.committed_task_ids,
        )

        replan_optimizer = MOALNSOptimizer(
            satellites=replan_sats,
            successor_map=succ_map,
            all_ships=self.all_ships,
            plan_duration=replan_end,
            archive_max_size=30,
            random_seed=int(trigger),
            frozen_tasks=frozen,
        )
        archive, _ = replan_optimizer.run(
            initial_sol=init_sol,
            max_iterations=max(200, self.iters_per_horizon // 5),
            initial_segment_size=20,
            min_remove=2,
            max_remove=5,
            init_temperature=30.0,
            cooling_rate=0.997,
            weight_decay=0.8,
            no_improve_threshold=100,
            max_restarts=1,
            archive_refresh_interval=20,
        )
        best_entry = archive.best_by_obj1()
        if best_entry:
            best_sol = best_entry[0]
            for sat in replan_sats:
                sat.scheduled_tasks = list(best_sol.satellite_schedules.get(sat.sat_id, []))
                sat.invalidate_cache()
            init_sol = best_sol

        commit_tasks_in_execution_window(
            init_sol, trigger, exec_end,
            self.committed_solution, self.committed_task_ids,
            self.global_satellites,
        )

        if em_id in self.committed_solution.task_id_to_scheduled:
            em_st = self.committed_solution.task_id_to_scheduled[em_id]
            delay = em_st.start_time - trigger
            if delay <= 0:
                profit = PHASE2_MAX
            elif delay < PHASE2_DECAY:
                profit = PHASE2_MAX - (PHASE2_MAX - PHASE2_MIN) * (delay / PHASE2_DECAY)
            else:
                profit = PHASE2_MIN
            em_st.profit = profit
            event.is_handled     = True
            event.scheduled_time = em_st.start_time
            event.scheduled_sat  = em_st.satellite_id
            event.response_delay = delay
            event.actual_profit  = profit
            return profit

        # ── 阶段3：全局兜底，收益=5 ─────────────────────────────
        p3_start, p3_sat, p3_win = _try_fixed_location_insert(replan_end, RHC_TOTAL_DURATION)
        if p3_sat is not None:
            p3_win.occupy(p3_start, p3_start + duration)
            event.is_handled     = True
            event.scheduled_time = p3_start
            event.scheduled_sat  = p3_sat.sat_id
            event.response_delay = p3_start - trigger
            event.actual_profit  = PHASE2_MIN
            return PHASE2_MIN

        event.is_handled = False
        return 0.0

    def _insert_ship_turn(self, event, earliest: float, phase1_end: float) -> float:
        """
        船突然转向事件阶段1：
        在全局卫星中搜索该船在 [earliest, phase1_end] 内的最早空闲时隙，
        成功则插入（收益 20），否则推迟（收益 10）。
        复用 RHC_Main 中 _handle_ship_turn_event 的窗口搜索逻辑。
        """
        ship_id  = event.ship_id
        duration = 180.0
        best_start, best_sat, best_win = float("inf"), None, None

        for g_sat in self.global_satellites:
            for gw in g_sat.windows:
                if gw.ship_id != ship_id:
                    continue
                for free_s, free_e in gw.get_free_intervals(earliest, phase1_end):
                    if free_e - free_s < duration:
                        continue
                    ps = max(free_s, earliest)
                    if ps + duration > free_e:
                        continue
                    if ps < best_start:
                        best_start, best_sat, best_win = ps, g_sat, gw

        if best_sat is not None:
            best_win.occupy(best_start, best_start + duration)
            event.is_handled     = True
            event.scheduled_time = best_start
            event.scheduled_sat  = best_sat.sat_id
            event.response_delay = best_start - event.trigger_time
            event.actual_profit  = 20.0
            return 20.0
        else:
            # 推迟到下一个时域（保留在 pending 里，给予部分奖励）
            event.actual_profit = 10.0
            return 10.0

    # ── 辅助 ─────────────────────────────────────────────────
    def _load_std(self) -> float:
        loads = []
        for sat in self._optimizer.satellites:
            total_t = sum(
                st.end_time - st.start_time for st in sat.scheduled_tasks
            )
            loads.append(total_t)
        if not loads:
            return 0.0
        mean = sum(loads) / len(loads)
        return (sum((l - mean) ** 2 for l in loads) / len(loads)) ** 0.5

    def render(self):
        pass

    def close(self):
        self._optimizer        = None
        self.global_satellites = []
        self.all_ships         = []


