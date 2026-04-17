"""
drl_env.py — ALNSEnv: 将 ALNS 单步接口包装为 Gymnasium 环境
"""
import copy
import random
from typing import List, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# ── 场景与数据路径 ────────────────────────────────────────────
SCENE_BASE   = r"D:\desktop\data\多场景数据"
TRAIN_SCENES = [f"场景{i}" for i in range(1, 12)]    # 1-11
TEST_SCENES  = [f"场景{i}" for i in range(12, 14)]   # 12-13
TEST_SEEDS   = [0, 1, 2]
SHIP_CSV     = r"D:\desktop\data\全球\100艘船的航迹\ShipTraj.csv"

# ── 动作映射：action_idx → (destroy_idx, repair_idx) ─────────
# destroy: 0=IntervalDestroy, 1=LoadBalanceDestroy, 2=ShipClusterDestroy
# repair:  0=GreedyProfitRepair, 1=RegretRepair, 2=EarliestCompletionRepair
N_DESTROY = 3
N_REPAIR  = 3
N_ACTIONS = N_DESTROY * N_REPAIR          # 9

ACTION_MAP: List[Tuple[int, int]] = [
    (d, r) for d in range(N_DESTROY) for r in range(N_REPAIR)
]


# ─────────────────────────────────────────────────────────────
class ALNSEnv(gym.Env):
    """
    Gymnasium 环境：每个 episode 对应一次完整的 ALNS 求解过程。

    Parameters
    ----------
    mode : str
        'train' 从 TRAIN_SCENES 随机抽取场景；
        'test'  遍历 TEST_SCENES × TEST_SEEDS（由外部 reset(options) 指定）。
    max_iterations : int
        每个 episode 的最大 ALNS 迭代步数。
    reward_weights : dict
        奖励函数权重，键：w_profit, w_load, w_pareto, w_terminal。
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        mode: str = "train",
        max_iterations: int = 2000,
        reward_weights: Optional[dict] = None,
        plan_duration: float = 86400.0,
    ):
        super().__init__()
        self.mode           = mode
        self.max_iterations = max_iterations
        self.plan_duration  = plan_duration

        rw = reward_weights or {}
        self.w_profit   = rw.get("w_profit",   1.0)
        self.w_load     = rw.get("w_load",     0.3)
        self.w_pareto   = rw.get("w_pareto",   2.0)
        self.w_terminal = rw.get("w_terminal", 10.0)

        from Main import MOALNSOptimizer
        self.STATE_DIM = MOALNSOptimizer.STATE_DIM

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.STATE_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(N_ACTIONS)

        # 运行时对象（在 reset 中初始化）
        self._optimizer = None
        self._prev_objs = None
        self._prev_load_std = None
        self._scene_name: Optional[str] = None

    # ── 辅助：构建初始解 ─────────────────────────────────────
    def _build_initial_solution(self, satellites, ships, rng):
        from Main import initial_solution
        return initial_solution(satellites, ships, rng)

    # ── 辅助：计算负载标准差 ─────────────────────────────────
    @staticmethod
    def _load_std(optimizer) -> float:
        loads = []
        for sat in optimizer.satellites:
            total_t = sum(st.end_time - st.start_time
                          for st in sat.scheduled_tasks)
            loads.append(total_t)
        if not loads:
            return 0.0
        mean = sum(loads) / len(loads)
        return (sum((l - mean) ** 2 for l in loads) / len(loads)) ** 0.5

    # ── reset ────────────────────────────────────────────────
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        np_rng = np.random.default_rng(seed)
        py_seed = int(np_rng.integers(0, 2**31))

        import os, sys
        sys.path.insert(0, r"D:\desktop\毕设\BiYeSheJi")

        from 卫星和窗口 import generate_satellites
        from 船和任务 import generate_ships_and_tasks
        from Main import MOALNSOptimizer, initial_solution
        from Model import Solution as EmptySol

        # 选择场景
        if options and "scene_name" in options:
            scene_name = options["scene_name"]
        else:
            scene_name = random.choice(TRAIN_SCENES if self.mode == "train"
                                       else TEST_SCENES)
        self._scene_name = scene_name
        scene_dir = os.path.join(SCENE_BASE, scene_name)

        # 构造船舶与任务
        ships = generate_ships_and_tasks(
            csv_path=SHIP_CSV,
            num_ships=100,
            plan_duration=self.plan_duration,
            seed=py_seed,
        )
        all_tasks = [task for ship in ships for task in ship.tasks]
        successor_map = {task.task_id: [] for task in all_tasks}
        for task in all_tasks:
            for dep in task.dependency_list:
                successor_map[dep.task_id].append(task.task_id)

        # 构造卫星（使用本场景时间窗）
        satellites = generate_satellites(12, base_dir=scene_dir)

        # 初始解：空解（让 ALNS 从零开始调度）
        initial_sol = EmptySol()

        # 初始化优化器
        self._optimizer = MOALNSOptimizer(
            satellites=satellites,
            all_ships=ships,
            successor_map=successor_map,
            plan_duration=self.plan_duration,
            archive_max_size=100,
            random_seed=py_seed,
        )
        self._optimizer.init_step_context(
            initial_sol=initial_sol,
            max_iterations=self.max_iterations,
            plan_duration=self.plan_duration,
        )

        ctx = self._optimizer._step_context
        self._prev_objs      = list(ctx["current_objs"])
        self._prev_load_std  = self._load_std(self._optimizer)
        self._init_profit    = max(-ctx["current_objs"][0], 1.0)

        state = np.array(self._optimizer.get_state_vector(), dtype=np.float32)
        info  = {"scene": scene_name, "seed": py_seed}
        return state, info

    # ── step ─────────────────────────────────────────────────
    def step(self, action: int):
        di, ri = ACTION_MAP[action]

        # 执行单步
        step_reward, done = self._optimizer.step_once(
            destroy_idx=di, repair_idx=ri
        )

        # 取当前目标值
        ctx       = self._optimizer._step_context
        cur_objs  = ctx["current_objs"]
        cur_profit = -cur_objs[0]
        prev_profit = -self._prev_objs[0]

        # 负载变化
        cur_load_std  = self._load_std(self._optimizer)
        delta_load    = cur_load_std - self._prev_load_std

        # 收益变化（归一化）
        delta_profit_norm = (cur_profit - prev_profit) / self._init_profit

        # 额外奖励（帕累托改进已在 step_once 内计入 step_reward）
        reward = (
            self.w_profit * delta_profit_norm
            - self.w_load  * delta_load / max(self.plan_duration, 1.0)
        )
        # step_once 已包含帕累托奖励，此处合并
        reward += step_reward * 0.1   # 缩放避免量纲过大

        # 终止奖励
        if done:
            best_entry  = self._optimizer.archive.best_by_obj1()
            final_profit = -best_entry[1][0] if best_entry else cur_profit
            terminal_bonus = self.w_terminal * final_profit / self._init_profit
            reward += terminal_bonus

        # 更新前序状态
        self._prev_objs     = list(cur_objs)
        self._prev_load_std = cur_load_std

        state = np.array(self._optimizer.get_state_vector(), dtype=np.float32)
        info  = {
            "iter":         ctx["total_iter"],
            "profit":       cur_profit,
            "load_std":     cur_load_std,
            "archive_size": self._optimizer.archive.size(),
        }
        # done 时补充最终档案最优收益，供回调直接读取
        if done:
            best_entry = self._optimizer.archive.best_by_obj1()
            info["final_profit"] = -best_entry[1][0] if best_entry else cur_profit
        return state, float(reward), done, False, info

    # ── render / close ───────────────────────────────────────
    def render(self):
        pass

    def close(self):
        self._optimizer = None
