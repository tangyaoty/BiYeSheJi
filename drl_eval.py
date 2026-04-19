"""
drl_eval.py — 在测试场景 1-2 上评估 PPO 策略，并与基线对比，生成可视化图

测试场景：场景1、场景2，各用种子 0/1/2，取均值±标准差
基线：
  - Random    : 每步随机选择算子对
  - FixedBest : 固定使用动作 4（LoadBalanceDestroy + RegretRepair）
  - Adaptive  : ALNS 原生自适应权重（run() 流程，贪心初始解）
"""
import os
import sys
import random
import statistics

sys.path.insert(0, r"D:\desktop\毕设\BiYeSheJi")

import numpy as np
from drl_env import (
    ALNSEnv, TEST_SCENES, TEST_SEEDS, SCENE_BASE, SHIP_CSV,
    ACTION_MAP, N_ACTIONS,
)
from drl_visualize import save_eval_plots, VIZ_DIR

MODEL_DIR   = r"D:\desktop\毕设\BiYeSheJi\drl_models"
RESULT_DIR  = r"D:\desktop\毕设\BiYeSheJi\drl_results"
os.makedirs(RESULT_DIR, exist_ok=True)

MAX_ITER     = 2000
FIXED_ACTION = 4      # LoadBalance + Regret
PLAN_DUR     = 86400.0
EmptySol     = None   # 延迟导入占位


# ── 辅助：构建贪心初始解（与 drl_env.py 保持一致） ─────────
def _build_greedy_initial_sol(ships, satellites, successor_map):
    from Model import TaskType, ConstraintChecker
    from Main import insert_task_to_window
    initial_sol = EmptySol()
    for phase_type in (TaskType.SEEK, TaskType.IDENTIFY, TaskType.TRACK):
        for ship in ships:
            for task in ship.tasks:
                if task.task_type != phase_type:
                    continue
                if not all(dep.task_id in initial_sol.task_id_to_scheduled
                           for dep in task.dependency_list):
                    continue
                earliest = 0.0
                latest   = PLAN_DUR - task.duration
                L        = None
                if phase_type == TaskType.IDENTIFY:
                    dep_end  = initial_sol.task_id_to_scheduled[task.dependency_list[0].task_id].end_time
                    earliest = max(earliest, dep_end)
                elif phase_type == TaskType.TRACK:
                    dep_st   = initial_sol.task_id_to_scheduled[task.dependency_list[0].task_id]
                    L        = dep_st.start_time + task.min_interval
                    earliest = max(earliest, dep_st.end_time)
                if earliest > latest:
                    continue
                task.earliest_start = earliest
                task.latest_start   = latest
                best_start      = float('inf')
                best_sat_window = None
                for sat in satellites:
                    cand_wins = ConstraintChecker.filter_by_window_type(task, sat.windows)
                    for window in cand_wins:
                        for free_s, free_e in window.get_free_intervals(
                                earliest, min(window.end_time, latest + task.duration)):
                            if free_e - free_s < task.duration:
                                continue
                            ps = max(free_s, earliest)
                            if ps + task.duration > free_e or ps > latest:
                                continue
                            if not ConstraintChecker.check_c3_dependency(task, ps, initial_sol):
                                continue
                            if not ConstraintChecker.check_c1_track_window(task, ps, initial_sol):
                                continue
                            if not ConstraintChecker.check_c5_no_overlap(sat, ps, ps + task.duration):
                                continue
                            if not ConstraintChecker.check_c2_orbit_energy(sat, task, ps):
                                continue
                            if ps < best_start:
                                best_start      = ps
                                best_sat_window = (sat, window)
                            break
                if best_sat_window is not None:
                    sat, window = best_sat_window
                    st = insert_task_to_window(task, window, confirmed_start=best_start, L=L)
                    sat.add_scheduled_task(st)
                    initial_sol.add_task(sat.sat_id, st)
    return initial_sol


# ── 辅助：在 env 上运行一个 episode ─────────────────────────
def run_episode(env: ALNSEnv, policy_fn, scene_name: str, seed: int):
    obs, _ = env.reset(seed=seed, options={"scene_name": scene_name})
    done = False
    while not done:
        action = policy_fn(obs)
        obs, _, done, _, info = env.step(action)
    best   = env._optimizer.archive.best_by_obj1()
    profit = -best[1][0] if best else 0.0
    sol    = best[0]    if best else env._optimizer._step_context['current_sol']
    return profit, sol, env._optimizer.satellites


# ── 策略函数 ──────────────────────────────────────────────────
def random_policy(obs):
    return random.randint(0, N_ACTIONS - 1)


def fixed_policy(obs):
    return FIXED_ACTION


# ── Adaptive 基线：使用 MOALNSOptimizer.run() 原生自适应 ─────
def run_adaptive_episode(scene_name: str, seed: int):
    from 卫星和窗口 import generate_satellites
    from 船和任务 import generate_ships_and_tasks
    from Main import MOALNSOptimizer

    scene_dir  = os.path.join(SCENE_BASE, scene_name)
    satellites = generate_satellites(12, base_dir=scene_dir)
    ships = generate_ships_and_tasks(
        csv_path=SHIP_CSV, num_ships=100, plan_duration=PLAN_DUR, seed=seed)
    all_tasks = [task for ship in ships for task in ship.tasks]
    successor_map = {task.task_id: [] for task in all_tasks}
    for task in all_tasks:
        for dep in task.dependency_list:
            successor_map[dep.task_id].append(task.task_id)

    initial_sol = _build_greedy_initial_sol(ships, satellites, successor_map)
    optimizer = MOALNSOptimizer(
        satellites=satellites, all_ships=ships,
        successor_map=successor_map, plan_duration=PLAN_DUR, random_seed=seed)
    archive, _ = optimizer.run(initial_sol=initial_sol, max_iterations=MAX_ITER)
    best   = archive.best_by_obj1()
    profit = -best[1][0] if best else 0.0
    sol    = best[0]    if best else initial_sol
    return profit, sol, satellites


# ── 主评估循环 ─────────────────────────────────────────────────
def evaluate():
    global EmptySol
    from Model import Solution as _Sol
    EmptySol = _Sol

    # 加载 PPO
    try:
        from stable_baselines3 import PPO
        model_path = os.path.join(MODEL_DIR, "ppo_alns.zip")
        if not os.path.exists(model_path):
            model_path = os.path.join(MODEL_DIR, "ppo_alns_best", "best_model.zip")
        ppo_model = PPO.load(model_path)
        def ppo_policy(obs):
            action, _ = ppo_model.predict(obs, deterministic=True)
            return int(action)
        print(f"✅ 已加载 PPO 模型: {model_path}")
    except Exception as e:
        print(f"⚠️  无法加载 PPO 模型: {e}，使用 Random 代替")
        ppo_policy = random_policy

    env = ALNSEnv(mode="test", max_iterations=MAX_ITER)
    policies = {"PPO": ppo_policy, "Random": random_policy, "FixedBest": fixed_policy}

    # results[method][scene] = [profit_seed0, ...]
    results = {name: {} for name in list(policies.keys()) + ["Adaptive"]}
    # 每场景最优解（用于卫星工作时间绘图）
    solutions_best = {}   # {scene: (method, sol, sats)}

    header = f"{'场景':<8} {'种子':<6} {'PPO':>12} {'Random':>12} {'FixedBest':>12} {'Adaptive':>12}"
    sep    = "=" * len(header)
    print("\n" + sep + "\n" + header + "\n" + sep)

    for scene in TEST_SCENES:
        scene_best_profit = -float('inf')
        for seed in TEST_SEEDS:
            row = f"{scene:<8} {seed:<6}"
            for name, fn in policies.items():
                profit, sol, sats = run_episode(env, fn, scene_name=scene, seed=seed)
                results[name].setdefault(scene, []).append(profit)
                row += f" {profit:>12.1f}"
                if name == "PPO" and profit > scene_best_profit:
                    scene_best_profit = profit
                    solutions_best[scene] = ("PPO", sol, sats)

            adp, adp_sol, adp_sats = run_adaptive_episode(scene_name=scene, seed=seed)
            results["Adaptive"].setdefault(scene, []).append(adp)
            row += f" {adp:>12.1f}"
            if adp > scene_best_profit:
                scene_best_profit = adp
                solutions_best[scene] = ("Adaptive", adp_sol, adp_sats)
            print(row)

    # ── 汇总 ─────────────────────────────────────────────────
    print("\n" + sep + "\n均值 ± 标准差（跨种子）：")
    all_methods = list(policies.keys()) + ["Adaptive"]
    print(f"{'场景':<8}", end="")
    for name in all_methods:
        print(f" {name:>20}", end="")
    print()
    for scene in TEST_SCENES:
        print(f"{scene:<8}", end="")
        for name in all_methods:
            vals = results[name].get(scene, [])
            mean = statistics.mean(vals) if vals else 0
            std  = statistics.stdev(vals) if len(vals) > 1 else 0
            print(f" {mean:>10.1f}±{std:<8.1f}", end="")
        print()
    print(sep)

    # ── 保存 CSV ─────────────────────────────────────────────
    out_path = os.path.join(RESULT_DIR, "eval_results.csv")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("scene,seed,PPO,Random,FixedBest,Adaptive\n")
        for scene in TEST_SCENES:
            for i, seed in enumerate(TEST_SEEDS):
                row_vals = [results[m].get(scene, [])[i] if i < len(results[m].get(scene, [])) else ""
                            for m in all_methods]
                f.write(f"{scene},{seed}," + ",".join(str(v) for v in row_vals) + "\n")
    print(f"\n✅ 评估结果已保存至: {out_path}")

    # ── 生成评估可视化图 ─────────────────────────────────────
    os.makedirs(VIZ_DIR, exist_ok=True)
    save_eval_plots(
        results        = results,
        scene_list     = TEST_SCENES,
        solutions_best = solutions_best,
        save_dir       = VIZ_DIR,
    )
    env.close()


if __name__ == "__main__":
    evaluate()
