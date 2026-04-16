"""
drl_eval.py — 在测试场景 14-15 上评估 PPO 策略，并与基线对比

基线：
  - random    : 每步随机选择算子对
  - adaptive  : ALNS 自适应权重（原始 run() 流程）
  - fixed_best: 固定使用动作 4（LoadBalanceDestroy + RegretRepair，经验最优）

测试：场景 14、15，各用种子 0/1/2，取均值±标准差
"""
import os
import sys
import random
import copy
import statistics

sys.path.insert(0, r"D:\desktop\毕设\BiYeSheJi")

import numpy as np
from drl_env import (
    ALNSEnv, TEST_SCENES, TEST_SEEDS, SCENE_BASE, SHIP_CSV,
    ACTION_MAP, N_ACTIONS,
)

MODEL_DIR   = r"D:\desktop\毕设\BiYeSheJi\drl_models"
RESULT_DIR  = r"D:\desktop\毕设\BiYeSheJi\drl_results"
os.makedirs(RESULT_DIR, exist_ok=True)

MAX_ITER     = 2000
FIXED_ACTION = 4      # LoadBalance + Regret


# ── 辅助：在给定 env 上运行一个 episode，policy_fn(obs)->action ──
def run_episode(env: ALNSEnv, policy_fn, scene_name: str, seed: int) -> float:
    obs, _ = env.reset(seed=seed, options={"scene_name": scene_name})
    done = False
    while not done:
        action = policy_fn(obs)
        obs, _, done, _, info = env.step(action)
    # 返回档案中最优收益
    best = env._optimizer.archive.best_by_obj1()
    return -best[1][0] if best else 0.0


# ── 策略函数 ──────────────────────────────────────────────────
def random_policy(obs):
    return random.randint(0, N_ACTIONS - 1)


def fixed_policy(obs):
    return FIXED_ACTION


def adaptive_policy(obs):
    """使用优化器内部自适应权重（破坏权重 × 修复权重 最大乘积）"""
    return FIXED_ACTION   # 占位；adaptive 基线通过 run_adaptive_episode 实现


def run_adaptive_episode(scene_name: str, seed: int) -> float:
    """使用 MOALNSOptimizer.run() 的原生自适应策略"""
    from 卫星和窗口 import generate_satellites
    from 船和任务 import generate_ships_and_tasks
    from Main import MOALNSOptimizer, initial_solution
    from Model import Solution as EmptySol

    scene_dir  = os.path.join(SCENE_BASE, scene_name)
    satellites = generate_satellites(12, base_dir=scene_dir)
    ships = generate_ships_and_tasks(
        csv_path=SHIP_CSV,
        num_ships=100,
        plan_duration=86400,
        seed=seed,
    )
    all_tasks = [task for ship in ships for task in ship.tasks]
    successor_map = {task.task_id: [] for task in all_tasks}
    for task in all_tasks:
        for dep in task.dependency_list:
            successor_map[dep.task_id].append(task.task_id)

    initial_sol = EmptySol()

    optimizer   = MOALNSOptimizer(
        satellites   = satellites,
        all_ships    = ships,
        successor_map= successor_map,
        plan_duration= 86400,
        random_seed  = seed,
    )
    archive, _  = optimizer.run(
        initial_sol    = initial_sol,
        max_iterations = MAX_ITER,
    )
    best = archive.best_by_obj1()
    return -best[1][0] if best else 0.0


# ── 主评估循环 ─────────────────────────────────────────────────
def evaluate():
    try:
        from stable_baselines3 import PPO
        model_path = os.path.join(MODEL_DIR, "ppo_alns.zip")
        if not os.path.exists(model_path):
            # 尝试 best model
            model_path = os.path.join(MODEL_DIR, "ppo_alns_best", "best_model.zip")
        ppo_model = PPO.load(model_path)
        def ppo_policy(obs):
            action, _ = ppo_model.predict(obs, deterministic=True)
            return int(action)
        has_ppo = True
        print(f"✅ 已加载 PPO 模型: {model_path}")
    except Exception as e:
        print(f"⚠️  无法加载 PPO 模型: {e}")
        has_ppo = False
        ppo_policy = random_policy

    env = ALNSEnv(mode="test", max_iterations=MAX_ITER)

    policies = {
        "PPO":      ppo_policy,
        "Random":   random_policy,
        "FixedBest": fixed_policy,
    }

    results = {name: {} for name in policies}
    adaptive_results = {}

    header = f"{'场景':<8} {'种子':<6} {'PPO':>12} {'Random':>12} {'FixedBest':>12} {'Adaptive':>12}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))

    for scene in TEST_SCENES:
        for seed in TEST_SEEDS:
            row = f"{scene:<8} {seed:<6}"

            # PPO / Random / Fixed
            for name, fn in policies.items():
                profit = run_episode(env, fn, scene_name=scene, seed=seed)
                results[name].setdefault(scene, []).append(profit)
                row += f" {profit:>12.1f}"

            # Adaptive (原生 run)
            adp = run_adaptive_episode(scene_name=scene, seed=seed)
            adaptive_results.setdefault(scene, []).append(adp)
            row += f" {adp:>12.1f}"

            print(row)

    # ── 汇总 ─────────────────────────────────────────────────
    print("\n" + "=" * len(header))
    print("均值 ± 标准差（跨种子）：")
    print(f"{'场景':<8}", end="")
    for name in list(policies.keys()) + ["Adaptive"]:
        print(f" {name:>20}", end="")
    print()

    for scene in TEST_SCENES:
        print(f"{scene:<8}", end="")
        for name in policies:
            vals = results[name][scene]
            print(f" {statistics.mean(vals):>10.1f}±{statistics.stdev(vals) if len(vals)>1 else 0:.1f}", end="")
        adp_vals = adaptive_results[scene]
        print(f" {statistics.mean(adp_vals):>10.1f}±{statistics.stdev(adp_vals) if len(adp_vals)>1 else 0:.1f}")

    # 保存到 CSV
    out_path = os.path.join(RESULT_DIR, "eval_results.csv")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("scene,seed,PPO,Random,FixedBest,Adaptive\n")
        for scene in TEST_SCENES:
            for i, seed in enumerate(TEST_SEEDS):
                ppo_v   = results["PPO"][scene][i]
                rand_v  = results["Random"][scene][i]
                fixed_v = results["FixedBest"][scene][i]
                adp_v   = adaptive_results[scene][i]
                f.write(f"{scene},{seed},{ppo_v:.2f},{rand_v:.2f},{fixed_v:.2f},{adp_v:.2f}\n")
    print(f"\n✅ 评估结果已保存至: {out_path}")

    env.close()


if __name__ == "__main__":
    evaluate()
