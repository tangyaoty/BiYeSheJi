"""
drl_infer.py — 加载训练好的 PPO 模型，对任意场景快速推理

用法
----
  # 直接运行（使用默认参数）：
  python drl_infer.py

  # 指定场景目录和种子：
  python drl_infer.py --scene D:\desktop\data\多场景数据\场景1 --seed 3

  # 批量跑多个种子：
  python drl_infer.py --scene D:\desktop\data\多场景数据\场景1 --seeds 0 1 2 3 4

  # 使用最佳模型（而不是最终模型）：
  python drl_infer.py --scene D:\desktop\data\多场景数据\场景1 --best

  # 不使用 DRL，直接跑纯 ALNS 对比：
  python drl_infer.py --scene D:\desktop\data\多场景数据\场景1 --alns-only
"""

import os
import sys
import time
import argparse

import numpy as np

sys.path.insert(0, r"D:\desktop\毕设\DRL")

# ── 路径配置 ───────────────────────────────────────────────────
MODEL_DIR       = r"D:\desktop\毕设\DRL\drl_models"
FINAL_MODEL     = os.path.join(MODEL_DIR, "ppo_alns.zip")
BEST_MODEL      = os.path.join(MODEL_DIR, "ppo_alns_best", "best_model.zip")
VEC_NORM        = os.path.join(MODEL_DIR, "vec_normalize.pkl")
DEFAULT_SCENE   = r"D:\desktop\data\多场景数据\场景2"
ITERS_PER_HOR   = 200   # 与训练时保持一致


# ══════════════════════════════════════════════════════════════
def run_ppo(scene_dir: str, seed: int, use_best: bool = False,
            model_path: str = None) -> dict:
    """
    用训练好的 PPO 模型推理一次完整 episode。

    Parameters
    ----------
    scene_dir : 场景目录路径，内含 access_windows_SAT-*.csv
    seed      : 随机种子（影响船只轨迹和事件生成）
    use_best  : True → 使用 best_model；False → 使用最终模型

    Returns
    -------
    dict  包含 committed_profit, elapsed_s, action_dist 等信息
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from drl_env import ALNSEnv

    # 确定场景名（取目录最后一段，如 "场景1"）
    scene_name = os.path.basename(scene_dir.rstrip("\\/"))

    # ── 加载模型 ──────────────────────────────────────────────
    if model_path is None:
        model_path = BEST_MODEL if use_best else FINAL_MODEL
    if not os.path.exists(model_path):
        # SB3 保存时有时不带 .zip 后缀
        model_path = model_path.replace(".zip", "")
    print(f"  加载模型: {model_path}")
    model = PPO.load(model_path)

    # ── 构建推理环境 ──────────────────────────────────────────
    raw_env = DummyVecEnv([lambda: ALNSEnv(mode="test", iters_per_horizon=ITERS_PER_HOR)])
    if os.path.exists(VEC_NORM):
        eval_env = VecNormalize.load(VEC_NORM, raw_env)
        eval_env.training    = False
        eval_env.norm_reward = False
        print(f"  已加载 VecNormalize 统计: {VEC_NORM}")
    else:
        eval_env = raw_env
        print(f"  [WARN] 未找到 VecNormalize 文件，观测不归一化（精度可能下降）")

    # ── 推理 ──────────────────────────────────────────────────
    obs = eval_env.reset()
    # 指定场景、种子和起始时间
    # drl_infer 需要从当天 0 点开始推理，而训练脚本仍可保持随机起点
    eval_env.env_method("reset", indices=[0],
                        seed=seed,
                        options={"scene_name": scene_name, "t_current": 0.0})
    obs = eval_env.reset()

    action_counts = [0] * 9
    t0   = time.time()
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = eval_env.step(action)
        action_counts[int(action[0])] += 1
        done = bool(dones[0])

    elapsed = time.time() - t0

    # ── 读取结果 ──────────────────────────────────────────────
    info = infos[0] if infos else {}
    if "final_profit" in info:
        profit = float(info["final_profit"])
    else:
        from Main import compute_objective as _compute_obj
        inner  = eval_env.envs[0]
        profit, _, _ = _compute_obj(
            inner.committed_solution, inner.all_ships, inner.global_satellites
        )
        profit = float(profit)

    inner = eval_env.envs[0]
    committed_count = len(inner.committed_task_ids)
    eval_env.close()

    # 动作分布（归一化为概率）
    total_acts = max(sum(action_counts), 1)
    action_dist = [c / total_acts for c in action_counts]

    return {
        "scene":           scene_name,
        "seed":            seed,
        "committed_profit": profit,
        "committed_tasks":  committed_count,
        "elapsed_s":        elapsed,
        "action_counts":    action_counts,
        "action_dist":      action_dist,
    }


# ══════════════════════════════════════════════════════════════
def run_alns_baseline(scene_dir: str, seed: int, iters: int = 2000) -> dict:
    """
    不用 DRL，直接用纯 ALNS（自适应权重）跑一次作为对比基线。
    """
    from drl_env import (
        RHC_TOTAL_DURATION, RHC_HORIZON_LEN, RHC_EXEC_STEP,
        SHIP_CSV, EMERGENCY_WINDOWS_FILE,
    )
    from 卫星和窗口 import generate_satellites
    from 船和任务 import generate_ships_and_tasks
    from Model import Solution
    from RHC_Main import (
        clip_windows_to_horizon, get_eligible_tasks_for_horizon,
        build_horizon_initial_solution, commit_tasks_in_execution_window,
        parse_emergency_windows, generate_fixed_location_events,
        generate_ship_turn_events,
    )
    from Main import MOALNSOptimizer

    scene_name = os.path.basename(scene_dir.rstrip("\\/"))
    print(f"  [ALNS-only] 场景={scene_name}  种子={seed}  迭代={iters}/时域")

    all_ships        = generate_ships_and_tasks(SHIP_CSV, 100, RHC_TOTAL_DURATION, seed=seed)
    global_sats      = generate_satellites(12, base_dir=scene_dir)
    committed_sol    = Solution()
    committed_ids    = set()
    successor_map    = {}
    all_tasks        = [t for ship in all_ships for t in ship.tasks]
    for task in all_tasks:
        successor_map[task.task_id] = []
        for dep in task.dependency_list:
            successor_map.setdefault(dep.task_id, []).append(task.task_id)

    t0         = time.time()
    t_current  = 0.0

    while t_current < RHC_TOTAL_DURATION:
        h_start  = t_current
        h_end    = min(h_start + RHC_HORIZON_LEN, RHC_TOTAL_DURATION)
        exec_end = min(t_current + RHC_EXEC_STEP, RHC_TOTAL_DURATION)

        h_sats   = clip_windows_to_horizon(global_sats, h_start, h_end)
        eligible = get_eligible_tasks_for_horizon(all_ships, h_start, h_end,
                                                  committed_ids, committed_sol)
        h_sol    = build_horizon_initial_solution(eligible, h_sats, committed_sol,
                                                  h_start, h_end, committed_ids)
        eligible_ids = {t.task_id for t in eligible}
        local_succ   = {t.task_id: [s for s in successor_map.get(t.task_id, [])
                                     if s in eligible_ids]
                        for t in eligible}
        frozen = [st for sat in h_sats for st in sat.scheduled_tasks
                  if st.task_id in committed_ids]

        opt = MOALNSOptimizer(
            satellites=h_sats, all_ships=all_ships,
            successor_map=local_succ, plan_duration=h_end,
            archive_max_size=50, random_seed=seed + int(t_current),
            frozen_tasks=frozen,
        )
        archive, _ = opt.run(h_sol, max_iterations=iters)

        best = archive.best_by_obj1()
        if best:
            best_sol = best[0]
            for sat in h_sats:
                sat.scheduled_tasks = list(best_sol.satellite_schedules.get(sat.sat_id, []))
                sat.invalidate_cache()
            horizon_sol = best_sol
        else:
            horizon_sol = h_sol

        commit_tasks_in_execution_window(
            horizon_sol, t_current, exec_end,
            committed_sol, committed_ids, global_sats,
        )
        t_current += RHC_EXEC_STEP

    elapsed = time.time() - t0
    return {
        "scene":            scene_name,
        "seed":             seed,
        "committed_profit": float(committed_sol.total_profit),
        "committed_tasks":  len(committed_ids),
        "elapsed_s":        elapsed,
    }


# ══════════════════════════════════════════════════════════════
def print_result(res: dict, label: str = "PPO"):
    DESTROY_NAMES = ["IntervalDestroy", "LoadBalanceDestroy", "ShipClusterDestroy"]
    REPAIR_NAMES  = ["GreedyProfit", "Regret", "EarliestCompletion"]
    print(f"\n{'─'*55}")
    print(f"  [{label}] 场景={res['scene']}  种子={res['seed']}")
    print(f"  提交收益  : {res['committed_profit']:.2f}")
    print(f"  提交任务数: {res['committed_tasks']}")
    print(f"  耗时      : {res['elapsed_s']:.2f} s")
    if "action_dist" in res:
        print("  算子分布  :")
        idx = 0
        for d, dn in enumerate(DESTROY_NAMES):
            for r, rn in enumerate(REPAIR_NAMES):
                pct = res["action_dist"][idx] * 100
                if pct > 1.0:
                    print(f"    {dn} + {rn}: {pct:.1f}%")
                idx += 1
    print(f"{'─'*55}")


# ══════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="DRL-ALNS 快速推理")
    parser.add_argument(
        "--scene", default=DEFAULT_SCENE,
        help=f"场景目录路径（含 access_windows_SAT-*.csv），默认: {DEFAULT_SCENE}"
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="单次运行随机种子（--seeds 未指定时生效），默认: 0"
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=None,
        help="批量种子列表，如 --seeds 0 1 2 3 4，指定后忽略 --seed"
    )
    parser.add_argument(
        "--best", action="store_true",
        help="使用 best_model（默认使用最终模型）"
    )
    parser.add_argument(
        "--model", default=None,
        help="直接指定模型文件路径（.zip），优先级高于 --best，例：--model D:\\models\\my_model.zip"
    )
    parser.add_argument(
        "--alns-only", action="store_true",
        help="不用 DRL，跑纯 ALNS 作为对比基线"
    )
    parser.add_argument(
        "--alns-iters", type=int, default=2000,
        help="纯 ALNS 每时域迭代次数（默认 2000）"
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="同时跑 PPO 和纯 ALNS 并对比（每个种子各跑一次）"
    )
    args = parser.parse_args()

    seeds = args.seeds if args.seeds is not None else [args.seed]
    scene_dir = args.scene

    print(f"\n{'='*55}")
    print(f"  DRL-ALNS 快速推理")
    print(f"  场景: {scene_dir}")
    print(f"  种子: {seeds}")
    mode_str = "best_model" if args.best else "final_model"
    print(f"  模型: {mode_str}")
    print(f"{'='*55}")

    ppo_results  = []
    alns_results = []

    for seed in seeds:
        if not args.alns_only:
            print(f"\n▶ PPO 推理  种子={seed}")
            res = run_ppo(scene_dir, seed, use_best=args.best, model_path=args.model)
            print_result(res, label="PPO")
            ppo_results.append(res)

        if args.alns_only or args.compare:
            print(f"\n▶ 纯ALNS 推理  种子={seed}  迭代={args.alns_iters}/时域")
            res = run_alns_baseline(scene_dir, seed, iters=args.alns_iters)
            print_result(res, label="ALNS")
            alns_results.append(res)

    # ── 汇总统计 ──────────────────────────────────────────────
    if len(seeds) > 1:
        print(f"\n{'='*55}")
        print(f"  汇总（{len(seeds)} 个种子）")
        if ppo_results:
            profits = [r["committed_profit"] for r in ppo_results]
            print(f"  PPO  平均收益 = {np.mean(profits):.2f}  ±  {np.std(profits):.2f}")
            print(f"       最大={max(profits):.2f}  最小={min(profits):.2f}")
        if alns_results:
            profits = [r["committed_profit"] for r in alns_results]
            print(f"  ALNS 平均收益 = {np.mean(profits):.2f}  ±  {np.std(profits):.2f}")
            print(f"       最大={max(profits):.2f}  最小={min(profits):.2f}")
        if ppo_results and alns_results:
            ppo_avg  = np.mean([r["committed_profit"] for r in ppo_results])
            alns_avg = np.mean([r["committed_profit"] for r in alns_results])
            delta    = ppo_avg - alns_avg
            pct      = delta / max(alns_avg, 1.0) * 100
            print(f"  PPO vs ALNS: {delta:+.2f}  ({pct:+.1f}%)")
        print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
