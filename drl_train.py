"""
drl_train.py — 使用 PPO (stable-baselines3) 训练 ALNS 算子选择策略

训练场景：场景1、2、3，每个 episode 随机抽取场景，种子从 0~10000 随机选取。
测试场景：场景1、2、3。
奖励：每步即时小奖励（step_once 得分 × 0.02）+ 时域总提升主奖励 + 终止小额加成。
模型保存至 D:\\desktop\\毕设\\DRL\\drl_models\\ppo_alns
"""
import os
import sys
import time
import numpy as np
sys.path.insert(0, r"D:\desktop\毕设\DRL")

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, CallbackList, BaseCallback
)
from stable_baselines3.common.monitor import Monitor

from drl_env import ALNSEnv, TEST_SCENES, TEST_SEEDS, SCENE_BASE, SHIP_CSV
from drl_logger import ExperimentLogger, make_exp_name

# ── 超参 ──────────────────────────────────────────────────────
TOTAL_TIMESTEPS   = 200000
N_ENVS            = 1          # 单进程（ALNS 内部已多线程），改为 >1 需 SubprocVecEnv
MAX_ITER_PER_EP   = 500   # 每个3h时域的ALNS迭代次数，全集=24×100=7200步
N_STEPS           = 4096       # PPO rollout 长度（加大提高样本效率）
BATCH_SIZE        = 512        # 需整除 N_STEPS*N_ENVS
N_EPOCHS          = 10
LEARNING_RATE     = 3e-4
CLIP_RANGE        = 0.2
GAMMA             = 0.99
GAE_LAMBDA        = 0.95
ENT_COEF          = 0.07       # 提高熵系数，促进动作探索（原0.01太小）
VF_COEF           = 0.2        # 降低值函数权重，防止Critic主导更新（原0.5）
MAX_GRAD_NORM     = 0.5        # 梯度裁剪

MODEL_DIR  = r"D:\desktop\毕设\DRL\drl_models"
LOG_DIR    = r"D:\desktop\毕设\DRL\drl_results"
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(LOG_DIR,    exist_ok=True)

FINAL_MODEL_PATH = os.path.join(MODEL_DIR, "ppo_alns")
BEST_MODEL_PATH  = os.path.join(MODEL_DIR, "ppo_alns_best")


def make_train_env():
    env = ALNSEnv(mode="train", iters_per_horizon=MAX_ITER_PER_EP)
    env = Monitor(env, LOG_DIR)
    return env


def make_eval_env():
    """评估环境：固定圶14，种嬅0"""
    env = ALNSEnv(mode="test", iters_per_horizon=MAX_ITER_PER_EP)
    env = Monitor(env)
    return env


class TrainingProgressCallback(BaseCallback):
    """
    每个 episode 结束时打印训练进度信息，并将数据写入 ExperimentLogger。
    额外功能：
      - 每 SAMPLE_EVERY 步采样一次 value / entropy，写入 value_samples.csv
      - 每时域结束时写入 horizon.csv（含 intermediate_profits）
      - 每 episode 结束时写入 episode.csv（含 avg_entropy、avg_value）
    """
    HORIZON_PRINT_EVERY = 20    # 时域内每隔多少步打印一次收敛情况
    SAMPLE_EVERY        = 10    # 每隔多少步采样一次 value/entropy 写入 CSV

    def __init__(self, print_freq: int = 1, verbose: int = 1,
                 logger: "ExperimentLogger" = None):
        super().__init__(verbose)
        self.print_freq   = print_freq
        self.ep_count     = 0
        self.ep_profits   = []
        self.ep_load_stds = []
        self._t_start     = None
        self._step_start  = 0
        self._ep_t_start  = None
        # logger
        self._logger: "ExperimentLogger" = logger
        # 每个并行 env 单独维护当前 episode 的最新指标
        self._env_profit:   dict = {}
        self._env_load_std: dict = {}
        self._env_arch:     dict = {}
        self._env_scene:    dict = {}
        # 算子选择统计
        self.action_counts_total = [0] * 9
        self.ep_action_counts: list = []
        self._cur_ep_actions = [0] * 9
        # 策略熵 & 值函数（episode 级均值）
        self._cur_ep_entropies: list = []
        self._cur_ep_values:    list = []
        # 时域级别缓存（每个 env 独立）
        self._hor_actions:    dict = {}   # env_i -> [0]*9
        self._hor_values:     dict = {}   # env_i -> list
        self._hor_idx:        dict = {}   # env_i -> int（当前时域序号）
        # step 计数（用于 SAMPLE_EVERY 控制）
        self._sample_step_counter = 0
        # 时域级别打印控制
        self._print_horizon = True

    def _on_training_start(self) -> None:
        self._t_start    = time.time()
        self._ep_t_start = time.time()
        self._step_start = 0
        print("\n" + "=" * 70)
        print(f"  训练开始 | 总目标步数: {TOTAL_TIMESTEPS:,} | MaxIter/ep: {MAX_ITER_PER_EP}")
        print("=" * 70)
        print(f"  {'ep':>6}  {'steps':>8}  {'profit':>10}  "
              f"{'load_std':>10}  {'arch':>5}  {'speed':>8}")
        print("  （每时域结束时缩进打印：[epN] 时域X/24  本域最优=...已提交任务=...）")
        print("-" * 70)

    def _on_step(self) -> bool:
        infos   = self.locals.get("infos", [])
        dones   = self.locals.get("dones", [])
        actions = self.locals.get("actions", [])

        # ── 采样 value / entropy（每 SAMPLE_EVERY 步写一次 value_samples.csv）──
        self._sample_step_counter += 1
        _log_probs = self.locals.get("log_probs", None)
        _values    = self.locals.get("values",    None)
        _step_ent, _step_val = float("nan"), float("nan")
        try:
            if _log_probs is not None:
                _step_ent = float(-_log_probs.mean().item())
                self._cur_ep_entropies.append(_step_ent)
            if _values is not None:
                _step_val = float(_values.mean().item())
                self._cur_ep_values.append(_step_val)
        except Exception:
            pass

        if (self._logger is not None
                and self._sample_step_counter % self.SAMPLE_EVERY == 0):
            for i, info in enumerate(infos):
                try:
                    _v_i = float(_values[i].item()) if _values is not None else float("nan")
                    _e_i = float(-_log_probs[i].item()) if _log_probs is not None else float("nan")
                except Exception:
                    _v_i, _e_i = float("nan"), float("nan")
                _act_i = int(actions[i]) if i < len(actions) else ""
                self._logger.log_value_sample({
                    "global_step":     self.num_timesteps,
                    "episode_idx":     self.ep_count + 1,
                    "horizon_idx":     self._hor_idx.get(i, ""),
                    "step_in_horizon": info.get("horizon_iter", ""),
                    "value":           round(_v_i, 6),
                    "entropy":         round(_e_i, 6),
                    "action":          _act_i,
                    "scene_name":      self._env_scene.get(i, ""),
                })

        # ── 统计动作 ──────────────────────────────────────────
        for act in actions:
            idx = int(act)
            if 0 <= idx < 9:
                self.action_counts_total[idx] += 1
                self._cur_ep_actions[idx]     += 1

        for i, info in enumerate(infos):
            if "profit"       in info: self._env_profit[i]   = float(info["profit"])
            if "load_std"     in info: self._env_load_std[i] = float(info["load_std"])
            if "archive_size" in info: self._env_arch[i]     = int(info["archive_size"])
            if "scene"        in info: self._env_scene[i]    = info["scene"]

            # 初始化时域级别缓存
            if i not in self._hor_actions:
                self._hor_actions[i] = [0] * 9
                self._hor_values[i]  = []
                self._hor_idx[i]     = 0
            # 时域内 value 采样
            try:
                if _values is not None:
                    self._hor_values[i].append(float(_values[i].item()))
            except Exception:
                pass
            # 时域内动作计数
            for act in actions:
                idx = int(act)
                if 0 <= idx < 9:
                    self._hor_actions[i][idx] += 1

            # ── 时域边界：写 horizon CSV（不打印，避免拖慢速度）────
            if info.get("horizon_end", False):
                h_idx   = info.get("horizon_idx", 0)
                h_best  = info.get("horizon_best_profit", float("nan"))
                h_start = info.get("horizon_start_profit", 1.0)
                h_commit= info.get("committed", 0)
                h_arch  = info.get("archive_size", 0)
                h_lstd  = float(info.get("load_std", float("nan")))
                h_inter = info.get("intermediate_profits", [])
                h_gain  = (h_best - h_start) / max(1.0, h_start)
                h_act   = list(self._hor_actions.get(i, [0]*9))
                h_vals  = self._hor_values.get(i, [])

                if self._logger is not None:
                    import json
                    self._logger.log_horizon({
                        "episode_idx":          self.ep_count + 1,
                        "horizon_idx":          h_idx,
                        "t_current_s":          info.get("t_current", ""),
                        "scene_name":           self._env_scene.get(i, ""),
                        "horizon_start_profit": round(h_start, 4),
                        "horizon_best_profit":  round(h_best,  4),
                        "horizon_gain":         round(h_gain,  6),
                        "horizon_reward":       "",
                        "load_std":             round(h_lstd,  4),
                        "archive_size":         h_arch,
                        "hor_action_0": h_act[0], "hor_action_1": h_act[1],
                        "hor_action_2": h_act[2], "hor_action_3": h_act[3],
                        "hor_action_4": h_act[4], "hor_action_5": h_act[5],
                        "hor_action_6": h_act[6], "hor_action_7": h_act[7],
                        "hor_action_8": h_act[8],
                        "avg_value":            round(float(np.mean(h_vals)), 4) if h_vals else "",
                        "intermediate_profits": json.dumps(h_inter),
                    })

                # 重置时域级别缓存
                self._hor_actions[i] = [0] * 9
                self._hor_values[i]  = []
                self._hor_idx[i]     = h_idx

            # ── episode 结束 ──────────────────────────────────
            if i < len(dones) and dones[i]:
                self.ep_count += 1
                elapsed_ep = time.time() - self._ep_t_start
                self._ep_t_start = time.time()

                terminal_info = info.get("terminal_info", info)
                profit   = float(terminal_info.get("final_profit",
                                  terminal_info.get("profit",
                                  self._env_profit.get(i, float("nan")))))
                load_std = float(terminal_info.get("load_std",
                                  self._env_load_std.get(i, float("nan"))))
                arch     = int(terminal_info.get("archive_size",
                                self._env_arch.get(i, 0)))
                scene_n  = self._env_scene.get(i, "")

                self.ep_profits.append(profit)
                self.ep_load_stds.append(load_std)

                ep_act  = list(self._cur_ep_actions)
                self.ep_action_counts.append(ep_act)
                self._cur_ep_actions = [0] * 9

                avg_ent = float(np.mean(self._cur_ep_entropies)) if self._cur_ep_entropies else float("nan")
                avg_val = float(np.mean(self._cur_ep_values))    if self._cur_ep_values    else float("nan")
                self._cur_ep_entropies = []
                self._cur_ep_values    = []

                # TensorBoard
                self.logger.record("episode/profit",      profit)
                self.logger.record("episode/load_std",    load_std)
                self.logger.record("episode/archive_size",arch)
                self.logger.record("episode/avg_entropy", avg_ent)
                self.logger.dump(self.num_timesteps)

                # 写 episode CSV
                if self._logger is not None:
                    self._logger.log_episode({
                        "episode_idx":         self.ep_count,
                        "total_timesteps":     self.num_timesteps,
                        "scene_name":          scene_n,
                        "seed":                "",
                        "committed_profit":    round(profit, 4),
                        "raw_profit":          "",
                        "bonus":               "",
                        "ship_bonus_count":    "",
                        "sat_full_cover_count":"",
                        "committed_task_count":terminal_info.get("committed", ""),
                        "seek_count":          "",
                        "identify_count":      "",
                        "track_count":         "",
                        "load_std":            round(load_std, 4),
                        "ep_reward":           "",
                        "avg_entropy":         round(avg_ent, 6),
                        "avg_value":           round(avg_val, 6),
                        "action_0": ep_act[0], "action_1": ep_act[1], "action_2": ep_act[2],
                        "action_3": ep_act[3], "action_4": ep_act[4], "action_5": ep_act[5],
                        "action_6": ep_act[6], "action_7": ep_act[7], "action_8": ep_act[8],
                        "elapsed_s": round(elapsed_ep, 2),
                    })
                    self._logger.flush_value_samples()   # episode 结束时 flush

                # 全天汇总打印
                day_done = terminal_info.get("day_done", False)
                if day_done:
                    day_profit   = float(terminal_info.get("day_final_profit",   0.0))
                    day_load_std = float(terminal_info.get("day_final_load_std", 0.0))
                    print(f"  ★ 场景{scene_n} 全天完成 | 全天收益={day_profit:.2f} | 负载标准差={day_load_std:.2f}")

                self._env_profit.pop(i, None)
                self._env_load_std.pop(i, None)
                self._env_arch.pop(i, None)

                if self.ep_count % self.print_freq == 0:
                    elapsed  = time.time() - self._t_start
                    steps    = self.num_timesteps
                    speed    = (steps - self._step_start) / max(elapsed, 1e-9)
                    self._t_start    = time.time()
                    self._step_start = steps
                    window   = min(10, len(self.ep_profits))
                    avg_p    = sum(self.ep_profits[-window:]) / window
                    avg_ls   = (sum(self.ep_load_stds[-window:]) / window
                                if self.ep_load_stds else float("nan"))
                    print(f"  {self.ep_count:>6}  {steps:>8,}  "
                          f"{profit:>10.2f}  {load_std:>10.2f}  "
                          f"{arch:>5}  {speed:>7.1f}/s"
                          f"  (avg10: profit={avg_p:.2f} load={avg_ls:.2f})")
        return True

    def _on_training_end(self) -> None:
        print("-" * 70)
        if self.ep_profits:
            valid_p  = [p for p in self.ep_profits   if not (p != p)]
            valid_ls = [s for s in self.ep_load_stds if not (s != s)]
            if valid_p:
                window = min(10, len(valid_p))
                avg_ls = (sum(valid_ls[-window:]) / window) if valid_ls else float('nan')
                print(f"  训练结束 │ 共 {self.ep_count} 个 episode")
                print(f"  最终收益     (last {window} ep avg): {sum(valid_p[-window:]) / window:.2f}")
                print(f"  最终负载标准差(last {window} ep avg): {avg_ls:.2f}")
                print(f"  全程最大收益: {max(valid_p):.2f}")
                print(f"  全程最小收益: {min(valid_p):.2f}")
                if valid_ls:
                    print(f"  全程最小负载标准差: {min(valid_ls):.2f}")
            else:
                print(f"  训练结束 │ 共 {self.ep_count} 个 episode，未能读取到收益数据")
        print("=" * 70 + "\n")
        if self._logger is not None:
            self._logger.close()


def main(
    excluded_destroy_idx: int = None,
    excluded_repair_idx: int = None,
    model_dir: str = None,
    log_dir: str = None,
    exp_tag: str = "",
):
    _model_dir = model_dir or MODEL_DIR
    _log_dir   = log_dir   or LOG_DIR
    os.makedirs(_model_dir, exist_ok=True)
    os.makedirs(_log_dir,   exist_ok=True)

    _final_model_path = os.path.join(_model_dir, "ppo_alns")
    _best_model_path  = os.path.join(_model_dir, "ppo_alns_best")

    print("=== PPO ALNS 算子选择训练 ===")
    if exp_tag:
        print(f"消融实验标签: {exp_tag}")
    print(f"训练总步数: {TOTAL_TIMESTEPS:,}")

    # 初始化实验数据记录器
    from drl_logger import ExperimentLogger, make_exp_name
    exp_config = {
        "iters_per_horizon":    MAX_ITER_PER_EP,
        "horizon_len":          int(10800),
        "exec_step":            int(3600),
        "total_timesteps":      TOTAL_TIMESTEPS,
        "n_steps":              N_STEPS,
        "batch_size":           BATCH_SIZE,
        "n_epochs":             N_EPOCHS,
        "learning_rate":        LEARNING_RATE,
        "clip_range":           CLIP_RANGE,
        "gamma":                GAMMA,
        "gae_lambda":           GAE_LAMBDA,
        "ent_coef":             ENT_COEF,
        "vf_coef":              VF_COEF,
        "train_scenes":         ["场景1", "场景2", "场景3"],
        "excluded_destroy_idx": excluded_destroy_idx,
        "excluded_repair_idx":  excluded_repair_idx,
        "ablation_tag":         exp_tag,
    }
    exp_name   = make_exp_name(exp_config) + (f"_{exp_tag}" if exp_tag else "")
    exp_logger = ExperimentLogger(exp_name, exp_config, base_dir=_log_dir)

    def _make_train_env():
        env = ALNSEnv(
            mode="train",
            iters_per_horizon=MAX_ITER_PER_EP,
            excluded_destroy_idx=excluded_destroy_idx,
            excluded_repair_idx=excluded_repair_idx,
        )
        env = Monitor(env, _log_dir)
        return env

    def _make_eval_env():
        env = ALNSEnv(
            mode="test",
            iters_per_horizon=MAX_ITER_PER_EP,
            excluded_destroy_idx=excluded_destroy_idx,
            excluded_repair_idx=excluded_repair_idx,
        )
        env = Monitor(env)
        return env

    train_env = DummyVecEnv([_make_train_env for _ in range(N_ENVS)])
    # VecNormalize：对观测和奖励归一化，缓解 Critic 拟合困难（explained_variance 极差）
    train_env = VecNormalize(
        train_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=GAMMA,
    )

    eval_env = DummyVecEnv([_make_eval_env])
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,   # 评估时不归一化奖励，保留真实值
        clip_obs=10.0,
        training=False,      # 评估环境不更新归一化统计
    )

    model = PPO(
        policy          = "MlpPolicy",
        env             = train_env,
        n_steps         = N_STEPS,
        batch_size      = BATCH_SIZE,
        n_epochs        = N_EPOCHS,
        learning_rate   = LEARNING_RATE,
        clip_range      = CLIP_RANGE,
        gamma           = GAMMA,
        gae_lambda      = GAE_LAMBDA,
        ent_coef        = ENT_COEF,
        vf_coef         = VF_COEF,
        max_grad_norm   = MAX_GRAD_NORM,
        verbose         = 1,
        tensorboard_log = _log_dir,
        # pi/vf 分离网络：给 Critic 更大容量以改善 explained_variance
        policy_kwargs   = dict(
            net_arch=dict(pi=[128, 128], vf=[256, 256, 256])
        ),
    )

    # 回调：每 50k 步评估一次，同时保存检查点
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path = _best_model_path,
        log_path             = _log_dir,
        eval_freq            = max(50_000 // N_ENVS, 1),
        n_eval_episodes      = 2,
        deterministic        = True,
        verbose              = 1,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq  = max(100_000 // N_ENVS, 1),
        save_path  = _model_dir,
        name_prefix= "ppo_alns_ckpt",
    )
    progress_callback = TrainingProgressCallback(print_freq=1, verbose=0, logger=exp_logger)
    callbacks = CallbackList([eval_callback, checkpoint_callback, progress_callback])

    model.learn(
        total_timesteps  = TOTAL_TIMESTEPS,
        callback         = callbacks,
        progress_bar     = False,
    )

    # 保存 VecNormalize 归一化统计（推理时需要加载）
    vec_norm_path = os.path.join(_model_dir, "vec_normalize.pkl")
    train_env.save(vec_norm_path)
    print(f"VecNormalize 统计已保存: {vec_norm_path}")

    model.save(_final_model_path)
    print(f"\n✅ 训练完成，模型已保存至: {_final_model_path}.zip")

    # ── 生成训练过程可视化图 ──────────────────────────────────
    from drl_visualize import save_training_plots, plot_all_scenes_eval, VIZ_DIR
    save_training_plots(
        ep_profits          = progress_callback.ep_profits,
        ep_load_stds        = progress_callback.ep_load_stds,
        action_counts_total = progress_callback.action_counts_total,
        ep_action_counts    = progress_callback.ep_action_counts,
        save_dir            = VIZ_DIR,
    )

    # ── 在全部 13 个场景上各测一次，生成分场景平均收益图 ─────
    _eval_all_scenes(model, VIZ_DIR)


def _eval_all_scenes(model, save_dir):
    """
    训练结束后在场景1上跑 10 个种子（0-9），绘制每个种子的收益柱状图，
    并打印最终平均收益。
    """
    from drl_env import ALNSEnv
    from drl_visualize import plot_all_scenes_eval
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    TEST_SCENE   = "场景1"
    EVAL_SEEDS   = list(range(10))   # 种子 0-9

    vec_norm_path = os.path.join(MODEL_DIR, "vec_normalize.pkl")
    print(f"\n📊 场景1 × 10个种子评估中（种子 0-9）...")
    print("-" * 50)

    raw_env = DummyVecEnv([lambda: ALNSEnv(mode="test", iters_per_horizon=MAX_ITER_PER_EP)])
    eval_env_vec = VecNormalize.load(vec_norm_path, raw_env)
    eval_env_vec.training    = False
    eval_env_vec.norm_reward = False

    seed_profits: dict = {}   # {seed: committed_profit}

    for seed in EVAL_SEEDS:
        obs, _ = eval_env_vec.env_method(
            "reset", indices=[0], seed=seed, options={"scene_name": TEST_SCENE}
        )[0]
        obs = eval_env_vec.reset()
        done = False
        final_profit = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = eval_env_vec.step(action)
            done = bool(dones[0])
            if done:
                # infos 经过 VecNormalize 包装后存在 terminal_observation 键
                info = infos[0] if infos else {}
                # 优先读 final_profit（episode done 时写入）
                if "final_profit" in info:
                    final_profit = float(info["final_profit"])
                else:
                    # 从底层 env 读 committed_solution
                    inner = eval_env_vec.envs[0]
                    final_profit = float(inner.committed_solution.total_profit)
        seed_profits[seed] = final_profit
        print(f"  种子 {seed:2d}：committed profit = {final_profit:.2f}")

    eval_env_vec.close()

    profits = list(seed_profits.values())
    avg_p   = float(np.mean(profits))
    std_p   = float(np.std(profits))
    print("-" * 50)
    print(f"✅ 场景1 共 {len(profits)} 个种子")
    print(f"   平均收益 = {avg_p:.2f}  ±  {std_p:.2f}")
    print(f"   最大收益 = {max(profits):.2f}  最小收益 = {min(profits):.2f}")
    print("-" * 50)

    # ── 绘图：每个种子的收益柱状图 ──────────────────────────
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    seeds  = list(seed_profits.keys())
    vals   = [seed_profits[s] for s in seeds]
    colors = ['#4CAF50' if v >= avg_p else '#FF9800' for v in vals]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar([f"种子{s}" for s in seeds], vals, color=colors,
                  alpha=0.85, edgecolor='white', linewidth=0.8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(avg_p * 0.005, 5),
                f'{v:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.axhline(avg_p, color='#E53935', linestyle='--', linewidth=1.8,
               label=f'10种子平均 = {avg_p:.1f}  ±  {std_p:.1f}')
    ax.set_ylim(max(0, min(vals) * 0.93), max(vals) * 1.08)
    ax.set_ylabel('提交收益（committed profit）', fontsize=11, fontweight='bold')
    ax.set_title(f'PPO-ALNS  场景1 × 10 个种子评估结果', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "scene1_10seeds_eval.png")
    plt.savefig(path, dpi=200, bbox_inches='tight')
    print(f"  → 图像已保存: {path}")
    plt.close()


if __name__ == "__main__":
    main()
