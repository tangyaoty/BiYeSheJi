"""
drl_train.py — 使用 PPO (stable-baselines3) 训练 ALNS 算子选择策略

训练场景：场景 3-15，每个 episode 随机抽取一个场景和随机种子。
测试场景：场景 1-2。
模型保存至 D:\\desktop\\BiYeSheJi\\drl_models\\ppo_alns
"""
import os
import sys
import time
import numpy as np
sys.path.insert(0, r"D:\desktop\毕设\BiYeSheJi")

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, CallbackList, BaseCallback
)
from stable_baselines3.common.monitor import Monitor

from drl_env import ALNSEnv, TEST_SCENES, TEST_SEEDS, SCENE_BASE, SHIP_CSV

# ── 超参 ──────────────────────────────────────────────────────
TOTAL_TIMESTEPS   = 200000
N_ENVS            = 1          # 单进程（ALNS 内部已多线程），改为 >1 需 SubprocVecEnv
MAX_ITER_PER_EP   = 50   # 每个3h时域的ALNS迭代次数，全集=24×100=7200步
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

MODEL_DIR  = r"D:\desktop\毕设\BiYeSheJi\drl_models"
LOG_DIR    = r"D:\desktop\毕设\BiYeSheJi\drl_results"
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
    每个 episode 结束时打印训练进度信息：
      - episode 的实际调度收益（从 env.step info 直接读取）
      - 负载标准差、Pareto 档案大小
      - 训练速度（steps/s）
    """
    def __init__(self, print_freq: int = 1, verbose: int = 1):
        super().__init__(verbose)
        self.print_freq   = print_freq
        self.ep_count     = 0
        self.ep_profits   = []
        self.ep_load_stds = []
        self._t_start     = None
        self._step_start  = 0
        # 每个并行 env 单独维护当前 episode 的最新指标
        self._env_profit:   dict = {}
        self._env_load_std: dict = {}
        self._env_arch:     dict = {}
        # 算子选择统计
        self.action_counts_total = [0] * 9   # 全程累计
        self.ep_action_counts: list = []     # 每个 episode 的选择次数（长度 9）
        self._cur_ep_actions = [0] * 9       # 当前 episode 中间计数器

    def _on_training_start(self) -> None:
        self._t_start    = time.time()
        self._step_start = 0
        print("\n" + "=" * 70)
        print(f"  训练开始 | 总目标步数: {TOTAL_TIMESTEPS:,} | MaxIter/ep: {MAX_ITER_PER_EP}")
        print("=" * 70)
        print(f"  {'ep':>6}  {'steps':>8}  {'profit':>10}  "
              f"{'load_std':>10}  {'arch':>5}  {'speed':>8}")
        print("-" * 70)

    def _on_step(self) -> bool:
        infos  = self.locals.get("infos", [])
        dones  = self.locals.get("dones", [])

        # 统计本步选择的动作
        actions = self.locals.get("actions", [])
        for act in actions:
            idx = int(act)
            if 0 <= idx < 9:
                self.action_counts_total[idx] += 1
                self._cur_ep_actions[idx]     += 1

        for i, info in enumerate(infos):
            # 每步都更新当前 episode 的最新指标（覆盖写）
            if "profit" in info:
                self._env_profit[i]   = float(info["profit"])
            if "load_std" in info:
                self._env_load_std[i] = float(info["load_std"])
            if "archive_size" in info:
                self._env_arch[i]     = int(info["archive_size"])

            # episode 结束：done=True 时汇总本轮指标
            if i < len(dones) and dones[i]:
                self.ep_count += 1

                # 优先从 terminal_info（SB3 自动存储的最后一步 info）读取
                terminal_info = info.get("terminal_info", info)
                # final_profit = 档案最优收益（done时写入）；退化到当前步profit
                profit   = float(terminal_info.get("final_profit",
                                  terminal_info.get("profit",
                                  self._env_profit.get(i, float("nan")))))
                load_std = float(terminal_info.get("load_std",
                                  self._env_load_std.get(i, float("nan"))))
                arch     = int(terminal_info.get("archive_size",
                                self._env_arch.get(i, 0)))

                self.ep_profits.append(profit)
                self.ep_load_stds.append(load_std)

                # 算子选择记录
                self.ep_action_counts.append(list(self._cur_ep_actions))
                self._cur_ep_actions = [0] * 9

                # 写入 TensorBoard
                self.logger.record("episode/profit",       profit)
                self.logger.record("episode/load_std",     load_std)
                self.logger.record("episode/archive_size", arch)
                self.logger.dump(self.num_timesteps)

                # 清除该 env 的缓存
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
                    print(
                        f"  {self.ep_count:>6}  {steps:>8,}  "
                        f"{profit:>10.2f}  {load_std:>10.2f}  "
                        f"{arch:>5}  {speed:>7.1f}/s"
                        f"  (avg10: profit={avg_p:.2f} load={avg_ls:.2f})"
                    )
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


def main():
    print("=== PPO ALNS 算子选择训练 ===")
    print(f"训练总步数: {TOTAL_TIMESTEPS:,}")

    train_env = DummyVecEnv([make_train_env for _ in range(N_ENVS)])
    # VecNormalize：对观测和奖励归一化，缓解 Critic 拟合困难（explained_variance 极差）
    train_env = VecNormalize(
        train_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=GAMMA,
    )

    eval_env = DummyVecEnv([make_eval_env])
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
        tensorboard_log = LOG_DIR,
        # pi/vf 分离网络：给 Critic 更大容量以改善 explained_variance
        policy_kwargs   = dict(
            net_arch=dict(pi=[128, 128], vf=[256, 256, 256])
        ),
    )

    # 回调：每 50k 步评估一次，同时保存检查点
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path = BEST_MODEL_PATH,
        log_path             = LOG_DIR,
        eval_freq            = max(50_000 // N_ENVS, 1),
        n_eval_episodes      = 2,
        deterministic        = True,
        verbose              = 1,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq  = max(100_000 // N_ENVS, 1),
        save_path  = MODEL_DIR,
        name_prefix= "ppo_alns_ckpt",
    )
    progress_callback = TrainingProgressCallback(print_freq=1, verbose=0)
    callbacks = CallbackList([eval_callback, checkpoint_callback, progress_callback])

    model.learn(
        total_timesteps  = TOTAL_TIMESTEPS,
        callback         = callbacks,
        progress_bar     = False,
    )

    # 保存 VecNormalize 归一化统计（推理时需要加载）
    vec_norm_path = os.path.join(MODEL_DIR, "vec_normalize.pkl")
    train_env.save(vec_norm_path)
    print(f"VecNormalize 统计已保存: {vec_norm_path}")

    model.save(FINAL_MODEL_PATH)
    print(f"\n✅ 训练完成，模型已保存至: {FINAL_MODEL_PATH}.zip")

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
    """训练结束后在全部 13 个场景上各跑一次 PPO 推理，绘制图12。"""
    from drl_env import ALNSEnv, TRAIN_SCENES, TEST_SCENES
    from drl_visualize import plot_all_scenes_eval
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import random as _random

    all_scenes   = TEST_SCENES + TRAIN_SCENES   # 共 15 个场景
    scene_profits = {}

    # 加载 VecNormalize 归一化统计，确保推理时观测与训练时一致
    vec_norm_path = os.path.join(MODEL_DIR, "vec_normalize.pkl")
    print("\n📊 训练后全场景评估（各跑1次）...")
    raw_env = DummyVecEnv([lambda: ALNSEnv(mode="test", iters_per_horizon=MAX_ITER_PER_EP)])
    eval_env_vec = VecNormalize.load(vec_norm_path, raw_env)
    eval_env_vec.training = False   # 冻结归一化统计，不再更新均值/方差
    eval_env_vec.norm_reward = False

    for scene in all_scenes:
        seed = 0
        obs = eval_env_vec.reset()
        # 指定场景：通过底层 env 设置
        eval_env_vec.env_method("reset", indices=[0], seed=seed, options={"scene_name": scene})
        obs = eval_env_vec.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = eval_env_vec.step(action)
            done = dones[0]
        inner_env = eval_env_vec.envs[0]
        best = inner_env._optimizer.archive.best_by_obj1()
        profit = -best[1][0] if best else 0.0
        scene_profits[scene] = profit
        print(f"  场景{scene}: {profit:.1f}")
    eval_env_vec.close()

    plot_all_scenes_eval(
        scene_profits = scene_profits,
        title         = 'PPO 在全部 15 个场景上的收益（训练后评估）',
        save_dir      = save_dir,
    )
    print("✅ 图12 已生成")


if __name__ == "__main__":
    main()
