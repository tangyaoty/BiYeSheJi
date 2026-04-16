"""
drl_train.py — 使用 PPO (stable-baselines3) 训练 ALNS 算子选择策略

训练场景：场景 1-13，每个 episode 随机抽取一个场景和随机种子。
模型保存至 D:\desktop\毕设\BiYeSheJi\drl_models\ppo_alns
"""
import os
import sys
sys.path.insert(0, r"D:\desktop\毕设\BiYeSheJi")

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, CallbackList
)
from stable_baselines3.common.monitor import Monitor

from drl_env import ALNSEnv, TEST_SCENES, TEST_SEEDS, SCENE_BASE, SHIP_CSV

# ── 超参 ──────────────────────────────────────────────────────
TOTAL_TIMESTEPS   = 2_000_000
N_ENVS            = 1          # 单进程（ALNS 内部已多线程），改为 >1 需 SubprocVecEnv
MAX_ITER_PER_EP   = 2000
N_STEPS           = 2048       # PPO rollout 长度
BATCH_SIZE        = 256
N_EPOCHS          = 10
LEARNING_RATE     = 3e-4
CLIP_RANGE        = 0.2
GAMMA             = 0.99
GAE_LAMBDA        = 0.95
ENT_COEF          = 0.01       # 鼓励探索

MODEL_DIR  = r"D:\desktop\毕设\BiYeSheJi\drl_models"
LOG_DIR    = r"D:\desktop\毕设\BiYeSheJi\drl_results"
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(LOG_DIR,    exist_ok=True)

FINAL_MODEL_PATH = os.path.join(MODEL_DIR, "ppo_alns")
BEST_MODEL_PATH  = os.path.join(MODEL_DIR, "ppo_alns_best")


def make_train_env():
    env = ALNSEnv(mode="train", max_iterations=MAX_ITER_PER_EP)
    env = Monitor(env, LOG_DIR)
    return env


def make_eval_env():
    """评估环境：固定场景14，种子0"""
    env = ALNSEnv(mode="test", max_iterations=MAX_ITER_PER_EP)
    env = Monitor(env)
    return env


def main():
    print("=== PPO ALNS 算子选择训练 ===")
    print(f"训练总步数: {TOTAL_TIMESTEPS:,}")

    train_env = DummyVecEnv([make_train_env for _ in range(N_ENVS)])
    eval_env  = DummyVecEnv([make_eval_env])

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
        verbose         = 1,
        tensorboard_log = LOG_DIR,
        policy_kwargs   = dict(net_arch=[128, 128]),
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
    callbacks = CallbackList([eval_callback, checkpoint_callback])

    model.learn(
        total_timesteps  = TOTAL_TIMESTEPS,
        callback         = callbacks,
        progress_bar     = True,
    )

    model.save(FINAL_MODEL_PATH)
    print(f"\n✅ 训练完成，模型已保存至: {FINAL_MODEL_PATH}.zip")


if __name__ == "__main__":
    main()
