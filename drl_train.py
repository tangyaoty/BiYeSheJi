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
# BiYeSheJi 自身模块（drl_env.py 等）优先；DRL 中的 Main.py/算子.py 等作为后备
sys.path.append(r"D:\desktop\毕设\DRL")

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
MAX_ITER_PER_EP   = 1000   # 每个3h时域的ALNS迭代次数（= 单 episode 步数）
# N_STEPS 在 run_single_experiment 中按 iters_per_ep 动态计算，此处为全局默认值
N_STEPS           = 1000       # 默认 rollout 长度 = iters_per_horizon，每次 rollout 恰好包含若干完整 episode
BATCH_SIZE        = 200        # 需整除 N_STEPS；单 episode=1000步 → batch 200，5 mini-batch/rollout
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

# ── 参数扫描实验开关 ──────────────────────────────────────────
# EXPERIMENT_SWEEP = 0  → 正常单次训练（使用上方超参）
# EXPERIMENT_SWEEP = 1  → 连续跑三组参数实验，训练结束后自动归档代码
# EXPERIMENT_SWEEP = 2  → 消融实验（依次去除 6 个算子之一）
EXPERIMENT_SWEEP = 2

# 要扫描的参数名（二选一）：
#   "MAX_ITER_PER_EP"  —— ALNS 每时域迭代次数（对应 iters_per_horizon）
#   "HORIZON_HOURS"   —— 滚动时域长度（小时），2/3/4 对应 7200/10800/14400 s
# 实验列表：每项为 (param_name, param_value, iters_per_ep, horizon_hours)
# MAX_ITER_PER_EP 实验：时域固定 3h，迭代次数变化
# HORIZON_HOURS   实验：迭代次数固定 1000，时域长度变化
SWEEP_EXPERIMENTS = [
    ("MAX_ITER_PER_EP", 500,  500,  3.0),
    ("MAX_ITER_PER_EP", 1000, 1000, 3.0),
    ("MAX_ITER_PER_EP", 1500, 1500, 3.0),
    ("HORIZON_HOURS",   2,    1000, 2.0),
    ("HORIZON_HOURS",   4,    1000, 4.0),
]

# 实验归档根目录（按参数名自动选子文件夹）
SWEEP_SAVE_ROOT = r"G:\DRL\参数设置\新"
PROJECT_ROOT = r"D:\desktop\毕设\参数设置-DRL"
PARAM_SUBDIR_MAP = {
    "MAX_ITER_PER_EP": "ALNS迭代次数",
    "HORIZON_HOURS":   "滚动时域长度",
}

# ── 消融实验配置 ──────────────────────────────────────────────
# 每次去掉一个算子，共 6 组
# 格式：(op_name, type, original_idx)
#   type="destroy" → disabled_destroy_idx=original_idx
#   type="repair"  → disabled_repair_idx=original_idx
ABLATION_OPERATORS = [
    ("IntervalDestroy",          "destroy", 0),
    ("LoadBalanceDestroy",       "destroy", 1),
    ("ShipClusterDestroy",       "destroy", 2),
    ("GreedyProfitRepair",       "repair",  0),
    ("RegretRepair",             "repair",  1),
    ("EarliestCompletionRepair", "repair",  2),
]
# 消融实验代码归档根目录（每个算子单独子目录）
ABLATION_CODE_ROOT = r"G:\DRL\消融实验"
# 消融实验 CSV 输出根目录（每个算子单独子目录）
ABLATION_CSV_ROOT  = r"D:\desktop\data\消融实验"


def save_project_snapshot(param_name: str, param_value, save_root: str, subdir: str) -> None:
    """
    将当前项目目录 PROJECT_ROOT 的全部文件复制到
    {save_root}/{subdir}/{param_name}-{param_value}/ 下。
    每个实验使用独立子目录保存，避免覆盖前一次归档。
    """
    import shutil
    dest_root = os.path.join(save_root, subdir, f"{param_name}-{param_value}")
    _IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".git")
    if os.path.exists(dest_root):
        shutil.rmtree(dest_root)
    os.makedirs(os.path.dirname(dest_root), exist_ok=True)
    shutil.copytree(PROJECT_ROOT, dest_root, ignore=_IGNORE)
    print(f"  📁 代码已归档 → {dest_root}")


def make_train_env(iters: int = MAX_ITER_PER_EP, horizon_len: float = 10800.0,
                   disabled_destroy_idx=None, disabled_repair_idx=None):
    env = ALNSEnv(mode="train", iters_per_horizon=iters, horizon_len=horizon_len,
                  disabled_destroy_idx=disabled_destroy_idx,
                  disabled_repair_idx=disabled_repair_idx)
    env = Monitor(env, LOG_DIR)
    return env


def make_eval_env(iters: int = MAX_ITER_PER_EP, horizon_len: float = 10800.0,
                  disabled_destroy_idx=None, disabled_repair_idx=None):
    """评估环境"""
    env = ALNSEnv(mode="test", iters_per_horizon=iters, horizon_len=horizon_len,
                  disabled_destroy_idx=disabled_destroy_idx,
                  disabled_repair_idx=disabled_repair_idx)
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
        # 天级别累积：每 24 个 episode = 1 天（86400s / 3600s）
        self.HORIZONS_PER_DAY  = 24
        self._day_idx          = 1      # 当前是第几天
        self._day_ep_in_day    = 0      # 天内已完成时域数
        self._day_accum_profit = 0.0    # 本天累积收益

    def _on_training_start(self) -> None:
        self._t_start    = time.time()
        self._ep_t_start = time.time()
        self._step_start = 0
        print("\n" + "=" * 90)
        print(f"  训练开始 | 每episode=1时域 | 每24ep=1天 | 总目标步数: {TOTAL_TIMESTEPS:,}")
        print("=" * 90)
        print(f"  {'ep':>6}  {'steps':>8}  {'day_profit':>13}  {'this_hor_profit':>14}  "
              f"{'load_std':>10}  {'arch':>5}  {'scene':>6}  {'speed':>7}  day")
        print("-" * 90)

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
                profit   = float(terminal_info.get("committed_profit",
                                  terminal_info.get("final_profit",
                                  terminal_info.get("profit",
                                  self._env_profit.get(i, float("nan"))))))
                load_std = float(terminal_info.get("load_std",
                                  self._env_load_std.get(i, float("nan"))))
                arch     = int(terminal_info.get("archive_size",
                                self._env_arch.get(i, 0)))
                scene_n  = self._env_scene.get(i, "")

                self.ep_profits.append(profit)
                self.ep_load_stds.append(load_std)

                # 天级别累积
                self._day_accum_profit += profit
                self._day_ep_in_day    += 1
                # 保存当前累积值供本 ep 打印使用（天末重置前）
                _print_accum   = self._day_accum_profit
                _print_in_day  = self._day_ep_in_day
                # 判断是否到天末，提前计算 day_total_for_csv 供 CSV 使用
                if self._day_ep_in_day >= self.HORIZONS_PER_DAY:
                    day_total_for_csv = self._day_accum_profit
                else:
                    day_total_for_csv = ""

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
                        "day_idx":             self._day_idx,
                        "day_ep_in_day":       self._day_ep_in_day,
                        "day_accum_profit":    round(self._day_accum_profit, 4),
                        "day_total_profit":    round(day_total_for_csv, 4) if day_total_for_csv != "" else "",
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

                self._env_profit.pop(i, None)
                self._env_load_std.pop(i, None)
                self._env_arch.pop(i, None)

                # ── 天结束：24 个时域 = 1 天 ───────────────────────
                if self._day_ep_in_day >= self.HORIZONS_PER_DAY:
                    # TensorBoard 天级别指标
                    self.logger.record("day/total_profit", day_total_for_csv)
                    self.logger.dump(self.num_timesteps)
                    print(f"  {'─'*66}")
                    print(f"  ✦ Day {self._day_idx:>3}  全天总收益 = {day_total_for_csv:>10.2f}"
                          f"  (ep {self.ep_count - self.HORIZONS_PER_DAY + 1}"
                          f" ~ {self.ep_count})")
                    print(f"  {'─'*66}")
                    self._day_idx         += 1
                    self._day_ep_in_day    = 0
                    self._day_accum_profit = 0.0

                if self.ep_count % self.print_freq == 0:
                    elapsed  = time.time() - self._t_start
                    steps    = self.num_timesteps
                    speed    = (steps - self._step_start) / max(elapsed, 1e-9)
                    self._t_start    = time.time()
                    self._step_start = steps
                    # 使用天末重置前保存的累积值
                    print(f"  {self.ep_count:>6}  {steps:>8,}  "
                          f"{_print_accum:>13.2f}  {profit:>14.2f}  "
                          f"{load_std:>10.2f}  {arch:>5}  {scene_n:>6}  {speed:>6.1f}/s  "
                          f"{_print_in_day}/{self.HORIZONS_PER_DAY}")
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


def run_single_experiment(
    iters_per_ep: int = MAX_ITER_PER_EP,
    horizon_hours: float = 3.0,
    param_name: str = "",
    param_value = None,
    archive: bool = False,
    disabled_destroy_idx=None,
    disabled_repair_idx=None,
    csv_output_dir: str = None,
) -> None:
    """
    运行一次完整训练实验。
    iters_per_ep        : ALNS 每时域迭代次数
    horizon_hours       : 滚动时域长度（小时）
    param_name          : 参数名（仅用于归档文件夹命名）
    param_value         : 参数值
    archive             : 训练结束后是否将项目归档到 SWEEP_SAVE_ROOT
    disabled_destroy_idx: 消融实验：要去除的破坏算子原始索引（0/1/2），None=不去除
    disabled_repair_idx : 消融实验：要去除的修复算子原始索引（0/1/2），None=不去除
    csv_output_dir      : CSV 输出根目录；None=使用默认 OUTPUT_BASE
    """
    horizon_len = horizon_hours * 3600.0
    print(f"\n{'='*70}")
    print(f"  实验参数: iters_per_ep={iters_per_ep}  horizon={horizon_hours}h")
    print(f"{'='*70}")

    from drl_logger import ExperimentLogger, make_exp_name
    exp_config = {
        "iters_per_horizon": iters_per_ep,
        "horizon_len":       int(horizon_len),
        "exec_step":         int(3600),
        "total_timesteps":   TOTAL_TIMESTEPS,
        "n_steps":           N_STEPS,
        "batch_size":        BATCH_SIZE,
        "n_epochs":          N_EPOCHS,
        "learning_rate":     LEARNING_RATE,
        "clip_range":        CLIP_RANGE,
        "gamma":             GAMMA,
        "gae_lambda":        GAE_LAMBDA,
        "ent_coef":          ENT_COEF,
        "vf_coef":           VF_COEF,
        "train_scenes":      ["场景1", "场景2", "场景3"],
    }
    # N_STEPS = iters_per_ep × N_ENVS（恰好 1 个 episode / rollout / env）
    ep_n_steps    = iters_per_ep * N_ENVS
    ep_batch_size = max(iters_per_ep // 5, 64)   # 约 5 个 mini-batch，且能整除 ep_n_steps
    # 保证 ep_batch_size 能整除 ep_n_steps
    while ep_n_steps % ep_batch_size != 0:
        ep_batch_size -= 1

    exp_config["n_steps"]    = ep_n_steps
    exp_config["batch_size"] = ep_batch_size
    exp_name   = make_exp_name(exp_config)
    exp_logger = ExperimentLogger(exp_name, exp_config, output_base=csv_output_dir)

    train_env = DummyVecEnv([
        (lambda i=iters_per_ep, h=horizon_len,
               dd=disabled_destroy_idx, dr=disabled_repair_idx:
               make_train_env(i, h, dd, dr))
        for _ in range(N_ENVS)
    ])
    train_env = VecNormalize(
        train_env, norm_obs=True, norm_reward=True,
        clip_obs=10.0, clip_reward=10.0, gamma=GAMMA,
    )

    eval_env = DummyVecEnv(
        [lambda i=iters_per_ep, h=horizon_len,
                dd=disabled_destroy_idx, dr=disabled_repair_idx:
                make_eval_env(i, h, dd, dr)]
    )
    eval_env = VecNormalize(
        eval_env, norm_obs=True, norm_reward=False,
        clip_obs=10.0, training=False,
    )

    model = PPO(
        policy          = "MlpPolicy",
        env             = train_env,
        n_steps         = ep_n_steps,
        batch_size      = ep_batch_size,
        n_epochs        = N_EPOCHS,
        learning_rate   = LEARNING_RATE,
        clip_range      = CLIP_RANGE,
        gamma           = GAMMA,
        gae_lambda      = GAE_LAMBDA,
        ent_coef        = ENT_COEF,
        vf_coef         = VF_COEF,
        max_grad_norm   = MAX_GRAD_NORM,
        verbose         = 1,          # 保留 PPO 自带迭代表格（ep_len_mean / ep_rew_mean 等）
        tensorboard_log = LOG_DIR,
        policy_kwargs   = dict(net_arch=dict(pi=[128, 128], vf=[256, 256, 256])),
    )
    print(f"  N_STEPS={ep_n_steps}  BATCH_SIZE={ep_batch_size}  (rollout=1 episode)")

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
        save_freq   = max(100_000 // N_ENVS, 1),
        save_path   = MODEL_DIR,
        name_prefix = "ppo_alns_ckpt",
    )
    progress_callback = TrainingProgressCallback(
        print_freq=1, verbose=0, logger=exp_logger
    )
    callbacks = CallbackList([eval_callback, checkpoint_callback, progress_callback])

    model.learn(
        total_timesteps = TOTAL_TIMESTEPS,
        callback        = callbacks,
        progress_bar    = False,
    )

    vec_norm_path = os.path.join(MODEL_DIR, "vec_normalize.pkl")
    train_env.save(vec_norm_path)
    print(f"VecNormalize 统计已保存: {vec_norm_path}")

    model.save(FINAL_MODEL_PATH)
    print(f"\n✅ 训练完成，模型已保存至: {FINAL_MODEL_PATH}.zip")

    from drl_visualize import save_training_plots, VIZ_DIR
    save_training_plots(
        ep_profits          = progress_callback.ep_profits,
        ep_load_stds        = progress_callback.ep_load_stds,
        action_counts_total = progress_callback.action_counts_total,
        ep_action_counts    = progress_callback.ep_action_counts,
        save_dir            = VIZ_DIR,
    )

    if archive and param_name:
        subdir = PARAM_SUBDIR_MAP.get(param_name, param_name)
        save_project_snapshot(param_name, param_value, SWEEP_SAVE_ROOT, subdir)


def run_ablation_experiments() -> None:
    """
    消融实验：依次去除 6 个算子之一，各运行一次完整训练。
    代码归档 → G:\\DRL\\消融实验\\{op_name}\\
    CSV 输出 → D:\\desktop\\data\\消融实验\\{op_name}\\
    固定参数：horizon=3h，ALNS iters=1000
    """
    print(f"\n{'='*70}")
    print("  [消融实验] 共 6 组，每组去除一个算子")
    print(f"{'='*70}\n")
    for op_name, op_type, op_idx in ABLATION_OPERATORS:
        print(f"\n>>> 消融算子: {op_name}  (type={op_type}, idx={op_idx})")
        dis_d = op_idx if op_type == "destroy" else None
        dis_r = op_idx if op_type == "repair"  else None
        csv_out = os.path.join(ABLATION_CSV_ROOT, op_name)
        os.makedirs(csv_out, exist_ok=True)
        run_single_experiment(
            iters_per_ep         = 1000,
            horizon_hours        = 3.0,
            param_name           = op_name,
            param_value          = f"remove_{op_name}",
            archive              = True,
            disabled_destroy_idx = dis_d,
            disabled_repair_idx  = dis_r,
            csv_output_dir       = csv_out,
        )
        # 额外归档代码到消融实验专用目录（G:\DRL\消融实验\{op_name}\）
        import shutil
        code_dest = os.path.join(ABLATION_CODE_ROOT, op_name)
        _IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".git")
        if os.path.exists(code_dest):
            shutil.rmtree(code_dest)
        os.makedirs(os.path.dirname(code_dest) if os.path.dirname(code_dest) else code_dest, exist_ok=True)
        shutil.copytree(PROJECT_ROOT, code_dest, ignore=_IGNORE)
        print(f"  📁 代码已归档 → {code_dest}")
    print("\n✅ 全部消融实验完成")


def main():
    print("=== PPO ALNS 算子选择训练 ===")
    print(f"训练总步数: {TOTAL_TIMESTEPS:,}")

    if EXPERIMENT_SWEEP == 1:
        # ── 参数扫描模式 ────────────────────────────────────
        print(f"\n[参数扫描] 共 {len(SWEEP_EXPERIMENTS)} 组实验")
        for param_name, param_value, iters, hours in SWEEP_EXPERIMENTS:
            run_single_experiment(
                iters_per_ep  = iters,
                horizon_hours = hours,
                param_name    = param_name,
                param_value   = param_value,
                archive       = True,
            )
        print("\n✅ 全部参数扫描实验完成")
        return

    if EXPERIMENT_SWEEP == 2:
        # ── 消融实验模式 ────────────────────────────────────
        run_ablation_experiments()
        return

    # ── 正常单次训练模式 ────────────────────────────────────
    # 初始化实验数据记录器
    from drl_logger import ExperimentLogger, make_exp_name
    exp_config = {
        "iters_per_horizon": MAX_ITER_PER_EP,
        "horizon_len":       int(10800),   # RHC_HORIZON_LEN
        "exec_step":         int(3600),    # RHC_EXEC_STEP
        "total_timesteps":   TOTAL_TIMESTEPS,
        "n_steps":           N_STEPS,
        "batch_size":        BATCH_SIZE,
        "n_epochs":          N_EPOCHS,
        "learning_rate":     LEARNING_RATE,
        "clip_range":        CLIP_RANGE,
        "gamma":             GAMMA,
        "gae_lambda":        GAE_LAMBDA,
        "ent_coef":          ENT_COEF,
        "vf_coef":           VF_COEF,
        "train_scenes":      ["场景1", "场景2", "场景3"],
    }
    exp_name   = make_exp_name(exp_config)
    exp_logger = ExperimentLogger(exp_name, exp_config)

    # N_STEPS = MAX_ITER_PER_EP（1 rollout = 1 episode）
    _ep_n_steps    = MAX_ITER_PER_EP * N_ENVS
    _ep_batch_size = max(MAX_ITER_PER_EP // 5, 64)
    while _ep_n_steps % _ep_batch_size != 0:
        _ep_batch_size -= 1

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

    eval_env = DummyVecEnv([lambda: make_eval_env()])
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
        n_steps         = _ep_n_steps,
        batch_size      = _ep_batch_size,
        n_epochs        = N_EPOCHS,
        learning_rate   = LEARNING_RATE,
        clip_range      = CLIP_RANGE,
        gamma           = GAMMA,
        gae_lambda      = GAE_LAMBDA,
        ent_coef        = ENT_COEF,
        vf_coef         = VF_COEF,
        max_grad_norm   = MAX_GRAD_NORM,
        verbose         = 1,          # 保留 PPO 自带迭代表格（ep_len_mean / ep_rew_mean 等）
        tensorboard_log = LOG_DIR,
        # pi/vf 分离网络：给 Critic 更大容量以改善 explained_variance
        policy_kwargs   = dict(
            net_arch=dict(pi=[128, 128], vf=[256, 256, 256])
        ),
    )
    print(f"  N_STEPS={_ep_n_steps}  BATCH_SIZE={_ep_batch_size}  (rollout=1 episode)")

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
    progress_callback = TrainingProgressCallback(print_freq=1, verbose=0, logger=exp_logger)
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
