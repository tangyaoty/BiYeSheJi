"""
drl_logger.py — 实验数据记录器，将训练过程数据保存为 CSV 格式

保存路径: D:\\desktop\\data\\输出\\{exp_name}\\
文件:
  - {exp_name}_config.json       实验配置元数据
  - {exp_name}_episode.csv       每个 episode 的训练数据（一行一个 episode）
  - {exp_name}_horizon.csv       每个时域 step 的数据（更细粒度，一行一个时域）

用法示例
--------
    from drl_logger import ExperimentLogger, make_exp_name
    import drl_train  # 读超参

    config = {
        "iters_per_horizon": drl_train.MAX_ITER_PER_EP,
        "horizon_len":       10800,
        ...
    }
    logger = ExperimentLogger(make_exp_name(config), config)
    # 在 callback 中：
    logger.log_episode({...})
    logger.log_horizon({...})
    # 训练结束：
    logger.close()
"""

import os
import csv
import json
import time
from typing import Any, Dict, List, Optional

OUTPUT_BASE = r"D:\desktop\data\输出"


# ──────────────────────────────────────────────────────────────
def make_exp_name(config: Dict[str, Any]) -> str:
    """
    根据关键配置自动生成实验名称，格式：
      iters{N}_hor{H}_lr{LR}_gamma{G}_{timestamp}
    方便后续按名称区分不同参数组合的实验结果。
    """
    iters = config.get("iters_per_horizon", "?")
    hor   = int(config.get("horizon_len",       10800)) // 3600   # 转为小时
    lr    = config.get("learning_rate",   "?")
    gamma = config.get("gamma",           "?")
    ts    = time.strftime("%m%d_%H%M")
    return f"iters{iters}_hor{hor}h_lr{lr}_gamma{gamma}_{ts}"


# ──────────────────────────────────────────────────────────────
class ExperimentLogger:
    """
    统一管理一次训练实验的所有数据写入。

    Parameters
    ----------
    exp_name : str
        实验名称，建议用 make_exp_name() 自动生成。
    config : dict
        实验配置字典，会写入 {exp_name}_config.json 供后续复现。
    """

    # episode CSV 列顺序（便于后续画图时索引稳定）
    EPISODE_FIELDS = [
        "episode_idx",
        "total_timesteps",
        "scene_name",
        "seed",
        # 时域收益（单个 episode / 1h 执行窗口）
        "committed_profit",       # 本时域已提交收益
        "raw_profit",
        "bonus",
        "ship_bonus_count",
        "sat_full_cover_count",
        # 天级别累积收益（每 24 个 episode = 1 天）
        "day_idx",                # 当前是第几天（1-based）
        "day_ep_in_day",          # 天内第几个时域（1-24）
        "day_accum_profit",       # 本天已累积收益（当前 ep 为止）
        "day_total_profit",       # 本天全天总收益（仅第 24 个 ep 填入）
        # 任务完成情况
        "committed_task_count",
        "seek_count",
        "identify_count",
        "track_count",
        # 负载均衡
        "load_std",
        # PPO 视角
        "ep_reward",
        "avg_entropy",
        "avg_value",
        # 算子选择（9 个）
        "action_0", "action_1", "action_2",
        "action_3", "action_4", "action_5",
        "action_6", "action_7", "action_8",
        # 耗时
        "elapsed_s",
    ]

    # horizon CSV 列顺序
    HORIZON_FIELDS = [
        "episode_idx",
        "horizon_idx",            # 第几个时域（0-based）
        "t_current_s",            # 时域起始秒
        "scene_name",
        # 收益
        "horizon_start_profit",
        "horizon_best_profit",
        "horizon_gain",           # (best - start) / start
        "horizon_reward",         # 该时域产生的奖励
        # 负载
        "load_std",
        # 档案
        "archive_size",
        # 算子选择（本时域内各算子被选次数，9 个）
        "hor_action_0", "hor_action_1", "hor_action_2",
        "hor_action_3", "hor_action_4", "hor_action_5",
        "hor_action_6", "hor_action_7", "hor_action_8",
        # 值函数（本时域各步采样均值）
        "avg_value",
        # 改进速率曲线：每 50 次迭代的最优收益（JSON 列表字符串）
        "intermediate_profits",
    ]

    # value 采样 CSV 列顺序（step 级，用于价值分布图）
    VALUE_SAMPLE_FIELDS = [
        "global_step",      # 训练总步数
        "episode_idx",
        "horizon_idx",
        "step_in_horizon",  # 当前时域内第几步
        "value",            # 值函数原始输出（未归一化）
        "entropy",          # 当步策略熵估计（-log_prob）
        "action",           # 本步选择的算子索引
        "scene_name",
    ]

    def __init__(self, exp_name: str, config: Dict[str, Any],
                 output_base: Optional[str] = None):
        self.exp_name = exp_name
        self.exp_dir  = os.path.join(output_base or OUTPUT_BASE, exp_name)
        os.makedirs(self.exp_dir, exist_ok=True)

        # ── 保存配置 ──────────────────────────────────────────
        config_path = os.path.join(self.exp_dir, f"{exp_name}_config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

        # ── 初始化 episode CSV ────────────────────────────────
        self._ep_path = os.path.join(self.exp_dir, f"{exp_name}_episode.csv")
        self._ep_file = open(self._ep_path, "w", newline="", encoding="utf-8")
        self._ep_writer = csv.DictWriter(self._ep_file,
                                         fieldnames=self.EPISODE_FIELDS,
                                         extrasaction="ignore")
        self._ep_writer.writeheader()

        # ── 初始化 horizon CSV ────────────────────────────────
        self._hor_path = os.path.join(self.exp_dir, f"{exp_name}_horizon.csv")
        self._hor_file = open(self._hor_path, "w", newline="", encoding="utf-8")
        self._hor_writer = csv.DictWriter(self._hor_file,
                                          fieldnames=self.HORIZON_FIELDS,
                                          extrasaction="ignore")
        self._hor_writer.writeheader()

        # ── 初始化 value_samples CSV ────────────────────────────
        self._val_path = os.path.join(self.exp_dir, f"{exp_name}_value_samples.csv")
        self._val_file = open(self._val_path, "w", newline="", encoding="utf-8")
        self._val_writer = csv.DictWriter(self._val_file,
                                          fieldnames=self.VALUE_SAMPLE_FIELDS,
                                          extrasaction="ignore")
        self._val_writer.writeheader()

        print(f"[ExperimentLogger] 实验目录: {self.exp_dir}")
        print(f"  episode CSV      : {self._ep_path}")
        print(f"  horizon CSV      : {self._hor_path}")
        print(f"  value_samples CSV: {self._val_path}")

    # ── 写入接口 ──────────────────────────────────────────────
    def log_episode(self, data: Dict[str, Any]) -> None:
        """写入一行 episode 级别数据，缺失字段自动填 '' 。"""
        row = {f: data.get(f, "") for f in self.EPISODE_FIELDS}
        self._ep_writer.writerow(row)
        self._ep_file.flush()

    def log_horizon(self, data: Dict[str, Any]) -> None:
        """写入一行时域级别数据，缺失字段自动填 '' 。"""
        row = {f: data.get(f, "") for f in self.HORIZON_FIELDS}
        self._hor_writer.writerow(row)
        self._hor_file.flush()

    def log_value_sample(self, data: Dict[str, Any]) -> None:
        """write one step-level value sample row."""
        row = {f: data.get(f, "") for f in self.VALUE_SAMPLE_FIELDS}
        self._val_writer.writerow(row)
        # 不在此 flush，由调用方按需批量 flush

    def flush_value_samples(self) -> None:
        """flush value_samples 缓冲（建议每个 episode 结束时调用一次）。"""
        self._val_file.flush()

    def close(self) -> None:
        self._ep_file.close()
        self._hor_file.close()
        self._val_file.close()
        print(f"[ExperimentLogger] 已关闭，数据保存于: {self.exp_dir}")
