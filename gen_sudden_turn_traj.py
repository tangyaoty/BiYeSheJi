"""
gen_sudden_turn_traj.py
=======================
读取 ShipTraj.csv（100艘船、24h、步长300s 的轨迹），
在 t=43200s（12h）时刻让每艘船随机转向 0~90°（左转或右转随机），
转向后保持原速、匀速直线运动，重新积分后续轨迹。

输出：同目录下 ShipTraj_SuddenTurn.csv，格式与原文件完全相同。
"""

from __future__ import annotations

import math
import random
import os
import csv

import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# 参数
# ──────────────────────────────────────────────────────────────────────────────
INPUT_CSV  = r"D:\desktop\data\全球\100艘船的航迹\ShipTraj.csv"
OUTPUT_CSV = r"D:\desktop\data\全球\100艘船的航迹\ShipTraj_SuddenTurn.csv"

TURN_TIME  = 43200   # 转向发生的时刻（秒），12h
STEP       = 300     # 时间步长（秒）
SEED       = 42      # 随机种子，保证可复现

# ──────────────────────────────────────────────────────────────────────────────
# 地理辅助函数（基于 WGS-84 球面近似）
# ──────────────────────────────────────────────────────────────────────────────
R_EARTH = 6371000.0  # 地球半径（米）

def bearing_deg(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """计算从点1到点2的初始方位角（度，正北=0，顺时针）。"""
    lat1r, lat2r = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    x = math.sin(dlon) * math.cos(lat2r)
    y = math.cos(lat1r) * math.sin(lat2r) - math.sin(lat1r) * math.cos(lat2r) * math.cos(dlon)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def speed_ms(lon1: float, lat1: float, lon2: float, lat2: float, dt: float) -> float:
    """用 Haversine 公式计算两点间的速度（m/s）。"""
    lat1r, lat2r = math.radians(lat1), math.radians(lat2)
    dlatr = math.radians(lat2 - lat1)
    dlonr = math.radians(lon2 - lon1)
    a = math.sin(dlatr / 2) ** 2 + math.cos(lat1r) * math.cos(lat2r) * math.sin(dlonr / 2) ** 2
    dist = 2 * R_EARTH * math.asin(math.sqrt(a))
    return dist / dt


def move_point(lon: float, lat: float, bearing_deg_val: float, dist_m: float):
    """
    从 (lon, lat) 出发，沿方位角 bearing_deg_val（度）移动 dist_m 米，
    返回新的 (lon, lat)。
    """
    d = dist_m / R_EARTH  # 角距离（弧度）
    latr = math.radians(lat)
    lonr = math.radians(lon)
    br   = math.radians(bearing_deg_val)

    lat2r = math.asin(
        math.sin(latr) * math.cos(d) +
        math.cos(latr) * math.sin(d) * math.cos(br)
    )
    lon2r = lonr + math.atan2(
        math.sin(br) * math.sin(d) * math.cos(latr),
        math.cos(d) - math.sin(latr) * math.sin(lat2r)
    )
    return math.degrees(lon2r), math.degrees(lat2r)


# ──────────────────────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    random.seed(SEED)

    # ── 读取原始数据 ──
    print(f"[INFO] 读取 {INPUT_CSV} ...")
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows   = list(reader)

    # 解析表头，找到各船的列索引
    # 表头格式：Time, Ship201_Lon, Ship201_Lat, Ship202_Lon, Ship202_Lat, ...
    ship_ids = []
    ship_col = {}  # ship_id -> (lon_col_idx, lat_col_idx)
    for i in range(1, len(header), 2):
        col_name = header[i]  # e.g. "Ship201_Lon"
        sid = col_name.split("_")[0]  # "Ship201"
        if sid not in ship_col:
            ship_ids.append(sid)
            ship_col[sid] = (i, i + 1)

    n_ships = len(ship_ids)
    n_rows  = len(rows)
    print(f"[INFO] 共 {n_ships} 艘船，{n_rows} 个时间步")

    # 解析时间列
    times = [int(r[0]) for r in rows]
    turn_row = None
    for idx, t in enumerate(times):
        if t == TURN_TIME:
            turn_row = idx
            break
    if turn_row is None:
        raise ValueError(f"在数据中找不到转向时刻 t={TURN_TIME}")
    print(f"[INFO] 转向时刻 t={TURN_TIME}s 对应行索引 {turn_row}")

    # ── 将原始数据加载为浮点数组 ──
    # data[row][col]  col=0 为 Time，后续为 lon/lat 交替
    data = []
    for r in rows:
        data.append([float(v) for v in r])
    data = np.array(data)  # shape: (n_rows, 1 + 2*n_ships)

    # ── 对每艘船随机生成转向角并重新积分 ──
    print("[INFO] 为每艘船生成随机转向 ...")
    for sid in ship_ids:
        lon_col, lat_col = ship_col[sid]

        # 转向前最后两个时间步的经纬度，用来估算方位角和速度
        # 取 turn_row 及 turn_row-1 两行
        if turn_row < 1:
            raise ValueError("转向行索引不足以计算前置方位角")

        lon_prev = data[turn_row - 1, lon_col]
        lat_prev = data[turn_row - 1, lat_col]
        lon_cur  = data[turn_row,     lon_col]
        lat_cur  = data[turn_row,     lat_col]

        # 原始方位角 & 速度
        orig_bearing = bearing_deg(lon_prev, lat_prev, lon_cur, lat_cur)
        orig_speed   = speed_ms(lon_prev, lat_prev, lon_cur, lat_cur, STEP)

        # 随机转向：45~90° 随机（保证转向幅度足够明显），左转或右转随机
        delta = random.uniform(45, 90)
        direction = random.choice([-1, 1])  # -1=左转, +1=右转
        new_bearing = (orig_bearing + direction * delta) % 360

        # 每步移动距离（保持速度不变）
        dist_per_step = orig_speed * STEP

        # 从 turn_row+1 开始重新积分
        for row in range(turn_row + 1, n_rows):
            prev_lon = data[row - 1, lon_col]
            prev_lat = data[row - 1, lat_col]
            new_lon, new_lat = move_point(prev_lon, prev_lat, new_bearing, dist_per_step)
            data[row, lon_col] = new_lon
            data[row, lat_col] = new_lat

    # ── 写出结果 ──
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    print(f"[INFO] 写出到 {OUTPUT_CSV} ...")
    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row_idx in range(n_rows):
            row_out = [int(data[row_idx, 0])]  # Time 列保持整数
            for col in range(1, data.shape[1]):
                # 保留4位小数，保证转向后的轨迹变化清晰可见
                row_out.append(round(data[row_idx, col], 4))
            writer.writerow(row_out)

    print(f"[INFO] 完成！共写出 {n_rows} 行（含表头 1 行）。")


if __name__ == "__main__":
    main()
