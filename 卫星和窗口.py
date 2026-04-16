#-------------------------------处理数据，生成卫星和它的时间窗口-------------------------
import sys
sys.path.append(r"D:\desktop\毕设\pythonProject\Sea")
import pandas as pd
from typing import List, Tuple, Optional, Dict
import os
from Model import TimeWindow, Satellite


def parse_window_string(cell: str) -> Optional[Tuple[float, float]]:
    """
    解析单元格字符串，如 "(123.45 - 678.90)"，返回 (start, end)
    如果是 "(0.00 - 0.00)" 则返回 None
    """
    if pd.isna(cell) or not isinstance(cell, str):
        return None
    cell = cell.strip()
    if cell == "(0.00 - 0.00)":
        return None
    content = cell[1:-1]  # 去掉首尾括号
    parts = content.split(" - ")
    if len(parts) != 2:
        return None
    try:
        start = float(parts[0])
        end = float(parts[1])
        return start, end
    except ValueError:
        return None


def merge_segments(segments: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """
    将首尾相接（end == next_start）或重叠的小片段合并成大窗口。
    segments: [(start, end), ...] 无需预先排序
    返回合并后的列表，按 start 升序排列。
    """
    if not segments:
        return []
    sorted_segs = sorted(segments, key=lambda x: x[0])
    merged = [sorted_segs[0]]
    for cur_s, cur_e in sorted_segs[1:]:
        prev_s, prev_e = merged[-1]
        # 首尾相接或重叠则合并
        if cur_s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, cur_e))
        else:
            merged.append((cur_s, cur_e))
    return merged


def load_windows_from_csv(file_path: str, satellite_id: int) -> List[TimeWindow]:
    """
    从单个CSV文件读取所有可见时间窗，自动合并首尾相接的小片段，
    返回合并后的 TimeWindow 列表。
    文件格式：第一列为时间，后续列为各船窗口数据，列名为船名（如 Ship201）。
    """
    df = pd.read_csv(file_path, header=0)
    all_columns = df.columns.tolist()
    ship_columns = all_columns[1:]  # 跳过 Time 列

    # 先按 (ship_id) 收集所有原始片段
    raw: Dict[int, List[Tuple[float, float]]] = {}
    for col_idx, col_name in enumerate(ship_columns, start=0):  # ship_id 0-based
        ship_id = col_idx
        raw[ship_id] = []
        for _, row in df.iterrows():
            parsed = parse_window_string(row[col_name])
            if parsed is not None:
                raw[ship_id].append(parsed)

    # 合并后生成 TimeWindow 对象
    windows: List[TimeWindow] = []
    for ship_id, segs in raw.items():
        merged = merge_segments(segs)
        for start, end in merged:
            tw = TimeWindow(
                satellite_id=satellite_id,
                ship_id=ship_id,
                start_time=start,
                end_time=end,
                win_type="ACCESS"
            )
            windows.append(tw)
    return windows


def generate_satellites(num_sats: int = 12,
                        base_dir: str = r"D:\desktop\data\输出") -> List[Satellite]:
    """
    生成 num_sats 颗卫星，每颗卫星从对应的单一文件中读取可见窗口数据。
    文件命名规则：access_windows_SAT-{sat_index}.csv

    Parameters
    ----------
    num_sats : int
        卫星数量，默认 12。
    base_dir : str
        包含 access_windows_SAT-*.csv 文件的目录路径。
        默认使用全球场景目录；传入多场景目录下的某个场景子目录即可切换场景。
    """
    satellites = []

    for sat_index in range(1, num_sats + 1):
        sat_id = sat_index - 1  # 0-based sat_id
        win_file = os.path.join(base_dir, f"access_windows_SAT-{sat_index}.csv")

        windows = load_windows_from_csv(win_file, satellite_id=sat_id)

        sat = Satellite(
            sat_id=sat_id,
            windows=windows
        )
        satellites.append(sat)

    return satellites


if __name__ == "__main__":
    sats = generate_satellites(12)
    print(f"\n共生成 {len(sats)} 颗卫星")
    print("\n卫星1 的前6个窗口：")
    for tw in sats[0].windows[:6]:
        print(f"  卫星{tw.satellite_id}, 船{tw.ship_id}, 时间[{tw.start_time:.2f}-{tw.end_time:.2f}]")