# Copilot Instructions — BiYeSheJi（卫星任务规划 ALNS）

## 项目概述
本项目是一个基于 **自适应大邻域搜索（ALNS）** 的卫星对海上目标观测任务调度系统。
规划周期 86 400 s（24 h），12 颗卫星，约 100 艘船，三类任务（Seek / Identify / Track）。

## 核心模块
| 文件 | 职责 |
|---|---|
| `Model.py` | 数据模型：`TimeWindow`、`Satellite`、`Task`、`ScheduledTask`、`Solution`、`ConstraintChecker` |
| `算子.py` | ALNS 破坏 / 修复算子：`RandomDestroy`、`ProfitDestroy`、`TimeWindowDestroy`、`ShipClusterDestroy`、`GreedyProfitRepair`、`RegretRepair` |
| `船和任务.py` | 生成 `Ship` 对象与各类 `Task`（含依赖链和 `prev_track_task`） |
| `卫星和窗口.py` | 从 CSV 读取可见时间窗并构建 `Satellite` 列表 |
| `Main.py` | ALNS 主循环：破坏→修复→接受准则→权重更新 |
| `数据处理.py` | 数据预处理工具 |

## 关键约束（C 编号）
- **C1** 跟踪任务间隔窗口（±600 s 内）
- **C2** 单圈能耗：每 12 h 最多使用 4 h（14 400 s）
- **C3** 任务依赖：后继任务必须在前驱结束后才能开始
- **C5** 卫星任务互斥：同一卫星不允许时间重叠

## TimeWindow 占用管理
```python
window.occupied_intervals  # List[Tuple[float,float]]，已占用区间（升序）
window.is_available(s, e)  # 检查 [s,e) 是否全部空闲
window.occupy(s, e)        # 标记区间为已占用（插入成功后必须调用）
window.get_free_intervals(query_start, query_end)  # 返回查询范围内所有空闲区间
```

## 修复算子窗口搜索规范
**不要** 使用 `ConstraintChecker.filter_by_window_type` 的单点可行性判断作为唯一插入点。
**应** 按以下模式枚举空闲区间：
```python
candidate_windows = [w for w in windows
                     if w.ship_id == task.ship_id
                     and w.end_time > earliest
                     and w.start_time < latest + task.duration]
for window in candidate_windows:
    for free_s, free_e in window.get_free_intervals(earliest, latest + task.duration):
        if free_e - free_s < task.duration:
            continue
        cand_start = max(free_s, earliest)
        if cand_start + task.duration > free_e or cand_start > latest:
            continue
        # 通过 C5 / C2 检查后即可插入
```

## 插入后必须做的事
1. `window.occupy(start, end)` — 更新窗口占用状态
2. `satellite.add_scheduled_task(st)` — 更新卫星任务列表并使缓存失效
3. `solution.add_task(sat_id, st)` — 更新解

## 任务类型与窗口类型对应
- `TaskType.SEEK` ↔ `win_type="SEEK"` ↔ `sat.windows_seek`
- `TaskType.IDENTIFY` ↔ `win_type="IDENTIFY"` ↔ `sat.windows_identify`
- `TaskType.TRACK` ↔ `win_type="TRACK"` ↔ `sat.windows_track`

## 时间单位
全部使用**秒**（浮点）。`orbit_period_minutes` 字段命名有误导性，实际存储也是秒（43 200 s）。

## 数据文件路径
CSV 文件位于 `D:\desktop\data\data\`，命名规则：`sat{1-12}-{Seek|Ident|Track}Win.csv`
