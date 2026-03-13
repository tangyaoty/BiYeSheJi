# 卫星时间窗口占用可视化功能说明

## 功能概述
为您的卫星调度项目添加了可视化功能，可以直观展示12个卫星的时间窗口占用情况。

## 生成的图表
1. **satellite_schedules.png** - 卫星时间线图
   - 横坐标：时间（秒）
   - 纵坐标：海上目标（船舶）
   - 每个卫星一个子图，显示其所有调度任务
   - 不同颜色表示不同任务类型：
     * 红色：搜索（SEEK）
     * 青色：识别（IDENTIFY）
     * 浅绿色：跟踪（TRACK）

2. **satellite_utilization.png** - 卫星利用率统计图
   - 左图：各卫星调度任务数量
   - 右图：各卫星总占用时间

## 使用方法

### 方法1：测试可视化（推荐用于快速测试）
```powershell
# 1. 安装依赖（如果还没安装）
python install_requirements.py

# 2. 运行测试脚本
python test_visualization.py
```

### 方法2：在完整优化流程中使用
直接运行Main.py，优化完成后会自动生成可视化图表：
```powershell
python Main.py
```

### 方法3：独立使用可视化函数
```python
from visualization import visualize_solution

# 在您的代码中调用
visualize_solution(
    solution=best_solution,      # Solution对象
    satellites=satellites,        # 卫星列表
    plan_duration=86400,         # 规划周期（秒）
    output_dir="results"         # 输出目录（可选，None则显示）
)
```

## 输出文件位置
默认保存在：`D:\desktop\毕设\pythonProject\Sea\results\`

## 可视化函数说明

### visualize_solution()
完整可视化（推荐使用）
- 生成时间线图和统计图

### plot_satellite_schedules()
仅生成时间线图
```python
from visualization import plot_satellite_schedules

plot_satellite_schedules(
    solution=solution,
    satellites=satellites,
    plan_duration=86400,
    save_path="my_schedule.png"  # None则显示不保存
)
```

### plot_satellite_utilization()
仅生成统计图
```python
from visualization import plot_satellite_utilization

plot_satellite_utilization(
    solution=solution,
    satellites=satellites,
    plan_duration=86400,
    save_path="my_stats.png"
)
```

## 注意事项
1. 需要安装 matplotlib 和 numpy 包
2. 中文显示使用黑体（SimHei），如果显示异常请安装中文字体
3. 图片默认为300dpi高分辨率，适合论文使用
4. 如果卫星没有调度任何任务，会显示"无调度任务"

## 自定义配置
可以在 visualization.py 中修改：
- 图形尺寸：`figsize=(16, num_satellites * 1.2)`
- 颜色方案：`colors` 字典
- 分辨率：`dpi=300`
- 字体大小：各处的 `fontsize` 参数

## 常见问题

**Q: 提示找不到模块？**
A: 运行 `python install_requirements.py` 安装依赖

**Q: 中文显示为方块？**
A: 修改 visualization.py 第8行的字体设置

**Q: 图片太大或太小？**
A: 修改 `figsize` 参数

**Q: 想要显示而不是保存？**
A: 将 `output_dir` 参数设为 `None`
