import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import numpy as np
from typing import List, Dict
from Model import Solution, Satellite, TaskType

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def plot_satellite_schedules(solution: Solution, satellites: List[Satellite], 
                            plan_duration: float = 86400, save_path: str = None):
    """
    绘制12个卫星的时间窗口占用情况图
    
    参数:
        solution: 优化后的解
        satellites: 卫星列表
        plan_duration: 规划周期（秒）
        save_path: 保存路径，如果为None则显示图像
    """
    num_satellites = len(satellites)
    
    # 创建颜色映射
    colors = {
        TaskType.SEEK: '#FF6B6B',      # 红色 - 搜索
        TaskType.IDENTIFY: '#4ECDC4',  # 青色 - 识别
        TaskType.TRACK: '#95E1D3'      # 浅绿 - 跟踪
    }
    
    # 创建图形，每个卫星一个子图
    fig, axes = plt.subplots(num_satellites, 1, figsize=(16, num_satellites * 1.2), 
                             sharex=True, constrained_layout=True)
    
    # 如果只有一个卫星，axes不是数组
    if num_satellites == 1:
        axes = [axes]
    
    # 为每个卫星绘制时间线
    for sat_idx, sat in enumerate(satellites):
        ax = axes[sat_idx]
        
        # 获取该卫星的所有调度任务
        if sat.sat_id in solution.satellite_schedules:
            tasks = solution.satellite_schedules[sat.sat_id]
            
            # 按船舶ID分组任务（用于y轴）
            ship_ids = sorted(set(task.demand_task.ship_id for task in tasks))
            ship_to_y = {ship_id: i for i, ship_id in enumerate(ship_ids)}
            
            # 绘制每个任务
            for task in tasks:
                ship_id = task.demand_task.ship_id
                y_pos = ship_to_y[ship_id]
                
                # 计算任务持续时间
                duration = task.end_time - task.start_time
                
                # 绘制条形
                color = colors[task.demand_task.task_type]
                rect = mpatches.Rectangle(
                    (task.start_time, y_pos - 0.4),
                    duration,
                    0.8,
                    facecolor=color,
                    edgecolor='black',
                    linewidth=0.5,
                    alpha=0.8
                )
                ax.add_patch(rect)
            
            # 设置y轴
            if ship_ids:
                ax.set_ylim(-0.5, len(ship_ids) - 0.5)
                ax.set_yticks(range(len(ship_ids)))
                ax.set_yticklabels([f'船{sid}' for sid in ship_ids], fontsize=7)
            else:
                ax.set_ylim(-0.5, 0.5)
                ax.set_yticks([])
        else:
            # 该卫星没有任务
            ax.set_ylim(-0.5, 0.5)
            ax.set_yticks([])
            ax.text(plan_duration / 2, 0, '无调度任务', 
                   ha='center', va='center', fontsize=10, color='gray')
        
        # 设置标题和标签
        task_count = len(solution.satellite_schedules.get(sat.sat_id, []))
        ax.set_ylabel(f'卫星{sat.sat_id}\n({task_count}任务)', 
                     fontsize=10, fontweight='bold')
        ax.grid(True, axis='x', alpha=0.3, linestyle='--')
        ax.set_xlim(0, plan_duration)
    
    # 设置最后一个子图的x轴标签
    axes[-1].set_xlabel('时间 (秒)', fontsize=12, fontweight='bold')
    
    # 创建图例
    legend_elements = [
        mpatches.Patch(facecolor=colors[TaskType.SEEK], edgecolor='black', 
                      label='搜索 (SEEK)', alpha=0.8),
        mpatches.Patch(facecolor=colors[TaskType.IDENTIFY], edgecolor='black', 
                      label='识别 (IDENTIFY)', alpha=0.8),
        mpatches.Patch(facecolor=colors[TaskType.TRACK], edgecolor='black', 
                      label='跟踪 (TRACK)', alpha=0.8)
    ]
    fig.legend(handles=legend_elements, loc='upper center', 
              bbox_to_anchor=(0.5, 0.99), ncol=3, fontsize=11, 
              frameon=True, fancybox=True, shadow=True)
    
    # 设置总标题
    total_tasks = sum(len(tasks) for tasks in solution.satellite_schedules.values())
    fig.suptitle(f'卫星时间窗口占用情况\n总收益: {solution.total_profit:.2f} | 总任务数: {total_tasks}', 
                fontsize=14, fontweight='bold', y=0.995)
    
    # 保存或显示
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存至: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_satellite_utilization(solution: Solution, satellites: List[Satellite], 
                               plan_duration: float = 86400, save_path: str = None):
    """
    绘制卫星利用率统计图
    
    参数:
        solution: 优化后的解
        satellites: 卫星列表
        plan_duration: 规划周期（秒）
        save_path: 保存路径
    """
    sat_ids = []
    task_counts = []
    total_times = []
    
    for sat in satellites:
        sat_ids.append(f'卫星{sat.sat_id}')
        
        if sat.sat_id in solution.satellite_schedules:
            tasks = solution.satellite_schedules[sat.sat_id]
            task_counts.append(len(tasks))
            total_time = sum(task.end_time - task.start_time for task in tasks)
            total_times.append(total_time / 3600)  # 转换为小时
        else:
            task_counts.append(0)
            total_times.append(0)
    
    # 创建图形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 任务数量柱状图
    bars1 = ax1.bar(range(len(sat_ids)), task_counts, color='steelblue', alpha=0.7)
    ax1.set_xlabel('卫星', fontsize=12, fontweight='bold')
    ax1.set_ylabel('任务数量', fontsize=12, fontweight='bold')
    ax1.set_title('各卫星调度任务数量', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(len(sat_ids)))
    ax1.set_xticklabels(sat_ids, rotation=45, ha='right')
    ax1.grid(True, axis='y', alpha=0.3)
    
    # 在柱子上添加数值标签
    for i, bar in enumerate(bars1):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=9)
    
    # 占用时间柱状图
    bars2 = ax2.bar(range(len(sat_ids)), total_times, color='coral', alpha=0.7)
    ax2.set_xlabel('卫星', fontsize=12, fontweight='bold')
    ax2.set_ylabel('总占用时间 (小时)', fontsize=12, fontweight='bold')
    ax2.set_title('各卫星总占用时间', fontsize=14, fontweight='bold')
    ax2.set_xticks(range(len(sat_ids)))
    ax2.set_xticklabels(sat_ids, rotation=45, ha='right')
    ax2.grid(True, axis='y', alpha=0.3)
    
    # 在柱子上添加数值标签
    for i, bar in enumerate(bars2):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}h',
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    # 保存或显示
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"统计图已保存至: {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_solution(solution: Solution, satellites: List[Satellite], 
                       plan_duration: float = 86400, output_dir: str = None):
    """
    完整的解决方案可视化（包含时间线图和统计图）
    
    参数:
        solution: 优化后的解
        satellites: 卫星列表
        plan_duration: 规划周期（秒）
        output_dir: 输出目录，如果为None则显示图像
    """
    if output_dir:
        import os
        os.makedirs(output_dir, exist_ok=True)
        schedule_path = os.path.join(output_dir, 'satellite_schedules.png')
        util_path = os.path.join(output_dir, 'satellite_utilization.png')
    else:
        schedule_path = None
        util_path = None
    
    # 绘制时间线图
    plot_satellite_schedules(solution, satellites, plan_duration, schedule_path)
    
    # 绘制统计图
    plot_satellite_utilization(solution, satellites, plan_duration, util_path)
    
    print("\n可视化完成！")
