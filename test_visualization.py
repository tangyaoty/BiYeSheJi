"""
测试可视化功能的独立脚本
"""
import sys
sys.path.append(r"D:\desktop\毕设\pythonProject\Sea")

from Main import initial_solution
from visualization import visualize_solution

def test_visualization():
    """测试可视化功能"""
    print("=" * 70)
    print("测试卫星时间窗口占用可视化")
    print("=" * 70)
    
    # 参数设置
    csv_path = r"D:\desktop\data\全球\100艘船的航迹\ShipTraj.csv"
    num_ships = 100
    plan_duration = 86400  # 24小时
    num_satellites = 12
    
    print("\n正在生成初始解...")
    solution, satellites = initial_solution(
        csv_path=csv_path,
        num_ships=num_ships,
        plan_duration=plan_duration,
        num_satellites=num_satellites
    )
    
    print(f"\n初始解生成完成！")
    print(f"总收益: {solution.total_profit:.2f}")
    print(f"调度任务数: {sum(len(tasks) for tasks in solution.satellite_schedules.values())}")
    
    print("\n开始生成可视化图表...")
    visualize_solution(
        solution=solution,
        satellites=satellites,
        plan_duration=plan_duration,
        output_dir=r"D:\desktop\毕设\pythonProject\Sea\results"
    )
    
    print("\n✓ 可视化完成！请查看 results 文件夹中的图片。")

if __name__ == "__main__":
    test_visualization()
