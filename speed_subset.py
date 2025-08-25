#!/usr/bin/env python3
"""
合并脚本功能：
1. 统计经过处理后的数据中的速度分布情况
2. 按速度区间划分数据：0<=v<5, 5<=v<10, 10<=v<=15, 15<v
3. 将处理后的.pt文件和对应的原始.csv文件分别复制到相应目录
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import shutil
import glob

def main():
    # 设置数据目录路径
    processed_dir = "../data_forecasting/train/processed"
    source_csv_dir = "../data_forecasting/train/data"
    
    # 检查目录是否存在
    if not os.path.exists(processed_dir):
        print(f"Directory '{processed_dir}' does not exist")
        exit()
    
    if not os.path.exists(source_csv_dir):
        print(f"Directory '{source_csv_dir}' does not exist")
        exit()
    
    # 获取所有.pt文件
    pt_files = list(Path(processed_dir).glob("*.pt"))
    print(f"Found {len(pt_files)} scene files")
    
    if len(pt_files) == 0:
        print("No .pt files found")
        exit()
    
    # 定义速度区间
    speed_ranges = [
        (0, 5, "0_5"),      # 0 <= v < 5
        (5, 10, "5_10"),    # 5 <= v < 10
        (10, 15, "10_15"),  # 10 <= v <= 15
        (15, float('inf'), "15_inf")  # 15 < v
    ]
    
    agent_velocities = []
    speed_subset_files = {range_name: [] for _, _, range_name in speed_ranges}
    
    print("Processing scene files...")
    
    # 处理每个文件
    for pt_file in tqdm(pt_files):
        try:
            data = torch.load(pt_file, map_location='cpu')
            
            if not hasattr(data, 'agent_index') or not hasattr(data, 'velocities'):
                continue
            
            agent_index = data.agent_index
            velocities = data.velocities
            
            if agent_index < 0 or agent_index >= len(velocities):
                continue
            
            agent_velocity = velocities[agent_index].item()
            
            if not np.isnan(agent_velocity) and not np.isinf(agent_velocity):
                agent_velocities.append(agent_velocity)
                
                # 根据速度区间分类文件
                for min_speed, max_speed, range_name in speed_ranges:
                    if min_speed <= agent_velocity < max_speed or (max_speed == float('inf') and agent_velocity > min_speed):
                        speed_subset_files[range_name].append((pt_file, agent_velocity))
                        break
                    
        except Exception as e:
            print(f"Error processing {pt_file.name}: {e}")
            continue
    
    # 转换为numpy数组
    agent_velocities = np.array(agent_velocities)
    
    # 打印统计信息
    print(f"\nAgent velocity statistics:")
    print(f"- Sample count: {len(agent_velocities)}")
    print(f"- Mean velocity: {np.mean(agent_velocities):.3f} m/s")
    print(f"- Median velocity: {np.median(agent_velocities):.3f} m/s")
    print(f"- Min velocity: {np.min(agent_velocities):.3f} m/s")
    print(f"- Max velocity: {np.max(agent_velocities):.3f} m/s")
    
    # 统计各速度区间的场景数量
    print(f"\nSpeed range statistics:")
    for min_speed, max_speed, range_name in speed_ranges:
        count = len(speed_subset_files[range_name])
        percentage = (count / len(agent_velocities)) * 100 if len(agent_velocities) > 0 else 0
        
        if max_speed == float('inf'):
            range_desc = f"≥ {min_speed} m/s"
        else:
            range_desc = f"{min_speed} - {max_speed} m/s"
        print(f"- {range_desc}: {count} scenes ({percentage:.1f}%)")
    
    # 创建速度子集并复制文件
    print(f"\nCreating speed-based subsets...")
    
    total_copied_pt = 0
    total_copied_csv = 0
    
    for min_speed, max_speed, range_name in speed_ranges:
        subset_files = speed_subset_files[range_name]
        
        if len(subset_files) == 0:
            print(f"No files in range {range_name}, skipping...")
            continue
        
        print(f"\nProcessing speed range {range_name} ({len(subset_files)} files)...")
        
        # 创建目录
        processed_subset_dir = Path(f"low_speed/v_{range_name}/train/processed")
        csv_subset_dir = Path(f"low_speed/v_{range_name}/train/data")
        processed_subset_dir.mkdir(parents=True, exist_ok=True)
        csv_subset_dir.mkdir(parents=True, exist_ok=True)
        
        # 复制.pt文件和对应的.csv文件
        copied_pt_count = 0
        copied_csv_count = 0
        missing_csv_count = 0
        
        for pt_file, velocity in tqdm(subset_files, desc=f"Copying {range_name} files"):
            filename_stem = pt_file.stem
            
            # 复制.pt文件
            try:
                target_pt_file = processed_subset_dir / pt_file.name
                shutil.copy2(pt_file, target_pt_file)
                copied_pt_count += 1
            except Exception as e:
                print(f"Error copying PT file {pt_file.name}: {e}")
                continue
            
            # 复制对应的.csv文件
            source_csv_file = Path(source_csv_dir) / f"{filename_stem}.csv"
            target_csv_file = csv_subset_dir / f"{filename_stem}.csv"
            
            if source_csv_file.exists():
                try:
                    shutil.copy2(source_csv_file, target_csv_file)
                    copied_csv_count += 1
                except Exception as e:
                    print(f"Error copying CSV file {filename_stem}.csv: {e}")
            else:
                missing_csv_count += 1
        
        print(f"  ✓ Copied {copied_pt_count} PT files to {processed_subset_dir}")
        print(f"  ✓ Copied {copied_csv_count} CSV files to {csv_subset_dir}")
        if missing_csv_count > 0:
            print(f"  ⚠ Missing {missing_csv_count} CSV files")
        
        total_copied_pt += copied_pt_count
        total_copied_csv += copied_csv_count
    
    print(f"\nTotal files copied:")
    print(f"- PT files: {total_copied_pt}")
    print(f"- CSV files: {total_copied_csv}")
    
    # 绘制图表
    print("\nPlotting velocity distribution...")
    
    # 1. 绘制并保存直方图
    fig1, ax1 = plt.subplots(1, 1, figsize=(10, 6))
    n_bins = min(50, int(np.sqrt(len(agent_velocities))))
    ax1.hist(agent_velocities, bins=n_bins, alpha=0.7, color='skyblue', edgecolor='black', linewidth=0.5)
    ax1.set_xlabel('Velocity (m/s)')
    ax1.set_ylabel('Number of Scenes')
    ax1.set_title('Agent Velocity Distribution Histogram')
    ax1.grid(True, alpha=0.3)
    
    # 添加统计线
    ax1.axvline(np.mean(agent_velocities), color='red', linestyle='--', 
                label=f'Mean: {np.mean(agent_velocities):.2f} m/s')
    ax1.axvline(np.median(agent_velocities), color='green', linestyle='--', 
                label=f'Median: {np.median(agent_velocities):.2f} m/s')
    
    # 添加区间分割线
    ax1.axvline(5.0, color='purple', linestyle=':', alpha=0.7, label='5 m/s')
    ax1.axvline(10.0, color='orange', linestyle=':', alpha=0.7, label='10 m/s')
    ax1.axvline(15.0, color='brown', linestyle=':', alpha=0.7, label='15 m/s')
    ax1.legend()
    
    plt.tight_layout()
    plt.savefig("agent_velocity_histogram.png", dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
    # 2. 绘制并保存区间分布图（更新版本）
    fig2, ax2 = plt.subplots(1, 1, figsize=(12, 6))
    
    # 使用新的速度区间
    range_labels = []
    range_counts = []
    range_colors = ['red', 'orange', 'lightgreen', 'lightblue']
    
    for i, (min_speed, max_speed, range_name) in enumerate(speed_ranges):
        if max_speed == float('inf'):
            label = f'{min_speed}+'
            count = np.sum(agent_velocities > min_speed)
        else:
            label = f'{min_speed}-{max_speed}'
            count = np.sum((agent_velocities >= min_speed) & (agent_velocities < max_speed))
        
        range_labels.append(label)
        range_counts.append(count)
    
    bars = ax2.bar(range_labels, range_counts, alpha=0.7, color=range_colors, 
                   edgecolor='black', linewidth=0.5)
    ax2.set_xlabel('Velocity Range (m/s)')
    ax2.set_ylabel('Number of Scenes')
    ax2.set_title('Agent Velocity Range Distribution (New Segmentation)')
    ax2.grid(True, alpha=0.3)
    
    # 添加数值标签
    for bar, count in zip(bars, range_counts):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + max(range_counts)*0.01,
                f'{count}', ha='center', va='bottom')
    
    # 添加统计信息
    info_text = "Speed range subsets created:\n"
    for i, (_, _, range_name) in enumerate(speed_ranges):
        info_text += f"v_{range_name}: {range_counts[i]} files\n"
    
    ax2.text(0.02, 0.98, info_text.strip(), 
             transform=ax2.transAxes, verticalalignment='top', 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig("agent_velocity_range_distribution_new.png", dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
    # 3. 创建原有的区间分布图（保持兼容性）
    fig3, ax3 = plt.subplots(1, 1, figsize=(10, 6))
    speed_ranges_old = [0, 2, 5, 10, 15, 20, 25, np.inf]
    speed_labels_old = ['0-2', '2-5', '5-10', '10-15', '15-20', '20-25', '25+']
    
    range_counts_old = []
    for i in range(len(speed_ranges_old)-1):
        if speed_ranges_old[i+1] == np.inf:
            count = np.sum(agent_velocities >= speed_ranges_old[i])
        else:
            count = np.sum((agent_velocities >= speed_ranges_old[i]) & (agent_velocities < speed_ranges_old[i+1]))
        range_counts_old.append(count)
    
    colors_old = ['red', 'orange', 'yellow', 'lightgreen', 'lightblue', 'lightcoral', 'lightgray']
    bars_old = ax3.bar(speed_labels_old, range_counts_old, alpha=0.7, color=colors_old, 
                       edgecolor='black', linewidth=0.5)
    ax3.set_xlabel('Velocity Range (m/s)')
    ax3.set_ylabel('Number of Scenes')
    ax3.set_title('Agent Velocity Range Distribution (Original)')
    ax3.grid(True, alpha=0.3)
    
    # 添加数值标签
    for bar, count in zip(bars_old, range_counts_old):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + max(range_counts_old)*0.01,
                f'{count}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig("agent_velocity_range_distribution_original.png", dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
    print(f"\nAnalysis completed!")
    print(f"- Histogram saved to: agent_velocity_histogram.png")
    print(f"- New range distribution saved to: agent_velocity_range_distribution_new.png")
    print(f"- Original range distribution saved to: agent_velocity_range_distribution_original.png")
    print(f"- Speed-based subsets created in: ./low_speed/v_*/")

if __name__ == "__main__":
    main()