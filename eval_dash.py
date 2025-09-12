# Copyright (c) 2022, Zikang Zhou. All rights reserved.
from argparse import ArgumentParser
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

import pytorch_lightning as pl
from torch_geometric.data import DataLoader

from datasets import ArgoverseV1Dataset
from models.hivt import HiVT
from metrics import ADE, FDE, MR

class DASHEvaluator:
    """DASH-HiVT 评估器，用于分析一致性和鲁棒性"""
    
    def __init__(self, model, dataloader, device=None):
        self.model = model
        self.dataloader = dataloader
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 初始化评估指标
        self.minADE = ADE().to(self.device)
        self.minFDE = FDE().to(self.device)
        self.minMR = MR().to(self.device)
        
    def evaluate_standard_metrics(self):
        """评估标准指标：minADE, minFDE, MR"""
        self.model.eval()
        self.model.to(self.device)
        
        # 重置指标
        self.minADE.reset()
        self.minFDE.reset()
        self.minMR.reset()
        
        all_ade = []
        all_fde = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.dataloader):
                batch = batch.to(self.device)
                
                # 修改：推理时直接使用forward，不使用forward_dash
                y_hat, pi = self.model(batch)  # 直接调用forward
                
                # 计算agent的指标
                if hasattr(batch, 'agent_index'):
                    y_hat_agent = y_hat[:, batch['agent_index'], :, :2]
                    y_agent = batch.y[batch['agent_index']]
                    
                    # 计算FDE并选择最佳模式
                    fde_agent = torch.norm(y_hat_agent[:, :, -1] - y_agent[:, -1], p=2, dim=-1)
                    best_mode_agent = fde_agent.argmin(dim=0)
                    y_hat_best_agent = y_hat_agent[best_mode_agent, torch.arange(len(batch['agent_index']))]
                    
                    # 更新指标
                    self.minADE.update(y_hat_best_agent, y_agent)
                    self.minFDE.update(y_hat_best_agent, y_agent)
                    self.minMR.update(y_hat_best_agent, y_agent)
                    
                    # 收集每个batch的ADE和FDE用于分析
                    batch_ade = torch.norm(y_hat_best_agent - y_agent, p=2, dim=-1).mean(dim=-1)
                    batch_fde = torch.norm(y_hat_best_agent[:, -1] - y_agent[:, -1], p=2, dim=-1)
                    all_ade.extend(batch_ade.cpu().numpy())
                    all_fde.extend(batch_fde.cpu().numpy())
        
        # 计算最终指标
        results = {
            'minADE': self.minADE.compute().item(),
            'minFDE': self.minFDE.compute().item(),
            'minMR': self.minMR.compute().item(),
            'all_ade': np.array(all_ade),
            'all_fde': np.array(all_fde),
            'ade_std': np.std(all_ade),
            'fde_std': np.std(all_fde)
        }
        
        return results
    
    def evaluate_consistency(self):
        """评估奇偶轨迹预测的一致性"""
        if not self.model.use_dash:
            print("Model is not using DASH, skipping consistency evaluation")
            return None
            
        self.model.eval()
        self.model.to(self.device)
        
        consistency_errors = []
        temporal_consistency = np.zeros(self.model.future_steps)
        count = 0
        
        with torch.no_grad():
            for batch in self.dataloader:
                batch = batch.to(self.device)
                
                # 获取DASH预测
                # 使用force_dash=True强制计算子轨迹
                y_hat_full, pi_full, y_hat_odd, pi_odd, y_hat_even, pi_even = self.model.forward_dash(batch, force_dash=True)
                
                if y_hat_odd is not None and y_hat_even is not None:
                    # 计算整体一致性误差
                    consistency_error = torch.norm(
                        y_hat_odd[:, :, :, :2] - y_hat_even[:, :, :, :2], 
                        p=2, dim=-1
                    ).mean().item()
                    consistency_errors.append(consistency_error)
                    
                    # 计算每个时间步的一致性
                    for t in range(self.model.future_steps):
                        temporal_error = torch.norm(
                            y_hat_odd[:, :, t, :2] - y_hat_even[:, :, t, :2],
                            p=2, dim=-1
                        ).mean().item()
                        temporal_consistency[t] += temporal_error
                    count += 1
        
        if count > 0:
            temporal_consistency /= count
        
        return {
            'mean_consistency': np.mean(consistency_errors) if consistency_errors else 0,
            'consistency_std': np.std(consistency_errors) if consistency_errors else 0,
            'temporal_consistency': temporal_consistency,
            'all_consistency_errors': consistency_errors
        }
    
    def evaluate_robustness(self, noise_levels=[0.1, 0.2, 0.3]):
        """评估模型对噪声的鲁棒性"""
        self.model.eval()
        self.model.to(self.device)
        
        robustness_results = {}
        
        for noise_level in noise_levels:
            self.minADE.reset()
            self.minFDE.reset()
            
            with torch.no_grad():
                for batch in self.dataloader:
                    batch = batch.to(self.device)
                    
                    # 添加噪声到输入
                    original_x = batch.x.clone()
                    noise = torch.randn_like(batch.x) * noise_level
                    batch.x = batch.x + noise
                    
                    # 预测
                    if self.model.use_dash:
                        y_hat, pi, _, _, _, _ = self.model.forward_dash(batch)
                    else:
                        y_hat, pi = self.model(batch)
                    
                    # 恢复原始输入
                    batch.x = original_x
                    
                    # 计算误差
                    if hasattr(batch, 'agent_index'):
                        y_hat_agent = y_hat[:, batch['agent_index'], :, :2]
                        y_agent = batch.y[batch['agent_index']]
                        
                        fde_agent = torch.norm(y_hat_agent[:, :, -1] - y_agent[:, -1], p=2, dim=-1)
                        best_mode_agent = fde_agent.argmin(dim=0)
                        y_hat_best_agent = y_hat_agent[best_mode_agent, torch.arange(len(batch['agent_index']))]
                        
                        self.minADE.update(y_hat_best_agent, y_agent)
                        self.minFDE.update(y_hat_best_agent, y_agent)
            
            robustness_results[noise_level] = {
                'minADE': self.minADE.compute().item(),
                'minFDE': self.minFDE.compute().item()
            }
        
        return robustness_results

def print_results(results, save_path=None):
    """打印和保存评估结果"""
    output = []
    output.append("="*60)
    output.append("DASH-HiVT Evaluation Results")
    output.append("="*60)
    
    # 标准指标
    if 'standard_metrics' in results:
        metrics = results['standard_metrics']
        output.append("\n📊 Standard Metrics:")
        output.append(f"  minADE: {metrics['minADE']:.4f} ± {metrics['ade_std']:.4f}")
        output.append(f"  minFDE: {metrics['minFDE']:.4f} ± {metrics['fde_std']:.4f}")
        output.append(f"  MR: {metrics['minMR']:.4f}")
    
    # 一致性分析
    if 'consistency' in results and results['consistency'] is not None:
        consistency = results['consistency']
        output.append("\n🔄 Consistency Analysis:")
        output.append(f"  Mean Consistency Error: {consistency['mean_consistency']:.4f} ± {consistency['consistency_std']:.4f}")
        output.append(f"  Temporal Consistency Range: [{consistency['temporal_consistency'].min():.4f}, {consistency['temporal_consistency'].max():.4f}]")
    
    # 鲁棒性分析
    if 'robustness' in results:
        output.append("\n🛡️ Robustness Analysis:")
        for noise_level, metrics in results['robustness'].items():
            output.append(f"  Noise Level {noise_level}:")
            output.append(f"    minADE: {metrics['minADE']:.4f}")
            output.append(f"    minFDE: {metrics['minFDE']:.4f}")
    
    output.append("="*60)
    
    # 打印结果
    for line in output:
        print(line)
    
    # 保存结果
    if save_path:
        with open(save_path, 'w') as f:
            f.write('\n'.join(output))
        print(f"\nResults saved to {save_path}")

def visualize_results(results, save_dir):
    """可视化评估结果"""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. ADE/FDE分布直方图
    if 'standard_metrics' in results:
        metrics = results['standard_metrics']
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        ax1.hist(metrics['all_ade'], bins=50, alpha=0.7, color='blue', edgecolor='black')
        ax1.axvline(metrics['minADE'], color='red', linestyle='--', label=f'Mean: {metrics["minADE"]:.3f}')
        ax1.set_xlabel('ADE (meters)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('ADE Distribution')
        ax1.legend()
        
        ax2.hist(metrics['all_fde'], bins=50, alpha=0.7, color='green', edgecolor='black')
        ax2.axvline(metrics['minFDE'], color='red', linestyle='--', label=f'Mean: {metrics["minFDE"]:.3f}')
        ax2.set_xlabel('FDE (meters)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('FDE Distribution')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(save_dir / 'metrics_distribution.png', dpi=150)
        plt.close()
    
    # 2. 时间一致性曲线
    if 'consistency' in results and results['consistency'] is not None:
        consistency = results['consistency']
        plt.figure(figsize=(10, 6))
        plt.plot(range(len(consistency['temporal_consistency'])), 
                consistency['temporal_consistency'], 
                marker='o', linewidth=2, markersize=4)
        plt.xlabel('Future Time Step')
        plt.ylabel('Consistency Error (meters)')
        plt.title('Temporal Consistency Analysis')
        plt.grid(True, alpha=0.3)
        plt.savefig(save_dir / 'temporal_consistency.png', dpi=150)
        plt.close()
    
    # 3. 鲁棒性分析
    if 'robustness' in results:
        noise_levels = sorted(results['robustness'].keys())
        ade_values = [results['robustness'][nl]['minADE'] for nl in noise_levels]
        fde_values = [results['robustness'][nl]['minFDE'] for nl in noise_levels]
        
        plt.figure(figsize=(10, 6))
        plt.plot(noise_levels, ade_values, marker='o', label='minADE', linewidth=2)
        plt.plot(noise_levels, fde_values, marker='s', label='minFDE', linewidth=2)
        plt.xlabel('Noise Level')
        plt.ylabel('Error (meters)')
        plt.title('Robustness to Input Noise')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(save_dir / 'robustness_analysis.png', dpi=150)
        plt.close()

def save_results_to_csv(results, save_path):
    """将结果保存为CSV格式"""
    data = []
    
    # 标准指标
    if 'standard_metrics' in results:
        metrics = results['standard_metrics']
        data.append({
            'Metric': 'minADE',
            'Value': metrics['minADE'],
            'Std': metrics['ade_std']
        })
        data.append({
            'Metric': 'minFDE',
            'Value': metrics['minFDE'],
            'Std': metrics['fde_std']
        })
        data.append({
            'Metric': 'MR',
            'Value': metrics['minMR'],
            'Std': 0.0
        })
    
    # 一致性指标
    if 'consistency' in results and results['consistency'] is not None:
        data.append({
            'Metric': 'Consistency Error',
            'Value': results['consistency']['mean_consistency'],
            'Std': results['consistency']['consistency_std']
        })
    
    df = pd.DataFrame(data)
    df.to_csv(save_path, index=False)
    print(f"Results saved to CSV: {save_path}")

if __name__ == '__main__':
    pl.seed_everything(2022)

    parser = ArgumentParser()
    parser.add_argument('--root', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--pin_memory', type=bool, default=True)
    parser.add_argument('--persistent_workers', type=bool, default=True)
    parser.add_argument('--ckpt_path', type=str, required=True)
    parser.add_argument('--save_dir', type=str, default='dash_evaluation_results')
    parser.add_argument('--eval_consistency', action='store_true', help='Evaluate consistency')
    parser.add_argument('--eval_robustness', action='store_true', help='Evaluate robustness')
    parser.add_argument('--use_lightning', action='store_true', help='Use PyTorch Lightning trainer.validate()')
    args = parser.parse_args()

    # 如果使用PyTorch Lightning的标准验证（与原eval.py相同）
    if args.use_lightning:
        trainer = pl.Trainer(gpus=1 if torch.cuda.is_available() else 0)
        # model = HiVT.load_from_checkpoint(checkpoint_path=args.ckpt_path, parallel=True)
        model = HiVT.load_from_checkpoint(checkpoint_path=args.ckpt_path, parallel=False)
        val_dataset = ArgoverseV1Dataset(root=args.root, split='val', 
                                         local_radius=model.hparams.local_radius)
        dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, 
                              num_workers=args.num_workers, pin_memory=args.pin_memory, 
                              persistent_workers=args.persistent_workers)
        # 这会自动打印minADE, minFDE, MR
        trainer.validate(model, dataloader)
    else:
        # 使用自定义评估器进行详细分析
        model = HiVT.load_from_checkpoint(checkpoint_path=args.ckpt_path, parallel=False)
        val_dataset = ArgoverseV1Dataset(root=args.root, split='val', 
                                         local_radius=model.hparams.local_radius)
        dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, 
                              num_workers=args.num_workers, pin_memory=args.pin_memory, 
                              persistent_workers=args.persistent_workers)
        
        evaluator = DASHEvaluator(model, dataloader)
        results = {}
        
        # 评估标准指标
        print("\n📊 Evaluating standard metrics...")
        results['standard_metrics'] = evaluator.evaluate_standard_metrics()
        
        # 评估一致性
        if args.eval_consistency:
            print("\n🔄 Evaluating consistency...")
            results['consistency'] = evaluator.evaluate_consistency()
        
        # 评估鲁棒性
        if args.eval_robustness:
            print("\n🛡️ Evaluating robustness...")
            results['robustness'] = evaluator.evaluate_robustness([0.05, 0.1, 0.2, 0.3])
        
        # 打印结果
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        print_results(results, save_dir / 'evaluation_results.txt')
        
        # 保存CSV
        save_results_to_csv(results, save_dir / 'metrics.csv')
        
        # 可视化
        visualize_results(results, save_dir)
        
        print(f"\n✅ All results saved to {save_dir}")