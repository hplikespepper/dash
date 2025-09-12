# import pytorch_lightning as pl
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from losses import LaplaceNLLLoss
# from losses import SoftTargetCrossEntropyLoss
# from metrics import ADE
# from metrics import FDE
# from metrics import MR
# from models import GlobalInteractor
# from models import LocalEncoder
# from models import MLPDecoder
# from utils import TemporalData


# class HiVT(pl.LightningModule):

#     def __init__(self,
#                  historical_steps: int,
#                  future_steps: int,
#                  num_modes: int,
#                  rotate: bool,
#                  node_dim: int,
#                  edge_dim: int,
#                  embed_dim: int,
#                  num_heads: int,
#                  dropout: float,
#                  num_temporal_layers: int,
#                  num_global_layers: int,
#                  local_radius: float,
#                  parallel: bool,
#                  lr: float,
#                  weight_decay: float,
#                  T_max: int,
#                  # DASH相关参数
#                  use_dash: bool = False,
#                  dash_consistency_weight: float = 0.1,
#                  dash_warmup_ratio: float = 0.3,
#                  dash_rampup_ratio: float = 0.4,
#                  dash_temporal_weighting: bool = True,
#                  **kwargs) -> None:
#         super(HiVT, self).__init__()
#         self.save_hyperparameters()
#         self.historical_steps = historical_steps
#         self.future_steps = future_steps
#         self.num_modes = num_modes
#         self.rotate = rotate
#         self.parallel = parallel
#         self.lr = lr
#         self.weight_decay = weight_decay
#         self.T_max = T_max
        
#         # DASH相关参数
#         self.use_dash = use_dash
#         self.dash_consistency_weight = dash_consistency_weight
#         self.dash_warmup_ratio = dash_warmup_ratio
#         self.dash_rampup_ratio = dash_rampup_ratio
#         self.dash_temporal_weighting = dash_temporal_weighting

#         self.local_encoder = LocalEncoder(historical_steps=historical_steps,
#                                           node_dim=node_dim,
#                                           edge_dim=edge_dim,
#                                           embed_dim=embed_dim,
#                                           num_heads=num_heads,
#                                           dropout=dropout,
#                                           num_temporal_layers=num_temporal_layers,
#                                           local_radius=local_radius,
#                                           parallel=parallel)
#         self.global_interactor = GlobalInteractor(historical_steps=historical_steps,
#                                                   embed_dim=embed_dim,
#                                                   edge_dim=edge_dim,
#                                                   num_modes=num_modes,
#                                                   num_heads=num_heads,
#                                                   num_layers=num_global_layers,
#                                                   dropout=dropout,
#                                                   rotate=rotate)
#         self.decoder = MLPDecoder(local_channels=embed_dim,
#                                   global_channels=embed_dim,
#                                   future_steps=future_steps,
#                                   num_modes=num_modes,
#                                   uncertain=True)
#         self.reg_loss = LaplaceNLLLoss(reduction='mean')
#         self.cls_loss = SoftTargetCrossEntropyLoss(reduction='mean')

#         self.minADE = ADE()
#         self.minFDE = FDE()
#         self.minMR = MR()

#     def create_dashed_trajectories(self, data: TemporalData):
#         """
#         创建两条虚线子轨迹（奇偶时间步分解）
#         """
#         # 创建奇数时间步轨迹数据
#         odd_data = TemporalData()
#         even_data = TemporalData()
        
#         # 获取设备信息
#         device = data.x.device
        
#         # 复制非时序相关的属性
#         for key in ['num_nodes', 'edge_index', 'agent_index', 'av_index', 
#                     'city', 'origin', 'theta', 'seq_id',
#                     'lane_vectors', 'is_intersections', 'turn_directions', 
#                     'traffic_controls', 'lane_actor_index', 'lane_actor_vectors',
#                     'velocities', 'dynamic_radii']:
#             if hasattr(data, key):
#                 setattr(odd_data, key, getattr(data, key))
#                 setattr(even_data, key, getattr(data, key))
        
#         # 处理时序数据 - 奇数时间步 (1, 3, 5, ..., 19)
#         odd_indices = torch.arange(1, self.historical_steps, 2, device=device)
#         odd_data.x = data.x[:, odd_indices]
#         odd_data.positions = data.positions[:, torch.cat([odd_indices, 
#                                                         torch.arange(self.historical_steps, 50, device=device)])]
#         odd_data.padding_mask = data.padding_mask[:, torch.cat([odd_indices,
#                                                                 torch.arange(self.historical_steps, 50, device=device)])]
#         # 确保bos_mask在正确的设备上
#         odd_data.bos_mask = torch.zeros(data.num_nodes, len(odd_indices), dtype=torch.bool, device=device)
#         odd_data.bos_mask[:, 0] = ~odd_data.padding_mask[:, 0]
#         for i in range(1, len(odd_indices)):
#             odd_data.bos_mask[:, i] = odd_data.padding_mask[:, i-1] & ~odd_data.padding_mask[:, i]
#         odd_data.rotate_angles = data.rotate_angles
#         odd_data.y = data.y if hasattr(data, 'y') else None
        
#         # 处理时序数据 - 偶数时间步 (0, 2, 4, ..., 18)
#         even_indices = torch.arange(0, self.historical_steps, 2, device=device)
#         even_data.x = data.x[:, even_indices]
#         even_data.positions = data.positions[:, torch.cat([even_indices,
#                                                         torch.arange(self.historical_steps, 50, device=device)])]
#         even_data.padding_mask = data.padding_mask[:, torch.cat([even_indices,
#                                                                 torch.arange(self.historical_steps, 50, device=device)])]
#         # 确保bos_mask在正确的设备上
#         even_data.bos_mask = torch.zeros(data.num_nodes, len(even_indices), dtype=torch.bool, device=device)
#         even_data.bos_mask[:, 0] = ~even_data.padding_mask[:, 0]
#         for i in range(1, len(even_indices)):
#             even_data.bos_mask[:, i] = even_data.padding_mask[:, i-1] & ~even_data.padding_mask[:, i]
#         even_data.rotate_angles = data.rotate_angles
#         even_data.y = data.y if hasattr(data, 'y') else None
        
#         return odd_data, even_data

#     def forward_dash(self, data: TemporalData):
#         """
#         DASH前向传播：同时处理完整轨迹和两条虚线子轨迹
#         """
#         # 处理完整轨迹
#         y_hat_full, pi_full = self.forward(data)
        
#         if not self.use_dash:
#             return y_hat_full, pi_full, None, None, None, None
        
#         # 创建虚线子轨迹
#         odd_data, even_data = self.create_dashed_trajectories(data)
        
#         # 临时修改local_encoder的historical_steps以处理子轨迹
#         original_steps = self.local_encoder.historical_steps
#         self.local_encoder.historical_steps = len(torch.arange(1, self.historical_steps, 2))
        
#         # 处理奇数时间步轨迹
#         y_hat_odd, pi_odd = self.forward(odd_data)
        
#         # 处理偶数时间步轨迹
#         self.local_encoder.historical_steps = len(torch.arange(0, self.historical_steps, 2))
#         y_hat_even, pi_even = self.forward(even_data)
        
#         # 恢复原始historical_steps
#         self.local_encoder.historical_steps = original_steps
        
#         return y_hat_full, pi_full, y_hat_odd, pi_odd, y_hat_even, pi_even

#     def calculate_consistency_weight(self):
#         """
#         计算当前epoch的一致性损失权重（渐进式策略）
#         """
#         if not self.use_dash:
#             return 0.0
        
#         current_epoch = self.current_epoch
#         total_epochs = self.T_max
        
#         warmup_epochs = int(total_epochs * self.dash_warmup_ratio)
#         rampup_epochs = int(total_epochs * self.dash_rampup_ratio)
        
#         if current_epoch < warmup_epochs:
#             # 预热阶段：权重为0
#             return 0.0
#         elif current_epoch < warmup_epochs + rampup_epochs:
#             # 线性增加阶段
#             progress = (current_epoch - warmup_epochs) / rampup_epochs
#             return self.dash_consistency_weight * progress
#         else:
#             # 稳定阶段
#             return self.dash_consistency_weight

#     def calculate_consistency_loss(self, y_hat_odd, y_hat_even):
#         """
#         计算一致性损失（带时间加权）
#         """
#         # 基础MSE损失
#         consistency_loss = F.mse_loss(y_hat_odd[:, :, :, :2], 
#                                       y_hat_even[:, :, :, :2], 
#                                       reduction='none')
        
#         if self.dash_temporal_weighting:
#             # 时间加权：近期预测权重更高
#             time_weights = torch.exp(-torch.arange(self.future_steps, 
#                                                    device=consistency_loss.device, 
#                                                    dtype=torch.float) * 0.05)
#             time_weights = time_weights / time_weights.sum()
#             time_weights = time_weights.view(1, 1, -1, 1)
#             consistency_loss = consistency_loss * time_weights
        
#         return consistency_loss.mean()

#     def forward(self, data: TemporalData):
#         if self.rotate:
#             rotate_mat = torch.empty(data.num_nodes, 2, 2, device=self.device)
#             sin_vals = torch.sin(data['rotate_angles'])
#             cos_vals = torch.cos(data['rotate_angles'])
#             rotate_mat[:, 0, 0] = cos_vals
#             rotate_mat[:, 0, 1] = -sin_vals
#             rotate_mat[:, 1, 0] = sin_vals
#             rotate_mat[:, 1, 1] = cos_vals
#             if data.y is not None:
#                 data.y = torch.bmm(data.y, rotate_mat)
#             data['rotate_mat'] = rotate_mat
#         else:
#             data['rotate_mat'] = None

#         local_embed = self.local_encoder(data=data)
#         global_embed = self.global_interactor(data=data, local_embed=local_embed)
#         y_hat, pi = self.decoder(local_embed=local_embed, global_embed=global_embed)
#         return y_hat, pi

#     def training_step(self, data, batch_idx):
#         if self.use_dash:
#             # DASH训练模式
#             y_hat_full, pi_full, y_hat_odd, pi_odd, y_hat_even, pi_even = self.forward_dash(data)
            
#             # 计算主要损失（完整轨迹）
#             reg_mask = ~data['padding_mask'][:, self.historical_steps:]
#             valid_steps = reg_mask.sum(dim=-1)
#             cls_mask = valid_steps > 0
#             l2_norm = (torch.norm(y_hat_full[:, :, :, :2] - data.y, p=2, dim=-1) * reg_mask).sum(dim=-1)
#             best_mode = l2_norm.argmin(dim=0)
#             y_hat_best = y_hat_full[best_mode, torch.arange(data.num_nodes)]
#             reg_loss = self.reg_loss(y_hat_best[reg_mask], data.y[reg_mask])
#             soft_target = F.softmax(-l2_norm[:, cls_mask] / valid_steps[cls_mask], dim=0).t().detach()
#             cls_loss = self.cls_loss(pi_full[cls_mask], soft_target)
            
#             # 计算一致性损失
#             consistency_weight = self.calculate_consistency_weight()
#             if consistency_weight > 0 and y_hat_odd is not None and y_hat_even is not None:
#                 consistency_loss = self.calculate_consistency_loss(y_hat_odd, y_hat_even)
#                 total_loss = reg_loss + cls_loss + consistency_weight * consistency_loss
                
#                 # 记录损失
#                 self.log('train_consistency_loss', consistency_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
#                 self.log('train_consistency_weight', consistency_weight, prog_bar=False, on_step=True, on_epoch=True, batch_size=1)
#             else:
#                 total_loss = reg_loss + cls_loss
                
#             self.log('train_reg_loss', reg_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
#             self.log('train_cls_loss', cls_loss, prog_bar=False, on_step=True, on_epoch=True, batch_size=1)
            
#             return total_loss
#         else:
#             # 原始HiVT训练模式
#             y_hat, pi = self(data)
#             reg_mask = ~data['padding_mask'][:, self.historical_steps:]
#             valid_steps = reg_mask.sum(dim=-1)
#             cls_mask = valid_steps > 0
#             l2_norm = (torch.norm(y_hat[:, :, :, :2] - data.y, p=2, dim=-1) * reg_mask).sum(dim=-1)
#             best_mode = l2_norm.argmin(dim=0)
#             y_hat_best = y_hat[best_mode, torch.arange(data.num_nodes)]
#             reg_loss = self.reg_loss(y_hat_best[reg_mask], data.y[reg_mask])
#             soft_target = F.softmax(-l2_norm[:, cls_mask] / valid_steps[cls_mask], dim=0).t().detach()
#             cls_loss = self.cls_loss(pi[cls_mask], soft_target)
#             loss = reg_loss + cls_loss
#             self.log('train_reg_loss', reg_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
#             return loss

#     def validation_step(self, data, batch_idx):
#         if self.use_dash:
#             # DASH验证模式
#             y_hat_full, pi_full, y_hat_odd, pi_odd, y_hat_even, pi_even = self.forward_dash(data)
#             y_hat, pi = y_hat_full, pi_full
            
#             # 计算并记录一致性指标
#             if y_hat_odd is not None and y_hat_even is not None:
#                 consistency_error = F.mse_loss(y_hat_odd[:, :, :, :2], 
#                                               y_hat_even[:, :, :, :2])
#                 self.log('val_consistency_error', consistency_error, prog_bar=True, 
#                         on_step=False, on_epoch=True, batch_size=1)
#         else:
#             y_hat, pi = self(data)
        
#         reg_mask = ~data['padding_mask'][:, self.historical_steps:]
#         l2_norm = (torch.norm(y_hat[:, :, :, :2] - data.y, p=2, dim=-1) * reg_mask).sum(dim=-1)
#         best_mode = l2_norm.argmin(dim=0)
#         y_hat_best = y_hat[best_mode, torch.arange(data.num_nodes)]
#         reg_loss = self.reg_loss(y_hat_best[reg_mask], data.y[reg_mask])
#         self.log('val_reg_loss', reg_loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=1)

#         y_hat_agent = y_hat[:, data['agent_index'], :, :2]
#         y_agent = data.y[data['agent_index']]
#         fde_agent = torch.norm(y_hat_agent[:, :, -1] - y_agent[:, -1], p=2, dim=-1)
#         best_mode_agent = fde_agent.argmin(dim=0)
#         y_hat_best_agent = y_hat_agent[best_mode_agent, torch.arange(data.num_graphs)]
#         self.minADE.update(y_hat_best_agent, y_agent)
#         self.minFDE.update(y_hat_best_agent, y_agent)
#         self.minMR.update(y_hat_best_agent, y_agent)
#         self.log('val_minADE', self.minADE, prog_bar=True, on_step=False, on_epoch=True, batch_size=y_agent.size(0))
#         self.log('val_minFDE', self.minFDE, prog_bar=True, on_step=False, on_epoch=True, batch_size=y_agent.size(0))
#         self.log('val_minMR', self.minMR, prog_bar=True, on_step=False, on_epoch=True, batch_size=y_agent.size(0))

#     def configure_optimizers(self):
#         decay = set()
#         no_decay = set()
#         whitelist_weight_modules = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.MultiheadAttention, nn.LSTM, nn.GRU)
#         blacklist_weight_modules = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm, nn.Embedding)
#         for module_name, module in self.named_modules():
#             for param_name, param in module.named_parameters():
#                 full_param_name = '%s.%s' % (module_name, param_name) if module_name else param_name
#                 if 'bias' in param_name:
#                     no_decay.add(full_param_name)
#                 elif 'weight' in param_name:
#                     if isinstance(module, whitelist_weight_modules):
#                         decay.add(full_param_name)
#                     elif isinstance(module, blacklist_weight_modules):
#                         no_decay.add(full_param_name)
#                 elif not ('weight' in param_name or 'bias' in param_name):
#                     no_decay.add(full_param_name)
#         param_dict = {param_name: param for param_name, param in self.named_parameters()}
#         inter_params = decay & no_decay
#         union_params = decay | no_decay
#         assert len(inter_params) == 0
#         assert len(param_dict.keys() - union_params) == 0

#         optim_groups = [
#             {"params": [param_dict[param_name] for param_name in sorted(list(decay))],
#              "weight_decay": self.weight_decay},
#             {"params": [param_dict[param_name] for param_name in sorted(list(no_decay))],
#              "weight_decay": 0.0},
#         ]

#         optimizer = torch.optim.AdamW(optim_groups, lr=self.lr, weight_decay=self.weight_decay)
#         scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.T_max, eta_min=0.0)
#         return [optimizer], [scheduler]

#     @staticmethod
#     def add_model_specific_args(parent_parser):
#         parser = parent_parser.add_argument_group('HiVT')
#         parser.add_argument('--historical_steps', type=int, default=20)
#         parser.add_argument('--future_steps', type=int, default=30)
#         parser.add_argument('--num_modes', type=int, default=6)
#         parser.add_argument('--rotate', type=bool, default=True)
#         parser.add_argument('--node_dim', type=int, default=2)
#         parser.add_argument('--edge_dim', type=int, default=2)
#         parser.add_argument('--embed_dim', type=int, required=True)
#         parser.add_argument('--num_heads', type=int, default=8)
#         parser.add_argument('--dropout', type=float, default=0.1)
#         parser.add_argument('--num_temporal_layers', type=int, default=4)
#         parser.add_argument('--num_global_layers', type=int, default=3)
#         parser.add_argument('--local_radius', type=float, default=20)
#         parser.add_argument('--parallel', type=bool, default=False)
#         parser.add_argument('--lr', type=float, default=5e-4)
#         parser.add_argument('--weight_decay', type=float, default=1e-4)
#         parser.add_argument('--T_max', type=int, default=64)
        
#         # DASH相关参数
#         parser.add_argument('--use_dash', type=bool, default=False, help='Enable DASH training')
#         parser.add_argument('--dash_consistency_weight', type=float, default=0.1, 
#                           help='Weight for consistency loss')
#         parser.add_argument('--dash_warmup_ratio', type=float, default=0.3, 
#                           help='Ratio of epochs for warmup (no consistency loss)')
#         parser.add_argument('--dash_rampup_ratio', type=float, default=0.4, 
#                           help='Ratio of epochs for ramping up consistency weight')
#         parser.add_argument('--dash_temporal_weighting', type=bool, default=True, 
#                           help='Apply temporal weighting to consistency loss')
        
#         return parent_parser


import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np  # 新增，用于余弦调度

from losses import LaplaceNLLLoss
from losses import SoftTargetCrossEntropyLoss
from metrics import ADE
from metrics import FDE
from metrics import MR
from models import GlobalInteractor
from models import LocalEncoder
from models import MLPDecoder
from utils import TemporalData


class HiVT(pl.LightningModule):

    def __init__(self,
                 historical_steps: int,
                 future_steps: int,
                 num_modes: int,
                 rotate: bool,
                 node_dim: int,
                 edge_dim: int,
                 embed_dim: int,
                 num_heads: int,
                 dropout: float,
                 num_temporal_layers: int,
                 num_global_layers: int,
                 local_radius: float,
                 parallel: bool,
                 lr: float,
                 weight_decay: float,
                 T_max: int,
                 # DASH相关参数
                 use_dash: bool = False,
                 dash_consistency_weight: float = 0.1,
                 dash_warmup_ratio: float = 0.3,
                 dash_rampup_ratio: float = 0.4,
                 dash_temporal_weighting: bool = True,
                 dash_schedule: str = 'linear',  #调度方式选择 'linear' 或 'cosine'
                 dash_loss_balance: bool = True,  # 新增：是否启用自适应损失平衡
                 dash_target_ratio: float = 0.3,  # 新增：一致性损失的目标占比
                 **kwargs) -> None:
        super(HiVT, self).__init__()
        self.save_hyperparameters()
        self.historical_steps = historical_steps
        self.future_steps = future_steps
        self.num_modes = num_modes
        self.rotate = rotate
        self.parallel = parallel
        self.lr = lr
        self.weight_decay = weight_decay
        self.T_max = T_max
        
        # DASH相关参数
        self.use_dash = use_dash
        self.dash_consistency_weight = dash_consistency_weight
        self.dash_warmup_ratio = dash_warmup_ratio
        self.dash_rampup_ratio = dash_rampup_ratio
        self.dash_temporal_weighting = dash_temporal_weighting
        self.dash_schedule = dash_schedule  

        # DASH损失平衡相关（新增）
        self.dash_loss_balance = dash_loss_balance
        self.dash_target_ratio = dash_target_ratio
        self.main_loss_ema = None  # 主损失的指数移动平均
        self.consistency_loss_ema = None  # 一致性损失的指数移动平均
        self.ema_alpha = 0.99  # EMA衰减率

        self.local_encoder = LocalEncoder(historical_steps=historical_steps,
                                          node_dim=node_dim,
                                          edge_dim=edge_dim,
                                          embed_dim=embed_dim,
                                          num_heads=num_heads,
                                          dropout=dropout,
                                          num_temporal_layers=num_temporal_layers,
                                          local_radius=local_radius,
                                          parallel=parallel)
        self.global_interactor = GlobalInteractor(historical_steps=historical_steps,
                                                  embed_dim=embed_dim,
                                                  edge_dim=edge_dim,
                                                  num_modes=num_modes,
                                                  num_heads=num_heads,
                                                  num_layers=num_global_layers,
                                                  dropout=dropout,
                                                  rotate=rotate)
        self.decoder = MLPDecoder(local_channels=embed_dim,
                                  global_channels=embed_dim,
                                  future_steps=future_steps,
                                  num_modes=num_modes,
                                  uncertain=True)
        self.reg_loss = LaplaceNLLLoss(reduction='mean')
        self.cls_loss = SoftTargetCrossEntropyLoss(reduction='mean')

        self.minADE = ADE()
        self.minFDE = FDE()
        self.minMR = MR()

    def create_dashed_trajectories(self, data: TemporalData):
        """
        创建两条虚线子轨迹（奇偶时间步分解）
        注意：不需要与原轨迹的位置编码对齐
        """
        # 创建奇数时间步轨迹数据
        odd_data = TemporalData()
        even_data = TemporalData()
        
        # 获取设备信息
        device = data.x.device
        
        # 复制非时序相关的属性
        for key in ['num_nodes', 'edge_index', 'agent_index', 'av_index', 
                    'city', 'origin', 'theta', 'seq_id',
                    'lane_vectors', 'is_intersections', 'turn_directions', 
                    'traffic_controls', 'lane_actor_index', 'lane_actor_vectors',
                    'velocities', 'dynamic_radii']:
            if hasattr(data, key):
                setattr(odd_data, key, getattr(data, key))
                setattr(even_data, key, getattr(data, key))
        
        # 处理时序数据 - 奇数时间步 (1, 3, 5, ..., 19)
        odd_indices = torch.arange(1, self.historical_steps, 2, device=device)
        odd_data.x = data.x[:, odd_indices]
        odd_data.positions = data.positions[:, torch.cat([odd_indices, 
                                                        torch.arange(self.historical_steps, 50, device=device)])]
        odd_data.padding_mask = data.padding_mask[:, torch.cat([odd_indices,
                                                                torch.arange(self.historical_steps, 50, device=device)])]
        odd_data.bos_mask = torch.zeros(data.num_nodes, len(odd_indices), dtype=torch.bool, device=device)
        odd_data.bos_mask[:, 0] = ~odd_data.padding_mask[:, 0]
        for i in range(1, len(odd_indices)):
            odd_data.bos_mask[:, i] = odd_data.padding_mask[:, i-1] & ~odd_data.padding_mask[:, i]
        odd_data.rotate_angles = data.rotate_angles
        odd_data.y = data.y if hasattr(data, 'y') else None
        
        # 处理时序数据 - 偶数时间步 (0, 2, 4, ..., 18)
        even_indices = torch.arange(0, self.historical_steps, 2, device=device)
        even_data.x = data.x[:, even_indices]
        even_data.positions = data.positions[:, torch.cat([even_indices,
                                                        torch.arange(self.historical_steps, 50, device=device)])]
        even_data.padding_mask = data.padding_mask[:, torch.cat([even_indices,
                                                                torch.arange(self.historical_steps, 50, device=device)])]
        even_data.bos_mask = torch.zeros(data.num_nodes, len(even_indices), dtype=torch.bool, device=device)
        even_data.bos_mask[:, 0] = ~even_data.padding_mask[:, 0]
        for i in range(1, len(even_indices)):
            even_data.bos_mask[:, i] = even_data.padding_mask[:, i-1] & ~even_data.padding_mask[:, i]
        even_data.rotate_angles = data.rotate_angles
        even_data.y = data.y if hasattr(data, 'y') else None
        
        return odd_data, even_data

    def forward_dash(self, data: TemporalData, force_dash: bool = False):
        """
        DASH前向传播：同时处理完整轨迹和两条虚线子轨迹
        
        Args:
            data: 输入数据
            force_dash: 强制使用DASH（用于评估一致性时）
        """
        # 处理完整轨迹
        y_hat_full, pi_full = self.forward(data)
        
        # 判断是否需要计算子轨迹
        # 1. 训练时且启用了DASH
        # 2. 或者显式要求计算DASH（用于一致性评估）
        if not self.use_dash and not force_dash:
            return y_hat_full, pi_full, None, None, None, None
        
        if not self.training and not force_dash:
            # 非训练模式且不强制使用DASH
            return y_hat_full, pi_full, None, None, None, None
        
        # 创建虚线子轨迹
        odd_data, even_data = self.create_dashed_trajectories(data)
        
        # 临时修改local_encoder的historical_steps以处理子轨迹
        original_steps = self.local_encoder.historical_steps
        self.local_encoder.historical_steps = len(torch.arange(1, self.historical_steps, 2))
        
        # 处理奇数时间步轨迹
        y_hat_odd, pi_odd = self.forward(odd_data)
        
        # 处理偶数时间步轨迹
        self.local_encoder.historical_steps = len(torch.arange(0, self.historical_steps, 2))
        y_hat_even, pi_even = self.forward(even_data)
        
        # 恢复原始historical_steps
        self.local_encoder.historical_steps = original_steps
        
        return y_hat_full, pi_full, y_hat_odd, pi_odd, y_hat_even, pi_even

    def calculate_consistency_weight(self):
        """
        计算当前epoch的一致性损失权重
        支持线性和余弦退火两种调度方式
        """
        if not self.use_dash:
            return 0.0
        
        current_epoch = self.current_epoch
        total_epochs = self.T_max
        
        warmup_epochs = int(total_epochs * self.dash_warmup_ratio)
        rampup_epochs = int(total_epochs * self.dash_rampup_ratio)
        
        if current_epoch < warmup_epochs:
            # 预热阶段：权重为0
            return 0.0
        
        if self.dash_schedule == 'linear':
            # 线性调度（原始实现）
            if current_epoch < warmup_epochs + rampup_epochs:
                # 线性增加阶段
                progress = (current_epoch - warmup_epochs) / rampup_epochs
                return self.dash_consistency_weight * progress
            else:
                # 稳定阶段
                return self.dash_consistency_weight
                
        elif self.dash_schedule == 'cosine':
            # 余弦退火调度
            if current_epoch >= warmup_epochs:
                # 从warmup结束后开始余弦调度
                progress = (current_epoch - warmup_epochs) / (total_epochs - warmup_epochs)
                # 使用余弦函数，从0增加到最大值
                weight = self.dash_consistency_weight * (1 - np.cos(progress * np.pi)) / 2
                return weight
            else:
                return 0.0
        else:
            raise ValueError(f"Unknown dash_schedule: {self.dash_schedule}")
        
    # 新增：自适应计算一致性权重
    def calculate_balanced_consistency_weight(self, main_loss, consistency_loss):
        """
        自适应计算一致性权重，使其与主损失在同一数量级
        """
        if not self.dash_loss_balance:
            # 如果不启用自适应平衡，使用原始权重计算
            return self.calculate_consistency_weight()
        
        # 获取基础权重（根据epoch的调度）
        base_weight = self.calculate_consistency_weight()
        
        if base_weight == 0:
            return 0
        
        # 更新EMA
        if self.main_loss_ema is None:
            self.main_loss_ema = main_loss.detach()
            self.consistency_loss_ema = consistency_loss.detach()
        else:
            self.main_loss_ema = self.ema_alpha * self.main_loss_ema + (1 - self.ema_alpha) * main_loss.detach()
            self.consistency_loss_ema = self.ema_alpha * self.consistency_loss_ema + (1 - self.ema_alpha) * consistency_loss.detach()
        
        # 计算平衡因子：使一致性损失贡献达到主损失的目标比例
        if self.consistency_loss_ema > 0:
            # balance_factor = (main_loss / consistency_loss) * target_ratio / (1 - target_ratio)
            balance_factor = (self.main_loss_ema / self.consistency_loss_ema) * self.dash_target_ratio / (1 - self.dash_target_ratio)
            # 限制平衡因子的范围，避免过度调整
            balance_factor = torch.clamp(balance_factor, min=0.1, max=50.0)
            adapted_weight = base_weight * balance_factor.item()
        else:
            adapted_weight = base_weight
        
        # 记录权重信息
        self.log('dash/base_weight', base_weight, prog_bar=False, on_step=True, on_epoch=False)
        self.log('dash/adapted_weight', adapted_weight, prog_bar=True, on_step=True, on_epoch=False)
        self.log('dash/main_loss_ema', self.main_loss_ema.item() if self.main_loss_ema is not None else 0, 
                 prog_bar=False, on_step=True, on_epoch=False)
        self.log('dash/consistency_loss_ema', self.consistency_loss_ema.item() if self.consistency_loss_ema is not None else 0, 
                 prog_bar=False, on_step=True, on_epoch=False)
        
        return adapted_weight

    # def calculate_consistency_loss_kl(self, pi_odd, pi_even, pi_full, y_hat_odd, y_hat_even, y_hat_full):
    #     """
    #     使用KL散度计算多模态轨迹的概率分布一致性
    #     """
    #     # 1. 计算概率分布的KL散度
    #     # 将logits转换为log概率
    #     log_pi_odd = F.log_softmax(pi_odd, dim=-1)
    #     log_pi_even = F.log_softmax(pi_even, dim=-1)
    #     log_pi_full = F.log_softmax(pi_full, dim=-1)
        
    #     # 将logits转换为概率
    #     prob_pi_full = F.softmax(pi_full, dim=-1)
        
    #     # KL(odd||full) + KL(even||full)
    #     # kl_odd_full = F.kl_div(log_pi_odd, prob_pi_full, reduction='batchmean')
    #     # kl_even_full = F.kl_div(log_pi_even, prob_pi_full, reduction='batchmean')
        
    #     # KL(odd||even) - 对称性一致性
    #     prob_pi_odd = F.softmax(pi_odd, dim=-1)
    #     prob_pi_even = F.softmax(pi_even, dim=-1)
    #     kl_odd_even = F.kl_div(log_pi_odd, prob_pi_even, reduction='batchmean')
    #     kl_even_odd = F.kl_div(log_pi_even, prob_pi_odd, reduction='batchmean')
        
    #     # 2. 轨迹预测的一致性（可选，作为辅助）
    #     traj_consistency = 0.0
    #     if self.dash_temporal_weighting:
    #         # 对每个模态计算轨迹一致性
    #         for mode in range(self.num_modes):
    #             mode_consistency = F.mse_loss(
    #                 y_hat_odd[mode, :, :, :2], 
    #                 y_hat_even[mode, :, :, :2],
    #                 reduction='none'
    #             )
                
    #             # 时间加权：近期预测权重更高
    #             time_weights = torch.exp(-torch.arange(self.future_steps, 
    #                                                    device=mode_consistency.device, 
    #                                                    dtype=torch.float) * 0.05)
    #             time_weights = time_weights / time_weights.sum()
    #             time_weights = time_weights.view(1, -1, 1)
                
    #             weighted_consistency = (mode_consistency * time_weights).mean()
                
    #             # 用概率加权每个模态的贡献
    #             mode_weight = (prob_pi_odd[:, mode].mean() + prob_pi_even[:, mode].mean()) / 2
    #             traj_consistency += weighted_consistency * mode_weight
        
    #     # 3. 组合所有一致性损失
    #     total_consistency_loss = (
    #         # 0.3 * (kl_odd_full + kl_even_full) +  # 与完整轨迹的一致性
    #         0.8 * (kl_odd_even + kl_even_odd) / 2 +  # 奇偶轨迹间的一致性
    #         0.2 * traj_consistency  # 轨迹级别的一致性（如果启用）
    #     )
        
    #     return total_consistency_loss

    # 新版一致性损失计算，增强各部分权重
    def calculate_consistency_loss_kl(self, pi_odd, pi_even, pi_full, y_hat_odd, y_hat_even, y_hat_full):
        """
        使用KL散度计算多模态轨迹的概率分布一致性（增强版）
        """
        # 1. 计算概率分布的KL散度
        # 将logits转换为log概率
        log_pi_odd = F.log_softmax(pi_odd, dim=-1)
        log_pi_even = F.log_softmax(pi_even, dim=-1)
        log_pi_full = F.log_softmax(pi_full, dim=-1)
        
        # 将logits转换为概率
        prob_pi_full = F.softmax(pi_full, dim=-1)
        prob_pi_odd = F.softmax(pi_odd, dim=-1)
        prob_pi_even = F.softmax(pi_even, dim=-1)
        
        # KL散度计算
        kl_odd_even = F.kl_div(log_pi_odd, prob_pi_even, reduction='batchmean')
        kl_even_odd = F.kl_div(log_pi_even, prob_pi_odd, reduction='batchmean')
        
        # 2. 轨迹预测的L2一致性（放大以匹配主损失量级）
        traj_l2_consistency = torch.norm(
            y_hat_odd[:, :, :, :2] - y_hat_even[:, :, :, :2], 
            p=2, dim=-1
        ).mean() * 10.0  # 放大10倍以增加影响力
        
        # 3. 时间加权的轨迹一致性（可选）
        traj_consistency_weighted = 0.0
        if self.dash_temporal_weighting:
            # 对每个模态计算轨迹一致性
            for mode in range(self.num_modes):
                mode_consistency = F.mse_loss(
                    y_hat_odd[mode, :, :, :2], 
                    y_hat_even[mode, :, :, :2],
                    reduction='none'
                )
                
                # 时间加权：近期预测权重更高
                time_weights = torch.exp(-torch.arange(self.future_steps, 
                                                       device=mode_consistency.device, 
                                                       dtype=torch.float) * 0.05)
                time_weights = time_weights / time_weights.sum()
                time_weights = time_weights.view(1, -1, 1)
                
                weighted_consistency = (mode_consistency * time_weights).mean()
                
                # 用概率加权每个模态的贡献
                mode_weight = (prob_pi_odd[:, mode].mean() + prob_pi_even[:, mode].mean()) / 2
                traj_consistency_weighted += weighted_consistency * mode_weight
        
        # 4. 组合所有一致性损失（调整权重以增强影响）
        total_consistency_loss = (
            2.0 * (kl_odd_even + kl_even_odd) / 2 +  # KL散度（增加权重）
            1.0 * traj_l2_consistency +  # L2轨迹一致性（增加权重）
            0.5 * traj_consistency_weighted  # 时间加权一致性
        )
        
        # 记录各个组件的贡献
        self.log('dash/kl_loss', ((kl_odd_even + kl_even_odd) / 2).item(), 
                 prog_bar=False, on_step=True, on_epoch=False)
        self.log('dash/traj_l2', traj_l2_consistency.item(), 
                 prog_bar=False, on_step=True, on_epoch=False)
        
        return total_consistency_loss

    def forward(self, data: TemporalData):
        if self.rotate:
            rotate_mat = torch.empty(data.num_nodes, 2, 2, device=self.device)
            sin_vals = torch.sin(data['rotate_angles'])
            cos_vals = torch.cos(data['rotate_angles'])
            rotate_mat[:, 0, 0] = cos_vals
            rotate_mat[:, 0, 1] = -sin_vals
            rotate_mat[:, 1, 0] = sin_vals
            rotate_mat[:, 1, 1] = cos_vals
            if data.y is not None:
                data.y = torch.bmm(data.y, rotate_mat)
            data['rotate_mat'] = rotate_mat
        else:
            data['rotate_mat'] = None

        local_embed = self.local_encoder(data=data)
        global_embed = self.global_interactor(data=data, local_embed=local_embed)
        y_hat, pi = self.decoder(local_embed=local_embed, global_embed=global_embed)
        return y_hat, pi

    # def training_step(self, data, batch_idx):
    #     if self.use_dash:
    #         # DASH训练模式
    #         y_hat_full, pi_full, y_hat_odd, pi_odd, y_hat_even, pi_even = self.forward_dash(data)
            
    #         # 计算主要损失（完整轨迹）
    #         reg_mask = ~data['padding_mask'][:, self.historical_steps:]
    #         valid_steps = reg_mask.sum(dim=-1)
    #         cls_mask = valid_steps > 0
    #         l2_norm = (torch.norm(y_hat_full[:, :, :, :2] - data.y, p=2, dim=-1) * reg_mask).sum(dim=-1)
    #         best_mode = l2_norm.argmin(dim=0)
    #         y_hat_best = y_hat_full[best_mode, torch.arange(data.num_nodes)]
    #         reg_loss = self.reg_loss(y_hat_best[reg_mask], data.y[reg_mask])
    #         soft_target = F.softmax(-l2_norm[:, cls_mask] / valid_steps[cls_mask], dim=0).t().detach()
    #         cls_loss = self.cls_loss(pi_full[cls_mask], soft_target)
            
    #         # 计算一致性损失（使用KL散度）
    #         consistency_weight = self.calculate_consistency_weight()
    #         if consistency_weight > 0 and y_hat_odd is not None and y_hat_even is not None:
    #             consistency_loss = self.calculate_consistency_loss_kl(
    #                 pi_odd, pi_even, pi_full, 
    #                 y_hat_odd, y_hat_even, y_hat_full
    #             )
    #             total_loss = reg_loss + cls_loss + consistency_weight * consistency_loss
                
    #             # 记录损失
    #             self.log('train_consistency_loss', consistency_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
    #             self.log('train_consistency_weight', consistency_weight, prog_bar=False, on_step=True, on_epoch=True, batch_size=1)
    #         else:
    #             total_loss = reg_loss + cls_loss
                
    #         self.log('train_reg_loss', reg_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
    #         self.log('train_cls_loss', cls_loss, prog_bar=False, on_step=True, on_epoch=True, batch_size=1)
            
    #         return total_loss
    #     else:
    #         # 原始HiVT训练模式
    #         y_hat, pi = self(data)
    #         reg_mask = ~data['padding_mask'][:, self.historical_steps:]
    #         valid_steps = reg_mask.sum(dim=-1)
    #         cls_mask = valid_steps > 0
    #         l2_norm = (torch.norm(y_hat[:, :, :, :2] - data.y, p=2, dim=-1) * reg_mask).sum(dim=-1)
    #         best_mode = l2_norm.argmin(dim=0)
    #         y_hat_best = y_hat[best_mode, torch.arange(data.num_nodes)]
    #         reg_loss = self.reg_loss(y_hat_best[reg_mask], data.y[reg_mask])
    #         soft_target = F.softmax(-l2_norm[:, cls_mask] / valid_steps[cls_mask], dim=0).t().detach()
    #         cls_loss = self.cls_loss(pi[cls_mask], soft_target)
    #         loss = reg_loss + cls_loss
    #         self.log('train_reg_loss', reg_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
    #         return loss

    # 改进后的training_step，增强一致性损失计算和自适应权重
    def training_step(self, data, batch_idx):
        if self.use_dash:
            # DASH训练模式
            y_hat_full, pi_full, y_hat_odd, pi_odd, y_hat_even, pi_even = self.forward_dash(data)
            
            # 计算主要损失（完整轨迹）
            reg_mask = ~data['padding_mask'][:, self.historical_steps:]
            valid_steps = reg_mask.sum(dim=-1)
            cls_mask = valid_steps > 0
            l2_norm = (torch.norm(y_hat_full[:, :, :, :2] - data.y, p=2, dim=-1) * reg_mask).sum(dim=-1)
            best_mode = l2_norm.argmin(dim=0)
            y_hat_best = y_hat_full[best_mode, torch.arange(data.num_nodes)]
            reg_loss = self.reg_loss(y_hat_best[reg_mask], data.y[reg_mask])
            soft_target = F.softmax(-l2_norm[:, cls_mask] / valid_steps[cls_mask], dim=0).t().detach()
            cls_loss = self.cls_loss(pi_full[cls_mask], soft_target)
            
            main_loss = reg_loss + cls_loss
            
            # 计算一致性损失（使用增强的KL散度）
            if y_hat_odd is not None and y_hat_even is not None:
                consistency_loss = self.calculate_consistency_loss_kl(
                    pi_odd, pi_even, pi_full, 
                    y_hat_odd, y_hat_even, y_hat_full
                )
                
                # 使用自适应权重
                consistency_weight = self.calculate_balanced_consistency_weight(
                    main_loss, consistency_loss
                )
                
                if consistency_weight > 0:
                    total_loss = main_loss + consistency_weight * consistency_loss
                    
                    # 记录损失和比例
                    self.log('train_consistency_loss', consistency_loss, 
                            prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
                    self.log('train_consistency_weight', consistency_weight, 
                            prog_bar=False, on_step=True, on_epoch=True, batch_size=1)
                    self.log('dash/loss_ratio', (consistency_weight * consistency_loss / main_loss).item(), 
                            prog_bar=True, on_step=True, on_epoch=False, batch_size=1)
                else:
                    total_loss = main_loss
            else:
                total_loss = main_loss
            
            self.log('train_main_loss', main_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
            self.log('train_reg_loss', reg_loss, prog_bar=False, on_step=True, on_epoch=True, batch_size=1)
            self.log('train_cls_loss', cls_loss, prog_bar=False, on_step=True, on_epoch=True, batch_size=1)
            
            return total_loss
        else:
            # 原始HiVT训练模式
            y_hat, pi = self(data)
            reg_mask = ~data['padding_mask'][:, self.historical_steps:]
            valid_steps = reg_mask.sum(dim=-1)
            cls_mask = valid_steps > 0
            l2_norm = (torch.norm(y_hat[:, :, :, :2] - data.y, p=2, dim=-1) * reg_mask).sum(dim=-1)
            best_mode = l2_norm.argmin(dim=0)
            y_hat_best = y_hat[best_mode, torch.arange(data.num_nodes)]
            reg_loss = self.reg_loss(y_hat_best[reg_mask], data.y[reg_mask])
            soft_target = F.softmax(-l2_norm[:, cls_mask] / valid_steps[cls_mask], dim=0).t().detach()
            cls_loss = self.cls_loss(pi[cls_mask], soft_target)
            loss = reg_loss + cls_loss
            self.log('train_reg_loss', reg_loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
            return loss

    def validation_step(self, data, batch_idx):
        # 验证时直接使用标准forward，不使用DASH
        y_hat, pi = self(data)  # 修改：直接调用forward而不是forward_dash
        
        reg_mask = ~data['padding_mask'][:, self.historical_steps:]
        l2_norm = (torch.norm(y_hat[:, :, :, :2] - data.y, p=2, dim=-1) * reg_mask).sum(dim=-1)
        best_mode = l2_norm.argmin(dim=0)
        y_hat_best = y_hat[best_mode, torch.arange(data.num_nodes)]
        reg_loss = self.reg_loss(y_hat_best[reg_mask], data.y[reg_mask])
        self.log('val_reg_loss', reg_loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=1)

        y_hat_agent = y_hat[:, data['agent_index'], :, :2]
        y_agent = data.y[data['agent_index']]
        fde_agent = torch.norm(y_hat_agent[:, :, -1] - y_agent[:, -1], p=2, dim=-1)
        best_mode_agent = fde_agent.argmin(dim=0)
        y_hat_best_agent = y_hat_agent[best_mode_agent, torch.arange(data.num_graphs)]
        self.minADE.update(y_hat_best_agent, y_agent)
        self.minFDE.update(y_hat_best_agent, y_agent)
        self.minMR.update(y_hat_best_agent, y_agent)
        self.log('val_minADE', self.minADE, prog_bar=True, on_step=False, on_epoch=True, batch_size=y_agent.size(0))
        self.log('val_minFDE', self.minFDE, prog_bar=True, on_step=False, on_epoch=True, batch_size=y_agent.size(0))
        self.log('val_minMR', self.minMR, prog_bar=True, on_step=False, on_epoch=True, batch_size=y_agent.size(0))

    def configure_optimizers(self):
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.MultiheadAttention, nn.LSTM, nn.GRU)
        blacklist_weight_modules = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm, nn.Embedding)
        for module_name, module in self.named_modules():
            for param_name, param in module.named_parameters():
                full_param_name = '%s.%s' % (module_name, param_name) if module_name else param_name
                if 'bias' in param_name:
                    no_decay.add(full_param_name)
                elif 'weight' in param_name:
                    if isinstance(module, whitelist_weight_modules):
                        decay.add(full_param_name)
                    elif isinstance(module, blacklist_weight_modules):
                        no_decay.add(full_param_name)
                elif not ('weight' in param_name or 'bias' in param_name):
                    no_decay.add(full_param_name)
        param_dict = {param_name: param for param_name, param in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0
        assert len(param_dict.keys() - union_params) == 0

        optim_groups = [
            {"params": [param_dict[param_name] for param_name in sorted(list(decay))],
             "weight_decay": self.weight_decay},
            {"params": [param_dict[param_name] for param_name in sorted(list(no_decay))],
             "weight_decay": 0.0},
        ]

        optimizer = torch.optim.AdamW(optim_groups, lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.T_max, eta_min=0.0)
        return [optimizer], [scheduler]

    @staticmethod
    def add_model_specific_args(parent_parser):
        parser = parent_parser.add_argument_group('HiVT')
        parser.add_argument('--historical_steps', type=int, default=20)
        parser.add_argument('--future_steps', type=int, default=30)
        parser.add_argument('--num_modes', type=int, default=6)
        parser.add_argument('--rotate', type=bool, default=True)
        parser.add_argument('--node_dim', type=int, default=2)
        parser.add_argument('--edge_dim', type=int, default=2)
        parser.add_argument('--embed_dim', type=int, required=True)
        parser.add_argument('--num_heads', type=int, default=8)
        parser.add_argument('--dropout', type=float, default=0.1)
        parser.add_argument('--num_temporal_layers', type=int, default=4)
        parser.add_argument('--num_global_layers', type=int, default=3)
        parser.add_argument('--local_radius', type=float, default=20)
        parser.add_argument('--parallel', type=bool, default=False)
        parser.add_argument('--lr', type=float, default=5e-4)
        parser.add_argument('--weight_decay', type=float, default=1e-4)
        parser.add_argument('--T_max', type=int, default=64)
        
        # DASH相关参数
        parser.add_argument('--use_dash', type=bool, default=False, help='Enable DASH training')
        parser.add_argument('--dash_consistency_weight', type=float, default=0.1, 
                          help='Weight for consistency loss')
        parser.add_argument('--dash_warmup_ratio', type=float, default=0.3, 
                          help='Ratio of epochs for warmup (no consistency loss)')
        parser.add_argument('--dash_rampup_ratio', type=float, default=0.4, 
                          help='Ratio of epochs for ramping up consistency weight')
        parser.add_argument('--dash_temporal_weighting', type=bool, default=True, 
                          help='Apply temporal weighting to consistency loss')
        parser.add_argument('--dash_schedule', type=str, default='linear',
                          choices=['linear', 'cosine'],
                          help='Schedule type for consistency weight')
        parser.add_argument('--dash_loss_balance', type=bool, default=True,  # 新增
                         help='Enable adaptive loss balancing')
        parser.add_argument('--dash_target_ratio', type=float, default=0.3,  # 新增
                         help='If enable dash_loss_balance, target ratio of consistency loss to total loss')  
        
        return parent_parser