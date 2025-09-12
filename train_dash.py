# Copyright (c) 2022, Zikang Zhou. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from argparse import ArgumentParser

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

from datamodules import ArgoverseV1DataModule
from models.hivt import HiVT

if __name__ == '__main__':
    pl.seed_everything(2022)
 
    parser = ArgumentParser()
    parser.add_argument('--root', type=str, default='../data_forecasting/')
    parser.add_argument('--train_batch_size', type=int, default=32)
    parser.add_argument('--val_batch_size', type=int, default=32)
    parser.add_argument('--shuffle', type=bool, default=True)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--pin_memory', type=bool, default=True)
    parser.add_argument('--persistent_workers', type=bool, default=True)
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--max_epochs', type=int, default=64)
    parser.add_argument('--monitor', type=str, default='val_minFDE', choices=['val_minADE', 'val_minFDE', 'val_minMR'])
    parser.add_argument('--save_top_k', type=int, default=5)
    parser.add_argument('--default_root_dir', type=str, default='hp_result')

    parser.add_argument('--min_radius', type=float, default=20.0, help='Minimum dynamic radius')
    parser.add_argument('--max_radius', type=float, default=80.0, help='Maximum dynamic radius')
    parser.add_argument('--speed_scale_factor', type=float, default=3.0, help='Speed scaling factor for dynamic radius')
    
    # DASH相关参数
    parser.add_argument('--enable_dash', action='store_true', help='Enable DASH training')
    parser.add_argument('--dash_weight', type=float, default=0.1, help='DASH consistency loss weight')
    parser.add_argument('--dash_warmup', type=float, default=0.3, help='DASH warmup ratio')
    parser.add_argument('--dash_rampup', type=float, default=0.4, help='DASH rampup ratio')
    parser.add_argument('--dash_temporal', action='store_true', help='Enable temporal weighting for DASH')
    parser.add_argument('--dash_weight_schedule', type=str, default='linear', choices=['linear', 'cosine'], help='DASH consistency weight schedule type')
    parser.add_argument('--loss_balance', action='store_true',
                   help='Enable adaptive loss balancing for DASH')
    parser.add_argument('--consistency_target_ratio', type=float, default=0.3,
                   help='Target ratio of consistency loss to total loss')

    parser = HiVT.add_model_specific_args(parser)
    args = parser.parse_args()
    
    # 设置DASH参数
    if args.enable_dash:
        args.use_dash = True
        args.dash_consistency_weight = args.dash_weight
        args.dash_warmup_ratio = args.dash_warmup
        args.dash_rampup_ratio = args.dash_rampup
        args.dash_temporal_weighting = args.dash_temporal
        args.dash_schedule = args.dash_weight_schedule
        args.dash_loss_balance = args.loss_balance
        args.dash_target_ratio = args.consistency_target_ratio

    model_checkpoint = ModelCheckpoint(monitor=args.monitor, save_top_k=args.save_top_k, mode='min')
    trainer = pl.Trainer.from_argparse_args(args, callbacks=[model_checkpoint], default_root_dir=args.default_root_dir)
    model = HiVT(**vars(args))
    datamodule = ArgoverseV1DataModule.from_argparse_args(args)
    trainer.fit(model, datamodule)