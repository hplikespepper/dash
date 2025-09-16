#!/bin/bash

# DASH-HiVT 实验脚本
# 包含对比实验、消融实验和权重敏感性分析
# 新增功能: 遇到任何实验报错时，脚本将明确指出失败的实验并立即终止

echo "Starting DASH-HiVT experiments..."

# 定义一个函数用于检查上一个命令的退出状态
# 接收一个参数：当前正在运行的实验的描述信息
check_exit_status() {
    # $? 变量存储了上一个命令的退出码
    # 0 表示成功，非 0 表示失败
    if [ $? -ne 0 ]; then
        # 如果上一个命令失败，打印错误信息并退出脚本
        # $1 是传递给函数的第一个参数 (实验描述)
        echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" >&2
        echo "Error: Experiment failed during: '$1'" >&2
        echo "Terminating script." >&2
        echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" >&2
        exit 1
    else
        echo "--- Experiment '$1' completed successfully. ---"
        echo ""
    fi
}


# 子轨迹均为20个时间步，而不是10个时间步
# 实验2: DASH-HiVT (标准配置)
experiment_name="实验2: DASH-HiVT (标准配置)"
echo "=========================================="
echo "$experiment_name"
echo "=========================================="
CUDA_VISIBLE_DEVICES=0,1 python train_dash.py \
    --root ../data_forecasting/ \
    --embed_dim 64 \
    --gpus 2 \
    --max_epochs 64 \
    --default_root_dir results_4/dash_hivt_standard_0.1 \
    --min_radius 20.0 \
    --max_radius 80.0 \
    --speed_scale_factor 3.0 \
    --enable_dash \
    --dash_weight 1.0 \
    --dash_warmup 0.00 \
    --dash_rampup 0.35 \
    --dash_temporal \
    --dash_weight_schedule cosine \
    --loss_balance \
    --consistency_target_ratio 0.1
check_exit_status "$experiment_name"

# # 实验3: DASH-HiVT (标准配置)
# experiment_name="实验3: DASH-HiVT (标准配置)"
# echo "=========================================="
# echo "$experiment_name"
# echo "=========================================="
# CUDA_VISIBLE_DEVICES=0,1 python train_dash.py \
#     --root ../data_forecasting/ \
#     --embed_dim 64 \
#     --gpus 2 \
#     --max_epochs 64 \
#     --default_root_dir results_4/dash_hivt_standard_0.2 \
#     --min_radius 20.0 \
#     --max_radius 80.0 \
#     --speed_scale_factor 3.0 \
#     --enable_dash \
#     --dash_weight 1.0 \
#     --dash_warmup 0.15 \
#     --dash_rampup 0.35 \
#     --dash_temporal \
#     --dash_weight_schedule cosine \
#     --loss_balance \
#     --consistency_target_ratio 0.2
# check_exit_status "$experiment_name"


echo "**************************************************"
echo "All DASH-HiVT experiments completed successfully!"
echo "**************************************************"