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

# # 实验1: 基线HiVT (无DASH)
# experiment_name="实验1: 基线HiVT (无DASH)"
# echo "=========================================="
# echo "$experiment_name"
# echo "=========================================="
# python train.py \
#     --root ../data_forecasting/ \
#     --embed_dim 64 \
#     --gpus 2 \
#     --max_epochs 64 \
#     --default_root_dir results/baseline_hivt \
#     --min_radius 20.0 \
#     --max_radius 80.0 \
#     --speed_scale_factor 3.0
# check_exit_status "$experiment_name"

# 实验2: DASH-HiVT (标准配置)
experiment_name="实验2: DASH-HiVT (标准配置)"
echo "=========================================="
echo "$experiment_name"
echo "=========================================="
python train_dash.py \
    --root ../data_forecasting/ \
    --embed_dim 64 \
    --gpus 2 \
    --max_epochs 64 \
    --default_root_dir results_2/dash_hivt_standard \
    --min_radius 20.0 \
    --max_radius 80.0 \
    --speed_scale_factor 3.0 \
    --enable_dash \
    --dash_weight 0.5 \
    --dash_warmup 0.2 \
    --dash_rampup 0.4 \
    --dash_temporal \
    --dash_weight_schedule cosine
check_exit_status "$experiment_name"

# # 实验4-7: 权重敏感性分析(渐进)
# for weight in 0.1 0.2 0.3 0.4 0.6 1; do
#     experiment_name="实验: DASH-HiVT (权重=${weight}, 渐进)"
#     echo "=========================================="
#     echo "$experiment_name"
#     echo "=========================================="
#     python train_dash.py \
#         --root ../data_forecasting/ \
#         --embed_dim 64 \
#         --gpus 2 \
#         --max_epochs 64 \
#         --default_root_dir results_2/dash_hivt_weight_${weight}_gradual \
#         --min_radius 20.0 \
#         --max_radius 80.0 \
#         --speed_scale_factor 3.0 \
#         --enable_dash \
#         --dash_weight ${weight} \
#         --dash_warmup 0.2 \
#         --dash_rampup 0.4 \
#         --dash_temporal \
#         --dash_weight_schedule cosine
#     check_exit_status "$experiment_name"
# done

# # 实验3: DASH-HiVT (无时间加权的轨迹mse损失)
# experiment_name="实验3: DASH-HiVT (无时间加权的轨迹mse损失)"
# echo "=========================================="
# echo "$experiment_name"
# echo "=========================================="
# python train_dash.py \
#     --root ../data_forecasting/ \
#     --embed_dim 64 \
#     --gpus 2 \
#     --max_epochs 64 \
#     --default_root_dir results/dash_hivt_no_temporal \
#     --min_radius 20.0 \
#     --max_radius 80.0 \
#     --speed_scale_factor 3.0 \
#     --enable_dash \
#     --dash_weight 0.1 \
#     --dash_warmup 0.3 \
#     --dash_rampup 0.4
# check_exit_status "$experiment_name"

# # 实验8-11: 权重敏感性分析(无渐进)
# for weight in 0.05 0.1 0.2 0.3; do
#     experiment_name="实验: DASH-HiVT (权重=${weight}, 无渐进)"
#     echo "=========================================="
#     echo "$experiment_name"
#     echo "=========================================="
#     python train_dash.py \
#         --root ../data_forecasting/ \
#         --embed_dim 64 \
#         --gpus 2 \
#         --max_epochs 64 \
#         --default_root_dir results/dash_hivt_weight_${weight}_no_gradual \
#         --min_radius 20.0 \
#         --max_radius 80.0 \
#         --speed_scale_factor 3.0 \
#         --enable_dash \
#         --dash_weight ${weight} \
#         --dash_warmup 0.0 \
#         --dash_rampup 0.0 \
#         --dash_temporal
#     check_exit_status "$experiment_name"
# done

# # 实验12-14: 预热/增长比例分析
# experiment_name="实验12: DASH-HiVT (无预热)"
# echo "=========================================="
# echo "$experiment_name"
# echo "=========================================="
# python train_dash.py \
#     --root ../data_forecasting/ \
#     --embed_dim 64 \
#     --gpus 2 \
#     --max_epochs 64 \
#     --default_root_dir results/dash_hivt_no_warmup \
#     --min_radius 20.0 \
#     --max_radius 80.0 \
#     --speed_scale_factor 3.0 \
#     --enable_dash \
#     --dash_weight 0.1 \
#     --dash_warmup 0.0 \
#     --dash_rampup 0.5 \
#     --dash_temporal
# check_exit_status "$experiment_name"

# experiment_name="实验13: DASH-HiVT (快速增长)"
# echo "=========================================="
# echo "$experiment_name"
# echo "=========================================="
# python train_dash.py \
#     --root ../data_forecasting/ \
#     --embed_dim 64 \
#     --gpus 2 \
#     --max_epochs 64 \
#     --default_root_dir results/dash_hivt_fast_rampup \
#     --min_radius 20.0 \
#     --max_radius 80.0 \
#     --speed_scale_factor 3.0 \
#     --enable_dash \
#     --dash_weight 0.1 \
#     --dash_warmup 0.1 \
#     --dash_rampup 0.2 \
#     --dash_temporal
# check_exit_status "$experiment_name"

# experiment_name="实验14: DASH-HiVT (长预热)"
# echo "=========================================="
# echo "$experiment_name"
# echo "=========================================="
# python train_dash.py \
#     --root ../data_forecasting/ \
#     --embed_dim 64 \
#     --gpus 2 \
#     --max_epochs 64 \
#     --default_root_dir results/dash_hivt_long_warmup \
#     --min_radius 20.0 \
#     --max_radius 80.0 \
#     --speed_scale_factor 3.0 \
#     --enable_dash \
#     --dash_weight 0.1 \
#     --dash_warmup 0.5 \
#     --dash_rampup 0.3 \
#     --dash_temporal
# check_exit_status "$experiment_name"

echo "**************************************************"
echo "All DASH-HiVT experiments completed successfully!"
echo "**************************************************"