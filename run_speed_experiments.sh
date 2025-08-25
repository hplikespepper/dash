#!/bin/bash

# HiVT Speed-based Training Experiments
# This script runs training on 4 different speed interval datasets

echo "Starting HiVT training experiments for different speed intervals..."

# Define the speed intervals and corresponding paths
declare -a SPEED_INTERVALS=("0_5" "5_10" "10_15" "15_inf")
declare -a DATA_PATHS=("./low_speed/v_0_5" "./low_speed/v_5_10" "./low_speed/v_10_15" "./low_speed/v_15_inf")
declare -a RESULT_DIRS=("hp_result_0_5" "hp_result_5_10" "hp_result_10_15" "hp_result_15_inf")

# Common training parameters
EMBED_DIM=64
GPUS=2

# Loop through each speed interval
for i in "${!SPEED_INTERVALS[@]}"; do
    SPEED_INTERVAL=${SPEED_INTERVALS[$i]}
    DATA_PATH=${DATA_PATHS[$i]}
    RESULT_DIR=${RESULT_DIRS[$i]}
    
    echo "=========================================="
    echo "Training on speed interval: ${SPEED_INTERVAL} m/s"
    echo "Data path: ${DATA_PATH}"
    echo "Result directory: ${RESULT_DIR}"
    echo "=========================================="
    
    # Check if data directory exists
    if [ ! -d "${DATA_PATH}" ]; then
        echo "Warning: Data directory ${DATA_PATH} does not exist. Skipping..."
        continue
    fi
    
    # Create result directory if it doesn't exist
    mkdir -p "${RESULT_DIR}"
    
    # Run training
    python train.py \
        --root "${DATA_PATH}" \
        --embed_dim "${EMBED_DIM}" \
        --default_root_dir "${RESULT_DIR}" \
        --gpus "${GPUS}"
    
    # Check if training completed successfully
    if [ $? -eq 0 ]; then
        echo "Training completed successfully for speed interval ${SPEED_INTERVAL}"
    else
        echo "Error: Training failed for speed interval ${SPEED_INTERVAL}"
        exit 1
    fi
    
    echo "Finished training for speed interval: ${SPEED_INTERVAL}"
    echo ""
done

echo "All speed interval experiments completed!"
echo "Results are saved in the following directories:"
for result_dir in "${RESULT_DIRS[@]}"; do
    echo "  - ${result_dir}"
done