#!/bin/bash
# RePRA zero-shot evaluation script
# Follows the style of script/Cross-Rag-zeroshot.sh in Cross-RAG

set -e

# ---------- Config ----------
DATASET="${DATASET:-milan_call}"   # milan_call / milan_internet / trentino_call / trentino_internet
DATA_ROOT="./data"
LOOKBACK_LENGTH=144
PREDICTION_LENGTH=36
COARSE_SIZE=20
RESIDUAL_THRESHOLD=0.1
MAX_CANDIDATES=10
MODEL_NAME="repra_base"
CHECKPOINT_PATH="./checkpoints/${MODEL_NAME}/checkpoint.pth"
DEVICE="cuda"
GPU_ID=0

# ---------- Step 1: Build the target retrieval database from historical data ----------
echo "=========================================="
echo "Step 1: Build the target retrieval database"
echo "=========================================="
python retrieval_build.py \
    --dataset ${DATASET} \
    --data_root ${DATA_ROOT} \
    --lookback_length ${LOOKBACK_LENGTH} \
    --prediction_length ${PREDICTION_LENGTH} \
    --stride 1 \
    --output_dir ./retrieval_database

# ---------- Step 2: Zero-shot evaluation ----------
echo ""
echo "=========================================="
echo "RePRA zero-shot evaluation"
echo "=========================================="
echo "Dataset: ${DATASET}"
echo "Prediction horizon: ${PREDICTION_LENGTH}"
echo "Model: ${MODEL_NAME}"
echo ""

python evaluate.py \
    --dataset ${DATASET} \
    --data_root ${DATA_ROOT} \
    --lookback_length ${LOOKBACK_LENGTH} \
    --prediction_length ${PREDICTION_LENGTH} \
    --coarse_size ${COARSE_SIZE} \
    --residual_threshold ${RESIDUAL_THRESHOLD} \
    --max_candidates ${MAX_CANDIDATES} \
    --checkpoint_path ${CHECKPOINT_PATH} \
    --model_name ${MODEL_NAME} \
    --device ${DEVICE} \
    --gpu_id ${GPU_ID}

echo ""
echo "Evaluation finished! Results are saved under ./results/${MODEL_NAME}/"
