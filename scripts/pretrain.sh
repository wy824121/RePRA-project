#!/bin/bash
# RePRA offline training script
# Follows the style of script/Cross-Rag-pretrain.sh in Cross-RAG

set -e

# ---------- Config ----------
PRETRAIN_DATA_PATH="${PRETRAIN_DATA_PATH:-./data/pretrain_corpus.csv}"
PRETRAIN_DATASET="csv"
PRETRAIN_NAME="${PRETRAIN_NAME:-pretrain}"
DATA_ROOT="./data"
LOOKBACK_LENGTH=144
PREDICTION_LENGTH=36
COARSE_SIZE=20
RESIDUAL_THRESHOLD=0.1
MAX_CANDIDATES=10
BATCH_SIZE=32
LEARNING_RATE=0.0002
TRAIN_EPOCHS=50
PATIENCE=10
SEED=42
MODEL_NAME="repra_base"
DEVICE="cuda"
GPU_ID=0

# ---------- Step 1: Build the offline retrieval database ----------
echo "=========================================="
echo "Step 1: Build the offline retrieval database"
echo "=========================================="
python retrieval_build.py \
    --dataset ${PRETRAIN_DATASET} \
    --data_path ${PRETRAIN_DATA_PATH} \
    --dataset_name ${PRETRAIN_NAME} \
    --lookback_length ${LOOKBACK_LENGTH} \
    --prediction_length ${PREDICTION_LENGTH} \
    --stride 1 \
    --output_dir ./retrieval_database

# ---------- Step 2: Offline training on the disjoint Chronos corpus ----------
echo ""
echo "=========================================="
echo "Step 2: Train the RePRA model offline"
echo "=========================================="
python train.py \
    --pretrain_data_path ${PRETRAIN_DATA_PATH} \
    --pretrain_dataset ${PRETRAIN_DATASET} \
    --pretrain_name ${PRETRAIN_NAME} \
    --data_root ${DATA_ROOT} \
    --lookback_length ${LOOKBACK_LENGTH} \
    --prediction_length ${PREDICTION_LENGTH} \
    --coarse_size ${COARSE_SIZE} \
    --residual_threshold ${RESIDUAL_THRESHOLD} \
    --max_candidates ${MAX_CANDIDATES} \
    --batch_size ${BATCH_SIZE} \
    --learning_rate ${LEARNING_RATE} \
    --train_epochs ${TRAIN_EPOCHS} \
    --patience ${PATIENCE} \
    --seed ${SEED} \
    --model_name ${MODEL_NAME} \
    --device ${DEVICE} \
    --gpu_id ${GPU_ID}

echo ""
echo "Training finished! The model is saved under ./checkpoints/${MODEL_NAME}/"
