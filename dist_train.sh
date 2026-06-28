#!/bin/bash
set -euo pipefail

mode="${1:-stanford2d3d}"
now=$(date +"%Y%m%d_%H%M%S")

epochs="${EPOCHS:-20}"
bs="${BATCH_SIZE:-2}"
gpus="${GPUS:-8}"
lr="${LR:-5e-5}"
encoder="${ENCODER:-vitl}"
img_size="${IMG_SIZE:-504,1008}"
min_depth="${MIN_DEPTH:-0.01}"
split_root="${SPLIT_ROOT:-dataset/splits}"
pretrained_from="${PRETRAINED_FROM:-checkpoint/depth_anything_v2_metric_hypersim_vitl.pth}"

case "$mode" in
    matterport3d)
        dataset="matterport3d"
        depth_type="metric"
        max_depth="${MAX_DEPTH:-10.0}"
        save_path="${SAVE_PATH:-exp/matterport3d_metric}"
        extra_args=(--matterport-root "${MATTERPORT_ROOT:?Set MATTERPORT_ROOT to the Matterport3D dataset directory}")
        ;;
    stanford2d3d)
        dataset="stanford2d3d"
        depth_type="metric"
        max_depth="${MAX_DEPTH:-10.0}"
        save_path="${SAVE_PATH:-exp/stanford2d3d_metric}"
        extra_args=(--stanford-root "${STANFORD_ROOT:?Set STANFORD_ROOT to the Stanford2D3D dataset directory}")
        ;;
    zero_shot)
        dataset="synthetic"
        depth_type="ssi"
        max_depth="${MAX_DEPTH:-1.0}"
        save_path="${SAVE_PATH:-exp/synthetic_zero_shot_ssi}"
        extra_args=(
            --structured3d-root "${STRUCTURED3D_ROOT:?Set STRUCTURED3D_ROOT to the Structured3D dataset directory}"
            --deep360-root "${DEEP360_ROOT:?Set DEEP360_ROOT to the Deep360 dataset directory}"
            --matterport-root "${MATTERPORT_ROOT:?Set MATTERPORT_ROOT to the Matterport3D dataset directory for zero-shot evaluation}"
            --stanford-root "${STANFORD_ROOT:?Set STANFORD_ROOT to the Stanford2D3D dataset directory for zero-shot evaluation}"
        )
        ;;
    *)
        echo "Usage: $0 [matterport3d|stanford2d3d|zero_shot]"
        exit 1
        ;;
esac

mkdir -p "$save_path"

master_port="${MASTER_PORT:-$((RANDOM % 1000 + 29000))}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

cmd=(
    torchrun
    --nproc_per_node="$gpus"
    --nnodes=1
    --node_rank=0
    --master_addr="localhost"
    --master_port="$master_port"
    train.py
    --epochs "$epochs"
    --encoder "$encoder"
    --bs "$bs"
    --lr "$lr"
    --save-path "$save_path"
    --dataset "$dataset"
    --depth-type "$depth_type"
    --img-size "$img_size"
    --min-depth "$min_depth"
    --max-depth "$max_depth"
    --pretrained-from "$pretrained_from"
    --split-root "$split_root"
    "${extra_args[@]}"
)

echo "Starting $mode training with command:"
echo "${cmd[@]}"
"${cmd[@]}" 2>&1 | tee -a "${save_path}/${now}.log"
