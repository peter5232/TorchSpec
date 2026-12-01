#!/bin/bash
# 单节点 HF 教师示例：默认2张训练卡+1张教师卡，teacher按已知序列前向采集特征。
# 脚本打印可见卡数但没有在此验证至少3卡；GPU总资源是否满足仍由启动流程判定。
# Train with HF backend (HFEngine + HFTargetModel)
#
# GPU allocation (default: 3 GPUs):
#   - 1 GPU for inference (HFEngine with HFTargetModel)
#   - 2 GPUs for training (FSDP/DP: draft model sharded across 2 GPUs)
#
# Usage:
#   ./examples/hf-quickstart/run.sh [EXTRA_ARGS...]
#
# Examples:
#   ./examples/hf-quickstart/run.sh
#   ./examples/hf-quickstart/run.sh training.num_train_steps=20

set -euo pipefail
set -x

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2}
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
ROOT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
export TORCHINDUCTOR_CACHE_DIR="$ROOT_DIR/cache/compiled_kernels"
export TORCHSPEC_LOG_LEVEL=INFO

CONFIG_FILE="$ROOT_DIR/configs/hf_qwen3_8b.yaml"

IFS=',' read -ra GPU_ARRAY <<< "$CUDA_VISIBLE_DEVICES"
TOTAL_GPUS=${#GPU_ARRAY[@]}

TRAIN_GPUS=2
INFERENCE_GPUS=1


echo "=============================================="
echo "HF Backend Training (Eagle3 Distillation)"
echo "=============================================="
echo "Config: $CONFIG_FILE"
echo "Total GPUs: $TOTAL_GPUS (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
echo "  - Training GPUs: $TRAIN_GPUS (FSDP/DP)"
echo "  - Inference GPUs: $INFERENCE_GPUS (HFTargetModel)"
echo "Extra args: $*"
echo "=============================================="

# 末尾 "$@" 作为更晚的dotlist覆盖值传入；脚本前面打印的GPU/配置值可能不是最终生效值。
# 解析器以CWD处理部分本地路径；本脚本定位ROOT_DIR不等于已经cd到仓库根目录。
python3 -m torchspec.train_entry \
    --config "$CONFIG_FILE" \
    training.training_num_gpus_per_node="$TRAIN_GPUS" \
    inference.inference_engine_type="hf" \
    inference.inference_num_gpus="$INFERENCE_GPUS" \
    inference.inference_num_gpus_per_engine=1 \
    inference.inference_num_gpus_per_node="$TOTAL_GPUS" \
    "$@"

echo "=============================================="
echo "Training completed!"
echo "=============================================="
