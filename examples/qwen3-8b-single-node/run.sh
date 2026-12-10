#!/bin/bash
# 通用单节点启动包装：首参数若是存在的文件则作为配置，否则保留给后续CLI覆盖解析。
# 实际默认可见8卡，但请求2张训练卡+2张推理卡；每引擎2卡、TP=2，因此是一份TP教师而非两个独立副本。
# 上面的英文布局简介可能与实际参数不同，以最后的 train_entry 参数及其覆盖顺序为准。
# Train with SGLang/vLLM async inference (multi-GPU version)
#
# GPU allocation (default: 4 GPUs total):
#   - 2 GPUs for inference (one teacher replica with tensor parallelism TP=2)
#   - 2 GPUs for training (DP/FSDP: model sharded across 2 GPUs)
#
# Usage:
#   ./examples/qwen3-8b-single-node/run.sh [CONFIG_FILE] [EXTRA_ARGS...]
#
# Examples:
#   # Run with default multi-GPU config
#   ./examples/qwen3-8b-single-node/run.sh
#
#   # Run with custom config
#   ./examples/qwen3-8b-single-node/run.sh configs/sglang_qwen3_8b.yaml
#
#   # Run with extra args
#   ./examples/qwen3-8b-single-node/run.sh configs/sglang_qwen3_8b.yaml training.num_train_steps=10

set -euo pipefail
set -x

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
ROOT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
export TORCHINDUCTOR_CACHE_DIR="$ROOT_DIR/cache/compiled_kernels"
export TORCHSPEC_LOG_LEVEL=INFO

CONFIG_FILE="${1:-$ROOT_DIR/configs/sglang_qwen3_8b.yaml}"
if [[ -f "$CONFIG_FILE" ]]; then
    shift 1 || true
elif [[ -f "$ROOT_DIR/$CONFIG_FILE" ]]; then
    CONFIG_FILE="$ROOT_DIR/$CONFIG_FILE"
    shift 1 || true
else
    CONFIG_FILE="$ROOT_DIR/configs/sglang_qwen3_8b.yaml"
fi

# Derive the tp_size override block from the config's engine type ("sgl" -> "sglang").
# `|| true` so a config without a literal inference_engine_type line falls back below instead of tripping set -e.
# 这里grep原始YAML而非OmegaConf合并结果；带引号/插值或CLI切换engine时TP_BLOCK未必同步变化。
ENGINE_TYPE=$(grep -oE "inference_engine_type:[[:space:]]*[a-zA-Z]+" "$CONFIG_FILE" | awk '{print $2}' || true)
case "$ENGINE_TYPE" in
    sgl) TP_BLOCK=sglang ;;
    *)   TP_BLOCK="${ENGINE_TYPE:-sglang}" ;;
esac

IFS=',' read -ra GPU_ARRAY <<< "$CUDA_VISIBLE_DEVICES"
TOTAL_GPUS=${#GPU_ARRAY[@]}

TRAIN_GPUS=2
INFERENCE_GPUS=2

LOCAL_IP=$(python3 -c "import socket; s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(('8.8.8.8', 80)); print(s.getsockname()[0]); s.close()")

echo "=============================================="
echo "Train with async inference"
echo "=============================================="
echo "Config: $CONFIG_FILE (nested format)"
echo "Total GPUs: $TOTAL_GPUS (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
echo "  - Training GPUs: $TRAIN_GPUS (FSDP/DP - model sharded)"
echo "  - Inference GPUs: $INFERENCE_GPUS (duplicate - full model per engine)"
echo "Local IP: $LOCAL_IP"
echo "Extra args: $*"
echo "=============================================="

if [[ "$TOTAL_GPUS" -lt $((TRAIN_GPUS + INFERENCE_GPUS)) ]]; then
    echo "Error: Not enough GPUs available. Total GPUs: $TOTAL_GPUS, Required: $((TRAIN_GPUS + INFERENCE_GPUS))"
    exit 1
fi

# TODO: unify tp_size config across sglang/vllm backends
# 末尾 "$@" 作为更晚的dotlist覆盖值传入；脚本前面打印的GPU/配置值可能不是最终生效值。
# 解析器以CWD处理部分本地路径；本脚本定位ROOT_DIR不等于已经cd到仓库根目录。
python3 -m torchspec.train_entry \
    --config "$CONFIG_FILE" \
    training.training_num_gpus_per_node="$TRAIN_GPUS" \
    inference.inference_num_gpus="$INFERENCE_GPUS" \
    inference.inference_num_gpus_per_engine=2 \
    inference.inference_num_gpus_per_node="$TOTAL_GPUS" \
    inference.${TP_BLOCK}.tp_size=2 \
    "$@"

echo "=============================================="
echo "Training completed!"
echo "=============================================="
