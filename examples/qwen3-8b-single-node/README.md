# SGLang Single-Node

中文说明：从仓库根目录运行，首个参数可传配置文件路径，不加 `--config`；其余参数为 dotlist 覆盖。默认 `CUDA_VISIBLE_DEVICES` 列出 8 张卡，但实际只申请 4 张。切换后端时优先传对应 YAML，脚本根据 YAML 中的引擎字段选择 TP 参数段；仅在末尾改引擎名不会重新计算这个段。

Demo of disaggregated training with SGLang async inference engine.

## Prerequisites

- 4+ GPUs (2 inference + 2 training by default)
- Model access to `Qwen/Qwen3-8B`
- SGLang installed (for example, via the SGLang option in `tools/build_conda.sh`)

## Config

The wrapper loads [`configs/sglang_qwen3_8b.yaml`](../../configs/sglang_qwen3_8b.yaml) and overrides its GPU settings:
- **Backend:** SGLang engine with async inference
- **Training:** 2 GPUs with FSDP, flex_attention
- **Inference:** one replica across 2 GPUs (TP=2, `inference_num_gpus_per_engine=2`). Running the YAML directly instead uses one inference GPU with TP=1.

## How to run

```bash
./examples/qwen3-8b-single-node/run.sh
```

With a custom config:

```bash
./examples/qwen3-8b-single-node/run.sh configs/sglang_qwen3_8b.yaml
```

Override settings:

```bash
./examples/qwen3-8b-single-node/run.sh configs/sglang_qwen3_8b.yaml training.num_train_steps=10
```

## What to expect

Training launches with SGLang serving the target model for inference. Loss and accuracy depend on the data and configuration; inspect them over multiple steps. Logs are printed to stdout/stderr; this wrapper does not tee a log file.

## Common customizations

```bash
# Use all 8 GPUs (two TP=2 inference replicas + 4 training GPUs)
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./examples/qwen3-8b-single-node/run.sh \
    training.training_num_gpus_per_node=4 \
    inference.inference_num_gpus=4
```
