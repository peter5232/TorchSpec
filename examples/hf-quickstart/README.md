# HF Quickstart

中文说明：从仓库根目录运行。脚本默认可见卡为 `0,1,2`，申请 2 张训练卡和 1 张 HF 教师卡；末尾的 `key=value` 会覆盖前面的脚本参数。教师对已有 token 序列前向采集特征，`inference_batch_size=4` 是请求打包大小，HFRunner 仍逐条处理，不能理解为变长样本被拼成一个教师 batch。

Simplest entry point: trains an Eagle3 draft model using the HuggingFace backend for target model inference.

## Prerequisites

- 3 GPUs (1 inference + 2 training)
- Model access to `Qwen/Qwen3-8B`

## Config

Uses [`configs/hf_qwen3_8b.yaml`](../../configs/hf_qwen3_8b.yaml):
- **Backend:** HFEngine with HFTargetModel (no SGLang required)
- **Training:** 2 GPUs with FSDP, flex_attention
- **Inference:** 1 GPU

## How to run

```bash
./examples/hf-quickstart/run.sh
```
## Common customizations

```bash
# Adjust training steps
./examples/hf-quickstart/run.sh training.num_train_steps=50

# Change learning rate
./examples/hf-quickstart/run.sh training.learning_rate=5e-5
```
