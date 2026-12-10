# Examples

中文说明：先区分 YAML 本身与 `run.sh` 追加的覆盖值；单节点 Qwen 包装脚本会把单卡教师改为 TP=2。配置文件中的本地数据路径相对 YAML 所在目录，命令行数据路径与输出目录相对当前工作目录，因此以下示例统一从仓库根目录运行。

Training examples ordered from simplest to most advanced. Run the commands from the repository root.

| Example | GPUs | Backend | Model | Nodes | Difficulty |
|---------|------|---------|-------|-------|------------|
| [hf-quickstart](hf-quickstart/) | 3 | HuggingFace | Qwen3-8B | 1 | Easiest |
| [qwen3-8b-single-node](qwen3-8b-single-node/) | 4+ | SGLang | Qwen3-8B | 1 | Easy |
| [kimi-k25-2node-h200](kimi-k25-2node-h200/) | 16 | SGLang | Kimi-K2.5 | 2 | Advanced |
| [kimi-k25-3node-h100](kimi-k25-3node-h100/) | 24 | SGLang | Kimi-K2.5 | 3 | Advanced |

## Quick start

If you just want to try TorchSpec locally, start with **hf-quickstart** (3 GPUs, no SGLang dependency):

```bash
./examples/hf-quickstart/run.sh
```

For production workloads with async inference, use **qwen3-8b-single-node**:

```bash
./examples/qwen3-8b-single-node/run.sh
```

## Switching inference backends

The distributed examples use SGLang; hf-quickstart uses HuggingFace. To use vLLM instead:

```bash
# Use vLLM backend with qwen3-8b-single-node example
./examples/qwen3-8b-single-node/run.sh \
    configs/vllm_qwen3_8b.yaml
```

## Data

Sample training data is in [`data/sample_conversations.jsonl`](data/sample_conversations.jsonl). HF, Qwen3 and Kimi 2-node configs use this file by default. The Kimi 3-node config has a required `dataset.train_data_path: ???`; supply a dataset override before running it.
