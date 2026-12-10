# Kimi-K2.5 2-Node Training (H200)

中文说明：从仓库根目录运行，Ray setup 脚本默认端口为 `6380`。两节点默认使用通用 sample_conversations 数据；本页的 Kimi 多模态样例需通过 `dataset.train_data_path` 显式选择。这里的 head/worker 角色布局是部署目标；默认 placement 按实际节点/GPU 映射排序，不保证训练恰好落在 Ray head。需要固定节点时使用 `training.placement_strategy=custom` 与双方的节点 IP 列表。延迟分词保留媒体引用，教师返回最终 token 后再构建监督 mask；只有字符串图片占位符不能提供像素数据。

Example 2-node setup for training an Eagle3 draft model for Kimi-K2.5 on H200 GPUs.

## Prerequisites

- 2 nodes with 16 GPUs total:
  - Node 0 (head): 8 GPUs for training
  - Node 1 (worker): 8 GPUs for inference (TP=8)
- Model access to `moonshotai/Kimi-K2.5`
- Mooncake transport configured for your network. The YAML enables RDMA and lists `mlx5_7,mlx5_8,mlx5_9,mlx5_10,mlx5_11`; replace this list for your machines or select TCP.
- Optionally validate model loading with `launch_sglang_server.sh`, then stop that standalone server before training so it does not retain the inference GPUs.

## Config

Uses [`configs/sglang_kimi_k25_2node.yaml`](../../configs/sglang_kimi_k25_2node.yaml) with draft model config [`configs/draft_models/kimi_k25_eagle3.json`](../../configs/draft_models/kimi_k25_eagle3.json).

## Dataset format

The dataset is a JSONL file where each row has a `conversations` field containing an OpenAI-style conversation. See [`examples/data/sample_kimi_k25_conversations.jsonl`](../data/sample_kimi_k25_conversations.jsonl) for complete examples covering text-only, multimodal (single/multi-image), system messages, multi-turn, and tool calls.

Example (multimodal with image):

```json
{
  "id": "kimi_mm_001",
  "conversations": [
    {
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://upload.wikimedia.org/...jpg"}},
        {"type": "text", "text": "What animal is in this image?"}
      ]
    },
    {
      "role": "assistant",
      "content": "<think>The image shows a domestic cat.</think>This is a cat."
    }
  ]
}
```

Key points:

- Set `dataset.chat_template=kimi-k25-vlm` and `inference.sglang.enable_multimodal=true` in your config.
- The bundled examples use `<think>...</think>` blocks for reasoning responses; this is a data convention, not a blanket requirement for every assistant message.
- For multimodal samples, use OpenAI-style list content with `image_url` or `image` fields — the pipeline extracts URLs for the SGLang engine and replaces image items with `<|image|>` placeholders for tokenization.
- Plain-string `<|image|>` placeholders tokenize correctly but won't send pixel data to the engine — always use list-of-dicts content for multimodal samples.
- For images in remote storage (S3, GCS, etc.), use pre-signed URLs so the engine can fetch them without credentials.

## How to run

### 1. Start the Ray cluster

On the **head node** (node 0):

```bash
NODE_ROLE=head bash examples/kimi-k25-2node-h200/setup_ray_cluster.sh
```

On the **worker node** (node 1):

```bash
HEAD_IP=<node0_ip> NODE_ROLE=worker bash examples/kimi-k25-2node-h200/setup_ray_cluster.sh
```

### 2. Launch training

On the **head node**:

```bash
RAY_ADDRESS=<node0_ip>:6380 bash examples/kimi-k25-2node-h200/run.sh
```

## Scripts

| Script | Purpose |
|--------|---------|
| `setup_ray_cluster.sh` | Start Ray head/worker nodes |
| `run.sh` | Launch training (run on head node after cluster is ready) |
| `launch_sglang_server.sh` | Reference: standalone SGLang server launch for Kimi-K2.5 |

## Common customizations

```bash
# Override GPU counts
TRAIN_GPUS=8 INFERENCE_GPUS=8 bash examples/kimi-k25-2node-h200/run.sh

# Override config
CONFIG_FILE=path/to/custom.yaml bash examples/kimi-k25-2node-h200/run.sh

# Pass extra overrides
bash examples/kimi-k25-2node-h200/run.sh training.learning_rate=1e-5
```
