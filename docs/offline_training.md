> **中文阅读入口：离线数据回放与在线消费契约的复用。** 从[原理与源码导读](reading-guide/zh/offline-walkthrough.md)建立阅读顺序，再查[配套细节](reading-guide/zh/system-tests-walkthrough.md)。下文已按本地实现校订；历史实验与外部后端边界另行标注。

# Offline Training

中文说明：离线只是将教师计算与草稿训练分时执行，并没有绕过统一消费协议。物化保存 token、监督 mask、特征及 norm 边界元信息，回放要保持辅助层选择和词表映射一致；元信息检查不能证明任意新配置都与旧数据兼容。单卡是每一阶段各用一张卡，不是教师和训练同时驻留一张卡。

Offline training lets you run target-model inference once, save the hidden
states, and reuse them for draft-model training. This is useful for development
because training no longer needs a target inference GPU, thus you can test your
workflows on only 1 GPU. **Warning:** This workflow is not optimized for
throughput yet.

## One GPU, bundled sample data

Run these commands from the TorchSpec repository root.

```bash
conda activate torchspec
```

### 1. Save the target hidden states

```bash
python -m torchspec.offline.generate \
  --config configs/sglang_qwen3_8b_dflash.yaml \
  --output outputs/qwen3-8b-dflash-offline-1000 \
  inference.inference_num_gpus=1 \
  inference.inference_num_gpus_per_node=1
```

This runs Qwen3-8B with SGLang on one GPU. The config uses the bundled sample
dataset. The number of replay records is the number of accepted source samples after preprocessing, filtering and ID deduplication; neither the output directory name nor this command imposes a 1,000-sample limit. Disk use depends on sequence lengths, captured layers and dtype.

Materialization reuses an existing output directory and skips duplicate records when saving. It still reloads the source dataset and may rerun inference for those IDs; it is not a resume of GPU execution from the last completed sample. Keep the source/model semantics unchanged when reusing a directory. Add `--overwrite` to replace the existing directory.

### 2. Train from the saved data

```bash
python -m torchspec.train_entry \
  --config configs/sglang_qwen3_8b_dflash.yaml \
  inference.inference_engine_type=offline \
  inference.offline.data_path=outputs/qwen3-8b-dflash-offline-1000 \
  inference.offline.num_engines=1 \
  training.training_num_gpus_per_node=1 \
  output_dir=outputs/qwen3-8b-dflash-offline-dev
```

This uses one GPU for training and CPU offline replay engine actors; it does not load a live target inference model. Ray queues and Mooncake remain in the replay data path. The
saved dataset can be reused for as many training runs as needed.

## Use your own data

Override the dataset path while materializing:

```bash
python -m torchspec.offline.generate \
  --config configs/sglang_qwen3_8b_dflash.yaml \
  --output /path/to/offline-data \
  dataset.train_data_path=/path/to/train.jsonl \
  inference.inference_num_gpus=1 \
  inference.inference_num_gpus_per_node=1
```

Then pass that output directory to
`inference.offline.data_path` when training.

The materialization and training configs must describe the same target model,
tokenizer, draft method, and hidden-state layout. Target-model weights must
remain available during training because TorchSpec still uses the target
embedding, normalization, and LM-head weights.

Offline training does not currently support USP or `train_with_decode`.
