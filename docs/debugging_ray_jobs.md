> **中文阅读入口：Ray 作业、日志与初始化排查。** 从[原理与源码导读](reading-guide/zh/startup-resources-walkthrough.md)建立阅读顺序，再查[配套细节](reading-guide/zh/deployment-scripts-walkthrough.md)。下文已按本地实现校订；历史实验与外部后端边界另行标注。

# Debugging Ray Jobs in TorchSpec

中文说明：先确认连接的是哪一个 Ray 集群，再定位 actor 所在节点与 PID。`session_latest` 是每台机器自己的会话，不能只查 head 日志；通配符必须放在引号外才会展开。初始化日志可交错，等待 GPU 总量最多 300 秒不等于 placement bundle 的 ready 等待也有同样超时，后者仍可能因资源不可调度而继续等待。

Reference for diagnosing stuck, slow, or failing distributed training runs.

## Log Locations

### 1. Main training log (driver stdout/stderr)

The Kimi multi-node wrappers tee driver output to `running_logs/`. The HF and Qwen3 single-node wrappers leave stdout/stderr on the terminal; redirect them explicitly if a persistent driver log is needed:

```bash
ls -lt running_logs/ | head -5
tail -f running_logs/<latest>.log
```

The filename encodes the recipe and timestamp, e.g. `kimi25_3node_train_20260220_020357.log`.

### 2. Ray worker logs (per-actor, most detailed)

Each Ray actor (SglEngine, TrainerActor, MooncakeMaster) gets its own `worker-*.out` (stdout) and `worker-*.err` (stderr) files. Application-level logs (Python `logging`) go to **stderr**.

The Ray temp dir varies by recipe:

| Recipe | RAY_TEMP_DIR |
|--------|-------------|
| Kimi 2-node / 3-node setup scripts | `/tmp/ray_torchspec_kimi25_$(id -u)` |
| HF / Qwen3 single-node wrappers | Ray default or the attached cluster's configured temp directory |
| default Ray | `/tmp/ray` |

```bash
RAY_TEMP_DIR="/tmp/ray_torchspec_kimi25_$(id -u)"  # adjust per recipe

# List most recently active workers
ls -lt "$RAY_TEMP_DIR/session_latest/logs/"worker-*.err | head -10

# Tail all worker stderr (noisy but complete)
tail -f "$RAY_TEMP_DIR/session_latest/logs/"worker-*.err

# Find a specific actor type
grep -l "TrainerActor\|SglEngine\|MooncakeMaster" "$RAY_TEMP_DIR/session_latest/logs/"worker-*.err
```

### 3. Ray system logs

```bash
# Raylet health (updates every few seconds when cluster is alive)
ls -lt "$RAY_TEMP_DIR/session_latest/logs/raylet.out"

# GCS server
tail "$RAY_TEMP_DIR/session_latest/logs/gcs_server.out"

# Monitor log (cluster-level events, autoscaling, errors)
tail "$RAY_TEMP_DIR/session_latest/logs/monitor.log"
```

### 4. Environment variable for log verbosity

```bash
export TORCHSPEC_LOG_LEVEL=DEBUG   # default is INFO; DEBUG gives per-step detail
export NCCL_DEBUG=INFO             # NCCL connection/transport debugging
```

## Startup Sequence & What to Expect

The training entry point (`torchspec/train_entry.py → train_async_no_generation`) has the following major phases. Dataset loading runs asynchronously alongside placement and Mooncake initialization, so log lines need not follow a strict order. Durations below are historical examples, not timeouts or guarantees:

| Phase | What happens | Visible in main log | Typical duration |
|-------|-------------|-------------------|-----------------|
| 1. Config & dataset | Parse YAML, load dataset | `Dataset loaded on controller: N train, M eval` | seconds |
| 2. Placement groups | Reserve GPUs, probe node/GPU mapping | `bundle N, actual_bundle_index: M, node: ...` | seconds |
| 3. Mooncake master | Launch mooncake subprocess actor | `Auto-resolved mooncake master_server_address` | seconds |
| 4. TrainerActor init | NCCL process group, FSDP2 model init | `Device mesh (1D)`, `Draft model: N trainable` (in worker-*.err) | ~1 min |
| 5. SglEngine init | **Model shard loading** → KV cache → CUDA graphs | `Multi-thread loading shards: N%` | **5–15 min for large models** |
| 6. Queue wiring | Connect Ray metadata queues; tensors travel through Mooncake | `set_train_queue` | seconds |
| 7. Training loop | Dispatch + train steps | `Training: N%` progress bar | ongoing |

**Phase 5 is the most common "looks stuck" phase.** After shards finish loading (100%), SGLang silently allocates KV cache and captures CUDA graphs — no output for several minutes.

## Quick Diagnostic Commands

### Is the cluster alive?

```bash
ray status   # or: ray status --address 127.0.0.1:6380
```

### Is anything still running?

```bash
RAY_TEMP_DIR="/tmp/ray_torchspec_kimi25_$(id -u)"

# Recent raylet.out writes indicate activity; use ray status to inspect cluster state
stat "$RAY_TEMP_DIR/session_latest/logs/raylet.out" | grep Modify

# Check if worker logs are still being written
ls -lt "$RAY_TEMP_DIR/session_latest/logs/"worker-*.err | head -3
```

### What phase are we in?

```bash
# Check the main log's last lines
tail -20 running_logs/<latest>.log

# Check the most recent worker stderr for actual progress
tail -30 "$(ls -t $RAY_TEMP_DIR/session_latest/logs/worker-*.err | head -1)"
```

### GPU utilization (are GPUs doing work?)

```bash
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv
# or watch continuously:
watch -n 2 nvidia-smi
```

### Check for OOM or crashes in worker logs

```bash
grep -i "error\|OOM\|killed\|exception\|traceback" "$RAY_TEMP_DIR/session_latest/logs/"worker-*.err | tail -20
```

## Common Failure Modes

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| Stuck after placement group creation | Workers haven't joined Ray cluster yet | Check `ray status` for expected GPU count; verify worker nodes ran `ray start` |
| `Multi-thread loading shards` stalls at <100% | Slow NFS/disk or OOM during model load | Check `dmesg` for OOM kills; check disk I/O with `iostat` |
| Shards 100% complete but no further output for >10 min | CUDA graph capture hung or KV cache OOM | Check `nvidia-smi` for GPU memory; check worker-*.err for CUDA errors |
| `NCCL timeout` or `dist.init_process_group` hangs | Network interface mismatch across nodes | Ensure `NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME`, `TP_SOCKET_IFNAME` match on all nodes |
| `Failed to establish connection to the metrics exporter agent` | Ray metrics exporter connection issue | Check actor health separately; metrics export can fail while training continues |
| `RayActorError` in main log | Actor crashed on remote node | Find the specific worker-*.err by PID from the error message |
| Training runs but loss is NaN | Gradient explosion or data issue | Check `max_grad_norm`, inspect data with `save_debug_train_data` |

## Multi-Node Specifics

- **Worker node logs** are on the worker machines, not the head node. SSH to the worker and check its `$RAY_TEMP_DIR/session_latest/logs/`.
- Ray deduplicates repeated worker output in the driver log (`[repeated Nx across cluster]`), so the main log may hide individual node progress. Always check worker-*.err on each node.
- The PID and IP shown in the main log (e.g. `(SglEngine pid=514428, ip=10.0.0.2)`) let you identify which node to SSH to.
