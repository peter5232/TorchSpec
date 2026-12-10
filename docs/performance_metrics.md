> **中文阅读入口：吞吐、等待时间和训练指标的解释。** 从[原理与源码导读](reading-guide/zh/evaluation-metrics-walkthrough.md)建立阅读顺序，再查[配套细节](reading-guide/zh/training-step-walkthrough.md)。下文已按本地实现校订；历史实验与外部后端边界另行标注。

# Performance Metrics

中文说明：先辨认指标归属的训练步，再比较瓶颈。Eagle3 的延迟指标可能在提交下一步后才返回，`_metrics_step` 用来匹配原来的 dispatch_wait，最后一次 flush 不增加优化器更新。data_time 是 CPU 取数等待，compute_time 是 CUDA 事件区间，两者不能简单相加；optimizer_time 已包含在 compute_time 内。I/T 是观测估计，thru 是池流入滑窗速率，均不等于纯 GPU 算力或逐步真实端到端吞吐。

TorchSpec includes an opt-in performance metrics system designed to identify
pipeline bottlenecks between the asynchronous inference and synchronous training
stages.

## Enabling

Set `debug.enable_perf_metrics: true` in your YAML config, or pass the CLI
override:

```bash
python -m torchspec.train_entry --config configs/hf_qwen3_8b.yaml debug.enable_perf_metrics=true
```

When disabled (default), optional performance timers and timing-event collection are skipped; ordinary training and metric aggregation still run.

## Metrics Reference

All metrics live under the `perf/` namespace in wandb (tied to `train/step`).

### Training Metrics (per optimizer step)

| Metric | Unit | Source | Description |
|---|---|---|---|
| `perf/step_time` | seconds | `trainer.py` | Immediate aggregation uses wall-clock `train_from_queue` duration; deferred aggregation uses recorded CUDA step events. These are different timing boundaries, so compare the same path/configuration. |
| `perf/data_time` | seconds | `trainer.py` | Wall-clock time spent in the data iterator (Ray queue get + Mooncake RDMA fetch + collation + H2D copy). Measured with `time.time()` since this is CPU/network-bound work. |
| `perf/compute_time` | seconds | `trainer.py` | CUDA-event duration for forward + backward + optimizer work. Deferred metrics wait on a completion event before reading elapsed times; no device-wide `torch.cuda.synchronize()` is required. |
| `perf/optimizer_time` | seconds | `trainer.py` | Optimizer segment measured by CUDA events; included in compute time, not an additional disjoint interval. |
| `perf/train_capacity` | samples/s | `loop.py` | `global_batch_size / step_time`. A step-based rate estimate, including the waits within the selected step timing boundary; it is not a compute-only maximum. |

### Inference Metrics (recent 10-second window, reported with training metrics)

| Metric | Unit | Source | Description |
|---|---|---|---|
| `perf/infer_capacity` | samples/s | `inference_manager.py` | System-level inference capacity: `per_slot_rate * max_concurrent_slots`. Per-slot rate is computed from recent `engine.generate()` batch times. |
| `perf/infer_batch_time` | seconds | `inference_manager.py` | Average wall-clock time of a single `engine.generate.remote()` call. Measured inside the semaphore (excludes engine slot wait time). |

### Pipeline Health Metrics

| Metric | Unit | Source | Description |
|---|---|---|---|
| `perf/dispatch_wait` | seconds | `loop.py` | Wall-clock time the main loop spent waiting for the sample pool to accumulate enough samples for dispatch. High values indicate inference is the bottleneck. |

## tqdm Progress Bar

When perf metrics are enabled, the progress bar shows additional fields:

```
Training: 10%|== | loss=0.350, acc=0.830, thru=12.1, I=18.5, T=13.2, wait=0.1s, pool=24, epoch=1/10
```

| Key | Meaning |
|---|---|
| `thru` | Observed sample-pool inflow (samples/s), derived from the controller's 10-second window. It can approximate steady-state pipeline throughput, but is not a count of completed optimizer samples per second. |
| `I` | Inference capacity (samples/s) — how fast inference *could* produce if training were infinitely fast. |
| `T` | Training step rate estimate (samples/s), computed as global batch size divided by measured step time; includes waits inside that boundary. |
| `wait` | Dispatch wait time (seconds) |
| `pool` | Current sample pool size |

When perf metrics are disabled, the extra `I`, `T` and `wait` fields are omitted; ordinary loss, accuracy, acceptance-length, throughput and epoch fields remain; `pool` is also only added with perf metrics enabled.

## Bottleneck Identification Guide

### Quick diagnosis

```
if dispatch_wait >> 0:
    bottleneck = "inference"    # training is starved for data
elif pool grows over time:
    bottleneck = "training"     # inference outpaces training
```

### Drill-down within training

```
if data_time >> compute_time:
    bottleneck = "mooncake transfer / data loading"
elif compute_time >> data_time:
    bottleneck = "GPU compute (forward/backward/optimizer)"
```

### Interpreting capacity metrics

- **`I > T`**: Inference can produce data faster than training can consume.
  Training is the bottleneck. The pool will tend to grow.
- **`T > I`**: Training can consume faster than inference produces.
  Inference is the bottleneck. You'll see high `dispatch_wait`.
- **`I ~ T`**: System is balanced. Pipeline throughput (`thru`) approaches
  both capacity values.

### Example scenarios

**Scenario 1: Inference bottleneck**
```
thru=8.2, I=8.5, T=15.3, wait=2.1s, pool=0
```
Inference capacity (8.5) is much lower than training capacity (15.3).
Dispatch wait is high (2.1s per step). Pool is empty. Consider adding more
inference engines or increasing `inference_batch_size`.

**Scenario 2: Training bottleneck**
```
thru=12.1, I=25.0, T=12.3, wait=0.0s, pool=48
```
Training capacity (12.3) is much lower than inference capacity (25.0).
Dispatch wait is near zero. Pool is large and growing. Check whether
`data_time` or `compute_time` dominates to decide between optimizing Mooncake
transfer or GPU computation.

**Scenario 3: Mooncake transfer bottleneck**
```
step_time=1.2s, data_time=0.9s, compute_time=0.25s
```
Data loading takes 75% of step time. Mooncake RDMA transfer or Ray queue
latency is the sub-bottleneck. Consider increasing Mooncake buffer sizes or
reducing sequence length.

## Implementation Notes

### Why CUDA events instead of `torch.cuda.synchronize()`?

`torch.cuda.synchronize()` forces the CPU to wait for all GPU work to
complete, which **stalls the CUDA execution pipeline** and can measurably
degrade training throughput. CUDA events (`torch.cuda.Event(enable_timing=True)`)
insert non-blocking markers into the GPU stream. Recording events still has overhead. In the deferred path, `DeferredTrainMetrics.finalize()` waits for the previous step's end event (or D2H-ready event) after the next step has been submitted, then reads CPU values and event durations. The final pending metrics are flushed at loop exit. This is an event-level wait, not an absence of synchronization.

### Why `time.time()` for data loading?

Data loading involves CPU/network operations (Ray queue get, Mooncake RDMA
fetch, tensor collation, H2D memcpy). The GPU stream may be idle during these
operations, so CUDA events would report near-zero time. Wall-clock time
correctly captures the actual wait.

### Concurrency model for inference capacity

Multiple inference engines run in parallel, controlled by an asyncio semaphore
(`max_concurrent_per_engine * num_engines` slots). Each `engine.generate.remote()`
call is timed individually **after** the semaphore is acquired (excluding slot
wait time). The system capacity is:

```
infer_capacity = (total_samples / total_engine_time) * max_concurrent_slots
```

This extrapolates recent service times to all configured slots. Backpressure, contention and workload changes can make actual throughput differ substantially.
