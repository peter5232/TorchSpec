> **中文阅读入口：Ray actor、资源预留与集群连接。** 从[原理与源码导读](reading-guide/zh/startup-resources-walkthrough.md)建立阅读顺序，再查[配套细节](reading-guide/zh/engine-lifecycle-walkthrough.md)。下文已按本地实现校订；历史实验与外部后端边界另行标注。

# Ray Architecture in TorchSpec

中文说明：Ray head 是集群控制节点，不天然等于训练节点。placement group 先预留资源，再按实际节点/GPU映射分配角色；要固定训练/推理机器应显式配置 custom 节点选择。连接已有集群时，driver 新设的 `CUDA_VISIBLE_DEVICES` 不会重写该集群已注册的 GPU 资源。offline 仍有 CPU 回放 actor 和 Mooncake，但只预留训练 GPU。

TorchSpec uses Ray as its distributed orchestration layer. Inference and training are orchestrated through Ray actors. The Mooncake master actor manages a CPU-side subprocess; it is not a GPU model workload.

## Package Layout & Actor Hierarchy

`RayActor` is the base class for all GPU-bound actors. It provides GPU setup, IP discovery, and port allocation so each actor doesn't reinvent them.

```
torchspec/ray/
├── ray_actor.py                    RayActor base class
├── train_group.py                  RayTrainGroup (training actor group manager)
└── placement_group.py              Placement group creation & GPU resource management

torchspec/inference/engine/
├── hf_engine.py                    HFEngine(InferenceEngine, RayActor)
└── sgl_engine.py                   SglEngine(InferenceEngine, RayActor)

torchspec/training/
├── trainer.py                      Trainer (ABC base)
├── trainer_actor.py                TrainerActor(RayActor) — wraps Eagle3Trainer
└── eagle3_trainer.py               Eagle3Trainer(Trainer) — FSDP2 training logic

torchspec/transfer/mooncake/
└── utils.py                        MooncakeMaster(RayActor)

torchspec/controller/
├── training_controller.py          AsyncTrainingController (standalone Ray actor)
└── inference_manager.py            AsyncInferenceManager (standalone Ray actor)
```

## Placement Groups

Placement groups reserve GPUs and place them on the correct nodes.
`create_placement_groups(args, roles=...)` is the single entry point. Online
training requests both roles, offline training defaults to training only, and
the materialization command requests inference only.

| Mode | Training GPUs | Inference GPUs | Use case |
|------|--------------|----------------|----------|
| Default | Sliced from unified PG | Sliced from unified PG | Production: deterministic node-to-role assignment |
| Online `custom` | Sliced from custom unified PG | Sliced from custom unified PG | Production: explicit node choice with the same unified reservation semantics |
| `colocate` | Shared PG | Shared PG | Dev: share GPUs between train & inference |
| Offline training | Dedicated PG | None | Train from materialized target outputs |
| Materialization | None | Dedicated PG | Produce target outputs for offline training |

Each placement group probes bundles with a temporary `InfoActor` to discover the actual (node IP, GPU ID) mapping, then sorts by (node, GPU ID) for deterministic ordering. `placement_strategy` applies only when online training creates both roles; single-role workflows use `PACK` placement.

## Ray Cluster Setup

TorchSpec connects to Ray via `_ensure_ray_initialized()` in `placement_group.py`. It reads `RAY_ADDRESS` (default `"auto"`) and calls `ray.init(address=...)`. A `ConnectionError` in `auto` mode falls back to a local instance; failure for an explicit non-auto address raises an error instead.

### Single-node (local)

No setup needed — TorchSpec starts a local Ray instance automatically. To pin
specific GPUs on a shared machine, use `CUDA_VISIBLE_DEVICES`:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 ./examples/qwen3-8b-single-node/run.sh
```

> **Note:** On shared machines, `auto` may attach to another user's cluster. Use
> `RAY_ADDRESS=local` to force a fresh local instance:
>
> ```bash
> RAY_ADDRESS=local CUDA_VISIBLE_DEVICES=4,5,6,7 ./examples/qwen3-8b-single-node/run.sh
> ```

### Multi-node (local cluster)

Start Ray manually before launching TorchSpec. Run these commands on each node:

**1. Head node** (run first):

```bash
ray start --head \
  --port 6380 \
  --node-ip-address <HEAD_IP> \
  --num-gpus <N> \
  --temp-dir /tmp/ray_$(id -u) \
  --disable-usage-stats
```

**2. Worker nodes** (run after head is up):

```bash
ray start \
  --address <HEAD_IP>:6380 \
  --num-gpus <N> \
  --temp-dir /tmp/ray_$(id -u) \
  --disable-usage-stats
```

**3. Run TorchSpec on the head node:**

```bash
RAY_ADDRESS=<HEAD_IP>:6380 ./examples/kimi-k25-3node-h100/run.sh \
  dataset.train_data_path=./examples/data/sample_kimi_k25_conversations.jsonl
```

The explicit `RAY_ADDRESS` above selects the intended cluster. Worker nodes don't
need to be up before the script starts — `_wait_for_gpu_resources()` will block
for up to 300 seconds until all expected GPUs are registered in the cluster. This checks total registered resources, not free schedulable GPUs; the subsequent placement-group ready wait has no matching timeout.

See `examples/kimi-k25-3node-h100/setup_ray_cluster.sh` for a concrete 3-node example.

### Kubernetes

On Kubernetes, we recommend using the [KubeRay operator](https://ray-project.github.io/kuberay/)
to manage the Ray cluster lifecycle. KubeRay handles head/worker pod scheduling,
autoscaling, and fault recovery. Once the `RayCluster` resource is running,
point TorchSpec at it with:

```bash
RAY_ADDRESS=ray://<kuberay-head-svc>:10001 ./examples/kimi-k25-3node-h100/run.sh \
  dataset.train_data_path=./examples/data/sample_kimi_k25_conversations.jsonl
```

### NCCL / Gloo networking

On multi-NIC machines, set the network interface explicitly:

```bash
export NCCL_SOCKET_IFNAME=<iface>   # e.g. eth0
export GLOO_SOCKET_IFNAME=<iface>
export TP_SOCKET_IFNAME=<iface>
```

Find your interface with `ip -o addr show | grep <your_node_ip>`.

## Multi-Node Training & Inference Config

### Training across nodes

`RayTrainGroup` creates `training_num_nodes × training_num_gpus_per_node` actors.
PACK tries to pack bundles into nodes; it does not by itself guarantee a specified per-node layout. Use custom placement for explicit node ownership.

| Key | Default | Description |
|-----|---------|-------------|
| `training.training_num_nodes` | 1 | Number of training nodes |
| `training.training_num_gpus_per_node` | 1 | GPUs per training node |

### Custom online node placement

By default, TorchSpec creates a unified placement group with Ray's `PACK`
strategy, probes the resulting bundles, and assigns the ordered bundles to
training or inference according to `training.placement_strategy`
(`training_first` or `inference_first`). Set
`training.placement_strategy: custom` to explicitly choose the nodes for each
role while still reserving the non-colocated training and inference bundles in a
single unified placement group.

IP-based placement uses Ray's per-node resource labels (`node:<ip>`) and does
not require custom Ray labels:

```yaml
training:
  placement_strategy: custom
  training_num_nodes: 2
  training_num_gpus_per_node: 8
  training_node_ips:
    - 10.0.0.1
    - 10.0.0.3

inference:
  inference_num_gpus: 16
  inference_num_gpus_per_node: 8
  inference_node_ips:
    - 10.0.0.2
    - 10.0.0.4
```

Ray label selectors are also supported when the installed Ray version supports
placement group `bundle_label_selector`. Start Ray nodes with labels, then use
matching selectors in the config:

```yaml
training:
  placement_strategy: custom
  training_num_nodes: 2
  training_num_gpus_per_node: 8
  training_node_selectors:
    - {"torchspec/node": "trainer-0"}
    - {"torchspec/node": "trainer-1"}

inference:
  inference_node_selectors:
    - {"torchspec/node": "infer-0"}
    - {"torchspec/node": "infer-1"}
```

The configured node order is preserved. For multi-node inference, this order
determines the order of inference engine actors and therefore the `node_rank`
passed to SGLang or vLLM. Within each selected node, bundles are ordered by the
actual GPU ID discovered by `InfoActor`.

The number of configured training nodes must equal
`training.training_num_nodes`. The number of configured inference nodes must
match `ceil(inference.inference_num_gpus / inference.inference_num_gpus_per_node)`.
For each role, set only one of `*_node_ips` or `*_node_selectors`.

### Inference across nodes (SglEngine multi-node TP)

When a single model is too large for one node, SglEngine supports multi-node
tensor parallelism via `inference.sglang.nnodes`.

```
Example: 16-GPU TP across 2 nodes, 8 GPUs each

  inference.inference_num_gpus=16, inference.sglang.nnodes=2, inference.inference_num_gpus_per_node=8

  Factory creates 2 SglEngine actors (one per node):
    engine 0: node_rank=0 (head)   — accepts generate() calls
    engine 1: node_rank=1 (worker) — participates in NCCL TP only
```

| Key | Default | Description |
|-----|---------|-------------|
| `inference.sglang.nnodes` | 1 | Nodes per inference replica |
| `inference.inference_num_gpus` | null | Total inference GPUs across all nodes; online recipes must configure it |
| `inference.inference_num_gpus_per_node` | 8 | GPUs per inference node |
| `inference.sglang.dist_init_addr` | auto | Override dist init address (auto-negotiated if unset) |
| `inference.sglang.dist_timeout` | 60 | Dist init timeout in seconds |

### Example: 3-node layout

```
Node 0 (head):   Ray head + 4 training GPUs
Node 1 (worker): 8 inference GPUs (TP node_rank=0, head)
Node 2 (worker): 8 inference GPUs (TP node_rank=1, worker)

training.training_num_nodes=1, training.training_num_gpus_per_node=4
inference.inference_num_gpus=16, inference.sglang.nnodes=2, inference.inference_num_gpus_per_node=8
```
