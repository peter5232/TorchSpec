# 启动、GPU 坐标与存储容量演算

本篇把配置中的数量落实到进程和内存。配合 [启动入口](../../../torchspec/train_entry.py)、[placement group](../../../torchspec/ray/placement_group.py)、[训练 actor 组](../../../torchspec/ray/train_group.py)、[actor 工具](../../../torchspec/ray/ray_actor.py) 阅读。先区分三个 group：Ray placement group 预留资源；PyTorch process group 参与 collective；数据 DP/SP 分组决定样本归属。它们不是同一种对象。

## 1. 四种 GPU 坐标

假设探测得到：原 bundle 0 在节点 B 的物理卡 0，bundle 1 在节点 A 卡 1，bundle 2 在节点 A 卡 0。按节点和 GPU 排序后，逻辑顺序对应原 bundle `[2,1,0]`。训练 rank 0 应指定 bundle 2，不能直接拿 rank 作为原 bundle 索引。

进一步假设某 actor 的 `CUDA_VISIBLE_DEVICES=4,7`，Ray 给出的物理卡号是 7。`setup_gpu` 把它映为进程内 `cuda:1`，并设置 `LOCAL_RANK=1`；即使它的全局训练 rank 是 5，也不能调用 `set_device(5)`。

| 坐标 | 表达的问题 |
| --- | --- |
| 全局 rank | 谁参与训练集合通信 |
| bundle 索引 | 向 Ray 请求哪一份已预留资源 |
| 物理 GPU ID | 当前节点上的哪张卡 |
| CUDA 本地索引 | 当前进程可见设备列表的第几个元素 |

辅助映射目前按整数解析可见卡列表，不能据此声称 UUID/MIG 字符串也被处理。不同节点都可能有物理 GPU 0，仅记录卡号不足以确定机器。

## 2. 集群“有卡”不等于已经拿到卡

启动先查看 `ray.cluster_resources()` 的 GPU 总量，等待节点注册达到要求。这里是总资源，不是空闲资源。下一步 `pg.ready()` 才等待 bundle 实际可以预留；本调用没有显式超时，不能把前一阶段等待的默认 300 秒当作全启动上限。

默认统一 PG 在预留后探测、排序，再按 training_first 等策略划分角色。这会稳定已选资源集合中的逻辑顺序，但 PACK 不是跨重启固定机器集合的承诺。需要固定节点时，要继续读 custom IP/label 约束及其校验。

普通分离部署若训练 4 卡、教师推理 8 卡，需要 12 卡资源；colocate 则共用位置。训练 actor 的小数 GPU 请求（分配入口使用 0.4）是 Ray 调度配额，不代表 CUDA 硬隔离了 40% 显存。是否放得下，仍由两个模型、KV cache、训练激活与传输 buffer 的实际占用决定。

offline 只创建训练 GPU 位置。返回字典中仍保留 inference 项，但其中 bundle/GPU 列表为空；这是接口占位，不是又分配了一组相同卡。

## 3. 首 rank 建地址，然后全组加载

`RayTrainGroup` 先创建 rank 0 的基础 actor，等待它返回主地址/端口，再把相同信息传给其他 rank。基础构造负责进程环境和设备选择，后续 `async_init` 才提交模型、优化器和通信初始化。

空闲端口探测与真正绑定是两步，探测不是端口租约。Ray 将 actor 放到正确节点，也不代表 NCCL 的 rendezvous 自动完成；训练器还要使用相同 world size、rank、地址建立进程组。

队列也有类似区别：重复一个 Ray Queue 句柄不等于广播其中的元素。`_expand_queues_for_usp` 可以映射句柄，但主控制器正常提供完整 DP×SP 队列并分别投递。不能让多个 SP rank 竞争同一个队列元素，再期待它们各自拿到同一份请求。

## 4. 为什么初始化不用简单串行执行

入口先启动 controller 上的数据加载，再在 driver 侧创建 PG 和 Mooncake，随后等数据长度以计算训练步数。训练与教师引擎的初始化也可以重叠。计时器分别记录任务从提交到完成的总时间和 driver 真正阻塞的时间：任务运行 10 秒，driver 在第 8 秒等待，则总时长约 10 秒、阻塞约 2 秒；各异步阶段总时长不能直接相加当作墙钟耗时。

decode 投机引擎若还没有草稿权重，需先从训练组导出 scratch draft，存在额外依赖，不能强行与未完成的训练初始化独立处理。普通 prefill 不需要这一步。所有启动成功后，队列/存储连接完成，主循环才启动持续供料；创建 actor 不等于训练已经开始更新参数。

## 5. 从张量字节数推导 buffer

[容量辅助函数](../../../torchspec/transfer/mooncake/helpers.py) 对 BF16 辅助特征、int64 token、可选 BF16 最后层特征估算：

```text
raw_bytes = B*S*(2*K*H + 8 + 2*H)   # 含最后层
budget = align256(int(raw_bytes * safety_margin))
```

例如 `B=1,S=1024,H=4096,K=3`，辅助特征 24 MiB、最后层 8 MiB、token 8192 字节，总计 33,562,624 字节。发送 staging 默认余量 2.0，得到 67,125,248 字节；接收估算默认余量 1.1，向上对齐后为 36,919,040 字节。这里的 K 是采集层数，不是草稿生成步数。

[Mooncake 配置](../../../torchspec/config/mooncake_config.py) 中的内存角色如下：

| 字段 | 服务对象 | 不能据此推断什么 |
| --- | --- | --- |
| `global_segment_size` | 客户端向对象存储池贡献的空间 | 不是单次发送的暂存区 |
| `host_buffer_size` | 单个发送 staging 槽 | 不是整个异步池的总大小 |
| `local_buffer_size` | store 的接收配置 | 不等于训练 tensor 的全部 CPU 占用 |
| `gpu_buffer_size` | GPU direct 接收区 | 不包含模型/激活/optimizer 全部显存 |

若异步池有 4 个 staging 槽，每槽上述约 64 MiB，单这一部分就约 256 MiB。还要另算存储段、元数据、其他客户端及训练端副本。配置构造只计算尺寸，真正分配在 [store 初始化](../../../torchspec/transfer/mooncake/store.py)；手填较小尺寸也不会自动补足。

这个估算不是通用显存计算器：没有词表 logits、模型参数、优化器状态、KV cache、媒体 tensor 或任意额外 payload。直接更改 K/H/S 会线性改变预算，但不能证明相应配置的真实传输布局已经适配。异步归属与释放顺序继续看 [传输时序演算](transfer-walkthrough.md)。

## 6. 沿阶段定位等待

遇到“卡住”先确认阶段，而不是立即增加所有 timeout：

- 集群 GPU 总量未达到：查看节点是否加入及配置所需总数。
- PG ready 未返回：查看资源占用及节点/标签约束，而非模型 forward。
- actor 初始化未完成：区分权重加载、rendezvous 和后端子进程启动。
- 已进入训练但队列无数据：转到 controller、推理结果发布与消费者链。
- 存储满：核对池积压与对象释放，增加单次 host buffer 不会扩大对象池。

这些是依据代码划分的调查路径，不代表本轮已运行 Ray 集群或做过网络故障注入。
