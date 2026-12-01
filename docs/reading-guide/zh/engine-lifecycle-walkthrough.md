# 引擎生命周期：actor 已创建，不代表教师已就绪

本篇沿 [factory.py](../../../torchspec/inference/factory.py) 和各引擎的 `init/health_check/shutdown` 阅读部署过程。张量位置及各后端采样差异见 [教师推理导读](teacher-inference-walkthrough.md)。这里把“能找到一个远程对象”“模型启动结束”“某条训练数据已经写好”分开，才能理解异步初始化和失败行为。

## 1. 四种容易混淆的状态

| 可观察事实 | 能说明什么 | 不能据此推出什么 |
| --- | --- | --- |
| Ray actor handle 存在 | 可以向该 actor 提交远程方法 | 权重已经加载 |
| init ObjectRef 成功完成 | 该 init 调用没有抛错 | 未来任意模型前向和存储写入都成功 |
| health_check 返回 True | 多数实现持有后端对象 | 子进程、模型或 Mooncake 都经过真实读写探测 |
| generate 返回 metadata | 有一份样本访问描述 | 每个后端都已在 actor 内读回验证物理对象 |

接口见 [InferenceEngine](../../../torchspec/inference/engine/base.py)。`shutdown()` 释放引擎资源，通常不删除已发布训练样本，也不等同 `ray.kill(actor)`。模型对象、Ray actor、存储键各有独立生命周期。

## 2. 完整启动链

[train_entry.py](../../../torchspec/train_entry.py) 调用 `prepare_inference_engines`，可以让教师加载与训练侧准备重叠。这个函数先根据 `inference_engine_type` 选择工厂分支，创建 actor，再发 `engine.init.remote(...)`，返回 `(head_engines, init_refs)`。

这里的非阻塞是**不等模型 init 完成**，不是整个函数不做任何等待：SGLang/vLLM 仍可能 `ray.get` 节点 IP、空闲端口等部署信息。返回之后必须等待所有 init_refs，再向 head 分发样本。

需要同步入口时，`create_inference_engines` 转到各后端 `_init_*`，通过 `_wait_for_init` 汇合任务。各后端有不同超时，HF 用 1200 秒，SGLang/vLLM 默认单节点 300、多节点 600，TRT 默认 600，TokenSpeed 默认 600；具体配置可覆盖对应可配置分支。offline replay 是另一个 CPU actor 分支，不需要在线推理 placement GPU。

普通构造函数只记录 args、rank、设备基址、空引擎等状态。真正模型加载发生在远端 init，目的是让资源在被分配的节点上创建，而不是在 driver 提前占 GPU。很多后端还需在 import/启动子进程前写环境变量，使 worker 继承设备与 Mooncake 配置。

## 3. placement、GPU 基址和 TP 不是一个数字

工厂收到 `(placement_group, reordered_bundle_indices, reordered_gpu_ids)`。同一个 offset 必须同时选择 bundle 与 GPU 基址；bundle 决定 actor 被放到哪，基址决定它后续绑定哪些设备。`num_gpus=0.2` 是多个后端 actor 的调度占位，不表示模型只用五分之一张卡。

以总 32 卡、每节点 8 卡、SGLang 每副本跨 2 节点为例：

| 工厂计算项 | 数量 |
| --- | --- |
| 每个模型副本占卡 | 2×8=16 |
| 独立模型副本数 | 32/16=2 |
| 节点 actor 数 | 2×2=4 |
| head 数 | 2 |
| 非 head worker 数 | 2 |
| 每副本 SGLang TP 度数 | 16，PP 固定 1 |

连续两个 actor 属于同一副本，`node_rank=i%2`；head 是副本的请求入口，不是唯一持有模型计算资源的进程。worker 也必须启动并参与通信。

vLLM 将同一副本总卡数再分给 PP：两节点各 8 卡、PP=4，则 TP=4，满足 `TP×PP=16`，不是两者都设成 16。PP>1 还需架构在 `_PER_STAGE_AUX_CAPTURE_ARCHITECTURES` 中，因为每阶段必须交回其拥有的辅助层。通过拓扑整除检查不代表通过捕获能力检查。

HF 工厂也用 `total_gpus // gpus_per_engine` 算 actor 数，但公共构建器没有把每引擎卡数传给 HFEngine，也没有在这里创建 HF TP 进程组。目标模型加载是否使用 TP 取决于其获取到的 TP group/mesh。不要把资源分组数直接读成 HF 实际 TP 度数。

TRT 的单卡 actor 让 Ray 设置可见设备；多卡 actor 在导入/初始化 TRT 前显式设置连续的 `CUDA_VISIBLE_DEVICES`，随后交由 MPI worker 启动。TokenSpeed 也要求单节点且配置 TP 等于每引擎卡数。各分支对总卡数是否整除、副本数是否为正的检查并不完全一致，不应把整数除法自动理解成完整的配置验证。

## 4. 为什么多节点先全部 init，再一起等

SGLang 先创建所有节点 actor，为每份模型副本协商独立的 dist-init 地址，再串行选择各 actor 使用的端口，最后把全部 init 请求发出去。如果先 init head 并立即等它完成，再启动 worker，head 的模型通信可能一直等待尚未启动的同伴。

串行扫描端口降低各引擎挑中同一端口的概率，但扫描结束并不等于永久绑定。SGLang 使用相邻两个候选作为 port/nccl_port；vLLM 的 head 地址可由它预选的端口组成。工厂里的“预分配”不要理解成持有一个永不被其他进程抢占的 socket。

返回的 `init_refs` 包含 head 和 worker，返回的 `head_engines` 却只含 head。只等待 head 不能证明 worker init 完成。非 head actor 的强引用被放进模块级 `_alive_worker_engines`，避免它们因局部列表消失被回收；这只是保活机制，不是任务队列或自动关闭机制。

## 5. 各后端在 init 中建立什么

| 后端 | 主要初始化动作 | 需要特别区分的状态 |
| --- | --- | --- |
| HF | 设备定位、检查 Mooncake、创建 HFRunner，加载 HFTargetModel | runner 自身 `setup` 有 `_initialized`，actor 的 health 只看 runner 引用 |
| SGLang | 导出 Mooncake 环境、捕获层配置、TP/节点信息，创建 `sgl.Engine` | PP=1；普通捕获与 decode 配置不同；非 head 仍有后端对象 |
| vLLM head | 设置 GPU 可见块，创建 LLM 与捕获 connector | 一个副本只有一个请求调度前端 |
| vLLM follower | 构造 headless `MultiprocExecutor`、启动监视线程 | `_engine` 为 None 仍可能是正常运行状态 |
| TokenSpeed | 校验模式/存储/TP，读 H 与层配置，创建 Engine | 必须 Mooncake，拒绝 decode、多模态、多节点 |
| TRT-LLM | 在 MPI worker 启动前导出设备、存储开关、键前缀，创建 PyTorch LLM | 单节点 TP、PP=1，发布逻辑依赖资源管理器补丁 |

vLLM follower 不能在每个节点再构造一个普通 LLM，否则会建立多个控制前端。该实现特意让 follower 的 health 在 `_headless_executor` 存在时返回 True，而 `get_status()['initialized']` 仍只看 `_engine`。因此 follower 可以出现“health=True、initialized=False”；这是当前两个接口判据不同，不能直接判为节点坏掉。

HFRunner 的 setup 重复调用会直接返回；这不表示所有 actor 的 init 都具备相同幂等性。各后端对象创建、环境变量写入及子进程启动顺序应逐实现阅读，不能靠基类签名推断可安全重复 init。

## 6. 热更新的是什么权重

SGLang decode mixin 提供 `update_weights_from_disk(model_path)`，构造 `UpdateWeightFromDiskReqInput(update_draft_model=True, flush_cache=True)`，通过后端内部事件循环和 tokenizer manager 提交。它更新的是 draft，不是把教师模型替换成刚训练的学生，也不是传一份 optimizer 状态过去。

本方法只返回 success/message，不负责保存 checkpoint 或选择何时与并发生成同步。调用方需要协调训练产物路径和更新时机。使用后端内部接口也意味着该集成与安装版本绑定，不能把它理解为所有推理引擎都实现的基类能力。

## 7. 超时和关闭没有自动回滚承诺

`_wait_for_init` 的超时处理调用 `ray.wait(..., timeout=0)` 统计完成数，再抛出原错误。它没有 cancel 初始化、kill actor 或遍历关闭后端。日志里称为 `Failed` 的 not_ready 只是未完成的引用；后台任务可能仍在运行。其他 init 异常也是记录后重新抛出，不能把失败的同步等待当成完整资源回滚。

正常关闭路径各不相同：

- HFEngine 调 runner.shutdown；runner 关闭 store，清模型引用，重置初始化标志。即使 store 是注入进来的实例，runner 也会关闭它，因此外部共享该连接时要理解这个所有权行为。
- SGLang 先关闭自身持有的存储引用，再调用后端 shutdown、清空引擎引用；TokenSpeed 调自己的 shutdown 后清空引用。这两段没有用 finally 保证后端抛错时仍清空所有状态。
- vLLM 先回收 follower executor，并限时 join 监视线程；head 兼容不同关闭入口，finally 中清引用和 CUDA 空闲缓存。
- TRT 捕获关闭异常后仍在 finally 清引用、回收 Python 垃圾与 CUDA 空闲缓存。

清掉 Python 引用或 empty_cache 不是已完成所有远端存储删除的证明；多节点 worker 的模块级保活引用也不在 `_wait_for_init` 中清理。基类定义了退出接口，但不提供一个统一的跨后端资源事务。

## 8. 当前验证能说明什么

[SGLang 工厂测试](../../../tests/test_sgl_engine_factory.py) 用模拟 Ray 核对拓扑与调用参数；[HF actor 测试](../../../tests/test_hf_engine.py)、[vLLM 测试](../../../tests/test_vllm_engine.py) 帮助理解接口分支和 follower 状态。这类测试不证明真实 NCCL/MPI 网络启动、GPU 可用性或后端补丁数值一致。

本次文档只依据当前仓库源码和本地补丁解释调用关系，没有启动真实引擎。排查一次实际训练时，可依次确认 init 引用是否完成、head/worker 身份是否正确、单批回包是否等长同序、物理对象是否可读；每个问题对应不同的代码边界，不能用一个 health 布尔值替代全部检查。
