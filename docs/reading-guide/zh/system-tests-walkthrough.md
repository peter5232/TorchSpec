# 从对话到训练样本的系统测试

[返回总路线](README.md) · [测试与工具索引](tests-and-tools.md)

熟悉 PyTorch 训练时，可以从 DataLoader 的一条样本倒推它的来源。TorchSpec 的目标模型通常交给独立的推理引擎。引擎执行 **prefill**，一次或分几段处理已有 prompt，得到每个 token 的隐藏状态。开启 **decode** 时才继续生成后续 token。训练进程通过 Mooncake 的键取回教师特征，在草稿模型的前向和 loss 中使用。控制器队列传的是样本身份、键、张量形状和监督信息，几千维的特征不会随每条队列消息复制一份。

```text
对话或预分词行 → input_ids、监督规则、data_id
                         ↓
目标引擎 → 隐藏状态 → Mooncake 中的整份对象或逐层片段
                         ↓
       控制器 → 每个 DP rank 的 TrainSample 队列
                         ↓
  MooncakeDataset 读取并重组 → collator → 草稿模型
```

下面沿这条数据流读测试。每一节给出可手算的输入和需要核对的断言。碰到替身时，先确认模型、分词、存储、RPC 或进程中的哪一环被替换。相邻的两个测试即使名称类似，覆盖范围也可能不同。

<a id="data-and-masks"></a>

## 1. 数据入口与每个 token 的监督

**先跟一条样本走完。** 在 ShareGPT 行中，`from="gpt"`、`value="answer"` 变成 `role="assistant"`、`content="answer"`。工具调用 ID、实参字符串与回答中的 reasoning 都可能被 renderer 消费。规范化测试用原始深拷贝、预期字典和对象身份分别检查内容、别名处理与标准输入的直接复用。数据路径测试则只决定本地文件、目录与 Hub ID 的分流，假 loader 记录最终格式与文件列表，没有读取远端样本。 [对话规范化](../../../tests/test_conversation_normalization.py) · [数据路径](../../../tests/test_data_utils.py) · [数据构造源码](data-construction-walkthrough.md)

预分词行给出 `input_ids=[10,11,12,13,14]` 与 `packed_loss_mask="2,2,1"`。压缩串从 0 开始交替计数，展开为 `[0,0,1,1,0]`，应有 `seq_len=5`、`loss_tokens=2`。逐行检查能区分长度错误、监督总数错误与两份同长度掩码的位置偏差。输出保留原 ID，不再渲染或静默截断。列表替身用于构造 schema 边界，Parquet 用例真的写读临时文件，缺 pyarrow 时会跳过。 [预分词契约](../../../tests/test_pretokenized_dataset.py)

**角色匹配发生在已确定的 token 流上。** 假设助手头为 `[10,20]`，轮末为 `[30,40]`，输入 `[10,20,7,8,30,40]` 的动态掩码是 `[0,0,1,1,0,0]`。如果回答截断后没有轮末，已出现的正文仍可监督。纯 CPU 基准逐 token 扫描，相同手写 mask 分别核验基准和生产实现。交叉验证测试还让真实 tokenizer 处理同一个渲染字符串，先确认两路 token 序列相等，再去掉 parser mask 中的轮末位置以统一比较口径。缺参考 tokenizer 或 parser 产生全零掩码时用例可能跳过。 [逐位置掩码](../../../tests/test_loss_mask.py) · [模板交叉验证](../../../tests/test_loss_mask_cross_validation.py)

**媒体展开可能改变 token 下标。** 图片占位符可能扩成多个 token。动态掩码以展开后的序列为准，旧的多模态压缩掩码应被丢弃，纯文本掩码仍可复用。自动末轮规则需要在还有消息字段时保留 `has_thinking` 的样本级判断，布尔值 `False` 也代表已完成判断。模型端只看到 token 时，无法从丢失的元数据重建原意。Kimi K3 测试在助手头之前人工插入四个媒体 token，两条掩码路径应逐位相等且插入区全零。还构造一个右截断用例，真正的末轮被整个切掉，保留下来的早期回答也不能重新获得监督。 [renderer 协议](../../../tests/test_renderer_registry.py) · [末轮与动态 mask](../../../tests/test_dynamic_last_turn_loss.py) · [Kimi K3 matcher](../../../tests/test_kimi_k3_renderer.py)

按模板继续读时，用具体断言判断它证明了什么。GLM 借下一条 user header 作轮末，用真实 tokenizer 跨文本和监督检查。Kimi K2.5 和 MiniMax 的本地 tokenizer 替身便于检查媒体标记、工具调用和历史 reasoning 清理。一些名为「工具结果无监督」的例只要求 `loss_mask.sum() > 0`，它们没有定位工具结果的掩码位。Kimi K2.5 的文件集成串起 JSONL、预处理和 collator，大部分仍用 tokenizer 替身，另有可跳过的真实 tokenizer 例。 [GLM](../../../tests/test_glm45_parser.py) · [Kimi K2.5 parser](../../../tests/test_kimi_k25_parser.py) · [Kimi K2.5 数据集成](../../../tests/test_kimi_k25_integration.py) · [MiniMax parser](../../../tests/test_minimax_parser.py)

<a id="queues-and-eval"></a>

## 2. 在队列中守住样本条数、负载和步数

**结果池的字节和队列里的条数是不同计量。** 控制器按 `prod(shape) × 元素字节数` 估算特征载荷。例如 `[1,128,4096]` 的 BF16 张量是 1,048,576 字节。两条不够每批四条时，派发返回 `False`，样本与计数都应保留。派发成功减少结果池字节，Mooncake 中的对象何时删除还取决于读取端的生命周期。线程测试检查本地并发推送后的最终计数，不测试远端背压。 [容量与字节计数](../../../tests/test_capacity_handling.py)

**区分“入队前分组”与“收到结果后的 DP 分配”。** 输入先按 epoch 进行可重现的 shuffle，再在定长窗口内按样本长度降序，用于让邻近请求长度更接近。中途恢复切掉的是排完序的前 N 项。结果池分配则有硬性的每 rank 条数。假设长度为 1000、800、200、100 且 DP=2，最长优先会配成 1000+100 与 800+200。若单 rank 一次只收一条，或结果数不能被 DP 整除，现有分区方法回退到轮转。测试同时比较每队条数和 ID 的集合，避免把一个样本重复两次却仍满足条数。 [入队前长度分组](../../../tests/test_length_grouping.py) · [结果池分区](../../../tests/test_partition_results.py) · [控制器源码导读](controller-walkthrough.md)

**数据迭代也有分布式约束。** 一个 DP rank 碰到低于监督阈值的样本，仍需产出一条 zero-mask micro batch，以免其他 rank 继续执行却等不到 collective。同样，一条 USP 样本按序列维分给两个 rank 时，完整 mask `[0,0,0,0,1,1,1,1]` 的 rank 0 只有 prompt，仍需参与同一步。测试分别模拟两个 shard 并检查都没有跳过。实际 CUDA clone 会异步读可复用接收区，旁边的 stream 替身例只检查 clone 和 synchronize 调用，并不执行异步 DMA 或 FSDP。 [训练取数与批次](../../../tests/test_data_fetcher.py) · [训练拓扑导读](distributed-walkthrough.md)

**预取不能越过 epoch，eval 必须等计划内结果到达。** 三步训练且预取深度 2 时，事件先是两次 dispatch，再训练第 0 步，然后补发一次；第二次 dispatch 临时失败时，已经就绪的第 0 步仍可执行。评估按 DP 条数组成一批，8 条、DP=2 的例调用四次每 rank 缓存 1 条。若只到达 4/8 条就 finalize，要报错；若 7 条已经全部到达、DP=2，则派三批并清理 1 条尾数。loop 测试以事件列表与 RPC 替身比较顺序，未执行 GPU 训练。 [训练循环与 eval](../../../tests/test_loop_cleanup.py) · [控制器 eval 池](../../../tests/test_capacity_handling.py) · [循环源码导读](loop-walkthrough.md)

<a id="publication-and-storage"></a>

## 3. 页索引、逐层发布与删除的时序

**先算地址，再看生命周期。** 一段 prompt 的逻辑 token 位置由引擎映射到若干物理页。每页能装 3 个 token，页 ID 为 `[2,7]` 时，逻辑顺序得到物理 slot `[6,7,8,21,22,23]`。只需 5 项就舍去最后一个 slot，ID 次序为 `[7,2]` 时也必须按原列表读取。CPU 高级索引用 `slot // page_size` 与 `slot % page_size` 独立检查 `[页, head, 页内 token, head_dim]` 的收集结果，HMA 用例特意把配置 block_size 与张量页宽分开；CUDA 索引例有独立跳过条件。 [物理地址换算](../../../tests/test_connector_slot_mapping.py)

**请求完成有两层含义。** vLLM 的请求完成回调保存 `req_id`、token 与正确缓存组的页 ID，要求暂缓释放。后续 worker 从 pending metadata 得到待发布项，按它拥有的层把特征和 IDs 交给 Mooncake。BF16 隐藏片段 `[3,2]` 占 12 字节，同一层的三个 int64 IDs 占 24 字节；60 字节的拼装缓冲可能在 hs 和 ids 之间拆开一次 put。测试按顺序列出拆完后的键，另有 scatter put 用 stride、地址和字节长度验证不连续页的读取顺序。 [connector 完成路径](../../../tests/test_mooncake_connector_finished.py) · [connector 源码](../../../torchspec/inference/engine/mooncake_hidden_states_connector.py)

- **提交与同步。** 模拟事件要求 worker 先开始 put、探测已完成的写故障、再进入 PP barrier。失败也须到达 barrier 后上抛，避免同组 stage 等一个没有参与的 peer。这个测试用本地假 barrier。
- **完成与可见。** `check_async_errors()` 对尚未完成的 `Future` 立即返回，只传播已经完成的失败；它不 drain。消费者每次 `store.get` 先用批量元数据查询等齐该次所需键，再搬字节；PP 读取器逐片段 get/clone，最后拼接，不是在第一次读取前等待整份 manifest 的所有片段。超时例用假单调时间检查错误含全部缺键。直接注册区路径是同步 put；主机 staging 可交给后台异步 put，而 GPU send buffer staging 在当前 CUDA stream 同步后执行同步 put，不能把 staging 都理解为异步。
- **读取与删除。** 强制删除用 `batch_remove(force=True)`，键已不存在可视为删除成功，瞬时错误按限额重试。写部分成功后的清理应保留最初的 put 失败。这里的客户端替身只记录 API 调用、错误码与指针，不能证明原生存储后的字节或回收时刻。 [异步发布](../../../tests/test_mooncake_async_publish.py) · [强制删除](../../../tests/test_mooncake_force_delete.py) · [传输源码导读](transfer-walkthrough.md)

master 管理测试再往外一层。路径优先级、启动参数、健康状态多数用 Popen 和 Ray 替身。所谓真实子进程用例启动的是一个临时 Shell 里持续 sleep 的假服务，核对应用能管理子进程与上报地址。实际监听端口、传输数据和管理集群节点需要其他实验。 [Mooncake master 生命周期](../../../tests/test_mooncake_master.py)

<a id="parallel-engines"></a>

## 4. 并行拓扑、引擎包装与 GPU 验收

**把 DP、TP、PP 分开算。** DP 中每个 rank 取不同的训练样本。TP 在一个目标模型副本内，把同一层的计算分到多个 GPU。PP 把前后层分给不同 stage，单请求沿这些 stage 流动。Ray placement group 的 bundle 表示资源申请，node 标签、bundle 下标、设备编号与模型 rank 是不同字段。用替身测试 custom/colocate/单角色申请，只证明资源规划与参数转发。 [placement group](../../../tests/test_placement_group.py) · [启动和资源](startup-resources-walkthrough.md)

**各包装层选不同的接缝。** HFEngine 负责把 actor 中的可见 GPU、参数、请求交给 HFRunner，单测替换后者的 `from_pretrained`。HFRunner 测真实初始化控制流，替换权重加载及 Mooncake 客户端。SGL 工厂中，一个三节点副本有三个 actor，但只会把 head 给外部发请求，另外两个留作 worker。每节点 8 张卡时，三节点副本的 TP 是 24。SGL decode 测试让假 Engine 返回预设完成长度，观察训练掩码与批次对齐。例如序列上限 4、min decode 为 2，两条 prompt 长度为 3、2 时，只送第二条去生成，最终结果仍用 `[None, 第二条结果]` 保留位置。 [HF actor](../../../tests/test_hf_engine.py) · [HF runner](../../../tests/test_hf_runner.py) · [SGL 拓扑](../../../tests/test_sgl_engine_factory.py) · [SGL decode](../../../tests/test_sgl_engine_decode.py)

vLLM 单元测试则检查请求保持身份、文本路径返回 token IDs、传输元数据、被支持的 PP 架构和层号换算。36 层模型的默认辅助层 `[1,17,32]` 转为捕获槽 `[2,18,33]`，最终 norm 之前还有独立的槽 36。PP 中每个阶段只发布自己负责的层，每个 TP 组由 rank 0 发布；PP=1 也使用同一逐层 manifest 协议。训练端按 manifest 把辅助层沿特征维拼接，末层另存。替身的 shape 和 dtype 来自预构造回复，不能单凭元数据证明数值布局。多模态样例文件还有一组内联的简化转换，只承担样例格式校验。 [vLLM 包装与 connector 单元测试](../../../tests/test_vllm_engine.py) · [教师推理导读](teacher-inference-walkthrough.md)

| 命令行入口 | 实际覆盖 | 阅读时核对 |
|---|---|---|
| [SGLang 取数脚本](../../../tests/test_sglang_engine_integration.py) | 真实引擎、权重、GPU、Mooncake，短/长 token IDs 与文本 prompt | 断言有存储键且不内联特征，按已知或返回的 token 数检查张量 shape |
| [vLLM 取数脚本](../../../tests/test_vllm_engine_integration.py) | 同类取数，再用 128 token 预算观察 200 和 400 token 的 chunked prefill | 缺 `kv_transfer_params` 只打印警告，返回 shape 不能代替逐请求发布或逐值验收 |
| [vLLM PP 等价脚本](../../../tests/test_vllm_pp_equivalence.py) | 同一模型和固定 token IDs，分别用 PP=1 与候选 PP 运行，经过实际训练读取器并保存张量 | 默认每次只提交一条，减小 GEMM 受 batch 变化影响的机会；比较 ID、两类隐藏状态 shape 与数值，容差需显式选择 |

三者由各自的 `main()` 启动，没有普通 `test_*` 测试函数。PP 比较以基准字典的 ID 为遍历范围，检测候选缺失却不拒绝额外 ID。脚本会拒绝全部采集层恰好落在同一 stage 的候选，因此真正覆盖跨 stage 拼装；其读写和数值结论仍限定在运行所指定的模型、后端、精度及拓扑。 [PP 等价实现](../../../tests/test_vllm_pp_equivalence.py) · [引擎生命周期](engine-lifecycle-walkthrough.md)

<a id="replay-and-checkpoints"></a>

## 5. 把数据续跑与优化过程续跑分开

**离线回放续的是数据。** 真实临时数据集写入 train 和 eval 两个 split 共用的根 manifest，以 ID 索引特征文件。再次 append 同一 split 同一 ID 返回 `False`，跨 split 重用同一 ID 要失败。用 DFlash 样例检查允许没有 `last_hidden_states` 与 `target`。回放 producer 在 CPU 读文件，把同样的键、shape、dtype、mask 和 metadata 交给下游；测试中的存储替身记录 put/flush，不复制远端数据。保存 actor 只支持普通整份对象的读取方式，识别到 PP 逐层清单须在读或删之前拒绝。 [回放契约](../../../tests/test_offline_replay.py) · [回放源码导读](offline-walkthrough.md)

**continual training 可以续权重并重开优化过程。** 人工旧 checkpoint 的 master 为 42、AdamW 步数为 7，新任务有另一组 lr、betas 和 weight decay。恢复后只检查 FP32 权重为 42，新超参数仍保留，AdamW 状态为空。DCP 读取由假函数把状态交给实际恢复代码；另一个 CPU 文件通过参数名测试 master 的保存与恢复，旧阶段冻结了 lm_head 时，新阶段完整加载遇到缺名应明确失败。trainer 初始化另有小型 safetensors 真实往返，核对发布草稿权重与目标 embedding 谁优先。 [连续训练恢复](../../../tests/test_continual_training_checkpoint.py) · [名称配对](../../../tests/test_optimizer_state_keys.py) · [trainer 初始化](../../../tests/test_eagle3_trainer.py) · [checkpoint 源码导读](checkpoint-walkthrough.md)

**优化器更新与指标聚合是不同验收。** CUDA fused AdamW 先执行一步产生动量，再注入 NaN/Inf 或模拟远端 rank 的 `found_inf=1`。BF16 权重、FP32 master、AdamW 动量与步数都要完全保持。EAGLE3 指标例用两个累积步，第一步正确 5/10、第二步 2/2，同一深度的准确率是 `7/12`，按均值 `(0.5+1)/2` 会给第二步过多权重。这里每深度 accuracy/alpha 按有效数池化；`vloss` 则对 micro-step 的值等权平均，再跨 rank AVG，不能套用同一个分母。当前 EAGLE3 聚合 fixture 用 `object.__new__` 跳过初始化且缺少 `draft_model`，而生产聚合入口先访问它的 `modules()`；静态对照显示两条非空 train 用例会先遇到 AttributeError。因此上述 7/12 是断言要保护的数学关系，并非本次运行通过的证据。CI 轨迹比较器再用已知损失序列验证相对误差门槛，不做训练。 [CUDA optimizer](../../../tests/test_optimizer.py) · [EAGLE3 指标](../../../tests/test_eagle3_trainer.py) · [CI 损失曲线比较](../../../tests/test_ci_convergence.py)

<a id="configuration"></a>

## 6. 在启动边界拒绝不可执行的配置

micro batch 若为 0，派发可能不产生训练样本，后续 rank 卡住时看到的却是 collective 超时。因此配置测试匹配前置 `ValueError` 的字段名，不复现真实挂起。梯度累积步数、学习率、最大梯度范数与推理 batch 也分别校验 0 和负数输入。另一组真实写读临时 YAML，检查 CLI 覆盖的是最终要保存的配置，Hub 数据集 ID 不被当作本地路径，显式选择保存时才写快照。环境测试只读 Ray actor 的环境字典，检查缺省启用 vLLM V2 与显式关闭值的转发。 [配置校验](../../../tests/test_training_config_validation.py) · [配置快照](../../../tests/test_save_config.py) · [环境转发](../../../tests/test_env.py)

测试包的 [初始化](../../../tests/__init__.py) 没有运行准备逻辑。小张量测试共享的 [norm_tensor](../../../tests/utils.py) 按设备、dtype 和 shape 构造可求导的截断正态随机张量，调用方可以另设种子。各类 CUDA、tokenizer、Ray 和原生客户端依赖决定了怎样运行这些文件，实际执行记录见 [验证](verification.md)。


## 逐函数复核补充：现有测试与实现边界

根目录 [conftest.py](../../../conftest.py) 只有在导入 torch 抛出 ImportError 时才安装重依赖替身。它并非逐个探测所有依赖；代理属性返回 MagicMock，不提供真实 Tensor 语义。原生库加载失败或进程 abort 也不会被这个 ImportError 分支兜底，因此不能把“能收集测试”当作真实数值验证。

本轮对照还发现几处既有协议偏差，已在测试和源码就近说明，未改执行逻辑：

- vLLM connector 的 PP=1 也返回逐层 manifest，而 PP 等价脚本仍有 PP=1 不带 manifest 的断言。另一个 vLLM 集成测试直接按总 key 读取，未消费当前逐层协议；需先核对读取路径，不能仅凭测试名称认为已覆盖当前实现。
- SGL 工厂部分替身未提供当前初始化流程预分配端口需要的返回值。这是 fixture 与实现的衔接问题，不是已经运行并证明多节点端口管理失败。
- OfflineSavingActor 按逐层 manifest 的存在拒绝输入；当前 vLLM PP=1 也产生该 manifest，所以错误信息建议的 pp_size=1 并不足以绕过此限制。

这些结论来自源码和测试的静态对照；本轮没有运行真实引擎、Mooncake 服务或模型权重。
