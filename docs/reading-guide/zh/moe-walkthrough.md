# MoE：从一个 token 的 FFN 到跨卡梯度

读者只需熟悉 PyTorch 的 `Linear`、反向传播和 DDP。MoE（混合专家）把普通 FFN 换成多个 FFN：每个 token 只选择其中 k 个 routed experts，另外可以有始终执行的 shared expert。它不改变 token 的时间位置，也不是 speculative decoding 中“接受几个 token”的判断。

先读 [Eagle4MoE](../../../torchspec/models/draft/eagle4_moe.py) 的 `route → forward`，再读 [Megatron 梯度辅助函数](../../../torchspec/megatron.py)。**这两份代码不是前后串联的一套 EP 实现**：前者在本地保存打包专家并调用 `grouped_mm`；后者服务于 [Qwen3.5 原生 Megatron MTP](../../../torchspec/models/qwen3_5_mtp.py) 的专家分片。完整 MTP 入口见 [Megatron MTP 说明](../../megatron_mtp.md)。

## 1. 路由决定“算谁”，混合权重决定“加多少”

输入 `[B,S,H]` 先展平为 `[T,H]`，其中 `T=B*S`。Eagle4 的 router 做 `sigmoid(x @ W.T)`，得到 `[T,E]` 分数。每个专家独立 sigmoid，E 个分数之和不要求等于 1。

选择时用 `scores + correction_bias`，混合输出时重新取未加 bias 的 `scores`。例如不分组、`k=2`：

| 专家 | sigmoid 分数 | correction bias | 选择分数 |
| --- | --- | --- | --- |
| 0 | 0.8 | 0 | 0.8 |
| 1 | 0.6 | -0.5 | 0.1 |
| 2 | 0.2 | 0.6 | 0.8 |

选中集合为 `{0,2}`（并列时这里不依赖返回顺序）。`norm_topk_prob=True` 时取原分数 `[0.8,0.2]` 并除其和；再乘 `routed_scaling_factor=2.5`，最终输出是 `2.0*expert0(x)+0.5*expert2(x)`，之后另加 shared 分支。权重之和是 2.5，不是始终为 1；关闭归一化时则直接使用所选原分数乘 scaling。

当 `n_group>1`，先把 E 个专家分组，按每组最高两个带 bias 分数的和选择 `topk_group` 个组，然后只在保留组中选 k 个专家。这并不是先在每组各选 k 个。E 必须能整除组数，每组至少两个专家，保留专家总数必须足够选 k；代码未逐项显式验证，错误配置可能抛异常，或者让最终 top-k 涉及已掩码位置。

离散的 top-k 索引不传梯度，但 `scores.gather` 的选中分数仍在计算图内；不能因此说 router 不训练。bias 是 buffer，由 `update_bias` 手工调整，不由 optimizer 更新。全局计数 `[6,2,4,4]` 的均值为 4，分别让 bias 减、加、不变、不变一个更新步长。该计数统计实际 forward 路由次数，包含 loss mask 不监督的行；训练重算若再次执行 forward 也会再次累加。它不是独立有效标签数。

[Eagle3Trainer](../../../torchspec/training/eagle3_trainer.py) 的 `_aggregate_metrics` 在每个 optimizer step 调用更新；默认分布式进程组求和后清空负载。无 token 时 `max/mean` 没有防零保护，会得到 NaN 指标。`eval()` 不累计负载。

## 2. 本地专家打包：排序不改变 token 归属

令两行 token 的路由为 `idx=[[2,0],[1,2]]`，展平后的四个位置依次代表 `(token0,expert2)`、`(token0,expert0)`、`(token1,expert1)`、`(token1,expert2)`。

按专家排序的一种合法结果是 `order=[1,2,0,3]`，对应输入行号 `tokens=order//2=[0,1,0,1]`。`counts=[1,1,2]`，累积结束位置 `offs=[1,2,4]`，告诉 `grouped_mm` 哪些输入行属于哪个专家。`argsort` 默认不保证同专家项的稳定次序；输入行与混合权重使用同一个 order，合并语义不依赖这种次序（浮点加和可能有舍入差异）。相同 token 出现两次是因为它要执行两个 FFN，不是增加了两个序列位置。

SwiGLU 专家将 gate/up 打包在 `w13_weight=[E,2I,H]`，down 为 `[E,H,I]`。计算 `act(gate)*up` 后做 down projection，每个结果乘其原路由权重，再通过 `index_add_` 加回原 token 行。若改成覆盖写入，一个 token 就只剩一个专家的贡献。

latent 版本先把 H 维投到 L 维，再运行 `[E,I,L]` 和 `[E,L,I]` 的专家，最后投回 H；shared expert 仍吃原 H 维输入，不乘 routed scaling。`n_shared_experts` 在实现中折叠为一个更宽的 shared FFN，并非 Python 循环调用多个模块。

routed down 权重初始化为零，所以初始 routed 输出为零；这不表示全部专家权重首步都有非零梯度。以普通 SwiGLU 为例，零 down 会阻断传回 up 和路由权重的该分支梯度，down 本身仍可能收到梯度。[现有测试](../../../tests/test_eagle4_moe.py) 的参考前向/梯度比较会先随机化专家权重，不能当作零初始化首步的梯度验证。

`split_latent_experts` / `stack_latent_experts` 只转换 checkpoint 的键和张量布局，**不做跨卡专家分片**。stack 按已有数字 id 排序，未验证 id 连续性，不能用它校验损坏 checkpoint。

## 3. EP 通信与梯度归约分别解决什么

Megatron MTP 构造明确选择 `moe_token_dispatcher_type="alltoall"`。概念上，源 rank 根据路由把 token 行发给拥有该专家的 rank，专家计算后将结果送回并还原 token 对应关系；反向也需沿通信关系传梯度。实际打包与通信由 Megatron 原生层负责，`torchspec/megatron.py` 不实现 dispatcher。

这里的 Qwen 路由使用所选 logits 的 softmax，不能套用 Eagle4 的 sigmoid+bias 数值公式。当前构造关闭辅助负载平衡 loss。

| 进程组 | 同组 rank 保存的参数 | 用途 |
| --- | --- | --- |
| `ep` | 不同 routed 专家分片 | 专家并行；全局范数收集不同分片 |
| `expt_dp` | 同一专家分片的副本 | 专家梯度 SUM |
| `dp` | 复制参数，包括 router/shared 等 | 复制参数梯度 SUM |

初始化固定 TP=PP=1，并检查 `dp_size=ep_size*expt_dp_size`。参数上的 Megatron `allreduce=False` 标记决定它属于专家分片；名字带 `expert` 并不能决定归约组。初始化通信组本身也不会把普通 PyTorch 参数自动切开。

## 4. 为什么专家梯度也除 dense DP 大小

仓库约定：**同一 EP 组每个 rank 收到相同 batch，数据按 expert-DP rank 分片**。辅助函数不检查这一约定。设四个 rank，EP=2、expert-DP=2、dense DP=4，两组分别处理 batch A/B；同一 batch 的每份 loss 缩放一致。

对某复制参数，单份 A/B 梯度分别为 2、6，则四 rank 为 `[2,2,6,6]`，dense DP 求和再除 4，得到 4。

对某 routed 专家参数，A 组内两个 rank 都送来一份 token，所以拥有该专家的 rank 已累积 `2*2=4`；B 的对应副本累积 `2*6=12`。expert-DP 只在这两个副本间求和，仍除 dense DP=4，得到 `(4+12)/4=4`。误除 expert-DP=2 会放大两倍。

这是对给定本地梯度的归约示例，不自动解决变长 batch 的 token 权重。loss 的 normalizer、micro-batch 累积与 rank 间平均必须共同安排；辅助函数不会读取有效 token 数，也不替任意 DDP 输入分片方案重新推导 loss 缩放。

## 5. 全局范数必须每个参数只算一次

顺序是 `backward → synchronize_gradients → clip_grad_norm_ → optimizer.step`。同步后复制梯度在各 rank 相同，专家副本也相同；但 EP rank 保存的是不同专家，所以只有专家平方和需要跨 EP 求和。

例：复制参数梯度平方和为 9，两个 EP 专家分片分别为 16、144。全局 L2 范数为 `sqrt(9+16+144)=13`。若复制部分也跨 EP 相加，会错误得到 `sqrt(178)`；只算第一个 rank 的本地参数则误得 `sqrt(9+16)=5`。阈值为 6.5 时所有分片乘约 0.5（代码分母另加 `1e-6`），保持同一模型的统一缩放。

这里返回的是裁剪前范数；不再跨 expert-DP 累加，因为那些只是同一专家的副本。函数假设至少一个参数有梯度，否则访问 `grads[0]` 会失败；还假设同步时各归约组的参数遍历和 `grad is None` 情况一致，避免 collective 调用不匹配。

现有 Eagle4 测试覆盖本地两种专家架构的参考前向、反向、服务权重布局与 bias 更新方向；它们不验证多 GPU EP 通信、归约除数或跨 rank 的范数。这些说明是根据源码和当前 MTP 使用约定推导的边界，不代表已经完成分布式运行验证。
