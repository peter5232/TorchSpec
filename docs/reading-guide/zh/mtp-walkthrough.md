# 从 PyTorch 训练读懂原生 MTP

本文对应 [模型包装](../../../torchspec/models/mtp.py)、[Qwen3.5 构造与导入](../../../torchspec/models/qwen3_5_mtp.py) 和 [目标函数](../../../torchspec/training/mtp.py)。实际使用顺序见 [Megatron MTP 用法](../../megatron_mtp.md)。这里实现的是单个原生 MTP 层的训练组件；当前仓库主训练器未调用这些入口，不应把它理解为已经接入主训练配置的另一种完整训练任务。

## 1. 先看一条序列，而不是先看并行配置

普通语言模型读到 `x[t]` 后，用教师隐藏态 `h_t` 预测 `x[t+1]`。这里的 MTP 又读入真实的 `x[t+1]`，把它的 embedding 与 `h_t` 结合，预测再后面的 `x[t+2]`。训练用真实后续 token 是 teacher forcing；推理时如何生成草稿、验证草稿及管理 KV cache 不在这三个文件里。

设输入是 `[a,b,c,d,e]`，教师状态来自 **final RMSNorm 之后**：

| MTP 输出行 | 教师状态 | MTP 读入 token | CE 标签 | 是否有合法标签 |
| --- | --- | --- | --- | --- |
| 0 | `h_a` | `b` | `c` | 有 |
| 1 | `h_b` | `c` | `d` | 有 |
| 2 | `h_c` | `d` | `e` | 有 |
| 3 | `h_d` | `e` | 序列外 | 无 |
| 4 | `h_e` | 卷回的 token | 序列外 | 无 |

`MegatronMTPModel.forward` 只转置 batch/sequence 轴，真正的 token 移位在原生 Megatron 层内。不要在送入包装器前再手动移位一次。`compute_mtp_objective` 取输出 `[:, :-2]` 和标签 `input_ids[:, 2:]`，排除最后两行。

## 2. 张量如何走到 loss

以 `B=2, S=5, H=16, V=32` 为例：

1. `input_ids` 为 `[2,5]`，`last_hidden_states` 为 `[2,5,16]`。
2. 包装器把教师状态转成连续的 `[5,2,16]`；`SequenceFirstEmbedding` 也把查表后的 `[2,5,16]` 转成 `[5,2,16]`。它保留传入 embedding 模块引用，不复制权重。
3. 原生 MTP 返回 sequence-first 状态，再转回 `[2,5,16]`。默认位置为每行 `0..4`。
4. 目标函数的 `valid = loss_mask[:,2:].bool()` 为 `[2,3]`。若其中有四个真值，布尔索引把有效输出收集成 `[4,16]`，标签收集成 `[4]`。
5. 冻结 LM head 得 `[4,32]` logits，转 FP32 计算 CE，最后得到标量 loss。这里先筛行再投词表，不必物化全部 `[2,5,32]`。

`loss_mask` 标记的是**目标 token**。例如 `[a,b,c,d,e]` 配 `[0,0,1,0,1]`，有效目标是 `c,e`，对应输出行 `0,2`，不是输出行 `2,4`。

mask 只排除直接的 CE 项，不会从 attention 上下文移除 token，也不保证被屏蔽位置在层内没有梯度贡献。包装器传的是 `attention_mask=None`，使用原生 causal mask，没有 padding 或样本分段 mask；按现有用法，应使用单序列 micro-batch 或无 padding 的等长行。不能把多篇文本直接拼成一行，再期望 loss mask 隔断跨文本 attention。

## 3. 冻结的 head 为什么仍能训练 MTP

设 MTP 输出为 `z`，head 权重为 `W`，则 `logits = z @ W.T`。冻结 `W` 只表示不累计 `W.grad`；链式求导仍计算 `dL/dz = dL/dlogits @ W`，进而更新 MTP 的投影、attention、MoE、norm 等可训练参数。把 head 前向包进 `no_grad()` 会破坏这条路径。

教师隐藏态也有明确边界：[capture_final_norm_boundary](../../../torchspec/models/target_hidden.py) 在 `no_grad` 下运行教师并返回 detach 的 pre/post-norm 状态；用法选择 `.post_norm`。MTP 包装器本身**不 detach** `last_hidden_states`，调用方若自行传入带图的教师输出，梯度可以继续回到教师。形状相同不意味着 pre-norm 与 post-norm 可以互换。

没有有效目标时，返回 `hidden_states.sum() * 0.0`，保持图连通，便于执行 backward。这个行为依赖输入有计算图且数值有限；它不会修复 NaN，也不会把原本不需要梯度的张量变成可反传结果。`keep_logits=True` 返回的 logits 已 detach，仅适合诊断，不用于重建可训练 loss。

## 4. micro-batch 平均与跨 rank 平均是两件事

默认 CE 对当前有效目标取均值。若两个 micro-batch 分别有 3 个和 2 个目标，直接累加两个均值会给 token 不同权重。两次调用都传 `normalizer=5`，再累加 loss，才得到这五个目标的总体均值。

函数本身不通信，不验证 `normalizer` 为正，也不知道 optimizer step 横跨哪些 micro-batch。传入的分母必须与累积范围一致，不能拿包含 padding 的序列总长替代。

[Megatron 梯度辅助函数](../../../torchspec/megatron.py) 对复制参数在 dense DP 组求和、对专家参数在 expert-DP 组求和，随后都除以 dense DP 大小。若每个数据副本有效 token 数不同，简单使用各自 token 均值后再做 rank 平均，并不等于全局 token 均值；直接把全局目标数当分母再调用一个取平均的 reducer，又可能多除一次副本数。这里没有自动解决该组合，调用方应联合推导 loss 分母、EP 重复输入及后续梯度缩放，而不是仅凭参数名认为已实现全局归一化。

## 5. Qwen3.5 权重不是按同名直接加载

`build_qwen35_mtp_model` 固定使用 Megatron-Core `0.18.0`，构造一个 MTP 层、TP=1、expert TP=1，通过 EP 分散专家，并用 all-to-all 交换路由 token。配置要求专家数可整除 EP 大小。每个 EP 组内各 rank 必须收到相同 batch，数据分片应沿 expert-DP 维度进行，具体约定见原始用法文档。

router 对 top-k logits 做 softmax，等价于先对全体 logits softmax、取 top-k、再归一化所选分数。额外的负载均衡 loss 被关闭，因此这里的训练目标只有硬标签 CE，没有教师软分布 KL。

导入有三类容易读错的变换：

- **RMSNorm**：HF 保存 `delta=gamma-1`，Megatron 保存 `gamma`。HF 权重 `0` 应导入为 `1`，不是 `0`。代码先转 FP32 加一，再复制到目的 dtype。
- **QKV 与 gate**：设 Q 头数 4、KV 头数 2、每头宽度 1，HF Q 投影按 `[Q0,G0,Q1,G1,Q2,G2,Q3,G3]` 排行。Megatron 需要 `[Q0,Q1,G0,G1,K0,V0,Q2,Q3,G2,G3,K1,V1]`。真实每头宽度 `D` 大于 1 时，每个符号表示连续 `D` 行；改变的是分组排列，不是头内元素顺序。
- **专家 FFN**：把 gate/up 投影沿输出行拼成 `linear_fc1`；down 投影写入 `linear_fc2`。checkpoint 用全局 expert 编号，目的模块用本 rank 的 local 编号，不能直接用本地编号拼源键。

例如 `H=16, Q=4, KV=2, D=4` 时，HF 的 q_proj 为 `[32,16]`，k/v 各 `[8,16]`，重排结果是 `[48,16]`。当前打包器始终要求 q_proj 包含 gate；即使配置里有 `attention_output_gate` 字段，也不能据此认为无 gate checkpoint 已被此导入器支持。

## 6. “复用教师权重”不等于共享 Parameter

Qwen 构造器新建一个 `Embedding(V,H)` 和一个独立 `Linear(H,V)`，冻结后分别加载 checkpoint 的 embedding 与 head 数值。它不接收教师模型实例，也不把这两个矩阵绑成同一个 Parameter。即使源矩阵数值相等，`copy_` 也只是复制数值；不要据此估算为只占一份显存。

通用 `MegatronMTPModel` 则保留调用方传入的模块引用。若手动把教师 embedding/head 模块传给它，`requires_grad_(False)` 会原地冻结那些同一对象。这与 Qwen 构造器新建容器是不同情况。

导入器要求 `model.safetensors.index.json`、固定的 Qwen 键名前缀以及显式 `lm_head.weight`。它不会为省略 head 键的 tied-embedding checkpoint 自动补键；也没有通用单文件 checkpoint 分支。

## 7. 导入报告、保存与导出之间的边界

加载前先把所有目的参数填成 NaN，加载后同时检查目的参数覆盖、有限性及源 MTP 键的消费情况。其他 EP rank 拥有的专家键允许跳过；本 rank 所有参数必须完成写入。加载失败不是事务回滚，旧权重已经被填 NaN 或部分覆盖，不能继续当成原模型使用。

报告中的 `max_abs_diff_vs_transformed_source` 比较的是转换到**目的 dtype** 后的数值。它为零可以确认复制结果，却不能证明从 FP32 到 BF16 没有精度损失，更不是 HF 与 Megatron 前向等价性测试。

这三个文件只提供 HF → Megatron 的导入，没有反向 HF 导出器。普通 `state_dict()` 保存的是当前模块的键名与布局：包括冻结 embedding/head，以及本 rank 拥有的专家参数。若要产生可供原 HF 实现加载的 checkpoint，需要另外完成逆向 QKV 排列、norm 减一、gate/up 拆分及 EP 专家汇集，不能把导入报告当权重文件，也不能把单 rank 的 state_dict 当成完整 HF 模型。此处描述的是缺失步骤，不代表仓库已有这些导出功能。

## 8. 测试证明了什么

[test_mtp.py](../../../tests/test_mtp.py) 覆盖嵌套配置解析、可手算的 QKV/gate 排列、`t+2` 标签与 mask 对齐，以及 micro-batch 分母的数学行为。目标函数测试使用恒等 head 隔离 CE 行选择，因此并未验证原生 Megatron forward、真实冻结 head 的反传、HF 全量权重导入、EP 多进程训练或推理草稿接受率。

读完本文可接着看 [分布式阅读指南](distributed-walkthrough.md) 和 [checkpoint 阅读指南](checkpoint-walkthrough.md)，但不要把通用训练器的 checkpoint 路径直接视为已接通 MTP 的训练恢复或 HF 导出路径。
