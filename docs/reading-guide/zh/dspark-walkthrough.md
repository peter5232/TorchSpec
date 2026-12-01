# DSpark：同一块位置怎样连起 Markov、蒸馏与 confidence

这篇面向熟悉 PyTorch 训练、尚不熟悉推测解码的读者。先把 DSpark 看作一个一次输出多槽特征的学生网络：教师提供上下文特征，学生并行产生候选位置的 hidden，再给每个位置算 CE、分布 L1 和置信度损失。这里的训练前向没有执行“生成候选、教师验证、拒绝后回滚”的服务循环。

建议对照 [训练目标](../../../torchspec/models/dspark.py)、[参数与 MLA 层](../../../torchspec/models/draft/dspark.py) 和 [trainer hook](../../../torchspec/training/dspark_trainer.py)。共享骨干的块可见性见 [attention 导读](draft-attention-walkthrough.md)，梯度累积见 [loss 导读](loss-walkthrough.md)。

## 一张表固定所有位置约定

用零基下标，设输入序列长 `S=8`，一个有效 anchor 为 `a=4`，块长 `K=3`，`x_i=input_ids[i]`。DSpark 继承 DFlash 的噪声、位置与 attention mask，但标签整体向后移一格：

| 块内槽 j | 0 | 1 | 2 |
| --- | --- | --- | --- |
| 骨干实际输入 | x4 | MASK | MASK |
| draft RoPE 位置 a+j | 4 | 5 | 6 |
| CE 标签 x_(a+j+1) | x5 | x6 | x7 |
| Markov 前驱 token | x4 | x5 | x6 |
| 教师末层 hidden 的位置 | 4 | 5 | 6 |
| decay 权重，gamma=4 | 1 | exp(-1/4) | exp(-2/4) |

因此真实 x5/x6 没有作为未来 token embedding 输入骨干，却会在损失端作为 Markov 前驱。训练是 teacher forcing；不能把这次前向理解成先从槽 0 采样 x5，再把结果输入骨干生成槽 1。只有 Markov 的条件涉及相邻 token，骨干仍利用长上下文。

在带 BlockMask 的路径，这个块可读取教师 context 位置 `<4` 和本块全部三个 draft 槽，不能读其他块。教师 `hidden[4]` 已看过 x4，供标签 x5 的教师分布使用；学生通过自己的 anchor embedding 接收 x4。这里“预测位置比 hidden 晚一格”正是普通语言模型 next-token 训练的位移。

## 从张量到两条分布

设 `B=2,N=3,K=4,H=64,V=128,R=16`，其中 N 是每样本分配的 anchor 槽数，R 是 Markov 秩：

| 中间量 | 形状 | 用途 |
| --- | --- | --- |
| `draft_hidden` | `[2,12,64]` | 共享骨干输出，12=N*K |
| `hidden_4d` | `[2,3,4,64]` | 恢复块结构，不重新排序 |
| `base_logits_4d` | `[2,3,4,128]` | 外部 LM head 投影 |
| `prev_token_ids` | `[2,3,4]` | 每个预测的真实前驱 |
| `markov_w1(prev_token_ids)` | `[2,3,4,16]` | 前驱低秩 embedding |
| `logits_4d` | `[2,3,4,128]` | 基础 logits 加 Markov 偏置 |
| `confidence_pred` | `[2,3,4]` | 每槽一个未经 sigmoid 的数 |

Markov 公式是 `z = base_logits + W2(E[prev])`。W2 没有 bias，E 和 W2 合计约 `2VR` 个参数，避免存一个 `V×V` 大表。它不是把两份概率相加：先加 logits，再 softmax 得学生分布 p。相同前驱的偏置相同，但上下文不同会改变 base_logits。

学生与教师都使用传入的 `lm_head_weight`。教师分布 q 来自 `last_hidden_states[a+j]`；学生分布 p 包含 Markov 偏置。DSpark 这里直接 `F.linear`，不调用父类可选择 draft 自有 head 的 `_compute_logits`，所以输出维度必须匹配外部权重。Markov 当前只实现 vanilla，输出也是完整 `config.vocab_size`，不能假定已支持裁剪词表映射。

## 三项损失分别要求什么

CE 用真实 token 做硬标签。L1 用完整词表分布，`L1=sum_v |p_v-q_v|`，并不是 hidden-state 的 L1，也不是对词表求平均。

例 `p=[0.6,0.3,0.1]`，`q=[0.2,0.5,0.3]`，则 L1=0.8，`alpha=1-L1/2=0.6=sum(min(p,q))`。在同一前缀、按 p 抽候选并用概率比验证的设定下，alpha 是期望接受概率。这不是某一次采样的 0/1 接受事件，也不是 greedy top-1 准确率。不能仅凭此指标宣称部署吞吐提高多少。

confidence 线性头可读 `hidden`，或 `[hidden,E[prev]]`，用 BCEWithLogits 拟合 `alpha.detach()`。例如预测 logit=0 时 sigmoid 为 0.5，目标 0.6 给出 logit 梯度 `0.5-0.6=-0.1`，推动预测上升。detach 仅阻断“修改标签来降低 BCE”的路径，不会冻结 confidence 输入：

- CE/L1 经学生 logits 更新骨干及 Markov 的 E、W2。
- BCE 更新 confidence head 和骨干；拼接 Markov embedding 时还更新 E，但不会通过该输入路径更新 W2。
- 正常 trainer 冻结 token embedding，并使用采集来的教师特征与冻结的教师 head。这个 forward 没有显式 detach 教师分布；手动传入需要梯度的教师张量时，L1 可以沿教师侧反传。

即使 L1 系数为零，只要存在启用且权重大于零的 confidence head，仍需要教师末层 hidden 来算 alpha。CE-only 且 confidence 不参与时才可不传它。代码缺少所需 hidden 会抛错并提示 `inference.store_last_hidden_states=true`。

## 哪些槽真的进入分母

`block_keep_mask`、标签不越界、`loss_mask>0.5` 三个条件相交，再沿块做 cumprod。`[True,False,True]` 变为 `[True,False,False]`：中间没有监督时，不让后面的 token 接着计入连续前缀目标。这里将 loss_mask 二值化；它不是任意实数 token 权重。

共享采样先要求 anchor 自己和下一 token 都满足 `loss_mask>0.5`，但不保证整个块都有监督；`S<=K` 时返回全无效占位块。固定 N 是张量容量，有效 anchor 不足时由 keep mask 排除空槽。

共享 anchor 采样允许尾端 `a=S-K`。例如 `S=8,K=3,a=5`，标签为 `[6,7,8]`，最后一格越界。gather 为安全把 8 clamp 成 7，但 valid mask 仍将这格排除；“所有 K 槽都可预测”不表示每块都有 K 个有效标签。

令 `w=eval_mask*exp(-j/gamma)`，共享分母 `D=sum(w)`，总分子为三项加权和：`0.1*CE_num+0.9*L1_num+1.0*BCE_num`（默认系数）。gamma 非正或为 None 时使用全 1 decay。关闭某个损失不会重新定义分母。

trainer 继承父类累积分子梯度，再用整个累积窗口、全部 rank 的分母归一化。例如两个 microbatch 的 `(num,den)=(2,1),(9,3)`，目标为 `11/4`，不是两个局部均值的平均 `2.5`。日志中的三项 `(num,den)` 已 detach，不能拿它们调用 backward。

逐槽 `loss_per_position` 是不带 decay 的 CE；accuracy 是 argmax 命中率。这些指标与 BCE/分布重合质量不同。`_anchor_slot_offset=0` 仅告诉父类汇总时保留首槽；标签位移已经在 wrapper 完成。

## K3 MLA 和这份实现的边界

K3 换的是 attention 投影：Q 只来自 draft，K/V 来自 `cat(context,draft)`。KV 先压缩，然后在训练前向立即展开成每头的 nope 键和值；rope 键只有共享的一头，旋转后扩展到所有头。V 不旋转，Q 与 K 使用各自的位置索引。这个模块没有实现服务时的压缩 KV cache 或其更新协议。

需要保留以下限制来理解代码和测试：

- 非 CUDA 的共享 backbone 不创建 BlockMask；attention fallback 是无 mask 的双向 SDPA。CPU 前向可检验损失/梯度接线，但不能证明未来信息被正确遮住。
- RoPE 缓存长度按 `context_len+draft_len` 请求，适用于共享 wrapper 的位置安排；直接传入更大的外部位置，需要调用方保证缓存范围。
- `mla_use_output_gate=True` 明确报未实现。`markov_rank=0` 不建 Markov head；若 confidence 仍要求拼接 Markov，则构造失败。
- confidence forward 只输出 logit；这些训练文件没有根据它动态截短块、执行接受/拒绝或维护 KV cache。模块说明中的推理用途不能当成此处已完成的服务流程。

[现有测试](../../../tests/test_dspark.py) 覆盖损失组合、全 mask 零损失、各槽监督、梯度到达及冻结 embedding、Markov/线性 confidence 公式、教师 hidden 需求和 K3 构造等。阅读时以具体测试函数为准：文件开头的旧文字仍提到六元组，当前 forward 和测试实际检查七元组，末项是可累加的 loss terms。本次仅补充注释和文档，不把这些单元测试的覆盖范围扩大解释成 GPU 块掩码或部署接受率验证。
