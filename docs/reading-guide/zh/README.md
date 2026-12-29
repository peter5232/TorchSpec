# 从 PyTorch 模型训练读懂 TorchSpec

这份教程面向能读懂 `nn.Module`、attention、autograd 和训练循环，但尚不熟悉推理服务、投机解码和分布式数据传输的读者。阅读目标是能够解释：**一个草稿模型为何接收这些张量、为何采用这种监督方式，以及这些张量为什么要跨进程流动。**

源码中的中文 `#` 注释与本教程配套：函数附近解释局部契约，复杂计算内部解释阶段和索引；教程负责跨文件的关系。原始英文注释和文档字符串保留。遇到与旧说明冲突之处，以当前代码和新增的边界说明为准。

**第一次读建议先走一遍 [跟着一条对话走到 backward](real-sample-walkthrough.md)**。用数据首行的 Great 跟踪七轮预测，再用分词和梯度两个小实验核对源码中的“贯穿样本”注释。

接着读 [同一条对话的推理过程](inference-sample-walkthrough.md)，用两轮验证分清教师读过的词、已经交付的词和仍待验证的草稿。

第三篇 [从验证行到训练样本](decode-hidden-states.md) 对照打过补丁的 SGLang，跟踪 hidden states 的去向，解释为什么有键仍可能读不到完整特征。

## 1. 先把仓库放进你熟悉的训练框架

你熟悉的监督训练可以写成：

```text
数据 → model(x) → loss(prediction, label) → backward → optimizer.step
```

TorchSpec 的关键变化是 label 不总是现成的类别编号。它还需要一个昂贵目标模型提供中间特征和输出分布：

```text
已知 token 序列 → 冻结目标模型 → 辅助层特征、最后层特征或 logits
                     ↓
同一 token 序列 + 辅助特征 → 可训练草稿模型 → 预测 → 与目标对齐 → backward
```

**目标模型负责提供训练信号；草稿模型才是主要优化对象。** 在某些草稿算法中还会使用真实 token 的硬标签、置信度或其他损失，不能把全仓都概括为同一个 KL 公式。先掌握一条 EAGLE3 路径，再读算法差异。

| 你熟悉的对象 | TorchSpec 中在哪里 | 新增的理解负担 |
|---|---|---|
| 数据集、tokenizer | [data/dataset.py](../../../torchspec/data/dataset.py) | 不同聊天协议、监督 mask、媒体展开 |
| `nn.Module.forward` | [models/eagle3.py](../../../torchspec/models/eagle3.py)、[models/draft/](../../../torchspec/models/draft/) | 多步草稿展开、teacher 特征对齐 |
| loss | [models/ops/loss.py](../../../torchspec/models/ops/loss.py) | 软分布、裁剪词表、分块计算 |
| 训练循环 | [training/trainer.py](../../../torchspec/training/trainer.py) | 累积、跨 rank 归一化和延迟指标 |
| DataLoader | [training/data_fetcher.py](../../../torchspec/training/data_fetcher.py) | 队列描述→远程张量→本地 batch |
| 主程序 | [train_entry.py](../../../torchspec/train_entry.py) | Ray 资源分配、依赖等待和并行初始化 |
| 保存模型 | [training/checkpoint.py](../../../torchspec/training/checkpoint.py) | 分片权重、优化器、FP32 master 与恢复语义 |

## 2. 为什么训练一个“小助手”能帮助推理

普通自回归生成需要不断执行“读取前文→算下一个 token→接回前文”。即使使用 KV cache 避免重算历史 K/V，后一个 token 仍依赖前一个 token 的结果。

投机解码让便宜的草稿模型先提出若干候选 token，再由目标模型验证。若连续候选符合验证规则，一轮昂贵计算能推进多个位置；若早早不接受，额外草稿成本可能抵消收益。实际速度还取决于硬件、batch、模型结构和验证实现。**预测准确率、接受长度、tokens/s 是不同指标。**

这里仅需理解训练动机，不必先实现一套接受/拒绝采样算法。TorchSpec 的主要工作是训练草稿模型；服务时具体的候选验证由接入的推理引擎承担。训练中的多步展开也不能直接当成在线采样过程：它会使用已有 token 和目标特征来构造监督。

两个基础词先记住：

- **Prefill**：一次处理一段已知 token，产生这些位置的状态。训练数据已给出整段回答时，也可以靠 prefill 采集回答位置的 teacher 特征，并不一定先生成回答。
- **Decode**：利用已有前文继续逐步生成新 token。本仓库另有 `train_with_decode` 路径，生产的数据来源和引擎调用与纯 prefill 不同。

KV cache 保存 attention 的历史 key/value；Mooncake 在本训练流水线里主要搬运教师特征。它们可以共用类似的存储技术，却不是同一种数据语义。

## 3. 分四轮读，不要先从启动脚本一路跳到最底层

### 第一轮：证明自己理解一个 batch 的数学意义

1. 看 [utils/types.py](../../../torchspec/utils/types.py)，认清 `InferenceInput`、`InferenceOutput`。
2. 看 [data/utils.py](../../../torchspec/data/utils.py) 的 `pack_loss_mask`、`resolve_loss_mask`、collator。
3. 看 [Eagle3Model.forward](../../../torchspec/models/eagle3.py) 和 [草稿基类](../../../torchspec/models/draft/base.py)。
4. 配合 [模型教程](models.md)，追踪 hidden state、位置偏移、mask 与 loss。
5. 阅读 [test_eagle3_loss.py](../../../tests/test_eagle3_loss.py)、[test_vocab_mapping.py](../../../tests/test_vocab_mapping.py) 的小规模输入和断言。

这一轮先把 Ray、Mooncake 当成“能把正确张量送来”的黑盒。完成标志：能画出 token 位置与教师目标位置的对应，能解释哪些参数有梯度。

### 第二轮：把一个 batch 放回完整训练步骤

按 [训练教程](training.md) 阅读 `Eagle3Trainer`、`Trainer`、优化器和 FSDP。回答：`micro_batch_size`、一次 dispatch、梯度累积、`optimizer.step` 四者分别是什么？哪个分母使不同长度样本和不同 rank 的梯度具有正确意义？

完成标志：给出 DP=4、micro-batch=2、累积=3 时一次更新消费 24 条样本的推导；再解释为什么 USP 模式不能照搬这条公式中的物理 GPU 数。

### 第三轮：解释张量是如何准时、安全地抵达训练器的

按 [流水线教程](pipeline.md) 读 controller，随后读 [推理与传输教程](inference-transfer.md)。先看 HFRunner 理解普通 PyTorch teacher 前向，再比较各高吞吐后端的特征捕获机制。

完成标志：能区分输入预取、结果池、训练队列、存储段、GPU 接收 buffer；能解释“拿到了 view”为什么不一定意味着数据永远归你所有。

### 第四轮：横向比较算法和工程实现

回到 [模型教程](models.md)，依次比较 anchored EAGLE3、DFlash、DFlash2、DSpark、MTP。再选择与你目标模型对应的 draft 架构和 attention 后端。最后使用 [全文件导航](source-map.md) 查缺补漏，并按 [测试与工具阅读路线](tests-and-tools.md) 阅读转换、性能和部署脚本。

完成标志：遇到新的 `forward`，能从输入契约、监督对齐、可见性 mask、归一化和状态生命周期五方面解释它，而不是只复述每条 Python 语句。

### 深入轮：跟着小张量走一次真实实现

完成四轮概念阅读后，按以下顺序检验自己是否能推导中间结果：

1. [监督与损失手算](loss-walkthrough.md)：聊天 mask → 锚点坐标 → gather → CE/KL → 子词表概率质量。
2. [模型逐步演算](model-walkthrough.md)：EAGLE 两轮预测链、DFlash 块与文本位置、BlockMask 前反向索引。
3. [跨进程时序演算](transfer-walkthrough.md)：六 token 请求、物理页地址、异步复制、远端发布、接收区复用。

训练更新衔接见[训练教程](training.md)的完整样本生命周期与梯度窗口手算；源码内进一步说明冻结 head 的输入梯度、加权分母、FP32 master 和预取结束边界。

继续深入调度与恢复时，按四条路径追踪具体状态：

1. [控制器与队列演算](controller-walkthrough.md)：四条样本如何分到 DP/SP，池水位为何不等于物理上限。
2. [主循环边界演算](loop-walkthrough.md)：五次供料如何形成累积窗口，预取、评估、保存与日志何时发生。
3. [检查点恢复演算](checkpoint-walkthrough.md)：模型与 FP32 master、Adam、进度及文件各自保存什么。
4. [离线数据全程演算](offline-walkthrough.md)：一条教师样本如何写入 manifest，再用新的传输 key 回放训练。

每条路径都区分正常返回与中途失败。遇到“已完成”“缓存命中”“恢复成功”时，先找具体对象与完成边界，不把局部结果扩展成整条流水线的保证。

深入 attention 与多卡实现时，继续按布局、计算、通信的顺序阅读：

1. [padding 与 USP 坐标演算](layout-walkthrough.md)：区分存储切片、主块、通信后长度与文本位置。
2. [EAGLE attention 内部演算](eagle-attention-walkthrough.md)：QKV/GQA/RoPE、多轮缓存、Flash 前反向与后端条件。
3. [DFlash attention 与 selector](draft-attention-walkthrough.md)：两路输入投影、头映射、块内卷积与候选打分。
4. [八 rank 分布式演算](distributed-walkthrough.md)：SP/DP 通信范围、梯度除数、meta 权重与 FSDP 参数管理。

这一组章节尤其要区分“参数名字相同”和“实现契约相同”：attention_mask 未必被每个后端读取，序列切片与参数分片不是一回事，REPLICATE 的梯度通信规则也不能直接套到 FULL_SHARD。

继续比较不同模型家族时，从配置追到实际目标和算子：

1. [模型路由与权重命名](model-routing-walkthrough.md)：architecture、训练器、层内算子为何要分别确认。
2. [DSpark 目标与置信度演算](dspark-walkthrough.md)：块预测、Markov 输入和置信度监督如何配合。
3. [MTP 位置与权重演算](mtp-walkthrough.md)：为何第 t 行监督 x[t+2]，如何导入教师 MTP 参数。
4. [MoE 路由与梯度演算](moe-walkthrough.md)：本地专家计算与跨卡专家并行的区别。

### 连续阅读：从一条原始对话到一次参数更新

这一组八章可连着读，不必每章重新寻找入口。先追数据身份与 token 坐标，再追张量所在进程，最后核对更新和指标的单位：

1. [配置逐层演算](configuration-walkthrough.md)：YAML/CLI、路径、派生参数和配置快照。
2. [启动、GPU 与容量](startup-resources-walkthrough.md)：rank/bundle/设备坐标、初始化依赖、buffer 字节预算。
3. [原始数据到监督样本](data-construction-walkthrough.md)：对话标准化、分词、mask、截断与缓存。
4. [多模态与 renderer](multimodal-walkthrough.md)：角色边界、媒体占位、展开后重新对齐。
5. [教师推理逐步演算](teacher-inference-walkthrough.md)：已知序列怎样产生草稿需要的特征。
6. [引擎生命周期与结果协议](engine-lifecycle-walkthrough.md)：后端适配、请求身份、初始化与释放。
7. [训练更新全程演算](training-step-walkthrough.md)：供料、前反向、优化器与学习率步数。
8. [评估与指标演算](evaluation-metrics-walkthrough.md)：不同分母、随机锚点、缓存和诊断 dump。

读完后先完成[五个贯通全链路的练习](end-to-end-exercises.md)，再尝试为一条样本同时记录三条线：数据 ID 是否变化、token/hidden/mask 是否仍对齐、哪些阶段已完成而哪些只提交了异步工作。再用损失和模型演算章节解释每个梯度从哪里来。

## 4. 读每个函数时固定问这六个问题

如果已经完成概念阅读，下一步用[监督与损失手算](loss-walkthrough.md)对照真实数组，逐项核对聊天 mask、锚点坐标、gather、CE/KL 和裁剪词表概率质量。不要只记住公式；尝试解释每个中间量在源码中来自哪一行，以及改掉它会破坏什么条件。

1. **谁调用它？** driver、Ray actor、CPU 线程还是 GPU kernel？是否有远程边界？
2. **输入的单位是什么？** token、样本、batch、字节、GPU rank、草稿深度，不要只看 `int`。
3. **张量每个轴是什么？** 先写 `[B,T,H]`，再写发生 reshape/gather/shift 后每个轴代表什么。
4. **返回值归谁拥有？** 独立 tensor、共享 buffer view、未来结果 ref，还是仅描述一个远程对象的 key？
5. **有谁参与梯度或通信？** `detach/no_grad` 切断什么；空样本 rank 是否仍必须参加 collective？
6. **哪个不变量让下一步成立？** mask 与 ID 同长、SP 同组使用同一序列、所有 rank 参与保存、teacher norm 仅应用正确次数。

推荐随手记一张表，而不是复制一大段源码：

| 名称 | 形状/单位 | 生产者 | 消费者 | 梯度 | 生命周期 |
|---|---|---|---|---|---|
| `input_ids` | `[B,T]`，整数 | tokenizer/engine | draft embedding | 无 | 当前 batch |
| 辅助特征 | 通常按层或拼接组织 | target 指定层 | draft 特征投影 | 教师侧冻结 | 存储→本地 batch |
| 最后层特征 | `[B,T,H_target]` | target final norm 边界 | teacher lm_head | 无 | 可延迟求概率 |
| `loss_mask` | `[B,T]`，零/一 | parser/动态 matcher | loss | 无 | 与真实 token 对齐 |
| `mooncake_key` | 字符串 | store writer | data fetcher | 不适用 | 读完后释放 |

具体 layout 以函数为准，表中的“通常”不是所有后端都相同的承诺。

## 5. 三个可以手算的例子

### 监督范围不等于可见范围

假设 token 为 `[用户头, 问题, 助手头, 答案A, 答案B]`，没有 padding 时 attention 有效位置可以都是 1，而 loss mask 为 `[0,0,0,1,1]`。模型仍应看见用户问题，才能学会回答；只是不给问题位置算输出监督。

再补两个 padding：attention 变为 `[1,1,1,1,1,0,0]`，loss 为 `[0,0,0,1,1,0,0]`。因果关系则由 attention 实现里的另一层 mask 表达。三者不要混成一个 mask。

### 为何不总把全词表概率搬到训练端

设 `B=2,T=4096,H=4096,V=128000`，只算一个 BF16 张量：

- 最后层特征：`B×T×H×2` 字节 = 64 MiB。
- 全词表 logits：`B×T×V×2` 字节 = 2000 MiB。

因此传 hidden state 并在训练端按块应用冻结 lm_head，可把通信与常驻中间张量压力换成训练端计算。实际总内存还包括辅助层、mask、buffer 和计算临时量；上面不是显存预算器，也不意味着概率必须用 BF16。

### 词表映射不应根据名字猜

选中目标 token ID `[2,5,9]`，草稿输出列编号为 `[0,1,2]`。当前 `process_token_dict_to_mappings` 返回：

```text
d2t = [2,4,7]        # 差值编码
目标ID = 草稿列 + d2t[草稿列]
t2d[2], t2d[5], t2d[9] = True，其余为 False
```

`d2t` 不是直接 ID 表，`t2d` 不是整数反向表。继续追踪模型如何使用它们，可以避免一种“shape 完全对、语义全错”的隐蔽问题。

## 6. 如何判断自己真的读懂了

先独立回答，再去相应章节核对：

- 输入都给出了，为什么还需要推理引擎？——为了产生昂贵目标模型的状态与监督分布。
- 控制器把 key 从 sample_pool 移走后，数据能立即删吗？——不能据此判断；消费、GPU 拷贝和 SP 分片仍有自己的生命周期。当前 USP 各 rank 读取并清理独立分片 key，基础 key 出账不代表它们都已读完。
- 推理越快训练就越快吗？——到训练消费能力上限后只会增加积压，需要背压。
- token top-1 一致率高，部署就一定快吗？——不一定；连续接受、草稿成本与验证系统都会影响速度。
- 全仓是否只有 EAGLE3？——没有；按真实 trainer/model 工厂选择代码路径，不能把旧文件简介当完整支持矩阵。

[验证说明](verification.md) 记录本注释分支实际做过的检查。静态等价检查证明没有改执行代码；它不等同于在 GPU 集群上验证了全部运行组合。

## 从实现走到验证与运行

学完模型与训练主线后，用下面的顺序补齐工程闭环。测试中的替身、参考实现和真实 GPU 路径有不同的证明范围；部署示例也有环境前提。

1. [模型测试导读](model-tests-walkthrough.md)：从张量契约、数值参考和梯度断言理解算法测试。
2. [系统测试导读](system-tests-walkthrough.md)：从数据协议、队列、检查点与传输生命周期理解故障边界。
3. [配置逐文件索引](configuration-catalog.md)：逐份解释 YAML 与草稿 JSON，把尺寸与资源换成具体数量。
4. [启动与部署脚本导读](deployment-scripts-walkthrough.md)：区分 shell 覆盖、Ray 调度和后端 TP/PP。
5. [外部补丁导读](patches-walkthrough.md)：理解为什么适配器之外还需要修改后端，以及版本之间的接口差异。
6. [工程环境与 CI](engineering-walkthrough.md)：追踪依赖、镜像、补丁、GPU 作业与发布产物的关系。
7. [覆盖台账](coverage.md)：核对收尾范围、验收证据与运行验证边界。


## 跨章节统一的术语与单位

| 术语 | 阅读时固定的含义 | 不应混用的对象 |
|---|---|---|
| teacher / target model | 生成训练特征与目标分布的目标模型 | 训练端只加载的冻结 head 不是整台 teacher |
| draft / student | 被训练、在服务时提出候选的草稿模型 | 训练 wrapper 与参数骨干的 forward 职责不同 |
| prefill / decode | 处理已知序列 / 在前缀上生成后续 token | 名为 generate 的方法未必执行 decode |
| TP / PP / DP / SP | 张量并行 / 流水线并行 / 数据并行 / 序列并行 | teacher 副本数、训练 rank 数和数据副本数要分别计算 |
| depth / layer / slot | 展开深度 / Transformer 层 / 张量或请求中的槽位 | EAGLE 展开深度不是模型层号；锚点槽号不是原 token 位置 |
| loss mask / attention mask | 哪些位置计监督 / 查询可读哪些键 | 不计 loss 的 prompt 仍可成为可见上下文 |
| micro batch / accumulation / optimizer step | 单次小批 / 梯度累积窗口 / 优化器更新尝试（非有限梯度等情况可跳过） | teacher 请求 batch 和队列 dispatch 各有自己的粒度 |
| key / manifest / tensor | 存储标识 / 片段描述清单 / 实际字节数据 | 返回 key 不代表异步发布完成；每次 GET 的等待也不是整份 manifest 屏障 |
| accuracy / 训练指标 alpha / throughput | 算法定义的 top-1 命中率（EAGLE 对教师 argmax，DFlash/DSpark 对真实 token） / 对应目标定义的概率重合量 / 单位时间处理量 | 配置中的 alpha 还可能是损失权重或平滑系数，不能与指标混用；训练统计也不能替代服务接受长度或加速比 |

这些是阅读约定，不抹平算法差异：各算法的 label 位移、loss 分母和 attention 可见性仍以对应专题的具体公式为准。需要查实际字段时从[源码地图](source-map.md)回到实现，而不是根据名称推测语义。
