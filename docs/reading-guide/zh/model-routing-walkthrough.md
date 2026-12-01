# 从配置找到真正执行的模型

当读者已经熟悉 EAGLE、DFlash 的数学过程，再遇到一个新配置时，最有效的起点是追踪三次选择：**配置字符串变成什么配置对象，配置对象选择什么训练目标，骨干内部又选择什么算子。** 这三次选择不是同一张表。

## 1. 从一个 EAGLE4 配置开始

打开 [EAGLE4 MoE 示例](../../../configs/draft_models/qwen3_8_27b_eagle4_moe.json)，看到 `architectures=["LlamaForCausalLMEagle4"]` 和 `enable_moe=true`。按下面的链条阅读：

1. [AutoDraftModelConfig.from_dict](../../../torchspec/models/draft/auto.py) 将字符串映射成 `EagleLlamaConfig`。
2. [训练器工厂](../../../torchspec/training/trainer_actor.py) 没有命中 DFlash 家族，返回 `Eagle3Trainer`。
3. [Eagle3Trainer](../../../torchspec/training/eagle3_trainer.py) 调用 `AutoEagle3DraftModel.from_config`；精确配置类型映射到 `LlamaForCausalLMEagle3`。
4. [LlamaDecoderLayer](../../../torchspec/models/draft/llama3_eagle.py) 根据 `enable_moe` 选择 `Eagle4MoE`，同时根据 `attention_backend` 选择 attention。

因此文件名中的 Eagle3 不意味着一定执行 dense MLP；architecture 写 Eagle4 也不能替代 `enable_moe`。这解释了为什么查找类名只能帮助定位，不能完成架构判断。`from_config` 的模型映射使用 `type(config)`，新增子类不会自动继承父配置的登记项；训练器工厂则使用 `isinstance`，必须先判断具体子类。

## 2. 训练目标与骨干分开读

| 路径 | 从哪里追训练目标 | 骨干/组件应关注什么 |
|---|---|---|
| EAGLE4 MoE | Eagle3Trainer 与 EAGLE 的多步监督 | 原来的 MLP 换成本地路由专家；不据此推断存在 EP 通信 |
| DSpark | DSparkTrainer → DSparkModel | 继承 DFlash 管线但补入 Markov/confidence 目标；配置子类必须先被识别 |
| Megatron MTP | 独立的 `compute_mtp_objective` API | 教师状态与后一个 token 配对，Megatron 层可以拥有 EP 专家 |

MTP 的构建和训练示例在 [Megatron MTP 文档](../../megatron_mtp.md)，当前没有登记进上述 Ray trainer 工厂。读到仓库中存在一个模型类，不能直接推断主训练入口已经能通过 architecture 字符串选择它。

## 3. 权重名字不是新的数学操作

[keymap.py](../../../torchspec/models/draft/keymap.py) 将内部键 `final_norm.weight` 转为服务导出键 `norm.weight`，值仍然是同一个 tensor。它没有执行 norm，也没有改形状或复制存储。

反向映射必须参考目标模型实际键集合：

```text
源键：norm.weight
EAGLE 目标含 norm.weight             → 原样保留
DFlash 目标只有 final_norm.weight    → 改成 final_norm.weight
目标两者都不含                       → 保留未知键，交给后续加载检查
```

“可反向映射”是结合模型家族才能成立的说法。若把不同命名体系混入一个字典，两个源键可能映到同一个目的键，当前函数按遍历顺序覆盖，不检查冲突。它也不会修复裁剪词表的列映射；`draft_vocab_size` 只提供尺寸，词表语义需要另外追踪。

## 4. 用三次提问组织后续阅读

- 我正在读的变化改变了监督信号，还是只改变相同输入输出之间的网络？前者去 trainer/model wrapper，后者去 draft 层。
- 它改变了参数所有权或通信组吗？本地 MoE 的稀疏选择不等于 EP 参数分片，必须找实际 dispatch 与 collective。
- checkpoint 的差别是键名、张量排列还是数值变换？前缀替换、QKV 行重排和 RMSNorm 的 `1+w` 转换需要分别理解。

随后分别阅读 [DSpark 演算](dspark-walkthrough.md)、[MTP 演算](mtp-walkthrough.md) 和 [MoE 演算](moe-walkthrough.md)，用具体张量检验这三次判断。
