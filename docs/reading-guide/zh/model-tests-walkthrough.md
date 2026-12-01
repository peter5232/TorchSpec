# 用模型测试核对草稿训练的数学契约

[返回总路线](README.md) · [测试与工具](tests-and-tools.md)

训练时把较大模型当教师，草稿模型学习在同一个前缀下预测后续 token。推理时草稿先提出候选，教师统一检查这些候选。下面用测试中的小张量核对三件事：某一行能读到哪些键、该行预测哪个真实 token、损失怎样对应到有效位置。先手算一行，再跟随 fixture 进入生产实现。需要补足推理背景时，从 [推理与传输](inference-transfer.md) 开始。

## EAGLE 的时间展开与键可见性

EAGLE TTT 在同一序列上模拟草稿连续预测。设原序列宽度为 4、展开三轮，平铺 KV 的三段分别是列 0–3、4–7、8–11。查询槽 1 可见首轮因果前缀 0、1，以及后两轮同槽的 5、9。后两轮的键代表这条链在更深一轮的状态。用这个例子读解析 BlockMask，先看逐 token 布尔矩阵，再读 FULL/PARTIAL 两种块。在 128×128 方块中，首轮严格下三角块所有键都可见。对角块和同槽后缀块还要检查元素谓词。矩形 256×128 的查询块覆盖两块 KV 边界，因此要分别检查前向按 KV 遍历和反向按 Q 遍历的表。[掩码实现](../../../torchspec/models/ops/flex_attention.py) · [test_build_eagle3_block_mask.py](../../../tests/test_build_eagle3_block_mask.py)

Anchored EAGLE 只在抽到的位置跑查询。测试取上下文长度 12、锚点位置 `[2,5,8,10]`。槽 1 的文本位置是 5，首轮上下文应见列 0–5，窗口宽 3 时只见 3–5。两轮后缀按 4 槽分块，因此该槽后缀键是 13、17。这里的原位置决定因果边界和 RoPE，槽号决定链身份。测试用前 40 个全监督位置和 64 个锚点预算消除抽样差异，再比较 dense 和 anchored 的第 1–3 轮损失与准确率。第 0 轮 dense 还包括没有监督后继的最后一个受监督位置 39（物理末行 63 本来不受监督），匹配组不比较这一轮。另一组反传逐轮检查 Q 投影接到梯度。[anchored 实现](../../../torchspec/models/anchored_eagle3.py) · [test_anchored_eagle3.py](../../../tests/test_anchored_eagle3.py)

锚点需要 `a` 和 `a+1` 同时受监督。采样按有效候选列表的下标跳步，`max_gap` 约束候选间距。以 6 个候选、3 个槽、步长 2 和相位 5 为例，取模后访问下标 `[5,1,3]`。回绕用例把随机相位固定为 0.99，检查首尾候选都能入选。已有 DFlash 单调顺序断言仅在没有回绕的抽样上成立。深度覆盖率例子用至少见过一次的 token 作分母，可用来观察预算和步长怎样改变已覆盖 token 的深度分布。[共享采样器](../../../torchspec/models/ops/anchors.py) · [test_anchored_eagle3.py](../../../tests/test_anchored_eagle3.py) · [test_dflash.py](../../../tests/test_dflash.py)

### 从逐元素掩码到 CUDA kernel

| 对照 | 输入和断言 | 阅读入口 |
|---|---|---|
| SDPA 与 Flex | FP32 的两条序列每轮输入 `[2,S,256]`，七轮分别比较隐藏输出，另用均匀上游梯度比较 Q/K/V/O 投影梯度。Flex 的生产掩码由轮宽与槽号生成，当前忽略传入的 attention mask。 | [test_flex_attention.py](../../../tests/test_flex_attention.py) |
| Flex 与 FA4 | CUDA BF16 比较实际 masked kernel。用 120、200、400 检查对齐及裁回。长序列测试以 Flex 为基准，是否使用 FA4 块稀疏由运行时条件决定。padding 测试完整比较第一条样本，第二条只检查无 NaN/Inf。 | [test_fa4.py](../../../tests/test_fa4.py) |
| FA 封装 | CPU 返回替身构造 `(out, lse, extra)`，验证自定义 autograd forward 能解包并保留 `[1,8,2,8]`。缓存梯度对照是另一测试，所替换的定长入口与当前源码使用的变长前缀入口不同，后者仍依赖实际执行环境。 | [test_flash_attn_fwd_compat.py](../../../tests/test_flash_attn_fwd_compat.py) · [test_flex_attention.py](../../../tests/test_flex_attention.py) |
| USP 与 Flex | 两个真实 NCCL rank 各处理 16 位置。纯 Ulysses 用交换把 Q 从 `[1,16,8,16]` 变成 `[1,32,4,16]`，纯 ring 保留本地序列/头布局并交换前缀。比对时对权重梯度求和、沿序列拼输入梯度。输出最大差作为诊断，主断言是 loss 和梯度。 | [test_usp_attention.py](../../../tests/test_usp_attention.py) |
| MLA 与常规 attention | K 每头 16 个非旋转维加 8 个旋转维，V 每头宽 16。缓存 `[B,4,depth,S,24]` 与 `[B,4,depth,S,16]` 的末维独立，深度轴增长。另比较 CPU/CUDA 上的延迟教师与预计算结果，以及 CUDA 上的 SDPA/Flex 损失。 | [test_deepseek_eagle.py](../../../tests/test_deepseek_eagle.py) |

按顺序对照 [EAGLE 注意力实现](../../../torchspec/models/draft/llama3_eagle.py) 和 [MLA 实现](../../../torchspec/models/draft/deepseek_eagle.py)。想从张量布局推导分支时，可继续读 [EAGLE 注意力详解](eagle-attention-walkthrough.md) 和 [分布式详解](distributed-walkthrough.md)。

## 标签位移、监督窗口与辅助目标

令一个块的锚点为位置 4，宽度为 3。DFlash 与 DSpark 都给骨干 `[x4,MASK,MASK]`，但训练目标如下。MTP 单列是为了对照第三种常见的偏移约定。

| 方法 | 标签和监督 | 可以手算的断言 |
|---|---|---|
| DFlash | 标签 `[x4,x5,x6]`。已输入的槽 0 去掉，槽 1 与 2 还受原始 loss mask 控制。教师上下文严格早于 anchor。 | decay 给槽 1 权重 1、槽 2 权重 `exp(-1/gamma)`。D-PACE 用当前预测真实 token 的概率构造 detached 权重。 |
| DFlash2 | 同 DFlash 主目标。selector 在预测槽上用真实前一个标签作为前驱，给 unary top-k 候选重新打分（保留候选槽顺序，不执行排序）。 | 词表分数 `[.1,.9,.8,.2]` 的前二是 ID 1 和 2。正确标签 0 缺失时，把 ID 2 及其分数换为 ID 0 的。 |
| DSpark | 标签 `[x5,x6,x7]`。槽 0 也预测新 token。Markov 的前驱使用真实 `[x4,x5,x6]`，连续监督 mask 遇见第一个空缺就截断。 | 单个槽的输出为基础 logits 加前驱 embedding 的低秩投影。教师和草稿概率的 L1 距离是 0.8 时，重合质量为 0.6，作为 detached confidence 软标签。 |
| MTP | 输入行 `t` 已见 `x[t+1]`，预测 `x[t+2]`。 | `x=[0,1,2,3,4]`、mask=`[1,1,1,0,1]` 只用第 0、2 输出行监督 2、4。恒等 head 下其它输出行梯度为零。 |

在 DFlash2 的小张量参考中，一块四槽有权重 `[0,1,.5,0]`。前两个有效槽上，正确候选的分数分别为 1 和 6，竞争候选为 4.5 和 7。日志分子是 `logsumexp([4.5,1])−1 + .5*(logsumexp([7,6])−6)`，分母为 1.5。外层目标再把该分子乘 0.4。改成 `[0,1,0,1]` 后，末槽虽有权重也被连续前缀规则去掉。分组卷积则可单独检查，把长度 6 拆成两个长 3 的块，修改第一块末槽只能影响该槽在这个输入上的 prepare 输出，不能越界影响第二块。[DFlash2 目标](../../../torchspec/models/dflash2.py) · [卷积和 selector](../../../torchspec/models/draft/dflash2.py) · [test_dflash2.py](../../../tests/test_dflash2.py)

DFlash、DFlash2 和 DSpark 的 CPU 模型测试实际使用无块掩码的 SDPA fallback。它们能检查标签、损失组合、短训和梯度，块隔离由单独的谓词真值表验证。DFlash 的几个短例子在测试体计算标签、decay 数值或入口条件，适合手算公式。检查生产路径时，读实际模型 forward、真正调用入口校验的 DFlash2 测试，以及 DFlash trainer 的聚合对照。[DFlash 训练模型](../../../torchspec/models/dflash.py) · [test_dflash.py](../../../tests/test_dflash.py) · [DSpark 训练模型](../../../torchspec/models/dspark.py) · [test_dspark.py](../../../tests/test_dspark.py)

MTP 的另一组用两批有效目标数 3、2，让每批 CE 总和都除以同一个 5，累计才等于拼接五个标签的均值。Qwen 权重导入的行排布也有独立算例，4 个 Q 头分两个 KV 组。第 0 组的交错输入 `[Q0,G0,Q1,G1]` 转成 `[Q0,Q1,G0,G1,K0,V0]`，再接第 1 组。此测试调用真实打包函数和真实损失函数，模型 head 由恒等替身提供。[MTP 目标](../../../torchspec/training/mtp.py) · [Qwen 导入](../../../torchspec/models/qwen3_5_mtp.py) · [test_mtp.py](../../../tests/test_mtp.py)

## 概率质量、有效行与全局平均

EAGLE 默认 `forward_kl` 实际优化软标签 CE。若教师和草稿都输出 `[.5,.5]`，每行损失仍为 `log(2)`。LK-alpha 是每位置 `−log(sum(min(p,q)))`，LK-lambda 则用整轮平均重合质量形成一个共享的 `lambda=exp(-eta*mean_alpha)` 再混合 KL 与 TV。两条有效行的 alpha 差异较大时，逐行算 lambda 会得出不同值，测试专门用这种分布区分两条公式。[目标函数](../../../torchspec/models/ops/loss.py) · [test_eagle3_loss.py](../../../tests/test_eagle3_loss.py)

手算词表裁剪时，设教师概率 `[.5,.2,.3]`，草稿只支持前两列。覆盖质量为 .7，子词表 softmax 得 `[5/7,2/7]`。用覆盖质量乘回去才能得到 `[.5,.2]`，这是 LK 计算 alpha 和子词表 TV 的输入。KL 则仍取归一化子词表分布。若该草稿 q 是 `[.6,.4]`，重合质量为 .7，当前子词表 TV 是 `(.1+.2)/2=.15`。对照完整分布 `[.6,.4,0]` 时还要加被省掉的 .3 的一半。教师 argmax 落在草稿词表外时，生产目标把该行标记为不可训练。[教师目标实现](../../../torchspec/models/eagle3.py) · [test_eagle3_loss.py](../../../tests/test_eagle3_loss.py) · [训练损失详解](loss-walkthrough.md)

词表的行号需要独立验算。收集到的目标 ID 是 `[10,20,30]` 时，`d2t=[10,19,28]`，恢复 ID 时与草稿列号 `[0,1,2]` 相加。`t2d` 在目标词表上只记录入选布尔值。测试先用 packed loss mask 与逐 token 计数参考对照，再核实 `t2d` 标记的所有行与 `d2t` 还原值一致。迁移权重时如果只换映射，即使张量尺寸相同也会修改 head 行的语义。[词表实现](../../../torchspec/data/preprocessing.py) · [test_vocab_mapping.py](../../../tests/test_vocab_mapping.py) · [test_initial_draft_model_path.py](../../../tests/test_initial_draft_model_path.py)

有效索引例子把 `[B,T,H]` 展平为 `[B*T,H]`，draft 隐藏、教师隐藏/概率及 coverage 都必须按同样的行号选择。延迟目标保存 `[B,T+length,H]` 与教师 head，只在选择有效行后才形成词表 logits。测试用同一个头构造预计算 `[B,T+length,V]` 的对照，再按轮比较数值。USP 在形成 lambda 之前归约 `[alpha_sum,count]`，空分片也提交 `[0,0]`。这里用通信替身看本地 loss 怎样消费归约值，真实 GPU collective 路径见 USP attention 对照。[test_eagle3_loss.py](../../../tests/test_eagle3_loss.py) · [test_usp_attention.py](../../../tests/test_usp_attention.py)

以 DFlash trainer 的附加损失统计为例，两份局部分子/分母是 `(20,10)` 和 `(120,30)`，全局值为 3.5。由同一个原则，参数梯度已除以四个累积步和两个 rank 时，若全局分母为 4，最终乘 `(4×2)/4`。这些测试以真实 trainer 方法消费构造的计数和 collective 替身。真实训练另有 CUDA 前反向、FSDP 归约与 optimizer 更新。[DFlash trainer](../../../torchspec/training/dflash_trainer.py) · [test_dflash.py](../../../tests/test_dflash.py)

## 位置参数、教师归一化与权重恢复

RoPE 的底数控制 Q/K 的位置频率。测试从 Transformers 配置原文读到顶层或嵌套 theta，再对照 attention 真正构造的值。顶层 10000 和嵌套 1000000 同时存在且矛盾时，共享解析器应拒绝。K3 配置先由家族构造器规范化旧字段，测试再核对 YaRN 的 `inv_freq` 与 50000 底数的参考表相符。用模拟 AutoConfig/AutoTokenizer 的测试只覆盖草稿配置生成时的字段复制和默认补齐。[RoPE 配置工具](../../../torchspec/config/utils.py) · [test_draft_model_config.py](../../../tests/test_draft_model_config.py) · [test_draft_rope.py](../../../tests/test_draft_rope.py) · [test_dspark.py](../../../tests/test_dspark.py)

教师归一化前后的张量都可能是 `[1,3,4]`。捕获测试用真实双层残差 decoder 和 RMSNorm，分别重放末层输出与 norm 输出。目标 head 测试则用临时分片索引，验算 `[1,-2,3,-4,5,-6,7,-8]` 的均方 25.5，确认 FP32 归一化、转回输入精度、乘尺度的顺序。显式请求 norm 时缺键会报错。用于测试的进程组替身只记录先协商初始化状态，再广播 head 与 norm 的顺序。[末层捕获](../../../torchspec/models/target_hidden.py) · [教师输出头](../../../torchspec/models/target/target_utils.py) · [test_target_hidden.py](../../../tests/test_target_hidden.py) · [test_target_lm_head.py](../../../tests/test_target_lm_head.py)

| 权重契约 | 核对方法 | 阅读入口 |
|---|---|---|
| 冻结输出头 | 对 `[V,H]=[128,64]` 的 head，冻结后少 8192 个可训练参数。反传检查 norm/fc 仍收到梯度；CUDA fused AdamW 三步后 head 保持精确相同。 | [test_freeze_lm_head.py](../../../tests/test_freeze_lm_head.py) |
| 低秩投影 | H=64、V=128、divisor=8 时 down/up 形状为 `[8,64]`、`[128,8]`，共 1536 参数。比较串联投影与显式矩阵乘积。加载器拒绝将教师稠密权重拷进低秩头。 | [test_low_rank_lm_head.py](../../../tests/test_low_rank_lm_head.py) |
| 本地预训练权重往返 | 四组小模型写入临时目录后从 HF 接口重新加载，逐键逐值比较参数和缓冲区。 | [test_draft_from_pretrained.py](../../../tests/test_draft_from_pretrained.py) |
| 从旧格式开始训练 | EAGLE 新 norm、DFlash2 新卷积/selector、DSpark 新头可按组保留构造初值。用共享权重加 0.125 或把新权重填 0.37 识别实际读到的值。故意删键、改 shape、给半组升级权重，检查拒绝；升级测试还检查异常后的接收端未被部分写入。 | [test_initial_draft_model_path.py](../../../tests/test_initial_draft_model_path.py) · [test_initial_draft_upgrades.py](../../../tests/test_initial_draft_upgrades.py) · [test_initial_dflash_weights.py](../../../tests/test_initial_dflash_weights.py) |
| EAGLE4 MoE | 8 专家、4 组、每 token 选 2 个。用逐 token 参考比较 grouped matmul，分别核对 SwiGLU 和 ReLU² latent 模式前向/梯度，以及打包到逐专家键的往返。另测 64 token 的训练负载累计 128 次选择、评估累计为零。 | [test_eagle4_moe.py](../../../tests/test_eagle4_moe.py) |
| DFlash2 发布 schema | 使用真实本地 JSON 和权重输出，检查教师深度与捕获层列表、`context_proj→fc`、省略共享 embedding。FSDP 源状态由替身提供，控制流测试模拟 rank 0 写盘失败和 rank 1 收到错误。 | [test_dflash2.py](../../../tests/test_dflash2.py) |

这些局部契约由 [初始权重与恢复路径](../../../torchspec/training/checkpoint.py)、[草稿基础类](../../../torchspec/models/draft/base.py) 和 [MoE 实现](../../../torchspec/models/draft/eagle4_moe.py) 实现。跟读实际训练 checkpoint 的优化器和步数恢复，可从 [检查点详解](checkpoint-walkthrough.md) 接着看。

## 用断言选择运行范围

先看纯公式、掩码谓词和本地 checkpoint，再检查是否需要 CUDA、可用的 PyTorch 编译后端或安装的可选 FlashAttention 依赖。CUDA 测试有些显式 skip，有些直接把张量分配到 CUDA。USP 对照需要两张 CUDA 卡、NCCL 和 yunchang。GPU 算子等价、真实引擎采集和服务接受长度各有独立的运行条件。统计测试定义也只能说明阅读入口的数量，例如 valid_idx 组由六种 mask 和四条损失路径动态生成 24 个用例。实际可以执行哪些组取决于环境及测试依赖。[验证条件](verification.md)
