# 跟着一条对话走到 backward

打开[训练数据](../../../examples/data/sample_conversations.jsonl)第一行 `local_000000`。用户问 “Can you explain algorithms and its key concepts?”，已有回答从 “Great question about algorithms!” 开始。先圈出 **Great**。当草稿模型拿到 Great 的上下文和 question 这个词时，它要学的是教师读完 question 后如何给整个词表打分。原文接下来写了 about，可以用它检查位置对齐。

全篇从 0 计数。用 `rg -n '贯穿样本' torchspec` 找源码旁注。跨进程时追同一个存储键，进入模型后固定看槽 32。先读各节首段，再用末尾的两个小实验验算。

读完本篇可接着看 [同一条对话如何生成和验证候选](inference-sample-walkthrough.md)。从同一个 Great 出发，看推理时谁来提供 question，以及猜错一个词如何影响整个后缀。

## 先固定实验条件

以 [HF 配置](../../../configs/hf_qwen3_8b.yaml) 为准，只覆盖 `training.micro_batch_size=1`，让一个训练进程的一批只含这条对话。保留两张训练卡、累积次数 1、单张教师卡、普通文本、FlexAttention 和七轮 EAGLE3。原配置每卡 2 条，一次更新共 4 条，另一条较长样本还可能改变本卡补齐长度。这里每次完整更新共 2 条。

* **实际复算**使用仓库文件和 [Qwen3-8B 的分词器及模板](https://modelscope.cn/models/Qwen/Qwen3-8B/files) 得到字符边界、ID 和监督区间。文件顺序不保证训练顺序。控制器会打乱并按长度分组，以下追踪该条被取到时的过程，不能据此断言默认 100 步内取到了它。
* **按代码推导**的形状、字节数、缓存列和梯度路径以这组配置为限。[入口](../../../torchspec/train_entry.py) 的 `_get_draft_model_config` 未收到草稿配置路径，调用 [generate_draft_model_config](../../../torchspec/config/utils.py) 生成单层草稿。隐藏宽度 H=4096，完整词表 V=151936，草稿保留全词表。默认 `REPLICATE` 在两卡上复制模型并同步梯度，详见 [apply_fsdp2](../../../torchspec/training/fsdp.py)。
* **手算数值**包括后文的投影、概率、梯度和裁剪例子。没有加载 8B 权重或运行 Ray、Mooncake、GPU 训练，不能把示意概率当作模型输出。

## 1. 从字符串找到第 32 行

[load_conversation_dataset → _tokenize_single](../../../torchspec/data/dataset.py) 在缓存未命中时把一条对话放入外层列表，送到 [preprocess_conversations](../../../torchspec/data/preprocessing.py)。[GeneralParser.parse → _tokenize_with_loss_mask](../../../torchspec/data/parse.py) 对整段文本分词，同时按助手首尾的字符位置分别编码两个前缀。两次长度是 28 和 124，因此给 `loss_mask[28:124]` 赋 1。不能直接拿字符位置切 ID，也不能用单独编码英文单词的长度拼凑边界。

| 原始位置 t | 模板或正文 | 实际 ID 或数量 | mask |
|---|---|---|---|
| 0–10 | 系统提示及边界 | 11 个 | 0 |
| 11–24 | 用户问题及边界 | 14 个 | 0 |
| 25–27 | 助手角色头 | 151644, 77091, 198 | 0 |
| 28–31 | `<think>\n\n</think>\n\n` | 151667, 271, 151668, 271 | 1 |
| 32–35 | `Great`、` question`、` about`、` algorithms` | 21396, 3405, 911, 25185 | 1 |
| 36–121 | 从感叹号所在 token 到回答末尾 | 86 个 | 1 |
| 122–123 | `<\|im_end\|>` 和换行 | 151645, 198 | 1 |

原回答没有思考内容，模板仍插入空思考段。因此第一个监督位置是 28，英文正文从 32 开始。长度 124 没碰到 2048 的截断上限。预处理把 `[124]` 的 ID 增维到 `[1,124]`，把 mask 编成 `"28,96"`，即先跳过 28 个、再监督 96 个。第二个数表示连续长度，右边界要相加。

## 2. 一次教师前向得到两种特征

[AsyncInferenceManager](../../../torchspec/controller/inference_manager.py) 的 `_prepare_engine_inputs` 和 `_dispatch_batch` 把最多 4 个请求交给 [HFEngine.generate](../../../torchspec/inference/engine/hf_engine.py)。[HFRunner.generate → _run_inference](../../../torchspec/inference/engine/hf_runner.py) 逐条前向。这里的 generate 处理完整问答，回答已经在 ID 中。一次并行读入整段上下文称为 prefill，因果注意力保证第 32 行只能用 0–32 行。即使把后面的 about 改掉，按因果依赖，第 32 行也不应读到改动。

[generate_eagle3_data](../../../torchspec/models/target/eagle3_target_model.py) 用 PyTorch forward hook 留下四份输出。临时全 1 的 attention mask 表示 124 个位置都有效，前 28 个位置仍提供语境。监督范围由队列里的压缩串另行决定。

| 捕获点 | 张量 | 行 32 的用途 |
|---|---|---|
| 36 个 block 中编号 1、17、32 的输出 | 各 `[1,124,4096]` | 同一前缀在三种网络深度的表示 |
| 三份沿最后一维 cat | `hidden_states [1,124,12288]` | 记为 f[32]，供草稿起步 |
| 第 36 个 block 之后的最终 RMSNorm | `last_hidden_states [1,124,4096]` | 记为 h[32]，接教师输出头预测 question 等候选 |

把隐藏宽度缩成 2 就能看清 cat。若三份是 `[1,2]`、`[3,4]`、`[5,6]`，拼成 `[1,2,3,4,5,6]`，仍然只占一行。若草稿投影的某行权重为 `[1,0,0,1,1,0]`，该输出通道就是 1+4+5=10。最后一份 h 单独保存，因为它要接冻结的教师输出头。

## 3. 穿过进程边界后如何找回 Great

[HFRunner](../../../torchspec/inference/engine/hf_runner.py) 为本次结果生成键，以下简写为 K。[EagleMooncakeStore.put](../../../torchspec/transfer/mooncake/eagle_store.py) 走 TCP 主机缓冲，把三个张量分开写入。把 K 换成另一个请求的键，即使形状恰好相同，也可能无声地配错文本。

| 对象 | 类型与形状 | 有效字节数 | 发送缓冲内起点 |
|---|---|---:|---:|
| K_hs | BF16 `[1,124,12288]` | 3,047,424 | 0 |
| K_ids | int64 `[1,124]` | 992 | 3,047,424 |
| K_lhs | BF16 `[1,124,4096]` | 1,015,808 | 3,048,416 |

总计 4,064,224 字节，不计协议和元数据。K_ids 内偏移 32×8=256 字节应读到 21396。传完整 BF16 词表分数仅这一项就需 124×151936×2=37,680,128 字节，所以传 h 到训练端按需投影可以省下带宽。此处没有 K_tgt。

1. 教师写完并 flush 后，`_parse_engine_output` 按请求配回键、形状、类型与 `"28,96"`。[AsyncTrainingController.try_dispatch_batch](../../../torchspec/controller/training_controller.py) 把两条结果分别交给两个数据并行进程。教师列表中的下标不能用来推断训练卡号。
2. [MooncakeDataset.__iter__ → _load_from_mooncake](../../../torchspec/training/data_fetcher.py) 按 K 取回本地张量并请求清理远端对象。默认预取深度 2，先读到 CPU。浅复制字典不会复制底层存储，若调试 TCP 缓冲复用，要核对视图在拼批前是否仍有效。
3. [resolve_loss_mask 和 DataCollatorWithPadding](../../../torchspec/data/utils.py) 还原监督标志并按 128 的倍数补齐。ID、attention mask、loss mask 都是 `[1,128]`，f 和 h 分别为 `[1,128,12288]`、`[1,128,4096]`。位置 27 的两种 mask 为 (1,0)，位置 32 为 (1,1)，位置 124 为 (0,0)。

## 4. 把一次训练拆成七次预测

[training_loop](../../../torchspec/controller/loop.py) 发起 [TrainerActor.train_from_queue](../../../torchspec/training/trainer_actor.py)。[Trainer._train_core_from_queue](../../../torchspec/training/trainer.py) 消费上节的预取结果，调用 [Eagle3Trainer._train_step → _forward](../../../torchspec/training/eagle3_trainer.py)。先在纸上写下三根箭头，x 表示原始 ID。

```text
槽 32 的上下文      f[32]   读完 Great 的三层特征
槽 32 的新增输入    x[33]   question，由已有回答直接给出
槽 32 的监督        h[33] → 教师输出头 → 整个词表的概率，原文下一词为 about
```

`padding(..., left=False)` 从左端去掉一行、右端补零。只有 x 和 h 先移一次，形状保持不变。若也移 f，第一步就给了草稿教师读完 question 的特征，跳过了要学的状态推进。若不移 h，教师还在预测已给出的 question。HF 已捕获最终归一化结果，训练端直接用它。[compute_lazy_target_padded](../../../torchspec/models/eagle3.py) 给移位后的 h 再补 7 行至 `[1,135,4096]`，每轮切 `[:,d:d+128]`，无需为七轮各存一份完整分布。

在 [Eagle3Model.forward](../../../torchspec/models/eagle3.py) 里，`d` 表示展开轮数。固定槽 t，输入为 x[t+1+d]，教师取 h[t+1+d]，监督开关看原 mask[t+d]。第二轮开始用同槽上一次草稿输出替代初始投影。新词仍从真实文本移入，即使上一轮猜错也不按猜错的词续写。七次复用同一层参数。

| d | 槽 32 输入与 ID | 教师行 | 原文后继 | RoPE 位置 | 本轮 K 写入列 | 选中后行号 |
|---:|---|---:|---|---:|---:|---:|
| 0 | question 3405 | 33 | about | 32 | 32 | 4 |
| 1 | about 911 | 34 | algorithms | 33 | 160 | 5 |
| 2 | algorithms 25185 | 35 | `!\n\n` | 34 | 288 | 6 |
| 3 | `!\n\n` 2219 | 36 | Here | 35 | 416 | 7 |
| 4 | Here 8420 | 37 | 's | 36 | 544 | 8 |
| 5 | 's 594 | 38 | what | 37 | 672 | 9 |
| 6 | what 1128 | 39 | you | 38 | 800 | 10 |

### 为什么 38、800 和 10 可以指向同一个槽

沿 [project_hidden_states → fuse_layer_input → LlamaFlexAttention.forward](../../../torchspec/models/draft/llama3_eagle.py) 看一次计算。

1. `fc` 用 `[4096,12288]` 权重把 f 投影为 `[1,128,4096]`。输入词经冻结的 embedding 得到同形张量。各自做 RMSNorm 再拼成 `[1,128,8192]`，保留隐藏分支用于残差。
2. Q 投影后把 4096 拆成 32×128，再用 `transpose(1,2)` 换到 `[1,32,128,128]`。K、V 各把 1024 拆成 8×128，得到 `[1,8,128,128]`。倒数第二轴是槽，末轴是通道。形状里恰有两个 128，调错轴也可能看不出来。每 4 个查询头共享一组 K/V。
3. 第 6 轮开始时旧缓存长 768，每轮占 128 列，所以位置编码前进 768/128=6 步，位置为 32+6=38。拼入本轮后 K/V 各为 `[1,8,896,128]`，当前槽写入 768+32=800。槽 32 可看首轮 0–32 和后续同槽 160、288、416、544、672、800。若首轮第 33 列也可见，那里已经输入 about，会泄露第一轮要预测的内容。
4. 注意力输出、残差和 MLP 之后仍为 `[1,128,4096]`。第 6 轮 mask 选中 22–117，故槽 32 排在第 32−22=10 行。这个行号只用于损失计算，下一次读取隐藏态依旧按原槽定位。

## 5. 从 96 行算出一轮 loss

[Eagle3Model._calculate_loss](../../../torchspec/models/eagle3.py) 展平 mask 并取非零下标。第 d 轮监督区间为 `[28-d,124-d)`，七轮都没移过左边界，所以每轮均有 96 行。[compiled_forward_kl_loss_from_hs](../../../torchspec/models/ops/loss.py) 两侧按同一组下标取 `[96,4096]`。学生做 RMSNorm 后接草稿头，教师直接接冻结头，各得到 `[96,151936]`。准确率逐行比较双方 argmax。没有用原文中的 911 直接充当单类别标签。

**检查尾部。** 第 0 轮的槽 122 取 h[123]，教师读完末尾换行仍能预测，数据里已没有下一个词。槽 123 取补齐的 h[124]=0，原 mask[123] 仍是 1。无偏置线性层给出全零分数，softmax 每项约 1/151936，argmax 并列取 0。这行仍参与 loss 和准确率。第 6 轮同样的两行移到槽 116、117。这里记录当前实现，不能把 96 解读成有 96 个真实后继词。

**手算正文一行。** 把词表缩成两项，假设教师 logits 为 `[ln 3,0]`，即 p=[0.75,0.25]，学生 logits z=[0,0]，即 q=[0.5,0.5]。两者 argmax 都取 0，这行 correct=1，分布却仍有差距。

* `_forward_kl_from_logits` 算 `logsumexp(z) − p·z = ln 2 ≈ 0.693147`。这是软标签交叉熵。扣掉固定教师熵约 0.562335 才是 KL≈0.130812，二者对学生的梯度相同。
* 对 z 求导，第一项给出 softmax(z)，第二项给出 −p，所以梯度是 `[-0.25,0.25]`。函数先返回 96 行之和，外层除以 96。首轮这一行对均值贡献约 0.007220，第一项梯度约 −0.002604。
* 若只看归一化后的学生向量 u，令 z=Wu，当前行贡献的输出头梯度为 `(q-p)[:,None] * u[None,:] / 96`。例如 u=[2,−1]，则 W 第一行梯度是 `[-0.5,0.25]/96`。向前一层传的梯度为 `W.T @ (q-p) / 96`，之后还要经过 RMSNorm 的导数。

## 6. 一次 backward 到底更新了谁

回到 [Eagle3Trainer._backward](../../../torchspec/training/eagle3_trainer.py)。每轮的 `plosses[d]` 保留计算图，日志使用 detach 后的统计量。七轮只调用一次 backward，标量为 `sum(0.8**d * plosses[d] for d in range(7)) / accumulation_steps`。本例累积次数为 1。若七轮均值恰好都是 ln 2，权重和 3.951424，反传值约 2.738918，日志的加权均值仍为 ln 2。

以 d=1 为例，第一项 logit 的直接梯度为 −0.25×0.8/96≈−0.002083。`index_select` 的反向把第 5 行梯度送回槽 32。共享层还会经后续轮的隐藏态和缓存 K/V 收到梯度。草稿输出头、单层网络和起始投影参与更新，冻结的输入 embedding、教师输出头以及远端教师不更新。跨进程存取特征没有连接教师的 autograd 图。

最后回到 [Trainer](../../../torchspec/training/trainer.py) 和 [BF16Optimizer.step](../../../torchspec/training/optimizer.py)。假设两张卡对同一参数分量分别贡献 0.06 和 −0.02，DDP 平均得到 0.02。另一条即使只有 48 个监督位置，也先在本卡求均值。若同步后全部梯度的 L2 范数是 2，上限 0.5 令该分量约缩到 0.005。AdamW 在 FP32 主参数上结合动量、学习率和权重衰减更新，再转回模型精度。日志中的范数仍为裁剪前的 2。遇到非有限梯度时，跨卡标志可让 AdamW 跳过更新，调度器仍前进一步。

## 7. 两个可以单独跑的检查

### 用原始数据复算边界

从仓库根目录执行。环境需要 `jinja2` 和 `tokenizers`，将 `QWEN_DIR` 指向本地 Qwen3-8B 目录。复核时三个文件 `tokenizer.json`、`tokenizer_config.json`、`config.json` 的 SHA-256 前 12 位依次为 `aeb13307a71a`、`d5d09f07b48c`、`f7c4eadfbbf5`。此段仅复现这一条对话的模板和分词步骤。

```python
import json
import os
import re
from pathlib import Path

import jinja2
from tokenizers import Tokenizer

root = Path(os.environ["QWEN_DIR"])
with Path("examples/data/sample_conversations.jsonl").open() as stream:
    sample = json.loads(next(stream))
assert sample["id"] == "local_000000"
config = json.loads((root / "tokenizer_config.json").read_text())
model = json.loads((root / "config.json").read_text())
assert (model["num_hidden_layers"], model["hidden_size"], model["vocab_size"]) == (36, 4096, 151936)
template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(config["chat_template"])
messages = [{"role": "system", "content": "You are a helpful assistant."}] + sample["conversations"]
text = template.render(messages=messages, add_generation_prompt=False)
tok = Tokenizer.from_file(str(root / "tokenizer.json"))

def encode(s):
    return tok.encode(s, add_special_tokens=False).ids

ids = encode(text)
start = re.escape("<|im_start|>assistant\n")
end = re.escape("<|im_end|>\n")
match = re.search(start + r"([\s\S]*?(?:" + end + "|$))", text)
a, b = [len(encode(text[:i])) for i in match.span(1)]
assert (len(ids), a, b - a) == (124, 28, 96)
assert ids[28:36] == [151667, 271, 151668, 271, 21396, 3405, 911, 25185]
assert ids[-2:] == [151645, 198]
mask = [int(a <= i < b) for i in range(128)]
for d in range(7):
    rows = [i for i, flag in enumerate(mask) if flag]
    assert (len(rows), rows.index(32), rows[-1] + 1 + d) == (96, 4 + d, 124)
    print(d, ids[33 + d], tok.decode([ids[34 + d]]), 32 + d, 128 * d + 32, rows.index(32))
    mask = mask[1:] + [0]
```

### 用有限差分检查深度权重

只扰动第 1 轮槽 32 的第一项 logit，其余项保持不变。常数项在差分里抵消，因此只写出这一行。这个检查验证局部梯度系数，不需要模型权重。

```python
import math

def contribution(z):
    ce = math.log1p(math.exp(z)) - 0.75 * z
    return 0.8 * ce / 96

eps = 1e-5
grad = (contribution(eps) - contribution(-eps)) / (2 * eps)
assert math.isclose(grad, -0.25 * 0.8 / 96, rel_tol=1e-8)
print(grad, sum(0.8**d for d in range(7)) * math.log(2))
```

读完可以换一个槽自测。若选 t=33、d=2，输入应为 x[36]=2219，教师取 h[36]，原文接 Here，RoPE 位置 35，缓存列 289，筛选后行号 7。若只有最后一项对不上，先检查 mask 是否在进入第一轮之前多移了一次。
