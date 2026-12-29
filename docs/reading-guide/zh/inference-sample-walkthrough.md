# 跟着同一条对话看 EAGLE3 如何生成、验证和更新缓存

[上一篇](real-sample-walkthrough.md)固定看第 32 行 Great。训练时，下一词 question 已经写在数据里。推理时，教师先选出 question，草稿模型再从这里猜后面的词。如果它猜了 **about → algorithms → what → you → need**，教师只同意前两个，接下来会发生什么？

先记住第二轮结束的两张清单。新增的教师 KV 对应 `question、about、algorithms`，本轮交给用户的新词却是 `about、algorithms、!\n\n`。原因是**读进一个词才能写它的 KV，这一行的输出则预测下一个词**。下面按发生顺序推导两张清单。

从 [Qwen3-8B 配置](../../../configs/train_with_decode/sglang_qwen3_8b.yaml) 和 [generate_with_decode](../../../torchspec/inference/engine/sgl_engine_decode.py) 开始，搜索 `rg -n '推理样本' torchspec configs` 可以找到源码旁注。所有位置从 0 计，区间右端不含。沿用上一篇的分词器，模型宽度 4096，词表 151936，教师 36 层，草稿 1 层。只看一条活跃请求、TP=1，忽略批次拼接与 CUDA Graph 填充。

**证据范围**　输入 ID 和长度使用仓库数据及 Qwen3 模板复算。生成词、概率、随机数和两次验证的结果是教学假设。为让例子在第九个新词结束，手算把 `decode.max_new_tokens` 从 512 设为 9，仓库配置保持原值。后端细节按 TorchSpec [固定提交](../../../docker/sglang/v0.5.14/SGLANG_COMMIT) 的 SGLang 源码分析。第 6 节单独检查本仓库补丁能否把这些行交给训练端，本文没有实跑 GPU 或 Mooncake。

## 1. 先确认模型究竟看到了什么

[原始首行](../../../examples/data/sample_conversations.jsonl)含用户问题及完整回答。[数据加载](../../../torchspec/data/dataset.py)把 `train_with_decode` 传给[预处理](../../../torchspec/data/preprocessing.py)，触发 [GeneralParser](../../../torchspec/data/parse.py) 追加助手头。保留已有回答会改变推理任务。

| 场景 | 输入 | Great 所在位置 | question 所在位置 |
|---|---|---:|---:|
| 上篇 HF 训练 | 完整问答 124 个 token | 32，已知 | 33，已知 |
| 独立服务只收到用户问题 | 系统、问题、助手头共 28 个 token | 若先生成 4 个空思考标记则为 32 | 若接着生成则为 33 |
| 本篇 TorchSpec decode 数据路径 | 完整问答后再加 `[151644,77091,198]`，共 127 个 | 旧词仍在 32，假设新生成的 Great 在 131 | 旧词仍在 33，新词在 132 |

独立服务那一行用来对应上篇的槽 32。若直接从训练文件删掉已有回答，[预处理的最少监督数检查](../../../torchspec/data/preprocessing.py)会把零监督样本滤掉。本文保留原记录。新旧上下文不同，不能据此期待相同的模型概率。

原始 mask 串 `"28,96,3"` 表示先跳过 28 行、保留 96 行、末尾跳过 3 行。[AsyncInferenceManager](../../../torchspec/controller/inference_manager.py) 传入整条 `[1,127]`，引擎去掉单例批次维后收到 127 个整数。mask 不会删除旧回答，也不决定因果可见性。

## 2. Prefill 读完提示，得到第一枚新词

TorchSpec 的 [SglEngine.init](../../../torchspec/inference/engine/sgl_engine.py) 装配教师、草稿路径和推理参数。`_engine.generate` 一次调用可以覆盖许多轮验证。进入 SGLang 的 [EAGLEWorkerV2.forward_batch_generation](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/speculative/eagle_worker_v2.py#L1070-L1159) 后，按正常生成路径先走 extend，再进入 draft、verify 和 draft extend。

1. 教师一次处理位置 0–126。用 PyTorch 视角表示，每层 Q 为 `[1,32,127,128]`，K、V 各为 `[1,8,127,128]`。32 个查询头共享 8 组 K/V，127 是序列长度，128 是每头宽度。实际内核可以把 token 轴展平，用页表索引物理池。这里说的行号均为逻辑位置。
2. 即使 127 个位置一起算，因果掩码也限制第 t 行只能看到 0–t。取最后一行的教师分数 `[1,151936]`，假设采到 `<think>`，ID 151667。现在输出已有 1 个新词，教师 KV 仍长 127。刚抽出的词还没有做过教师前向。
3. 让草稿也熟悉提示。[_draft_extend_for_prefill](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/speculative/eagle_worker_v2.py#L722-L808) 把 `[x0,…,x126]` 改成 `[x1,…,x126,151667]`。配对的教师辅助特征仍是 `[f0,…,f126]`。三路宽度合计 12288，经 fc 投影到 4096，与新词 embedding 分别归一化、拼成 8192 维。末行用 f126 和 151667 猜第一个候选。对照 [TorchSpec 草稿层](../../../torchspec/models/draft/llama3_eagle.py) 和 [SGLang 服务模型](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/models/llama_eagle3.py) 阅读，两边各自执行前向。

### 用第一轮把前缀推进到 Great

已确定、将作为验证输入第 0 列的词称为根。第一轮根为 151667。假设草稿给出 `[271,151668,271,21396,911]`，教师接受前四个，拒绝最后的 about，另抽到 question。把输出和缓存分开数。

| 时刻 | 新增输出 ID | 累计生成 | 教师有效 KV 长度 |
|---|---|---:|---:|
| prefill 结束 | 151667 | 1 | 127 |
| 第一次验证结束 | 271, 151668, 271, 21396, 3405 | 6 | 132 |
| 第二次验证结束 | 911, 25185, 2219 | 9 | 135 |

第一次验证保留了根和四个通过的候选。教师最后读到位置 131 的 Great，选定位置 132 的 question。下一轮开始时已确定 133 个词，教师只读过 132 个。这个相差一行的状态会在每次正常验证后重现。

## 3. 为什么五个猜测只需再跑四次草稿前向

[上轮的草稿补算](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/speculative/eagle_worker_v2.py#L809-L915)已经把 f[131] 和 question 配对，留下末行候选 about 和隐藏态。[draft_forward](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/speculative/eagle_worker_v2.py#L575-L636) 先取这份结果。单链 `topk=1` 下，首选 ID 和概率各为 `[1,1]`，反馈隐藏态为 `[1,4096]`。之后每次输入一个已猜出的词，得到下一份 `[1,151936]` 分数。收齐第五个候选就停，无需再喂 need。

| 对应训练深度 d | 上篇槽 32 的输入 | 本轮草稿输入 | 草稿首选 | 这个候选是否交付 |
|---:|---|---|---|---|
| 0 | question | question，由上轮补算 | about 911 | 接受 |
| 1 | about | about | algorithms 25185 | 接受 |
| 2 | algorithms | algorithms | what 1128 | 拒绝 |
| 3 | `!\n\n` | what | you 498 | 前缀已错，丢弃 |
| 4 | Here | you | need 1184 | 前缀已错，丢弃 |

训练 [Eagle3Model.forward](../../../torchspec/models/eagle3.py) 用真实文本左移来提供下一词，同时反馈上轮隐藏态。推理的后四步只能接着自己的猜测走。即使教师在正确前缀下也喜欢 you，仍不能复用以 what 为条件的那一行。上篇训练的七轮、当前 YAML 的训练五轮和服务端每轮五个候选分别由训练配置和解码配置决定。

## 4. 教师一次验证六行，为什么只交付三个词

[EAGLEWorkerV2.verify](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/speculative/eagle_worker_v2.py#L1431-L1569) 将已确定的根与五个候选放在一起。候选矩阵 `[1,6]` 的一行是 `[3405,911,25185,1128,498,1184]`，送模型时可展平为 `[6]`。此前 132 行 KV 已可读。六个新查询每层的逻辑 Q 为 `[1,32,6,128]`，新 K/V 各为 `[1,8,6,128]`。六行共同过一次教师，产生 `[6,151936]` 的 logits。单链因果关系保证第 j 行最多看见前 132 行和本批前 j+1 行。

| 验证行 | 教师刚读入 | 可见末位置 | 这一行检查什么 | 处理 |
|---:|---|---:|---|---|
| 0 | question | 132 | 是否接 about | 通过 |
| 1 | about | 133 | 是否接 algorithms | 通过 |
| 2 | algorithms | 134 | 是否接 what | 拒绝，改抽 2219 |
| 3 | what | 135 | 是否接 you | 已经算出，结果作废 |
| 4 | you | 136 | 是否接 need | 同上 |
| 5 | need | 137 | 若五个全对，再给一个词 | 本轮用不到 |

第 2 行的输入 algorithms 是正确的，必须保留它的 KV。失败的是**它后面的候选**。这也是为何验证五个猜测需要六行。若全对，最后一行还可以直接采一个新词。

### 按当前采样路径手算

配置 `temperature=1.0`，`speculative_eagle_topk=1` 只限制草稿树宽。按该版本 [默认参数](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/server_args.py#L1484-L1495) 和 [eagle_sample](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/speculative/eagle_utils.py#L435-L563)，CUDA 非贪心、未开启额外 rejection sampling 时，先把教师 logits 经温度和采样过滤转为 `[1,6,151936]` 概率，再进入 [target-only 内核](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/sgl-kernel/csrc/speculative/speculative_sampling.cuh#L66-L117)。单链且两个阈值都是 1，每个父节点只有一个孩子，接受条件简化为 `u ≤ p_teacher(候选)`。

* about 的概率为 0.8，随机数 0.2，通过。换下一行，algorithms 的概率为 0.6，随机数 0.4，通过。
* what 的概率为 0.1，随机数 0.7，拒绝。假设这行另有 2219 占 0.72、Here 占 0.18。去掉 what 后重新归一化，两者概率为 0.8 和 0.2。另取独立随机数 0.3，按 ID 从小到大累加，选到 2219。
* 为什么要去掉 what？它已经有 0.1 的机会在第一次检验中被选中。剩余 0.9 的分支给 2219 的总概率是 0.9×0.8=0.72，恰好还原教师分布。若在拒绝后从原分布重抽，what 总概率会变成 0.1+0.9×0.1=0.19。

全贪心时走另一分支，按教师 argmax 逐项匹配，首次不一致就给出教师首选。这里的随机例子不能直接套用一般双分布拒绝采样的 `min(1,p/q)`。训练的 [forward_kl 损失及 correct](../../../torchspec/models/ops/loss.py) 又是另一种统计。教师和草稿都把 about 排第一时 correct=1，但本例换成 u=0.9 就会拒绝。

## 5. KV Cache 如何提交、舍弃与补算

读 [prepare_for_decode](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/speculative/eagle_info_v2.py#L45-L70) 和 [_resolve_spec_v2_tokens](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L531-L587) 时，要区分已分配容量、有效行数、生成词数。以下以一轮结算完成时为准，异步执行中的 CPU 计数可能暂时滞后。

```text
位置                  132        133      134          135    136  137
教师试算输入          question   about    algorithms   what   you  need
提交到教师 KV         question   about    algorithms   ·      ·    ·
各有效行的输出        about      algorithms  !\n\n
下一轮教师根                                            !\n\n
```

* **教师 KV**　`num_correct_drafts=2`，`accept_lens=[3]`，三个有效输入行的局部索引为 0、1、2。`new_seq_lens=[132]+[3]=[135]` 这里指张量逐元素相加。调度器先预记一行，结算时再记 3−1=2 行。单链已按前缀排列，跳过树分支搬移。逻辑位置 135–137 的错误试写不再可见，后续可覆写。物理页不必立即释放或清零。若请求还有预算，下一个教师输入 2219 将占位置 135，覆盖 what 的逻辑位置。
* **草稿 KV**　此前用猜测递推得到的状态可能偏离教师。`_draft_extend_for_decode` 批量拿六个槽补算，可信的三对是 `(f132,911)`、`(f133,25185)`、`(f134,2219)`。最后一对说明草稿已经吃进纠正词，教师此时刚读完 algorithms。对批中第 i 条请求，用 `i*6 + accept_lens[i] - 1` 选下一轮起点。这里 i=0，选行 2，不能固定取行 5。若 i=1 且仅接受一个候选，就取 6+2−1=7。
* **显存直觉**　按 BF16、无额外压缩估计，教师每行 K 和 V 合计 36×2×8×128×2=147456 字节。六行试算对应 864 KiB，有效增长三行对应 432 KiB。草稿一层每行 4 KiB。这是有效数据量，分配器可能预留整页。训练时 FlexAttention 的列 `128*d+t` 用于把多个训练起点放在同一张量内，与这里的请求页表独立。

若第一个候选就错，保留根的一行 KV，交付一个教师词。若五个候选都通过，保留六行 KV，交付五个候选加一个教师词。上述计数假设没有 EOS 或预算在中途截断。示例正好在第二轮末尾用完预算，没有下一轮消费 2219 的教师 KV。

## 6. 从生成结果回到训练

[请求级统计](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/managers/tokenizer_manager.py#L2301-L2335) 在两次验证后有 `spec_verify_ct=2`，正确候选共 4+2=6，提议数 2×5=10。于是 `spec_accept_rate=60%`，`spec_accept_length=9/2=4.5`。后者分子含 prefill 采出的首词。只平均两轮的 `accept_lens` 会得到 (5+3)/2=4。TorchSpec 引擎日志的 `accepted_count` 还另有含义，这条请求如果通过过滤就加 1。

**回包契约**　若后端返回了完整轨迹的存储键、P=127 和 C=9，[适配器](../../../torchspec/inference/engine/sgl_engine_decode.py) 以 P+C−1=135 声明 ID `[135]`、辅助特征 `[135,12288]` 和启用末层存储时的 `[135,4096]`。位置 135 的 2219 已生成，但不需要它的输入特征。新 mask 为 `"127,8"`，只打开 127–134。接回 [Eagle3Trainer._forward](../../../torchspec/training/eagle3_trainer.py) 后，槽 131 以 f131 配 x132=question，监督取 h132。由此可以对照上篇槽 32。训练端仍会左移 h，最后一个开着的槽 134 可能取到补零目标，不能把八个标志都理解成有真实后继特征。

**后端限制**　[当前补丁](../../../patches/sglang/v0.5.14/sglang.patch) 中 `_append_prefill_hidden_states` 按 `len(req.origin_input_ids)` 取行，`_send_hidden_states_to_mooncake` 写原提示 ID。纯 prefill 的 logits 分支还会返回占位 EOS。补丁注释提到 EAGLE worker 在 decode 时关闭训练标志，但补丁没有修改该 worker，也没有展示将每轮有效行拼入同一键的完整过程。仅凭本地适配器无法确认已部署后端能生成并写全 135 行。若实际只写 127 行，辅助张量就少 8×12288×2=196608 字节。排查顺序是核对生成 ID、每轮有效行、键对应对象的实际长度，最后再看 mask。参见[补丁逐段导读](patches-walkthrough.md#sglang)。

**权重如何回来**　[训练入口](../../../torchspec/train_entry.py) 在没有指定草稿路径时先导出初始参数。[控制循环](../../../torchspec/controller/loop.py) 每 15 个优化步尝试再导出并通知引擎更新。训练学到的投影、注意力和输出头随权重导出，具体请求的 KV 不随之导出。当前 YAML 指定辅助层 `[2,4,6]`，上篇 HF 默认取 `[1,17,32]`。两者虽同为 12288 维，复用权重前仍要核对实际捕获层和归一化位置。

## 7. 在 CPU 上复算

第一段在仓库根目录运行，`QWEN_DIR` 同上一篇，目录含 `tokenizer.json` 和 `tokenizer_config.json`。它同时检查两个 prompt 的边界和所有教学用词的真实 ID。

```python
import json
import os
from pathlib import Path

import jinja2
from tokenizers import Tokenizer

with Path("examples/data/sample_conversations.jsonl").open() as stream:
    row = json.loads(next(stream))
assert row["id"] == "local_000000"
root = Path(os.environ["QWEN_DIR"])
cfg = json.loads((root / "tokenizer_config.json").read_text())
template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(cfg["chat_template"])
tok = Tokenizer.from_file(str(root / "tokenizer.json"))
messages = [{"role": "system", "content": "You are a helpful assistant."}] + row["conversations"]

def encode(turns, add_header):
    text = template.render(messages=turns, add_generation_prompt=add_header)
    return tok.encode(text, add_special_tokens=False).ids

train = encode(messages, False)
service = encode(messages[:-1], True)
decode = encode(messages, True)
assert (len(train), len(service), len(decode)) == (124, 28, 127)
assert service == train[:28] and decode == train + [151644, 77091, 198]
assert train[28:37] == [151667, 271, 151668, 271, 21396, 3405, 911, 25185, 2219]
assert train[37:42] == [8420, 594, 1128, 498, 1184]
print(tok.decode(train[28:37], skip_special_tokens=False))
```

第二段只用 Python 标准库。用小词表概率表代替模型前向，用 ID 清单表示各行 KV 所属的输入，只模拟默认阈值下单链的接受与提交规则。第一轮把拒绝后的剩余概率全部给 question，第二轮按第 4 节的两个备选词抽样。

```python
def verify(root, guesses, probabilities, coins, remainder, draw):
    assert len(guesses) == len(probabilities) == len(coins) == 5
    k = next((i for i, (p, u) in enumerate(zip(probabilities, coins)) if u > p), 5)
    # remainder 给出该行排除被拒词后的未归一化权重，全对时给最后一行完整分布。
    if k < 5:
        assert guesses[k] not in remainder
        assert abs(sum(remainder.values()) - (1 - probabilities[k])) < 1e-8
    threshold = draw * sum(remainder.values())
    for token, mass in sorted(remainder.items()):
        threshold -= mass
        if threshold < 0:
            break
    else:
        raise ValueError("无可用概率")
    return [root] + guesses[:k], guesses[:k] + [token], k

kv = [None] * 127
output = [151667]
counts = []
rounds = [
    ([271, 151668, 271, 21396, 911], [.9, .8, .8, .7, .2], [.1, .2, .3, .4, .9], {3405: .8}, .5),
    ([911, 25185, 1128, 498, 1184], [.8, .6, .1, .9, .9], [.2, .4, .7, .1, .1], {2219: .72, 8420: .18}, .3),
]
for args in rounds:
    committed, emitted, k = verify(output[-1], *args)
    kv.extend(committed)
    output.extend(emitted)
    counts.append(k)
    assert kv[127:] == output[:-1]
    print(k, committed, emitted, len(kv))

assert counts == [4, 2] and len(kv) == 135
assert sum(counts) / (5 * len(rounds)) == 0.6 and len(output) / len(rounds) == 4.5
assert output == [151667, 271, 151668, 271, 21396, 3405, 911, 25185, 2219]
assert kv[-3:] == [3405, 911, 25185]
print(sum(counts) / (5 * len(rounds)), len(output) / len(rounds))

# 首个候选被拒和五个全对，分别只提交 1 行和提交全部 6 行。
for p, expected in [(0, 1), (1, 6)]:
    rows, words, k = verify(10, [11, 12, 13, 14, 15], [p]*5, [.5]*5, {16: 1}, .3)
    assert len(rows) == len(words) == k + 1 == expected
```

最值得保留的断言是 `kv[127:] == output[:-1]`。若把根重复交付、把纠正词提前算进教师 KV，或者在 what 被拒后继续保留 you，这个等式就会暴露错位。
