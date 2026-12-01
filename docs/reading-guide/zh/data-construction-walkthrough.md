# 数据构建：一段对话怎样成为训练 token 与监督区间

这里先不看 GPU。对熟悉 PyTorch 的读者，数据入口的核心产物是两个对齐的一维序列：`input_ids[t]` 告诉教师读取什么，`loss_mask[t]` 告诉训练端哪些 token 可作为监督目标。提示词不算 loss，仍需参加上下文计算。后续模型如何做 next-token 位移，是模型 wrapper 的职责，不能在数据入口随意提前 shift。

入口是 [load_conversation_dataset](../../../torchspec/data/dataset.py)，模板消息经过 [preprocessing](../../../torchspec/data/preprocessing.py) 和 [parse](../../../torchspec/data/parse.py)；K3 等复杂协议走 [renderer](../../../torchspec/data/renderers/kimi_k3.py)。图片展开另见 [多模态导读](multimodal-walkthrough.md)。

## 1. 先区分三种输入契约

| 输入/配置 | 入口做什么 | 输出及边界 |
| --- | --- | --- |
| 原始消息，本地分词 | 规范化、套协议、分词、建 mask | 截断到 max length，监督不足的行过滤 |
| 原始消息，defer_tokenization | 规范化、格式化字符串 | 不在此生成 ID/mask；此分支也不按实际 token 数过滤 |
| schema 有 input_ids 和一种 mask | 直接校验离线产物 | 不再套模板、不截断，超长报错 |

预分词检测发生在“必须指定模板或 renderer”之前，但 renderer 名称及 renderer/defer 配置冲突的检查仍更早。检测依赖 HF schema 的列名；JSONL 在这个加载器中按原始消息处理，不因某行碰巧带 `input_ids` 就自动进入预分词通路。

`defer_tokenization` 并不意味着完全不加载 tokenizer：format worker 仍加载它来执行聊天模板，只把整段文本编码留给引擎。renderer 不允许 defer，也不支持 `train_with_decode=True`。

## 2. 从 ShareGPT 字段到保留工具语义的消息

示例原始数据：

```python
[
    {"from": "human", "value": "查一下 x"},
    {"from": "gpt", "value": "", "thinking": "需要查询",
     "tool_calls": [{"id": "call_1", "function": {"name": "lookup", "arguments": "{}"}}]},
    {"from": "tool", "value": "42", "tool_call_id": "call_1"},
    {"from": "gpt", "value": "答案是 42"},
]
```

`_normalize_conversation` 把 human/gpt 映射为 user/assistant，from/value 改为 role/content。工具调用和关联 ID 保留，非空 thinking 等别名按优先级收敛到 reasoning_content。多个 reasoning 别名同时存在时只取第一个，不把它们相加。

分支由第一条消息决定；它不是逐条修复混合 schema 的工具。已经是 role/content 的列表直接原样返回。ShareGPT 路径会新建每条消息字典，但嵌套 content/tool_calls 不深拷贝。后面展平媒体会就地写 content，不能把所有处理都当作纯函数。

[规范化测试](../../../tests/test_conversation_normalization.py) 核对扩展字段、别名和标准列表的对象身份。它不保证任意混合输入格式都合法。

## 3. 字符坐标怎样变成 token 坐标

普通 parser 先拿到完整格式化字符串，如抽象的 `USER头 问题 END ASSISTANT头 答案 END`。GeneralParser 正则捕获 assistant 头之后的内容，**包含结束标记**。Kimi K2.5/MiniMax 的捕获区间不包含结束标记，因此相同自然语言回答不意味着相同的监督 token 集合。

假设某回答的字符区间为 `[20,24)`，编码回答前的全文前缀得到 8 个 token，编码到回答末尾得到 11 个 token，便把 `loss_mask[8:11]` 置 1。中文字符可能拆成多个 token，英文若干字符也可能合成一个；索引 20 不能直接拿来切 token。

这里是两次**前缀编码长度换算**，不是真正 offset mapping。若 tokenizer 的 BPE 跨角色/正文边界合并，前缀编码和完整编码未必可直接对应；模板和 tokenizer 必须一起核对。正则也不会自动辨别正文里恰好出现的 header 字面量。

Harmony 另用 tokenizer 的 offset mapping：只有 token 的 `[start,end)` 完整落在匹配字符区间里才监督。例如字符区间 `[10,20)`，token offset `(9,12)` 不选，`(10,13)` 选。其 assistant 区间跨到下一个 user 前，不能套用 GeneralParser 的结束符规则。

GeneralParser 的角色顺序检查是有限的：禁止首条非 user（除去已取出的 system），并约束 tool/assistant 前驱，却不禁止所有异常序列，例如 user→user。模板抛 ValueError/TypeError 时会进入简单回退；回退只输出 system/user/assistant，不保留完整工具协议。

## 4. “最后一轮”先在哪个序列里选

`last_turn_loss_only="auto"` 在原始消息上检查 assistant 是否有非空思考内容或独立 reasoning 字段。有则选择该样本最后一轮监督，不能等格式化后再判断，因为 Kimi 可能主动补空 `<think></think>`。用户正文提到 `<think>` 不会触发 assistant 检测。

parser 先在完整文本选最后匹配区间，再把边界裁到截断后 token 长度。K3 renderer 也是先从完整 ID 流算 mask，再同步右截断 ID/mask。例如两轮回答在 token `[10,15)` 与 `[90,95)`，最大长度 80、只监督末轮时，保留下来的 mask 全零，**不会回退监督第一轮**。

本地预处理要求至少 `max(1,min_loss_tokens)` 个监督 token，即使配置 0 也不保留全零样本。这个判断在截断后进行。attention_mask 在该阶段全 1，因为没有 padding；例 `loss=[0,0,1,1,0]` 对应 `attention=[1,1,1,1,1]`。

Kimi K2.5 保留最后 assistant 的思考，历史 assistant 先恢复缺失的 `<think>` 再 strip 思考；MiniMax 以最后 user 为界，工具往返中的多条 assistant 都可能保留 reasoning。数据的工具回包不是 assistant 答案，不能仅按“最后一条消息”选监督。

## 5. 预分词数据与紧凑 mask

预分词入口要求非空整数 ID 列表和可解码 mask。紧凑 mask 存交替的零段/一段长度，`"2,3,1"` 代表 `[0,0,1,1,1,0]`，总长必须等于 6 个 input_ids；监督数为奇数位置段长之和，即 3。

同时提供显式 mask 时，两份必须逐项一致；seq_len/loss_tokens 元数据也需匹配。零监督、超长、重复 ID 都报错。这里没有 tokenizer，因此并未验证每个 ID 是否在实际词表内，也不检查它是否真是整数编码出的有效聊天协议。

该路径的 data_id 优先级是 data_id→id→sample_i，随后转字符串去重；`or` 会把数值 0/空串当缺省。原始消息路径优先 id→data_id，而且没有同样的重复 ID 检查。额外列只保留非空标量作为 metadata，避免把大 tensor/list 长期挂在控制器里。

[预分词测试](../../../tests/test_pretokenized_dataset.py) 覆盖 schema、长度、重复 ID、mask 一致性、标量 metadata，以及 Parquet 绕过渲染。它不等于词表合法性验证。

## 6. worker 与缓存究竟节省什么

每个 worker 加载一次 tokenizer，保留 parser/renderer。主进程先提取消息与媒体引用，工作项交给 worker 格式化/分词；`imap` 保持顺序，下方 zip 才能给结果配回原 data_id。NumPy 承载返回 ID，减少逐 token Python 对象和大量 torch 共享内存句柄；回到主进程再包装 tensor。

模板分支目前没有把样本顶层 tools/generation_config 两列转交给 preprocess；renderer 分支会传入。消息内 tool_calls 是另一回事，不能把两种位置混为一谈。

磁盘缓存保存预处理后的条目，**不是教师 hidden states**。key 包含路径、模型路径、最大长度、模板/renderer 名称、renderer 版本、最后轮策略、defer/decode、最少监督数。本地单文件还包含大小和 mtime，但不是文件内容哈希。

要特别分清未覆盖项：同一路径下更换 tokenizer、修改普通模板正文但保留模板名、切换 prompt_key，都不保证得到新 key；目录/Hub 数据也未逐文件取内容指纹。renderer 的 CACHE_VERSION 是人工语义版本，不是源码哈希。注册表 override 同名同版本不会自动失效旧缓存。

另一个旧入口 `build_eagle3_dataset` 用 HF Dataset.map 的缓存参数；cache_dir/cache_key 应同时提供或同时省略，只给一个会警告且未初始化后续所需局部变量。它与在线列表入口、新版 offline manifest 回放都不是同一接口。

## 7. 裁剪词表与数据 mask 的联系

频率统计只认 packed_loss_mask；缺 packed 时按全监督计数，并不会读同条目的显式 loss_mask。例 ids `[10,20,10]`、packed 表示 `[0,1,1]`，频数是 10:1、20:1，避免提示词频率压过回答分布。

选最高频 token 后按目标 ID 排序。假设选中 `[2,5,9]`，保存的 `d2t=[2,4,7]` 是差值，draft 列 j 对应 `j+d2t[j]`；`t2d` 是目标词表上的布尔选择 mask，并不是 target→draft 整数索引表。先选 top-N 再过滤越界 ID，不会自动补足被过滤掉的列。这些编码约定应与模型读词表映射的实现一起阅读。
