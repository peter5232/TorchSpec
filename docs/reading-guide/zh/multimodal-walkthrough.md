# 多模态：图片引用、占位 token 与展开后的监督坐标

图片样本同时携带两种东西：文本中的“图片放在哪里”，以及图片文件/URL 引用。文本占位符不是像素，也不等于固定数量的视觉 token。对熟悉普通文本训练的读者，关键变化是：**教师实际接收的 token 长度可能在数据预处理之后改变**。

先看 [dataset.py](../../../torchspec/data/dataset.py) 的媒体提取与条目组装，再对照 [utils.py](../../../torchspec/data/utils.py) 的提取/展平、[Kimi parser](../../../torchspec/data/parse.py) 和 [K3 renderer](../../../torchspec/data/renderers/kimi_k3.py)。普通对话构建见 [数据导读](data-construction-walkthrough.md)。

## 1. 地址必须在展平之前取出

原始 user content 可为：

```python
[
    {"type": "image_url", "image_url": {"url": "a.png"}},
    {"type": "text", "text": "描述它"},
]
```

`extract_media_urls` 先得到 `{"images":["a.png"],"videos":None}`，随后模板路径把 content 就地改成 `"<占位符>\n描述它"`。如果先展平，图片地址已经不在消息结构里了。函数只提取引用，不在这里下载图片。

图片或视频项缺地址时保留 None，不把该位置删除，以免后续图片引用顺序与占位符不一致。这不是有效媒体检查：真正读取是否成功是后续组件的事。已经是纯字符串 `"<image>描述它"` 的消息不会凭字面量自动生成 URL。

renderer 路径不调用通用 flatten，原始结构化 content 连同 tools 交给对应 renderer/tokenizer。不能因此推断任意 renderer 都支持任意媒体格式；K3 的编码语义由 checkpoint tokenizer 提供。

## 2. Kimi K2.5 的两个格式化选择

`KimiK25Parser` 在 user 字符串中把 `<|image|>` 换成：

```text
<|media_begin|>image<|media_content|><|media_pad|><|media_end|>
```

这里是模型协议的占位结构，仍不等于已经完成图片特征提取。延迟分词路径传 `expand_media_tokens=False`，保留原始占位符，让引擎完成自己的编码。对结构化列表，parser 也能拼接 text 和 image/image_url 项，但这不是一个通用视频解析器；不能把 utils 能提取 video 地址等同于所有 parser 都能正确渲染视频。

图片与回答的监督还要遵守角色协议：普通 user 图片标记不应成为 assistant 训练目标。Kimi 的 assistant 头、末尾 END 不属于正文捕获区间；思考标签、工具调用序列化如果位于 assistant 正文里则参与监督。插入空 `<think></think>` 是格式化行为，不代表原始数据有真实 reasoning。

[相关测试](../../../tests/test_kimi_k25_parser.py) 核对占位展开/保留、工具回包、历史思考移除及 mask，但使用替身 tokenizer 的文本测试不能验证真实图像预处理和视觉 token 数量。

## 3. 展开后的 mask 不能靠原来的下标继续使用

用示意 token 流，不代表真实模型的固定 ID：

```text
本地：USER IMG_PLACEHOLDER SEP ASSISTANT 答 案 EOM
mask：  0         0        0      0      1  1   0
```

若引擎把一个占位位置展开成 4 个视觉位置，答案整体后移 3 格。继续沿用旧 mask 会选中错误位置。多张图、不同分辨率和模型处理规则还可能让偏移不恒定；数据入口无法安全预先假定一个固定补零长度。

本地分词的多模态样本要求 `dynamic_loss_mask=True`，组装条目时不保留原 packed_loss_mask。训练侧根据引擎实际返回的 input_ids，用 header/end 匹配重建。纯文本则可保留原 mask。延迟分词一开始就没有本地 ID/mask，此加载器的 format-only 分支不执行相同的本地长度/监督阈值检查。

`last_turn_loss_only="auto"` 的决定必须随 metadata 的 `has_thinking` 传下去。否则媒体展开后只剩 token 流，无法可靠恢复“格式化前是否有真实思考”。控制器将此字段传入 TrainSample，训练侧沿用该样本的决定。

缓存命中后也会调用 `_drop_stale_multimodal_masks`。若丢掉旧多模态 mask 时发现 auto 决策元数据缺失，会报错要求重新生成缓存或使用显式 true/false，不能靠猜测补上。这个检查不是对所有缓存字段的全量迁移：它只在确实移除了 mask 的条件下检查缺失决策。dynamic_loss_mask 不在缓存 key 内，因此也不能把缓存命中视为对任意模式切换的完整验证。

## 4. K3 为什么直接消费 tokenizer 的 ID 流

K3 的 XTML 可能含嵌套结构、工具调用和额外头属性。renderer 把 `tokenize=True` 交给 checkpoint 自带 `apply_chat_template`，不走“先拼整段字符串再普通 encode”。它读取四种 special ID，并用最小 assistant 消息探测实际 header，而不硬编码普通文本 assistant 对应的分词 ID。

构造时还编码两份 user 消息：普通文本、含 `<|open|><|close|><|sep|><|end_of_msg|>` 字面量的文本。若后者增加控制 ID 计数便拒绝 tokenizer。目的是避免用户正文的字面量变成角色边界；这是有限探测，不能理解成任意输入都已形式化验证。

静态 span 扫描识别固定 assistant header 后，继续向后找 SEP，所以可以跨过 name 等头属性。正文从 SEP 后开始，到 EOM 前结束。例如：

```text
[固定 assistant header, name 属性, SEP, 答案, CLOSE, EOM]
[           0             0       0     1      1     0 ]
```

CLOSE 并不是停止条件，它若位于 SEP 与 EOM 之间也会被监督。“只监督正文”并不意味着自动屏蔽所有结构 token。缺少 SEP 会抛错；找到 SEP 但没有 EOM 时，当前实现将正文延伸到流末尾。

动态 matcher 接收的是固定 `header+SEP` 与 `EOM`。对普通无额外属性的头，这让 SEP 留在 mask 外，媒体展开也不影响 header 本身。但若头与 SEP 之间插入 name 等属性，固定子串不再匹配，不能保证与静态扫描等价。[K3 测试](../../../tests/test_kimi_k3_renderer.py) 验证了静态 named assistant，以及无属性头的媒体展开后动态一致性；这两项不能合并解释成 named header 的动态一致性已通过。

静态 last_turn_only 先选语义上的最后 span，再右截断。通用动态 matcher 则从实际流中的 mask 找最后一段连续的 1；遇到截断或空尾轮时，两者的选择条件不完全一样。具体实现见 [loss_mask.py](../../../torchspec/models/ops/loss_mask.py)。

## 5. generation_config 的含义和缓存版本

K3 未提供 generation_config 时使用 `(thinking=True, effort=None)`，不要求 tokenizer 注入显式 effort 系统消息；空字典并不等价，会因为没有布尔 thinking 报错。显式开启 thinking 时 effort 必须是 low/high/max；不接受通用 medium。关闭时 effort 必须为 None；可选 reasoning_effort 必须与前述决定一致。

关闭 thinking 后，renderer 拒绝非空独立 reasoning 字段以免悄悄丢内容。它不扫描 content 内嵌的 `<think>` 标签，所以这不是对所有思考载体的完整保护。这些选项控制数据如何编码，此处没有执行采样推理。

`CACHE_VERSION` 由实现人工维护，数据 key 纳入它。改变 header 边界、思考选项或正文监督范围都会改变训练数据，需要考虑版本失效；同名同版本替换实现不会由注册表自动清缓存。真实 tokenizer、媒体展开和训练 matcher 三者共同决定最终监督，单独在本地字符串上看见“格式正确”还不足以证明训练坐标正确。
