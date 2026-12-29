# 教师推理：从一条 token 序列到可训练的隐藏态

对熟悉 PyTorch 的读者，可以把这部分看成异步运行的冻结教师数据生产器。它的产物通常不是聊天回答，而是每个 token 的中间表示、最后表示、token ID 和存储地址。后续训练用这些数据训练 draft；这里不执行 draft 的 backward。

先读 [HFRunner](../../../torchspec/inference/engine/hf_runner.py) 和 [HFTargetModel](../../../torchspec/models/target/eagle3_target_model.py)，再对照其他适配器。启动和回收另外见 [引擎生命周期](engine-lifecycle-walkthrough.md)，数据搬运见 [transfer 导读](transfer-walkthrough.md)。

## 1. 一条完整的 HF 链

假设两条训练文本已分词为 `A=[a,b,c,d,e]` 和 `B=[u,v,w]`，每层隐藏宽度 `H=16`，辅助层选 `[1,3,5]`。这些是零基 decoder block 编号，不是 token 位置。

1. [InferenceManager](../../../torchspec/controller/inference_manager.py) 组织两条输入和各自 packed loss mask，选一个已初始化的引擎，调用 `HFEngine.generate.remote(...)`。
2. [HFEngine](../../../torchspec/inference/engine/hf_engine.py) 解引用 token 列表，把调用转给 runner。它没有把两条变长序列 pad 成同一个张量，runner 对 A、B 分别前向。
3. A 的 `[5]` 补为 `[1,5]`。runner 建全一 attention mask 和内部 loss mask；全一表示没有 padding，不表示取消模型内部的因果 attention。用户指定哪些 token 参与训练的 mask 留在外层传递。
4. `HFTargetModel.generate_eagle3_data` 给 block 1、3、5 注册输出 hook，给 final norm 另注册输出 hook，在 `no_grad` 下调用模型，`use_cache=False`，不请求全部层的 `output_hidden_states`。
5. 三份 `[1,5,16]` 按配置顺序沿最后一维拼接，得到 aux `[1,5,48]`；final norm 的输出为 last `[1,5,16]`。B 对应长度为 3。这里只拼特征轴，不把三个层拼成三个时间段。
6. 当前 `Eagle3TargetOutput.target` 默认为 `None`，该前向没有填它。模型内部可能计算过 logits，但 runner 的输出不是一份已保留的 `[S,V]` 概率表。需要教师分布时，训练端可从 last hidden 接冻结的教师 head。
7. 有 Mooncake 时，每条样本创建新 UUID、调用 `store.put`，回包使用其返回的 shape/dtype；最后 `flush()` 才交还结果。无 store 时返回 `{"tensors": sample, ...}`，保留实际张量。
8. manager 检查两条输入有两条结果，再按位置配对。训练端随后按回包读取对象；packed loss mask 决定监督范围，而不是这里省略了哪些教师位置。

这条链中，token 的序列坐标始终不变。普通 next-token loss 或 draft 多步目标如何移位，是训练模型的工作；不要因为教师输出用于预测下一个 token 就在这个适配器里再移一次 input_ids。

HF 的实际限制也要沿调用链看：`HFRunner.from_pretrained` 将 `max_seq_length`、`trust_remote_code` 存入配置，但 `_setup_target_model` 当前只向 `HFTargetModel.from_pretrained` 传模型路径和 dtype；接收的额外 `kwargs` 也没有继续透传。不能据构造函数签名断言这些选项已经作用于加载或截断。HFEngine 忽略文本、多模态和两个 return 开关，要求预分词 token 与 packed mask。

## 2. 三个“编号”不能混在一起

| 编号 | 例子 | 决定什么 |
| --- | --- | --- |
| token 位置 | `t=4` | 序列中的第五个 token |
| 模型层编号/捕获槽 | 用户 block 1，vLLM 槽 2 | 哪一层残差流成为输入特征 |
| 请求/存储身份 | 业务 A、后端 request 7、UUID | 回包关联到哪个样本、去哪读张量 |

例如 `hidden_states[4,16:32]` 可以表示第五个 token 在第二个所选辅助层的 16 维特征。此时 token 下标 4 和模型 block 编号 3 是独立坐标；vLLM 层号加一也不会改变 token 下标。

HF 的 hook 捕获 block 输出，last 来自 final norm 输出。vLLM 集成则把用户层号加一，并追加模型总层数 `L` 的 final pre-norm 槽。举例 `L=8`、辅助层 `[1,3,4]`，其捕获清单为 `[2,4,5,8]`：前三槽组成 aux，最后槽单独供 last 使用。训练端需要先补 final norm，不能直接把 pre-norm 状态当成 HF 的 post-norm 状态。

这一转换不自动排序或去重；[connector](../../../torchspec/inference/engine/mooncake_hidden_states_connector.py) 要求严格递增且末项为 `L`。用户已经选择最后 block 时，final 槽不会重复加入，也不会再同时保留一份同槽 aux。配置同样的列表长度，不保证各后端最后得到相同的辅助层数。

TRT-LLM 使用原 post-layer 层号，另加 `-1` 请求 final post-norm。SGLang 适配器直接传辅助层号，本地补丁在 logits processor 取得 last 状态；跨模型的实际 hook 语义仍需与相应补丁/模型核对。TokenSpeed 适配器只传捕获层列表，不在这个文件内验证 norm 边界。不能仅凭 `last_hidden_states` 字段名判定是否已经 norm。

## 3. prefill 和 decode 到底差在哪

prefill 是让一个已知序列经过教师，捕获其各位置表示。decode 则在 prompt 后生成新 token，再把生成轨迹做成训练数据。二者都可能调用后端名为 `generate` 的方法，方法名不足以区分。

| 入口 | 实际采样参数 | 回包的训练长度 |
| --- | --- | --- |
| HFRunner | 普通完整模型 forward，无采样循环 | 每条已知 token 序列长度 |
| SGLang `generate` | `max_new_tokens=0` | `prompt_tokens`，token 输入可回退原长 |
| TokenSpeed `generate` | `max_new_tokens=0, temperature=0` | `prompt_tokens`，token 输入可回退原长 |
| vLLM `generate` | `max_tokens=1, temperature=0` | `len(output.prompt_token_ids)`，不是再加 1 |
| TRT-LLM `generate` | `max_tokens=1` | `len(output.prompt_token_ids)`，不是再加 1 |
| SGLang `generate_with_decode` | 配置的 min/max、temperature、top-p、top-k 等 | `prompt_tokens + completion_tokens - 1` |

`max_tokens=1` 是适配层传入的生成上限，不能读成实际必定生成一个 token。仓库内两份 vLLM 夜版 PP 补丁及 V2 路径使用 `prefill_only`，跳过 logits/采样，以空 sampled token 列表结束提取请求；详见[补丁导读](patches-walkthrough.md)。TRT 的 SaveHiddenStates 模式同样接收上限 1，但不能据此套用 vLLM 的补丁机制。两条适配器均按 prompt 长度返回训练特征，不属于 TorchSpec 的 completion 训练路径。

完整的两轮推演见 [从 prefill 到 KV 更新](inference-sample-walkthrough.md)，其中区分了 SGLang 的候选验证、训练特征写入和回包声明。

### SGLang decode 的手算例子

令 prompt 为 `[a,b,c,d]`，completion 为 `[e,f,g]`。适配器用后端计数声明 `S=4+3-1=6`，packed mask 段长 `[4,2]` 展开为 `000011`。这是存储数据的长度/监督约定，actor 没有下载七行张量再执行切片；实际捕获由后端完成，训练中的进一步目标对齐仍在训练模型里。

若批次 `[A,B,C]` 中 B 的 prompt 长 9，而最大序列长 10、最少 completion 长 2，则 B 被预筛。请求只发 A、C，结果通过 `active_indices` 放回 `[A结果,None,C结果]`。各输入分支按同一 active_indices 筛选相应字段；packed mask 只在 token 输入分支筛选并传递，文本分支不传，避免把两种输入契约混在一起。

文本估长仅是尽力调用 tokenizer：找不到 tokenizer 或编码失败就保留请求，不把估长当实际多模态展开后长度。返回后 completion 长度不超过 1、第一输出 token 为配置的停止 token、没有存储键，也都保留 None 槽。若返回数量不同于活跃请求数，则直接报错。decode 当前只取每结果的第一把键；普通 SGLang prefill 会展开所有键。

## 4. 各后端回包为何不同

### SGLang：后端发布，适配器推导尺寸

[sgl_engine.py](../../../torchspec/inference/engine/sgl_engine.py) 把业务 ID 传成 `spec_training_data_id`，读 `meta_info.spec_training_mooncake_store_keys`，根据实际 `prompt_tokens` 推导尺寸。若 S=5、H=16、K=3，则声明 aux `[5,48]`、ids `[5]`，启用存储 last 时再声明 `[5,16]`，不含 batch 维。

文本必须报告 prompt 长度；不能用字符数替代分词长度。token 输入虽有回退长度，但自动截断或媒体展开时仍应以后端报告为准。图像批次保留空占位，例如 `[无图,两张图]` 转为 `[[],[图1,图2]]`。

last 的存储开关在 init 决定，并非由本次 `return_last_hidden_states` 决定。shape 是按配置推算，不是逐键读回的结果。普通 prefill 缺键会跳过该结果、多键会展开；上层若发现条数变化，会把整个批次标为失败。

### vLLM：捕获清单比一个大张量更重要

[vllm_engine.py](../../../torchspec/inference/engine/vllm_engine.py) 同时配置 `extract_hidden_states` 和 `MooncakeHiddenStatesConnector`。前者负责提取，后者负责发布；不能只开其中一个就期待训练端能取到完整数据。

connector 回传逻辑 shape 与 `pp_layer_manifest`。例如逻辑 aux `[5,48]` 可以对应三份独立 `[5,16]` 层对象，再加一份 final 对象。`vllm_pp_complete=True` 是清单协议标志，actor 并没有逐层读取并证明数据到齐；物理层键及最终拼装见 connector 与读取端。

该适配器按输出列表位置取 `data_ids[i]`，没有把业务 ID 传入后端用于结果重排。缺 `kv_transfer_params` 时会跳过该条，上层数量检查随即失败；即使数量相等，正确性仍依赖后端的请求/输出顺序契约。多模态输入转换支持图像/视频的相应包装，实际模型是否支持这些媒体还取决于模型和后端。

### TokenSpeed：严格一结果一键，但不是全字段透传

[tokenspeed_engine.py](../../../torchspec/inference/engine/tokenspeed_engine.py) 限定单节点、文本、prefill、必须保存 last、必须提供 Mooncake，TP 配置必须等于每引擎 GPU 数。每条结果必须恰有一把键；不是一把就抛错。

它丢弃 `data_id`、packed loss mask 和两个返回开关，回包只含键、shape、dtype，不透传原 mask、不返回 target。请求条数仍由上层核对。不要据统一签名假定与 HF 的原 mask 透传等价。

`_PROTECTED_ENGINE_KEYS` 会禁止 extra_args 覆盖一些集成参数，但该集合列出的每个键并非都会显式传入 Engine。例如这里没有给 `enforce_eager`、`disable_overlap_schedule` 写入值；旧模块说明里的 eager 不能作为实际后端执行模式的证明。未显式设置的行为应查安装的 TokenSpeed 版本，本指南不把它们猜成既定状态。

### TRT-LLM：公开请求 ID 与内部计数器不同

[trtllm_engine.py](../../../torchspec/inference/engine/trtllm_engine.py) 通过 [本地资源管理器补丁](../../../patches/trtllm/v1.3.0rc18/trtllm.patch) 写入对象。补丁按 `context_requests` 原顺序推进 token_offset 切捕获缓冲区，不按槽号排序；否则变长请求的切片会串样本。

本地补丁优先用 `py_client_id`，缺失时才回退 `py_request_id`。适配器使用公开的 `RequestOutput.request_id`：例如 actor rank=2、request_id=7，得到 `e2_7`。旧 docstring 的“等于内部 py_request_id”不能当当前契约；warmup 等内部请求可能让内部计数器与客户端编号分离。业务 data_id 主要关联 mask，不用于重建这个键。

TRT 辅助层被转成 set 后加入 `-1`，但 metadata 的辅助宽度仍按原列表长度计算，因此重复层不是可安全接受的配置。任意用户列表顺序是否和后端捕获顺序一致，也不能仅凭 shape 相同判断。当前只支持单节点 TP、PP=1、无多模态。

TRT 回包按规则重建键，没有检查它是否已成功写入；本地补丁的存储初始化/put 失败会记日志。格式正确的 metadata 不是写入完成证明。

## 5. 为什么不能用 KV 前缀缓存直接代替教师特征

两条文本共享 `[a,b,c]`，但后一条还需要 d、e 的表示。如果后端只重新前向 `[d,e]`，缓存的 K/V 不会自动补齐 a、b、c 在所有所选辅助层的输出。声明 S=5 却只有两行捕获，会造成数据长度不一致。

因此 SGLang 配置禁用 radix cache，vLLM 禁用 prefix caching，TRT 禁用 block/partial reuse。TRT 还关闭 chunked prefill 和 overlap scheduler，保护捕获缓冲区的完整性和读取时机。TokenSpeed 的适配器没有在此显式给出同样的全部开关，不能把其他后端的处理照搬为它的事实。

## 6. 如何阅读验证范围

[HF runner 测试](../../../tests/test_hf_runner.py)、[SGLang decode 测试](../../../tests/test_sgl_engine_decode.py)、[vLLM 适配器测试](../../../tests/test_vllm_engine.py) 能帮助核对接口、条件分支与位置契约，其中替身后端并不能证明真实模型的捕获数值正确。仓库另有 [SGLang 集成脚本](../../../tests/test_sglang_engine_integration.py) 和 [vLLM 集成脚本](../../../tests/test_vllm_engine_integration.py)，需要对应服务与设备。

本次阅读材料没有执行这些 GPU/服务集成脚本。跨后端比较时，应同时核对 token 序列、辅助层语义和顺序、pre/post-norm、存储 dtype，再比较数值；只看张量形状一致是不够的。
