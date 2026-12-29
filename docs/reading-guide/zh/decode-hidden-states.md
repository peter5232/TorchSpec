# 从验证行到训练样本，追踪 SGLang 的 hidden states

[上一篇的两轮推理](inference-sample-walkthrough.md)结束时，最后输出了 `!\n\n`。现在把问题倒过来。训练端想用 Great、question、about 继续训练，它从哪把键读到这三个词的特征？打开 [SglDecodeEngineMixin.generate_with_decode](../../../torchspec/inference/engine/sgl_engine_decode.py)，先停在 `self._engine.generate`，再找 `store_keys[0]` 和 `seq_len`。三处分别代表后端执行、选择对象和**推算**长度。只有把写入的内容也查清楚，才能回答这个问题。

**核查结论**　将 [TorchSpec 补丁](../../../patches/sglang/v0.5.14/sglang.patch) 应用到 [固定的 SGLang 基线](../../../docker/sglang/v0.5.14/SGLANG_COMMIT) 后，当前实现没有打通这条完整链路。存在两个可以分别验证的问题。

1. 在带训练 ID 的普通 eager 前向中，补丁把需要继续生成的请求也送入占位 EOS 分支。返回对象里的 logits 为空，采样或草稿前向就可能失败。不能假定一定能写出提示的 127 行。
2. 单独检查写端，能定位到的 Mooncake 写入发生在 prefill。上游确实有从 verify 结果选择有效行的逻辑，但它追加到请求的 CPU 列表。补丁对使用 Mooncake 的请求又省略了这个列表。没有发现把这些行、对应 ID 和末层特征一起写回训练对象的步骤。

以下用 [Qwen3 decode 配置](../../../configs/train_with_decode/sglang_qwen3_8b.yaml)，普通文本、TP=1、TCP、非 USP、启用末层存储。`local_000000` 的原问答及追加助手头共 P=127 个 token，来自实际分词。C=9、两轮各交付 5 和 3 个词沿用前篇假设，示例将生成预算从 512 缩到 9。第 3 节起按“若完成这两轮”推算所需数据。**未跑 GPU 服务或真实 Mooncake 集群**。复核方式及范围见第 7 节。源码搜索 `rg -n '特征回流' torchspec tests`。

## 1. 先把三个容易混淆的变量分开

| 名字 | 谁产生 | 一个位置是什么 | 谁用 |
|---|---|---|---|
| `hidden_states`，记为 f | 教师三个辅助层 | 3×4096 个数 | 草稿起始投影 fc |
| `last_hidden_states`，记为 h | 教师最后一层经最终归一化 | 4096 个数 | 训练端冻结的教师输出头 |
| KV Cache | 各层注意力的 K/V 投影 | 每层两份 8×128 个数 | 下一次注意力读取历史 |

KV 已提交 135 行只说明注意力的前缀推进到了那里。K/V 没有携带原始 token ID、三层拼接向量和最终 h。训练读者还需要一份独立保存的数据。

[SglEngine.init](../../../torchspec/inference/engine/sgl_engine.py) 传入辅助层 `[2,4,6]`。[Qwen3 的捕获设置](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/models/qwen3.py#L692-L705) 对编号加一得到 `[3,5,7]`，因为[继承的 Qwen2Model.forward](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/models/qwen2.py#L369-L398) 在执行下一个块**之前**将残差和当前输出相加。比如循环 i=3 时刚完成块 2。`LogitsProcessor._get_hidden_states_to_store` 在 FULL 模式沿最后一维拼接三个 `[127,4096]`。固定行 32，通道 0、4096、8192 分别取三层的第一个数。这是原提示中的 Great，新生成的 Great 要到第 131 行找。

再看 [EAGLEWorkerV2.forward_batch_generation](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/speculative/eagle_worker_v2.py#L1070-L1105)。教师先用 FULL，草稿补算提示时用 LAST。这个开关控制**保留哪些隐藏态**。另有 `has_spec_training` 决定补丁的训练处理分支。修改捕获范围并不会顺带清除训练标志。

## 2. 为什么可能在第一次写入前就停下

沿补丁中的符号追踪，行号按应用补丁后的文件计算。上游链接指向未打补丁的固定提交。

| 位置 | 本例值与后果 |
|---|---|
| `entrypoints/engine.py` → `managers/tokenizer_manager.py` → `ScheduleBatch.init_new` | 请求带 `spec_training_data_id`。用内部 rid 查业务 ID，再用业务 ID 查压缩串 `"28,96,3"` 和存储键列表。批中有训练请求就会有 `spec_training_info`。 |
| `model_executor/forward_batch_info.py:716` → `layers/logits_processor.py:232` | `has_spec_training = batch.spec_training_info is not None`，再传给 LogitsMetadata。普通 eager 路径中没有在 V2 worker 找到补丁注释声称的清除操作。 |
| `layers/logits_processor.py:347–417` | 有训练标记时暂存末层 h。若 `is_extend()` 为真，返回 f、h、占位 EOS 和 `next_token_logits=None`。没有检查本次是否真的只需 prefill。 |
| `managers/tp_worker.py` → `model_executor/model_runner.py:3105–3123` | 本例要求生成，教师进入 `sample`，先调 `_preprocess_logits`，再判断 `skip_sampling_next_token_ids`。两者顺序决定能否拿到占位 ID。 |

[训练端配置类](../../../torchspec/config/train_config.py) 的 `DecodeConfig.min_new_tokens` 默认是 2。为避免过早结束，[最少生成数惩罚](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/sampling/penaltylib/min_new_tokens.py#L6-L76) 需要在 logits 上给结束词加负无穷。正常可以把某一行 `[1.2,0.5]` 加上 `[0,−∞]`，第二项的 softmax 概率变成 0。此处整张分数张量为空。直接施加惩罚或[预累计后再加](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/sampling/sampling_batch_info.py#L249-L283)均可能在 `add_` 处失败。占位 ID 已在返回对象里，不代表调度器收到了它。

即使隔离掉这一步，也不能靠跳过惩罚恢复解码。[_draft_extend_for_prefill](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/speculative/eagle_worker_v2.py#L722-L808) 对同一批次执行草稿前向。草稿还要把分数传给 [renorm_draft_probs](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/speculative/spec_utils.py#L81-L94)。若仍带训练标记，`torch.softmax(None, dim=-1)` 无法执行。另外，[ForwardMode.is_extend](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/model_executor/forward_batch_info.py#L106-L114) 也包含 TARGET_VERIFY。修复时需要逐种前向模式核查。假定第一次采样成功仍不足以保证验证阶段有分数。

## 3. 假设验证能完成，哪些行才应留下

本例只考虑单链、无 grammar 提前终止、没有预算中途截断。教师每轮读根和 5 个候选，共 6 行。根已在前一步选定，尚需教师计算它的特征。每轮若通过 k 个候选，就保留 k+1 行输入特征。最后一个输出词会成为下一轮根，请不要提前给它配上一行。

| 阶段 | 教师真正读入的 ID | 有效行 | 本轮交付的新 ID |
|---|---|---|---|
| prefill | 提示 127 个 ID | 0–126 | 151667 |
| 验证一 | 151667, 271, 151668, 271, 21396, ~~911~~ | 127–131 | 271, 151668, 271, 21396, 3405 |
| 验证二 | 3405, 911, 25185, ~~1128, 498, 1184~~ | 132–134 | 911, 25185, 2219 |

第一轮被拒的 911 和第二轮通过的 911 是同一词 about，却处在不同前缀下。第一轮它紧跟 Great，第二轮它跟在 question 后面。按 ID 去重会选错特征。读取第二轮局部行 1 才能拿到正确的 f133 和 h133。

[上游结果处理器](https://github.com/sgl-project/sglang/blob/49e384ce9d304648e9959666ecb8ce8cd98d0deb/python/sglang/srt/managers/scheduler_components/batch_result_processor.py) 的 `_resolve_spec_v2_tokens` 先按固定步幅切出各请求的有效输出。`process_batch_result_decode` 在 `req.return_hidden_states` 为真且有特征时用 `start=i*stride` 和 `n=len(next_token_id)` 切出 `[start:start+n]`，再 `.cpu().clone().tolist()` 追加到 `req.hidden_states`。例如两个请求共 `[12,12288]`，有效长度分别为 5、3，应取 `[0:5]` 和 `[6:9]`。取整批前 8 行会把第一条被拒的第 5 行混进第二条。

这段代码只处理 `logits_output.hidden_states`。普通 logits 返回路径没有为此列表另附每个位置的 `last_hidden_states`。即使找回辅助特征，仍须另外取得同一前缀下的 h。若存在终止截断，应以实际对外输出长度再次核对，不能盲目把所有试算行拼入训练序列。

## 4. 找到真正的写入调用

把 [补丁](../../../patches/sglang/v0.5.14/sglang.patch) 的 `batch_result_processor.py` 和 [EagleMooncakeStore](../../../torchspec/transfer/mooncake/eagle_store.py) 并排打开。只追踪一条无分块、无重算的请求。这里单独分析“若执行到 prefill 结果处理器”，不预设第 2 节的采样成功。

1. `process_batch_result_prefill` 同步结果事件，然后逐请求调用 `_append_prefill_hidden_states`。取 `N=len(req.origin_input_ids)=127`。若前一个提示占 40 行，就切 `[40:167]`，返回偏移 167。此偏移用于从扁平批次分离不同请求，与 verify 中每条固定 6 行的步幅无关。
2. 请求已登记且存储可用时，`_send_hidden_states_to_mooncake` 以业务 ID 和随机后缀生成基础键 K。ID 来自 `req.origin_input_ids`。末层输出存在且存储开关打开时，按同一偏移切 h。这里没有拼入 `req.output_ids` 或 `req.hidden_states`。
3. `_put_spec_training_mooncake` 的普通路径调 `store.put`。写端按后缀拆成独立对象。`put` 返回实际 shapes 和 dtypes，补丁调用处没有用这份返回值生成训练元数据。请求与批次各保存 K。
4. TCP 写入 GPU 张量时，`_put_raw_tensors` 让复制流等待计算流完成，把张量搬到主机缓冲，记录 `copy_done`，后台写入等待此事件。`record_stream` 防止源张量被过早复用。`_stream_output_generation` 在发送键前调用 `flush` 等待已提交的任务。**flush 不会发现 CPU 列表里还有八行，也不会替它发起第二次 put。**
5. `_GenerationStreamAccumulator.accept` 在注意力 TP rank 0、训练 ID 存在且 Mooncake 活跃时，将普通隐藏态输出留作 `None`。`tokenizer_manager` 将存储键列表放进 `meta_info`。[TorchSpec 适配器](../../../torchspec/inference/engine/sgl_engine_decode.py) 只取第一把键。即使另一个实现分别回了 127、5、3 行的三个键，当前读法也不会自动拼接。

可以把这两条路径画在纸上。箭头表示代码中存在的数据传递，虚线处是本次没有找到的连接。

```text
prefill 输出 → 按提示长度切片 → put(K) → flush → meta_info 的键列表 → store_keys[0]
verify 输出  → 按请求步幅截取 → req.hidden_states（CPU 列表）
                                      ┄┄ 缺少与原提示、ID、末层 h 合并后发布的步骤
```

## 5. 为什么键都存在，训练仍可能失败

假定有后端向 TorchSpec 报告 `prompt_tokens=127`、`completion_tokens=9` 且返回 K。适配器据此推算 `127+9−1=135`，相当于 127 行提示加上两轮的 5、3 行。`_get_tensor_shapes` 不会访问 Mooncake。若存储中只有提示，双方的字节数如下。为隔离长度问题，表中假设三把键都存在。

| 对象 | 每行 | 127 行写入字节 | 135 行期望字节 | 缺少字节 |
|---|---:|---:|---:|---:|
| K_hs，BF16 辅助特征 | 12288×2 | 3,121,152 | 3,317,760 | 196,608 |
| K_ids，int64 输入 | 8 | 1,016 | 1,080 | 64 |
| K_lhs，BF16 末层 | 4096×2 | 1,040,384 | 1,105,920 | 65,536 |
| 合计 | 32,776 | 4,162,552 | 4,424,760 | 262,208 |

按下面的顺序排查，可以分清生成错误、过滤、取不到对象和长度不对。

| 看到的现象 | 先查哪里 | 实际影响 |
|---|---|---|
| `generate` 抛出空 logits 相关错误 | 第 2 节的标志和采样调用顺序 | 尚未到回包解析，不宜先归因于网络 |
| 回包无键或 C≤1 | `generate_with_decode` 原下标 | 留下 `None`，推理管理器跳过，不是向训练队列发结束信号 |
| 有基础键，缺某个后缀 | [wait_for_keys](../../../torchspec/transfer/mooncake/store.py) | 正等待上限到期抛 `TimeoutError`。元数据已可见但读取缓冲仍为 `None` 时，主机读取有单独的重试和 `RuntimeError` |
| 键齐全，长度短 | [主机读取](../../../torchspec/transfer/mooncake/eagle_store.py) | 本例 TCP 先核对 K_hs，得到 `Size mismatch for hidden_states: got 3121152 bytes, expected 3317760 bytes`。尚未 reshape、清理键或应用 mask |
| 换用 GPUDirect，返回正的短读长度 | `_get_tensors_gpu_direct` | 当前分支只告警，可能仍按声明长度建视图，末尾可能是旧数据。不能靠 shape 证明读全。本例未使用该分支 |

## 6. 如果完整写入，训练端会拿到什么

[AsyncInferenceManager._parse_engine_output](../../../torchspec/controller/inference_manager.py) 用新 mask `"127,8"` 覆盖提示阶段的 `"28,96,3"`。[控制器](../../../torchspec/controller/training_controller.py) 的结果池按**声明值**计入 4,424,760 字节。`try_dispatch_batch` 向对应训练队列发送 TrainSample，含 K、形状、类型和 mask。队列传递这些描述信息，训练进程自己去取三个大对象。

[MooncakeDataset._load_from_mooncake](../../../torchspec/training/data_fetcher.py) 经 `get` 和 `to_tensor_dict` 取本地张量。配置每卡微批 2，所以要保留第一条，再取第二条，避免下一次接收覆盖第一条的数据。成功后才尝试清理键。[DataCollatorWithPadding](../../../torchspec/data/utils.py) 按批内最长序列向上对齐到 128 的倍数。假设另一条长 180，批内长度就是 256，辅助特征 `[2,256,12288]`，末层 `[2,256,4096]`，ID 和 mask 各 `[2,256]`。本条 127–134 开启监督，135–255 是 padding。

在 [Eagle3Trainer._forward](../../../torchspec/training/eagle3_trainer.py) 逐行核对第 0 轮。`f` 不动，ID 和末层向左移一格。`h` 给出的监督是教师分布，表中的下一词仅用于对齐。

| 草稿槽 | 保留的上下文 | 移入的 ID 与 h | 文本后继 |
|---:|---|---|---|
| 131 | f131，Great | 3405，h132，question | about |
| 132 | f132，question | 911，h133，about | algorithms |
| 133 | f133，about | 25185，h134，algorithms | `!\n\n` |
| 134 | f134，algorithms | 0，补零向量 | 2219 已输出，未再作为教师输入 |

最后一格揭示了另一个边界。即便存储真的有 135 行，八个监督标志也只有前七个能取到真实的下一行。若最后一格未被进一步过滤，无偏置教师头把零向量投到全零 logits，softmax 为均匀分布。这与存储缺八行是两个不同问题。

## 7. 如何复核

### 在临时目录对照上游与补丁

本次以 [构建脚本](../../../tools/build_conda.sh) 使用的提交 `49e384ce9d304648e9959666ecb8ce8cd98d0deb` 为准。以下在 TorchSpec 根目录执行，假设同级 `../sglang` 已有该提交。`git archive` 导出原文件，不改变上游工作区。先查写入调用，再查普通返回列表的用途。

```bash
pin=$(cat docker/sglang/v0.5.14/SGLANG_COMMIT)
tmp=$(mktemp -d)
patch="$PWD/patches/sglang/v0.5.14/sglang.patch"
git -C ../sglang archive "$pin" python/sglang/srt | tar -xf - -C "$tmp"
git -C "$tmp" apply --check "$patch" && git -C "$tmp" apply "$patch"
src="$tmp/python/sglang/srt"
rg -n 'has_spec_training|skip_sampling_next_token_ids' "$src"
rg -n '_send_hidden_states_to_mooncake|_put_spec_training_mooncake|req.hidden_states.extend|uses_mooncake' "$src/managers"
```

在隔离 CPU 环境里，另将打补丁后涉及的函数体单独加载，用真实 PyTorch 张量、构造的元数据和内存缓冲逐段检查。这里替代了模型前向、分布式调度和传输。以下三组检查独立执行，不能拼成一次 GPU 运行日志。

| 传入的条件 | 在函数边界观察到的结果 |
|---|---|
| `LogitsProcessor.forward`，训练标记开启，EXTEND + FULL，三个辅助张量 | f 形状 `[127,12288]`，h 形状 `[127,4096]`，logits 为空。改成 TARGET_VERIFY + FULL、6 行，logits 仍为空 |
| 给 `ModelRunner.sample` 准备最少生成数惩罚 | 对空值调用 `add_` 触发 AttributeError。禁用该惩罚且无其他偏置时可拿到占位 EOS。另将带训练标记的草稿 EXTEND + LAST 的分数送进 `renorm_draft_probs`，触发 softmax 的 TypeError |
| 单独调用补丁的 `_append_prefill_hidden_states`，在 `store.put` 边界记录实际张量，再交给 TorchSpec 主机读取方法 | 按 127 行能重建 ID。将相同缓冲声明为 135 行时，在第一个对象触发第 5 节的 RuntimeError |

### 在 CPU 上用行号代替真实特征

这个实验只需 PyTorch。把每行第一个数设为逻辑位置，其他两个辅助层分别填 4、6。用 −1 标记另一条请求，用 −2 标记本请求的拒绝后缀。若误用紧凑下标或保存了错误分支，行号断言会失败。最后检查训练端槽 131 和尾部槽 134。

```python
import torch

def features(rows):
    h = torch.zeros(len(rows), 4096, dtype=torch.bfloat16)
    h[:, 0] = torch.tensor(rows)
    f = torch.cat([h, torch.full_like(h, 4), torch.full_like(h, 6)], dim=-1)
    return f, h

def select(start, n):
    # 两条请求，每条 6 行。本条在批内下标 1。
    f, h = features([-1] * 6 + list(range(start, start + n)) + [-2] * (6 - n))
    return f[6:6+n], h[6:6+n]

p, h0 = features(list(range(127)))
a, h1 = select(127, 5)
b, h2 = select(132, 3)
f = torch.cat([p, a, b])
h = torch.cat([h0, h1, h2])
assert f.shape == (135, 12288) and h.shape == (135, 4096)
assert f[:, 0].tolist() == h[:, 0].tolist() == list(range(135))
assert f[131, ::4096].tolist() == [131, 4, 6]
assert p.nbytes == 3121152 and f.nbytes == 3317760
assert f.nbytes - p.nbytes == 196608

# 这里复用前篇生成 ID，前 127 个原提示 ID 在本实验中用 0 占位。
generated = [151667, 271, 151668, 271, 21396, 3405, 911, 25185, 2219]
ids = torch.tensor([0] * 127 + generated[:-1], dtype=torch.long)
assert ids[131:135].tolist() == [21396, 3405, 911, 25185]
assert f.nbytes + ids.nbytes + h.nbytes == 4424760
mask = torch.zeros(256, dtype=torch.bool)
mask[127:135] = True
padded = torch.nn.functional.pad(h, (0, 0, 0, 256 - len(h)))
shifted = torch.cat([padded[1:], torch.zeros_like(padded[:1])])
assert shifted[131, 0].item() == 132
assert shifted[mask, 0].tolist() == [128, 129, 130, 131, 132, 133, 134, 0]
print(f.shape, h.shape, ids.shape, shifted[mask, 0].tolist())
```

### 在真实部署上判定是否已经补齐

先记录实际后端提交和补丁版本。[Dockerfile](../../../docker/sglang/v0.5.14/Dockerfile) 对导入和参数做检查，这些检查不执行两轮生成。[现有适配器测试](../../../tests/test_sgl_engine_decode.py) 使用替身回包，[引擎集成脚本](../../../tests/test_sglang_engine_integration.py) 的请求上限为一个新词。二者都不能单独覆盖这个例子。

验收时使用同一请求的真实输出 y，以实际长度替换 9。首先确认教师和草稿有可采样的分数。接着逐轮记录有效行和生成词，若用一把基础键，训练读取的 ID 应等于 `原提示 + y[:-1]`，两份特征行数都应匹配。最后用相同模型、同一辅助层和精度，对这串 ID 重新做一次完整因果前向，在正常浮点误差内比较两轮交界处及末行的 f 和 h。这一步能发现形状、字节数都正确却写入了被拒分支的情况。
