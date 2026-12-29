# 从上游补丁追踪教师特征

想象一个已经分词的训练样本 `[a,b,c,d]`。冻结的教师模型对这四行做一次 `forward`，每个选定层能提供一个 `[4,H]` 张量。草稿模型训练时需要同一批 token 的辅助特征，以及用于构造教师监督的最后隐状态或 logits。推理后端通常围绕生成新 token 管理请求，这些补丁把完整输入的特征接到其调度、缓存和发布流程。版本与镜像入口见[补丁索引](../../../patches/README.zh.md)。

| 要核对的坐标 | vLLM 夜版 | SGLang v0.5.14 | TensorRT-LLM v1.3.0rc18 |
|---|---|---|---|
| 配置里选零基第 `j` 层的输出 | 捕获 ID `j+1`。ID `0` 是 embedding，模型层数 `N` 对应最终 norm 前的槽 | 适配器传模型的后层索引，模型捕获钩子负责解释。最终隐状态另取 logits processor 接到的全 token `hidden_states` | 后层索引直接传。`-1` 请求最终 norm 后的状态，位于捕获缓冲区末尾 |
| 写出前的辅助层布局 | 每阶段使用 `[T,K,H]` 捕获缓冲。`T` 是本次 forward 的 token 数，`K` 是包括最后槽的全局捕获槽数 | 批内按 token 打包后，对请求切 `[S,K*H]`。`S` 为请求 token 数，`K` 为辅助层数 | 按请求读 `[S,(K+1)*H]`，最后 `H` 列单拆 |
| 对象的身份 | vLLM 请求 ID 规范化，再追加真实捕获 ID，如 `req_7_layer4` | 内部 `rid` 查业务样本 ID，发布键附随机后缀，如 `sample7_1a2b3c4d` | 引擎副本前缀加 TRT-LLM 客户端请求号，如 `e2_7` |
| 远端字段 | 每层单独写 `_hs` 和 `_ids`。清单决定哪层充当 `last_hidden_states` | 每样本 `_hs`、`_ids`、可选 `_lhs`，USP 配置可加 `_uspN` 分片 | 每样本 `_hs`、`_ids`、可选 `_lhs` |

一个请求经历几种不同的完成点。scheduler 标为完成表示本次计算足够结束请求。worker 交还缓存页表示这些页可以复用。Mooncake 对象可读意味着消费者能按键搬运数据。训练端完成复制和校验后才会删除相应对象。后面各节沿这几个边界阅读，相关实现见[教师推理](teacher-inference-walkthrough.md)与[传输逐步演算](transfer-walkthrough.md)。

<a id="rotary"></a>
## vLLM v0.22.1 的 rotary 导入

[`vllm.patch`](../../../patches/vllm/v0.22.1/vllm.patch) 只有一个代码 hunk。`vllm/model_executor/layers/rotary_embedding/common.py` 原文件约第 136 行先把 `self.apply_rotary_emb_flash_attn` 置为 `None`。非 CPU 且 `find_spec("flash_attn")` 找到包时，才尝试导入 `flash_attn.ops.triton.rotary.apply_rotary`。FA4 可以提供顶层 `flash_attn`，却缺这个子模块。补丁捕获 `ImportError` 和 `ModuleNotFoundError`，保留 `None`，让初始化继续沿已有兼容路径运行。它只改可选函数加载，无捕获层、请求键或传输改动。

补丁头部还记录了从 `v0.19.1` 迁移时删掉的本地改动。量化 KV 类型、VLM `text_config`、`HiddenStateCacheSpec`、Qwen3Next 捕获钩子以及异构页缓存支持已由该版本基准中的改动覆盖。`7794` K3 补丁头部进一步记载，夜版基准的 rotary 导入已有 `suppress(ModuleNotFoundError)`。这些是库内补丁对各自基准的说明。 [v0.22.1 补丁](../../../patches/vllm/v0.22.1/vllm.patch)、[7794 K3 补丁](../../../patches/vllm/nightly-7794b1e08bf505ff28664515ffaaeeec955ab796/vllm_k3.patch)

<a id="k3"></a>
## vLLM 7794 的 Kimi K3 AttnRes 捕获

普通残差流可以看作每个 token 一行 `x`，跨层继续传下去。Kimi K3 的 AttnRes 同时保存当前块的累积 `prefix_sum` 和已提交块的 `block_residual`。一个 token 上，假设两个已提交块是 `[1,0]`、`[0,2]`，当前 prefix 是 `[2,2]`，聚合权重是 `0.2,0.3,0.5`，下一消费者看到的 pre-norm 混合为 `[1.2,1.6]`。只保存 `[2,2]` 会在形状完全相同的情况下改变教师特征。真实权重由消费者的 score norm 和投影计算，例子中的权重只用于展示聚合。

| 补丁里的上游文件 | 原文件 hunk 起点 | 为什么改 |
|---|---:|---|
| `vllm/envs.py` | `196`、`1539` | `VLLM_KIMI_K3_AUX_ATTN_RES_STREAM` 接收整数字符串，默认 `1`。置 `0` 切回 `prefix_only`，配置捕获层时日志写明模式。补丁头部说明该回移与所述上游 PR 的默认值有差异。 |
| `vllm/models/kimi_k3/nvidia/model.py` | `1066`、`1095` | 非末阶段为相邻阶段首层复制 `self_attention_res_norm.weight` 和 `self_attention_res_proj.weight`，两者初值都是 NaN。请求捕获边界且选择混合模式时，非有限的权重触发配置错误。 |
| 同上 | `1095`、`1161` | `_capture_aux_hidden_stream` 在循环内按 `layer_idx+1` 捕获。阶段内读取下一层的 score 参数与 `prev_valid_blocks`。全模型最后一层用输出聚合的权重与块数。非末阶段最后一层用复制的边界权重，代码依赖该阶段块数等于下一层 `prev_valid_blocks`。 |
| 同上 | `1146` | 跨 PP 交接已经把待加 delta 折进 prefix。非首阶段如果第一层并非 block-write，补一个同形状同 dtype 的全零 delta，使该层仍满足原生 fused `attn_res` 的实参条件。首阶段无交接，block-write 层走原有分支。 |
| 同上 | `1213`、`1290` | `_maybe_boundary_attn_res_name` 只匹配 `layers.{end_layer}` 的两项 score 权重。`load_weights` 在 PP 过滤丢弃下一阶段权重前，把它们重定向到本地复制参数。 |

若两个阶段分别执行零基层 `[0,4)`、`[4,8)`，捕获 ID `4` 的数据由前一阶段产生，用于给它打分的 norm/proj 却来自零基第 `4` 层，即后一阶段第一层。复制两项权重使前一阶段可以直接捕获。为保持这次额外读取无写副作用，代码先用 `prefix_sum + pending_mlp_out` 构造临时 prefix，再以 `delta=None`、`block_write_idx=-1`、`output_norm_eps=0.0` 调 `attn_res`。如果把真实 delta 直接传入，kernel 对 prefix 的就地写入可能让正常模型路径重复加这项。这里的 `delta=None` 用于**特征读取**，上一段的零 delta 用于**阶段首层计算**。 [K3 补丁](../../../patches/vllm/nightly-7794b1e08bf505ff28664515ffaaeeec955ab796/vllm_k3.patch)、[AttnRes 推导与测量](../../kimi_k3_attn_res_capture.md)

补丁头部记录了 GB300 上的结果。在其给定模型和设置下，边界捕获对应 PP=1，且加入零 delta 后两阶段的 31 个切分点都逐位相同。这个历史测量与本地源码测试中的 mock 断言是两份证据，分别见补丁头部和[测试 hunk](#k3-tests)。K3 补丁负责产生正确定义的层特征，后续共享 PP 补丁才负责让非末阶段把它交给捕获路径。

<a id="vllm-v1"></a>
## vLLM 两个夜版的共享补丁与旧版 runner

`7794` 在 K3 补丁之后应用旧版 runner 的 PP 补丁。`e9d` 对同一组模型、调度器和旧版 runner 改动做了移植，再叠加新版 runner 的补丁。下面的 hunk 起点用两个版本各自的**原文件**行号表示。两个 PP 补丁在主要功能上对应，基准上下文、类旁的字段和部分行号不同。`e9d` 补丁头提到异步发布与重叠支持，而同目录 `series` 的注释强调将提取正确性与后续发布优化分开。判断同步和释放点时，应以 runner 的调用和 TorchSpec connector 的实现为准。 [7794 PP 补丁](../../../patches/vllm/nightly-7794b1e08bf505ff28664515ffaaeeec955ab796/vllm_pp_hidden_states.patch)、[e9d PP 补丁](../../../patches/vllm/nightly-e9d1398d9edfd90fcc1cf783805240e3effec013/vllm_pp_hidden_states.patch)

| 两份补丁的上游文件 | `7794` / `e9d` 原文件 hunk 起点 | 改动及原因 |
|---|---|---|
| `vllm/model_executor/models/extract_hidden_states.py` | `23, 336–385` / `23, 324–373` | `ExtractHiddenStatesModel` 声明 `SupportsPP`，补空 `IntermediateTensors` 工厂，`forward` 接收直接给的 `hidden_states`，或从 `intermediate_tensors["hidden_states"]` 读取。调用 cache-only attention，关注的是写缓存的副作用。 |
| `vllm/model_executor/models/qwen2.py` | 两版 `400, 412` | `start_layer == 0` 时才尝试写 embedding 槽。循环的局部下标加 `start_layer+1` 后才是全局捕获 ID。启用全局捕获时，非末阶段返回 `(IntermediateTensors, aux_hidden_states)`。 |
| `vllm/model_executor/models/qwen3_next.py` | `652–701` / `615–649` | 与 Qwen2 一样限定 ID `0` 的所有者并返回阶段局部捕获列表。此处 hunk 增加返回约定与 embedding 判断。 |
| `vllm/models/kimi_k3/nvidia/model.py` | `1198, 1263` / `1341, 1391` | 阶段输入只在首阶段作为 ID `0` 捕获。非末阶段交接已有 hidden/residual，同时返回本阶段捕获列表。`e9d` 这一份只改 PP 捕获返回和首阶段条件，其中没有 `7794` 的完整 K3 AttnRes 改动。 |
| `vllm/v1/spec_decode/extract_hidden_states.py` | `6, 73–171` / `6, 68–166` | `ExtractHiddenStatesProposer` 保存捕获 ID 列表，依 PP 阶段计算自己负责的**列表下标**。新的 `cache_hidden_states` 先清零 token 范围再填本地槽。空列表仍从 attention metadata 的 `slot_mapping` 取 token 数。`propose` 共用缓存逻辑，兼容地返回 sampled tokens 的第一列。 |
| `vllm/v1/worker/gpu_model_runner.py` | `440–653, 4452–4567` / `487–701, 4574–4689` | 隐状态提取在每阶段建 proposer，rejection sampler 仍在末阶段。`execute_model` 将各层截到 `num_scheduled_tokens` 后写缓存，普通末阶段分支跳过 logits 计算。`sample_tokens` 的提取分支 finalize connector，末阶段返回 `prefill_only=True`、每请求一个空 token 列表，非末阶段不等异步 sampled token 广播。 |
| `vllm/v1/core/sched/async_scheduler.py` | 两版 `25` | `is_prefill_only` 跳过 sampled token 占位逻辑。 |
| `vllm/v1/core/sched/scheduler.py` | `117, 1809` / `126, 1899` | 设置每步采样 token 数为零。收到 `prefill_only` 且请求已走完本次 prompt 的最后一块时，设为 `FINISHED_STOPPED`。中间块继续等待剩余 prompt。 |
| `vllm/v1/engine/input_processor.py`、`vllm/v1/outputs.py` | `49, 431`、`307` / `49, 469`、`359` | 纯提取允许 prompt 恰好占满上限，超长判断仍有效。`ModelRunnerOutput` 的 `prefill_only` 字段把无采样完成传回调度器。 |

用八层模型、捕获列表 `[0,2,4,6,8]` 演算。阶段 `[0,4)` 写列表下标 `[0,1,2]`，阶段 `[4,8)` 写 `[3,4]`。对于 `T=3,H=2`，两个阶段都准备 `[3,5,2]` 的有效缓冲区，分别清零并填自己持有的槽。模型前向按全局层行进产生列表，proposer 按配置列表下标去填，因此两边需要相同的顺序约定。TorchSpec connector 要求配置严格递增且末项等于后端模型层总数。它只读取该阶段拥有的槽，空阶段可以参加流程而没有层对象发出。这里有三个独立的数字。`4` 是捕获 ID，`2` 是它在例子的列表下标，request slot 则是分页缓存里 token 的位置。 [本地 connector](../../../torchspec/inference/engine/mooncake_hidden_states_connector.py)

`VllmEngine` 将用户配置的后层索引 `+1`，追加最后槽，关闭 prefix caching，并同时配置 `extract_hidden_states` 与 `MooncakeHiddenStatesConnector`。它用架构白名单检查 PP 模型是否能从每个阶段交出辅助层，支持接口本身只能让校验放行。适配器给 `generate` 传 `max_tokens=1`，夜版 `prefill_only` 分支仍可不产生 sampled token。若长 prompt 被调度为多块，第一块落页后请求继续，只有最后块回报时才走结束协议。 [VllmEngine](../../../torchspec/inference/engine/vllm_engine.py)

<a id="vllm-v2"></a>
## vLLM e9d 的新版 runner

新版 runner 源码是 `vllm/v1/worker/gpu/model_runner.py`，路径中有 `gpu/` 目录。旧版是 `vllm/v1/worker/gpu_model_runner.py`。新版补丁用共享补丁带来的模型返回和 `prefill_only`，再让自己的执行状态、元数据和 connector 回调贯通各阶段。`e9d` 镜像默认 `VLLM_USE_V2_MODEL_RUNNER=1`，TorchSpec 的环境导出也将其作为默认值。 [V2 补丁](../../../patches/vllm/nightly-e9d1398d9edfd90fcc1cf783805240e3effec013/vllm_v2_pp_hidden_states.patch)、[镜像配置](../../../docker/vllm/nightly-e9d1398d9edfd90fcc1cf783805240e3effec013/Dockerfile)、[TorchSpec 环境变量](../../../torchspec/utils/env.py)

| 上游文件与原文件 hunk 起点 | 捕获如何继续 |
|---|---|
| `worker/gpu/model_runner.py` `137, 243, 255` | 记录 `self.extract_hidden_states`，提取模式各阶段创建 `ExtractHiddenStatesSpeculator`。在这里解除的是该提取模式的 PP 限制，其他需要 aux 输出的 speculative 方法仍受原限制。 |
| 同文件 `1670` | 提前在所有阶段拆 `(model_output, aux_hidden_states)`。末阶段的 `model_output` 是 `Tensor`，非末阶段的是 `IntermediateTensors`。没有本地捕获槽时仍遵守 tuple 约定，aux 列表为空。 |
| 同文件 `1726` | 用 batch、attention metadata 和逐层 slot mapping 缓存本地层。然后推进 computed token 状态，以 `0` 个输出 token 后处理模型状态，经 `kv_connector.post_forward(finished_req_ids)` 回报。输出包含有序请求 ID、对应下标、空采样列表和 `prefill_only=True`。 |
| `worker/gpu/spec_decode/extract_hidden_states.py` `8, 47, 57, 118, 150` | `ExtractHiddenStatesSpeculator` 共用 `get_pp_indices` 的阶段所有权公式。普通 `propose` 取 `last_sampled[input_batch.idx_mapping,:1]`，dummy 路径按原条件跳过写缓存。纯提取直接调用 `cache_hidden_states`，缺失列表或列表长度不对时报错，空本地层用 `input_batch.num_tokens_after_padding`。清零后按本阶段下标写入 `[T,K,H]`，再将特征交给缓存模型。 |

写出完成点放在 connector。V2 的补丁注释明确避免 runner 再调用一次 PP barrier，因为 connector 遇到本地错误会同步一次后再抛出。若其余阶段仍进入第二次同步，抛出错误的阶段不会到达那里。

### vLLM 的页表、清单和释放

1. 调度端在 `build_connector_meta` 保存新请求的完整 prompt，预先按 vLLM `request_id` 构造 `pp_layer_manifest`。`request_finished_all_groups` 取隐状态专用缓存组的页号。`request_finished` 留下 token ID 与页号的快照，返回 `True` 延后页释放，随请求回传 Mooncake 元数据。下一轮 `build_connector_meta` 把挂起任务交给 worker。业务 `data_id` 由 TorchSpec 按生成返回的位置关联，和后端请求号分属两个坐标。
2. worker 的 `get_finished` 使用元数据里的保存任务。缓存视图是 `[物理块数, 捕获层数, 页长, H]`。页长 `4`、逻辑块表 `[5,2]`、序列长 `6` 时请求槽为 `[20,21,22,23,8,9]`。这个顺序是用户 token 顺序，物理页号可下降。如果 `H=8` 且 BF16，给某一层的两个有效页片段分别是 `4*8*2=64` 字节和 `2*8*2=32` 字节。每个 PP 阶段的 TP rank 0 发送自己拥有的层，并将 token IDs 随每层发布。TP 内的其他 rank 也参与约定的完成边界。
3. 已注册 CUDA BF16 缓存满足直传条件时，同一层的多个页片段通过同步 multi-buffer put 写成 `[S,H]` 对象。先等待 CUDA 缓存写完成，再等发送返回，原页才能复用。否则 gather 会得到独立的张量，再经过 staging，背景发送可跨过原页的释放时点。`get_finished` 先尝试发布、检查已完成的异步错误，再由各阶段同步一次，然后回报 `finished_sending` 或抛出本地异常。无保存任务时立即返回。`wait_for_save` 也是检查已完成的后台错误，尚在途的写入留给消费者按键等待。 [Mooncake connector](../../../torchspec/inference/engine/mooncake_hidden_states_connector.py)
4. 例如请求 `req/7` 规范化后，捕获 ID `4` 对应 `req_7_layer4_hs` 和 `req_7_layer4_ids`。最后 ID `8` 用同样的物理后缀，清单将其角色标为 `last_hidden_states`。清单可随回包先到，`vllm_pp_complete` 表示走这个拼装协议。`EagleMooncakeStore.get` 等该次读所需的键都可见，再搬数据。`MooncakeDataset` 按清单逐层读、在接收区复用前复制、验证各层 token ID 相同，并在条件满足后删除片段。辅助层按清单顺序拼成 `[S,K*H]`，最后槽单列 `[S,H]`。现有删除循环依赖此前读完并通过校验，读到一半出错不能从此循环推出已清理所有键。 [Eagle store](../../../torchspec/transfer/mooncake/eagle_store.py)、[训练取数](../../../torchspec/training/data_fetcher.py)

<a id="k3-tests"></a>
## 7794 源码测试之 Kimi K3

[`vllm_k3_tests.patch`](../../../patches/vllm/nightly-7794b1e08bf505ff28664515ffaaeeec955ab796/tests/vllm_k3_tests.patch) 面向含模型补丁的上游源码 checkout，当前镜像 `series` 不装这些测试。补丁头部有当时的执行记录，包含无 GPU 与无 `vllm._C` 的环境失败。

| 文件与原文件 hunk 起点 | 断言保护的行为 |
|---|---|
| `tests/models/kimi_k3/test_eagle3.py` `30` | 给既有共享层配置测试的模型替身补 `use_attn_res=False`，因为配置钩子会读取该字段。 |
| 同文件 `126` | 捕获列表第一项仍是起始特征，第二项改为 mocked 聚合结果。分别检查 aux 调用和模型输出聚合调用都读取同一 `block_residual`。aux 调用收到 `prefix_sum+layer_hidden_states`、`delta=None`、`block_write_idx=-1`，从调用参数锁定只读方式。 |
| 新文件 `tests/models/kimi_k3/test_pp_handoff.py` | 构造 `[[1,2],[3,4]]` prefix、mock 的首层和 PP group。非首阶段、非 block-write 层必须收到同形同 dtype 的零张量。参数化反例明确覆盖“非首阶段且 block-write”和“首阶段且 block-write”，两者的 delta 为 `None`。 |

这组测试通过替身检查前向传入什么、捕获返回什么。真实权重、fused kernel、边界数值一致性和跨 GPU 通信须由实机验证。尤其是零张量测试只检查首层实参，并未执行 fused `attn_res`。 [AttnRes 实机测量说明](../../kimi_k3_attn_res_capture.md)

<a id="vllm-pp-tests"></a>
## 7794 源码测试之 PP 提取

[`vllm_pp_hidden_states_tests.patch`](../../../patches/vllm/nightly-7794b1e08bf505ff28664515ffaaeeec955ab796/tests/vllm_pp_hidden_states_tests.patch) 修改 `tests/v1/spec_decode/test_extract_hidden_states.py`。原文件 `7`、`24` 附近更新 imports 并加接口检查，`278` 附近追加下表三个行为测试。

| 测试 | 输入与断言 | 证据范围 |
|---|---|---|
| `test_extract_hidden_states_model_declares_pipeline_parallel_support` | 断言 `supports_pp(ExtractHiddenStatesModel)` | 验证能力声明。模型前向、缓存布局和多 stage 调度需要其他断言。 |
| `test_cache_hidden_states_accepts_pipeline_local_layers` | 捕获列表 `[2,8,14,20]`，手动给 proposer 注入本地下标 `(1,3)`。两张 `[3,H]` 的输入应填第 `1`、`3` 槽，`0`、`2` 槽应全零。调用一次替身缓存模型 | 验证 buffer 填位和清零。测试主动注入下标，没有测试 `get_pp_indices` 算出的归属，也没有物理写 cache。 |
| `test_non_last_pp_stage_flushes_before_completion_barrier` | 空 `execute_model_state`、`world_size=4` 的替身，并希望事件恰为 `['flush','barrier']` | 历史断言假设 runner 在 `finalize_kv_connector()` 后亲自调用 barrier。同目录目前的运行 hunk 只显示 finalize，TorchSpec connector 在 `get_finished` 持有 barrier，`wait_for_save` 只检查已经完成的后台错误。这条测试不能验证当前发布协议。 |
| `test_extract_hidden_states_prefill_only_skips_sampler` | 放入 `{'req-0':7}` 的假调度结果，令 `_sample` 若被调用就失败。校验请求 ID、`[[]]`、完成标记与 finalize 调用 | 验证 runner 分支拼装的结果。没有执行 logits 前向、调度器的最后 chunk 判断与真正写出。 |

本库的 `test_mooncake_connector_finished.py` 验证当前本地边界，靠替身记录 `put → check_async_errors → barrier`，检查发布失败也先参与同步，再抛异常。`test_mooncake_async_publish.py` 在替身上检查异步错误、按键等待与可选直传路径。运行版的 `test_vllm_pp_equivalence.py` 要用两块以上 GPU、对应的补丁镜像和 Mooncake，分别采集 PP=1 与候选 PP 的输出，经真实 connector 发布、经 `MooncakeDataset` 组装，再比较 token ID 和两个 hidden 字段。它默认逐位比较，支持显式开启阈值比较，同一批次的组合也需一致。这三份本地测试各自保护不同层次的行为。 [结束协议测试](../../../tests/test_mooncake_connector_finished.py)、[异步发布测试](../../../tests/test_mooncake_async_publish.py)、[PP 等价性验证](../../../tests/test_vllm_pp_equivalence.py)

<a id="sglang"></a>
## SGLang v0.5.14 的训练请求与 prefill 捕获

[`sglang.patch`](../../../patches/sglang/v0.5.14/sglang.patch) 的基准头为 `49e384ce9d`，本地版本文件固定到同一提交。适配器纯 prefill 调用已安装的 `Engine.generate`，给每条请求传 `spec_training_data_id`，token-ID 模式还传已有的 `packed_loss_mask` 字符串。它启用全隐状态和 aux 捕获、Mooncake、关闭 radix cache，并将 `chunked_prefill_size` 设为 `-1`，以便完整序列布局可供读取。使用 `formatted_prompts` 时，下游根据后端实际 token 数处理样本。 [基准提交](../../../docker/sglang/v0.5.14/SGLANG_COMMIT)、[SglEngine](../../../torchspec/inference/engine/sgl_engine.py)

**继续追踪 decode**　[生成特征如何回流](decode-hidden-states.md) 逐段核对训练标志、占位 EOS、验证行筛选和 Mooncake 读写。示例还原了按 135 行读取 127 行对象时的字节错误。

### 请求字段和捕获 hunk

以下上游路径都相对于 `python/sglang/srt/`。括号是原文件 hunk 起点范围，便于按应用目标定位。

| 路径、原文件行号 | 字段如何通过 |
|---|---|
| `entrypoints/engine.py` (`349–488`) | 同步与异步入口把两个可选字段传给 `GenerateReqInput`。 |
| `entrypoints/http_server.py` (`812`) | 新增 `POST`/`PUT /generate_for_spec_training`，复用 tokenizer manager，并取 generator 的第一项。注释预期有训练字段，函数本身没有专门拒绝缺字段的请求。 |
| `managers/io_struct.py` (`284–1254`) | 从单值/列表表示规范成按请求索引的字段。`None` 生成为 `num` 个空项，标量广播，列表按 `parallel_sample_num` 重复。`__getitem__` 取单请求值，tokenized input 保留两个字段，batch token 与 string 输出有并排的 ID、mask 和键列表。 |
| `managers/tokenizer_manager.py` (`1172,1939`) 与 `managers/detokenizer_manager.py` (`450`) | tokenizer 把字段带到 tokenized request。detokenizer 在 token 到文本的响应转换中保持三列输出。tokenizer 逐行用索引 `i` 组装 `meta_info`，只在对应训练 ID 有值时回传三项。 |
| `speculative/spec_training_info.py`（新文件）、`managers/schedule_batch.py` (`109–2847`) | `Req` 保存业务 ID、mask、已写键。批状态用 `rid → data_id` 和 `data_id → mask/keys` 两级字典。init 按非空业务 ID 登记，filter 删掉已出批的 `rid`，同一 `data_id` 在批中还有其他 `rid` 时保留附属项。merge 更新字典，`copy()` 把同一状态对象传给结果处理视图。这些字典的清理由 batch 生命周期触发，远端对象清理由训练读者触发。 |
| `managers/scheduler.py` (`432–3350`) | 仅 attention TP rank 0 后台初始化 `EagleMooncakeStore` 并预热。启动阶段 `join` 后传播线程记录的异常，内部 ImportError 仅记录警告。请求构造复制训练字段，两处结果复制分支避免把训练批的隐藏张量提前拷到 CPU。 |
| `model_executor/forward_batch_info.py` (`602–709`) | 从 batch 训练字段得 `has_spec_training`。未显式覆盖 capture mode 时，自动用 `CaptureHiddenMode.FULL`。这对应每个已知 token 一行。 |
| `layers/logits_processor.py` (`129–438`) | metadata 接力后，训练批保留 logits processor 收到的完整 `hidden_states` 为 `last_hidden_states`，并断言 `hidden_states_before_norm is None`。含训练请求的普通 extend 路径保留所有行，提前返回捕获张量和每序列一个假 EOS，`next_token_logits=None`。EOS 配置为列表时取首项。 |
| `model_executor/model_runner.py` (`471,1006,3107`) | 允许在独立提取场景打开 `eagle_use_aux_hidden_state`、设置模型层 ID。不支持 `set_eagle3_layers_to_capture` 就在配置时失败。采样入口完成现有预处理后直接返回假 token，跳过 sampler。 |
| `models/qwen3_5.py` (`1253`) | 混合层捕获同时接受 DFlash 的 per-layer `_is_layer_to_capture`，以及 Qwen3VL 包装器直接设置的 `layers_to_capture`。任一条件满足才向当前层交捕获列表。 |
| `models/qwen3_next.py` (`1033,1147`)、`models/qwen3_next_mtp.py` (`101`) | 普通模型和 MTP 变体都初始化 `hot_token_id`，MTP 变体也显式设 `capture_aux_hidden_states=False`。权重加载循环把 `d2t` 偏移转为索引 `offset + arange(N)`，例如偏移 `[4,7,7]` 对应教师 token `[4,8,9]`，匹配 `t2d` 的项跳过。这是词表映射兼容。 |
| `server_args.py` (`1550`) | `enable_spec_training_mooncake=False`、`enable_aux_hidden_states=False`、`aux_hidden_state_layer_ids=None`、`spec_training_store_last_hidden_states=True` 是补丁提供的默认值。适配器负责打开前两项。 |

### 从打包 token 到键的 hunk

`managers/scheduler_components/batch_result_processor.py` 的原文件 `78`、`256`、`466` 附近连接结果处理。在 prefill 结果按请求遍历时，普通 `return_hidden_states`，或 attention TP rank 0 的训练请求，且有捕获张量时，推进 `hidden_state_offset`。若 A 的 `origin_input_ids` 长 `3`、B 长 `2`，顺序为 A、B，则 A 取 `[0:3]`、B 取 `[3:5]`。辅助特征与最后层必须用同一 token 切片。假设 `K=2,H=4`，两条的 aux 分别是 `[3,8]` 和 `[2,8]`，最后层分别是 `[3,4]` 和 `[2,4]`。这个逻辑依赖捕获张量的前向打包顺序和结果遍历一致。输入 ID 用 `torch.long` 放到同一设备。该 hunk 按请求源长度切片，结合适配器给普通提取关闭 chunked prefill 来理解。

有训练记录且 store 已初始化时，按 `rid` 查 `data_id`，追加随机 UUID 的前八个十六进制字符构造样本基础键，调用 `store.put` 并登记在请求和 batch。没有 store 时回退到普通 CPU 列表。在 `TORCHSPEC_USP_SHARDED_MOONCAKE=1` 下改走 `put_usp_shards`，用 SP、ring、TTT 步数和长度上限配置训练布局。比如 SP=2 产生 `${key}_usp0_*`、`${key}_usp1_*`。布局会考虑训练展开和位置需求。该调用把 `target` 设为 `None`，而 store 要求 USP 分片有最后状态或显式 target，所以这个写入分支需要前者。 [Eagle store](../../../torchspec/transfer/mooncake/eagle_store.py)、[USP 布局演算](layout-walkthrough.md)

`managers/scheduler_components/output_streamer.py` 原文件 `43–547` 附近加 store getter，attention TP rank 0 在收集返回键前调用 `flush`。该方法正常返回时已经等待待发写入并检查错误。accumulator 按请求保持 ID、mask 和键列表的同一顺序。已经使用 Mooncake 的训练请求省略常规 hidden-state 响应，保留占位维持索引。SglEngine 从 `meta_info` 取每个键，用 `prompt_tokens` 或已知输入长度构造形状，缺键时记录错误并跳过。请求返回和训练读后清理各有边界，常规直接写入以基础键带 `_hs`、`_ids`、可选 `_lhs` 发布，训练读取后按实际字段删除。 [SGLang 补丁](../../../patches/sglang/v0.5.14/sglang.patch)、[SglEngine](../../../torchspec/inference/engine/sgl_engine.py)、[训练取数](../../../torchspec/training/data_fetcher.py)

### SGLang 的模式和验证边界

`has_spec_training` 是 batch 级开关。一个批只要登记任意训练请求就能触发纯 prefill 的保留全行和假 EOS 逻辑，补丁本身未提供同一批各请求分别选择采样的实现。纯 prefill 的 `max_new_tokens=0` 适配器仍执行完整教师前向。补丁注释提到 decode 的 EAGLE worker 会清除这个标志，补丁文件没有修改该 worker。请用这个补丁解释目前可见的 prefill 实现。TorchSpec 的 decode 适配器则按真实 completion 计数构造长度和 mask，例如 `4+3-1=6` 行，标记最后两行参与监督，并保留原批索引上的失败占位。它同样需要后端回传实际键，本地长度计算无法验证后端写出的字节。 [SGLang decode 适配器](../../../torchspec/inference/engine/sgl_engine_decode.py)

SGLang Dockerfile 的构建断言只检查 `SpecTrainingInfo` 可导入和两个参数存在。`tests/test_sgl_engine_decode.py` 通过替身测试 completion 过滤、最小长度和批位置。相应的 SGLang 集成脚本才涉及模型、引擎与数据传输环境。 [SGLang 镜像构建](../../../docker/sglang/v0.5.14/Dockerfile)、[decode 单元测试](../../../tests/test_sgl_engine_decode.py)、[SGLang 集成脚本](../../../tests/test_sglang_engine_integration.py)

<a id="trtllm"></a>
## TensorRT-LLM v1.3.0rc18 的 SaveHiddenStates 发布

[`trtllm.patch`](../../../patches/trtllm/v1.3.0rc18/trtllm.patch) 沿用 PyTorch 后端 `SaveHiddenStatesDecodingConfig` 及其捕获缓冲区。`TrtllmEngine` 传 `set(aux_ids) | {-1}`，用本地模型配置推导辅助层宽度，构造 LLM 前导出 Mooncake 参数、写入开关和副本键前缀。补丁依赖 `-1` 排在捕获缓冲区特征轴末尾。层集合会去重且没有用户列表顺序，手工改配置时，辅助层数量和每段特征的实际位置仍要与数据消费者一致。 [TrtllmEngine](../../../torchspec/inference/engine/trtllm_engine.py)

| 上游文件与原文件 hunk 起点 | 为什么改 |
|---|---|
| `tensorrt_llm/_torch/speculative/save_hidden_state.py` `1,15,45` | 导入日志及键规范化工具，由非空环境变量 `TORCHSPEC_TRTLLM_MOONCAKE` 开启重定向。启用时初始化 store 字段并跳过建输出目录。未启用时保留既有磁盘路径。 |
| 同文件 `73,83` | `process_and_save` 在开启时转 `_process_and_store_mooncake`。只由 `local_mpi_rank()==0` 处理，并在第一次尝试时建 store。之后按 `context_requests` 的原始顺序推进 token_offset、切片并逐请求 put，最后 flush。建 store 失败缓存为不可用，单次 put 抛错记录日志后继续遍历，flush 处没有同样的逐请求捕获。 |
| `tensorrt_llm/llmapi/mpi_session.py` `174` | worker 环境过滤器扩展到 `TORCHSPEC*`、`MOONCAKE*`、`MC_*` 和 `CUDA_VISIBLE_DEVICES`，保证启动的 MPI worker 能看到发布和设备选择参数。 |
| `tensorrt_llm/llmapi/llm_args.py` `4525` | Mooncake 版已按请求拆批，所以保留配置的 `max_batch_size`。磁盘路径继续限制为 1。两个分支都关 overlap scheduler 和 CUDA graph，保留 `max_draft_len=1`。共享 capture buffer 每前向复用，发布方须在下一次覆盖前读取。 |

假设 `context_requests` 按 A（slot `3`、三个 token）、B（slot `1`、两个 token）列出，前向缓冲中是连续五行 `[A0,A1,A2,B0,B1]`。先做 `buf[0:3]` 再做 `buf[3:5]`，若按 slot 排序后使用同一 offset，B 会被错误绑定到 A 的前两行。设 `H=4,K=2`，整块视图前五行是 `[5,12]`，A 切出 `[3,12]` 后 `[:,:-4]` 即 `[3,8]` auxiliary，`[:,-4:]` 即 `[3,4]` 最终 post-norm。B 仍用相同列边界。适配器关闭 block reuse、partial reuse 和 chunked prefill，使上下文的完整 token 行在同一次前向中可得。

补丁优先从 `request.py_client_id` 构造键，字段缺失时才退用 `py_request_id`。补丁注释说明 proxy 交给客户端的请求号与 backend 内部计数器可因 JIT warmup 等分离。比如副本 rank `2`、公开 `RequestOutput.request_id=7`、内部号 `11`，适配器会找 `e2_7`。worker 用客户端号才会得同一键，用内部号会写到 `e2_11`。两端都把非 ASCII 字母、数字、`_` 或 `-` 替换成 `_`，键首是数字时加 `k`。按同一规则可以从公开号重建键，规范化后的字符串本身不一定可反推原始字符串。业务 `data_id` 在适配器中按批次位置关联，独立于这个键。

worker 在每个 context batch 后 `flush`。适配器按请求号重建描述和形状，对 store 没有读回确认。初始化失败后跳过写入或单请求 put 失败后继续处理的路径仍可能让上层收到形式正确的键，因此实际可读性要看消费者按 `_hs`、`_ids` 和可选 `_lhs` 获取的结果。`TORCHSPEC_TRTLLM_STORE_LAST_HIDDEN=0` 时只发布前两项。消费者根据描述读完数据并删除对应对象。这个补丁没有配套的 TensorRT-LLM 上游测试文件，读补丁和适配器能核对键、切片和完成约定，实际捕获精度及运行时 MPI 调度依赖固定镜像。 [TensorRT-LLM 镜像构建](../../../docker/trtllm/v1.3.0rc18/Dockerfile)、[Eagle store](../../../torchspec/transfer/mooncake/eagle_store.py)、[训练取数](../../../torchspec/training/data_fetcher.py)

<a id="fa4"></a>
## FA4 的 CUTLASS DSL 导入兼容

[`flash_attention.patch`](../../../patches/custom/flash_attention.patch) 只有一个新文件 hunk，目标路径为 `nvidia_cutlass_dsl/python_packages/cutlass/utils/ampere_helpers.py`。补丁头写到 CUTLASS DSL 4.4.2 移除了 `ampere_helpers`，FA4 beta7 仍导入 `SMEM_CAPACITY['sm80']`。补丁创建数据表，使 FA4 能读到所需共享内存容量。`sm80` 是 `(164-1)*1024=166912` 字节，`sm86` 和 `sm89` 都是 `101376` 字节。这里修的是 FA4 依赖的子模块缺失，[vLLM v0.22.1 的 rotary hunk](#rotary)绕过的是 vLLM 所期待的另一套 FlashAttention 子模块缺失。

TorchSpec 的草稿模型入口 `llama3_eagle.py` 也包含进程内兼容路径。在发现 `cutlass.utils` 且找不到其 `ampere_helpers` 时，将有相同常量的临时模块放进 `sys.modules`，然后继续导入 `flash_attn.cute`。两种办法提供同一个常量，外部补丁提供磁盘模块，Python 路径提供当前进程内可导入的模块。这个 hunk 无特征捕获、请求号或远端对象。`test_flash_attn_fwd_compat.py` 检查包装器能接收额外返回项，`test_fa4.py` 在具备条件时对照 attention 前向与梯度，两者的断言都没有专门覆盖这个依赖版本组合的导入。 [草稿模型导入入口](../../../torchspec/models/draft/llama3_eagle.py)、[包装器测试](../../../tests/test_flash_attn_fwd_compat.py)、[FA4 对照测试](../../../tests/test_fa4.py)
