# 逐配置阅读目录：先选任务，再核对数字

本页覆盖 configs 中全部29份YAML、13份JSON，以及 torchspec/config 中3份内置草稿JSON。YAML是作业/数据/资源配置，JSON是草稿几何；JSON保持合法格式，解释放在这里而不插入非法注释。每个链接对应当前文件，不表示已在其命名硬件上实测。

先读[配置机制](configuration-walkthrough.md)，再读[模型路由](model-routing-walkthrough.md)。本页列出的完整窗口样本数按非USP、非提前结束、没有CLI覆盖推导；实际是否更新还需看[训练步骤](training-step-walkthrough.md)。

## 1. 三组经常被误当同一参数的数字

- **训练副本/累积**：普通路径DP=训练节点数×每节点卡数，完整窗口样本数=DP×micro_batch×accumulation。它不是教师一次处理的请求数。
- **教师TP/PP/副本**：一个 vLLM 副本使用 TP×PP 张卡。以总共 32 张教师卡、每副本 16 张为例，得到两个副本。PP=2 时，每副本 TP=8。单节点由 `inference_num_gpus_per_engine` 决定副本卡数。跨节点的 vLLM 与 SGLang 工厂用 `nnodes × inference_num_gpus_per_node`，每个副本只有一个 head 接收请求。当前 SGLang 适配器要求 PP=1，并用配置的 `sglang.tp_size` 核对推导值。vLLM 直接从资源规模和 PP 推导 TP。 [引擎工厂](../../../torchspec/inference/factory.py)、[vLLM 拓扑解析](../../../torchspec/inference/engine/vllm_engine.py)
- **block/层数/深度**：DFlash的block_size表示块槽数，num_anchors表示采样块预算；采集层数决定输入特征宽度。EAGLE的ttt_length则是训练展开深度，不能靠同一个整数互换语义。

YAML 的 `???` 表示 OmegaConf 缺失值，`??` 则是普通字符串。文件中的值先合入 schema，再由命令行 dotlist 覆盖。数据和草稿配置路径如何解析见[配置加载](../../../torchspec/config/train_config.py)。

## 2. YAML逐文件导读

### ci/vllm_qwen3_8_27b_dflash2_2gpu_smoke.yaml

[打开配置](../../../configs/ci/vllm_qwen3_8_27b_dflash2_2gpu_smoke.yaml)。CI 运行 block=8、五层采集的 DFlash2。启动脚本先确认 `DFlash2Trainer` 路由，再单独启动训练，检查日志中的优化器步号连续且损失有限、为正。 [CI 入口](../../../tools/ci/run_2gpu_training_smoke.sh)

- 教师：`Qwen/Qwen3.8-27B`；引擎选择：`vllm`。
- 训练：1×1 rank，microbatch=1，累积=1，完整窗口=1条；最大序列长度 `16384`。
- 教师资源：总卡数 `1`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[configs/ci/qwen3_8_27b_dflash2_draft.json](../../../configs/ci/qwen3_8_27b_dflash2_draft.json)。
- 阅读重点：[DFlash2骨干与selector](draft-attention-walkthrough.md)，核对JSON层列表与YAML采集层。

### ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml

[打开配置](../../../configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml)。CI DSpark短链路，同时启用三项loss，保持末层教师输出；与Eagle smoke不能只比较同名loss绝对值。

- 教师：`Qwen/Qwen3.8-27B`；引擎选择：`vllm`。
- 训练：1×1 rank，microbatch=1，累积=1，完整窗口=1条；最大序列长度 `16384`。
- 教师资源：总卡数 `1`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[configs/ci/qwen3_8_27b_dspark_draft.json](../../../configs/ci/qwen3_8_27b_dspark_draft.json)。
- 阅读重点：[DSpark目标](dspark-walkthrough.md)，尤其末层特征是L1/confidence标签来源。

### ci/vllm_qwen3_8_27b_eagle3_2gpu_smoke.yaml

[打开配置](../../../configs/ci/vllm_qwen3_8_27b_eagle3_2gpu_smoke.yaml)。CI 用一张教师卡和一张训练卡，在固定数据顺序下验证短链路。`save_interval=0` 关掉周期保存，`save_per_epoch=false` 关掉 epoch 保存，`output_dir` 为空使训练收尾也没有 checkpoint 目录。 [训练循环](../../../torchspec/controller/loop.py)、[CI 入口](../../../tools/ci/run_2gpu_training_smoke.sh)

- 教师：`Qwen/Qwen3.8-27B`；引擎选择：`vllm`。
- 训练：1×1 rank，microbatch=1，累积=1，完整窗口=1条；最大序列长度 `16384`。
- 教师资源：总卡数 `1`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[configs/ci/qwen3_8_27b_eagle3_draft.json](../../../configs/ci/qwen3_8_27b_eagle3_draft.json)。

### ci/vllm_qwen3_8_27b_eagle3_pp_convergence.yaml

[打开配置](../../../configs/ci/vllm_qwen3_8_27b_eagle3_pp_convergence.yaml)。CI 对照底稿将 `num_train_steps` 与 `lr_total_steps` 都设为 4。脚本分别覆盖成 TP2×PP1 和 TP1×PP2，要求相应步的 loss 相对差在阈值内，默认阈值为 0.01。 [CI 入口](../../../tools/ci/run_2gpu_training_smoke.sh)、[轨迹比较](../../../tools/ci/compare_eagle3_convergence.py)

- 教师：`Qwen/Qwen3.8-27B`；引擎选择：`vllm`。
- 训练：1×2 rank，microbatch=1，累积=1，完整窗口=2条；最大序列长度 `16384`。
- 教师资源：总卡数 `2`，每引擎 `2`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[configs/ci/qwen3_8_27b_eagle3_draft.json](../../../configs/ci/qwen3_8_27b_eagle3_draft.json)。

### default.yaml

[打开配置](../../../configs/default.yaml)。该模板给出 `model.target_model_backend=sglang` 和 SGLang 子段。配置合并后实际引擎仍从 `InferenceConfig.inference_engine_type` 得到默认 `hf`。目标模型、数据和输出目录保留 `???`。 [引擎 schema](../../../torchspec/config/inference_config.py)、[引擎工厂](../../../torchspec/inference/factory.py)

- 教师路径 `???`，引擎 `hf`（继承 schema 默认值）。
- 教师资源：总卡数 `未写`，每引擎 `未写`；这是配置声明，不替代工厂的拓扑校验。

### dflash_qwen3_8b_repro.yaml

[打开配置](../../../configs/dflash_qwen3_8b_repro.yaml)。DFlash复现实验参数：3卡REPLICATE训练、1卡教师、累积2；文件名不意味着换硬件/数据后复现了原报告数值。

- 教师：`Qwen/Qwen3-8B`；引擎选择：`sgl`。
- 训练：1×3 rank，microbatch=1，累积=2，完整窗口=6条；最大序列长度 `2048`。
- 教师资源：总卡数 `1`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[torchspec/config/dflash_draft_config.json](../../../torchspec/config/dflash_draft_config.json)。
- 阅读重点：[块位置演算](model-walkthrough.md)，首槽、块内可见性与有效目标分母。

### hf_qwen3_8b.yaml

[打开配置](../../../configs/hf_qwen3_8b.yaml)。HF教师基线；inference_batch_size=4仍由HFRunner逐样本前向，不意味着四条变长输入被pad为一个教师batch。

- 教师：`Qwen/Qwen3-8B`；引擎选择：`hf`。
- 训练：1×2 rank，microbatch=2，累积=1，完整窗口=4条；最大序列长度 `2048`。
- 教师资源：总卡数 `1`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。

### sglang_kimi_k25_2node.yaml

[打开配置](../../../configs/sglang_kimi_k25_2node.yaml)。8 张训练卡加单节点 TP8 教师。启用多模态与 `defer_tokenization`，数据预处理先格式化对话，引擎给出媒体展开后的最终 token，训练端再计算监督 mask。RDMA 设备名单随节点环境变化。 [数据处理](../../../torchspec/data/dataset.py)

- 教师：`moonshotai/Kimi-K2.5`；引擎选择：`sgl`。
- 训练：1×8 rank，microbatch=1，累积=1，完整窗口=8条；最大序列长度 `20000`。
- 教师资源：总卡数 `8`，每引擎 `8`；这是配置声明，不替代工厂的拓扑校验。

### sglang_kimi_k25_3node.yaml

[打开配置](../../../configs/sglang_kimi_k25_3node.yaml)。8 张训练卡加一份跨两节点的 TP16 教师。工厂给两个节点各建一个引擎 actor，只有首节点接请求。`train_data_path=???` 待填。 [引擎工厂](../../../torchspec/inference/factory.py)

- 教师：`moonshotai/Kimi-K2.5`；引擎选择：`sgl`。
- 训练：1×8 rank，microbatch=1，累积=1，完整窗口=8条；最大序列长度 `20000`。
- 教师资源：总卡数 `16`，每引擎 `16`；这是配置声明，不替代工厂的拓扑校验。

### sglang_minimax_m25_5node.yaml

[打开配置](../../../configs/sglang_minimax_m25_5node.yaml)。16卡训练加24卡推理，每教师TP4得到6副本；数据占位与长序列的内存/网卡设置需结合机器核对。

- 教师：`MiniMaxAI/MiniMax-M2.5`；引擎选择：`sgl`。
- 训练：2×8 rank，microbatch=1，累积=1，完整窗口=16条；最大序列长度 `120000`。
- 教师资源：总卡数 `24`，每引擎 `4`；这是配置声明，不替代工厂的拓扑校验。

### sglang_qwen36_35b_dflash.yaml

[打开配置](../../../configs/sglang_qwen36_35b_dflash.yaml)。Qwen3.6目标配8层特征的DFlash方案；当前引用的dflash_draft_config_qwen36_35b.json未随仓库提供，不能原样运行。

- 教师：`qwen/Qwen3.6-35B-A3B-FP8`；引擎选择：`sgl`。
- 训练：1×6 rank，microbatch=1，累积=2，完整窗口=12条；最大序列长度 `2048`。
- 教师资源：总卡数 `2`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：`torchspec/config/dflash_draft_config_qwen36_35b.json`（当前仓库缺失）。
- 阅读重点：[块位置演算](model-walkthrough.md)，首槽、块内可见性与有效目标分母。

### sglang_qwen3_8b.yaml

[打开配置](../../../configs/sglang_qwen3_8b.yaml)。直接使用这份 YAML 是单卡 SGLang 教师。通用启动脚本默认覆盖成两张教师卡、每副本两卡和 TP=2，末尾 CLI 覆盖仍可改变这些值。 [单节点启动脚本](../../../examples/qwen3-8b-single-node/run.sh)

- 教师：`Qwen/Qwen3-8B`；引擎选择：`sgl`。
- 训练：1×2 rank，microbatch=1，累积=1，完整窗口=2条；最大序列长度 `16384`。
- 教师资源：总卡数 `1`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。

### sglang_qwen3_8b_dflash.yaml

[打开配置](../../../configs/sglang_qwen3_8b_dflash.yaml)。DFlash块预测训练，block=16、5个辅助层，关闭末层传输；硬标签CE不要求每个位置搬教师全词表分布。

- 教师：`Qwen/Qwen3-8B`；引擎选择：`sgl`。
- 训练：1×4 rank，microbatch=1，累积=2，完整窗口=8条；最大序列长度 `2048`。
- 教师资源：总卡数 `4`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[torchspec/config/dflash_draft_config.json](../../../torchspec/config/dflash_draft_config.json)。
- 阅读重点：[块位置演算](model-walkthrough.md)，首槽、块内可见性与有效目标分母。

### sglang_qwen3_8b_dflash2.yaml

[打开配置](../../../configs/sglang_qwen3_8b_dflash2.yaml)。DFlash2 使用 block=8 和 selector 监督。入口要求训练 block 等于草稿 JSON 的 block，`dflash_num_target_layers` 等于层列表长度。`inference.aux_hidden_states_layers` 如显式提供，值和顺序也必须与 JSON 层列表一致，省略时用列表派生。 [训练入口](../../../torchspec/train_entry.py)

- 教师：`Qwen/Qwen3-8B`；引擎选择：`sgl`。
- 训练：1×4 rank，microbatch=1，累积=2，完整窗口=8条；最大序列长度 `2048`。
- 教师资源：总卡数 `4`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[torchspec/config/dflash2_draft_config.json](../../../torchspec/config/dflash2_draft_config.json)。
- 阅读重点：[DFlash2骨干与selector](draft-attention-walkthrough.md)，核对JSON层列表与YAML采集层。

### sglang_qwen3_8b_dspark.yaml

[打开配置](../../../configs/sglang_qwen3_8b_dspark.yaml)。DSpark共享DFlash供料但预测槽从0开始；CE/L1/confidence同时启用，所以需要末层教师特征。

- 教师：`Qwen/Qwen3-8B`；引擎选择：`sgl`。
- 训练：1×4 rank，microbatch=1，累积=2，完整窗口=8条；最大序列长度 `2048`。
- 教师资源：总卡数 `4`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[torchspec/config/dspark_draft_config.json](../../../torchspec/config/dspark_draft_config.json)。
- 阅读重点：[DSpark目标](dspark-walkthrough.md)，尤其末层特征是L1/confidence标签来源。

### sglang_qwen3_8b_mla_draft.yaml

[打开配置](../../../configs/sglang_qwen3_8b_mla_draft.yaml)。教师仍是Qwen，草稿改用MLA；目标模型结构与草稿attention架构不必相同，特征/词表契约仍需匹配。

- 教师：`Qwen/Qwen3-8B`；引擎选择：`sgl`。
- 训练：1×2 rank，microbatch=1，累积=1，完整窗口=2条；最大序列长度 `16384`。
- 教师资源：总卡数 `1`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[configs/draft_models/qwen3_8b_eagle3_mla.json](../../../configs/draft_models/qwen3_8b_eagle3_mla.json)。

### tokenspeed_qwen3_8b.yaml

[打开配置](../../../configs/tokenspeed_qwen3_8b.yaml)。`torchspec.offline.generate` 用本配置将 TokenSpeed 教师特征落盘，物化入口只分配推理 GPU。当前适配器处理单节点文本 prefill，要求 `store_last_hidden_states=true`。`model_download_dir` 指向机器本地模型目录。 [物化入口](../../../torchspec/offline/generate.py)、[TokenSpeed 适配器](../../../torchspec/inference/engine/tokenspeed_engine.py)

- 教师：`Qwen/Qwen3-8B`；引擎选择：`tokenspeed`。
- 训练：1×1 rank，microbatch=1，累积=1，若走训练入口，完整窗口=1条；最大序列长度 `2048`。
- 教师资源：总卡数 `1`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。

### train_with_decode/sglang_kimi_k25_nvfp4.yaml

[打开配置](../../../configs/train_with_decode/sglang_kimi_k25_nvfp4.yaml)。SGLang 在 TP4 教师副本上同时加载 NVFP4 目标模型和服务草稿，另一组两卡训练草稿。`weight_sync_interval=10` 按已完成的优化器步触发服务权重同步。 [生成适配器](../../../torchspec/inference/engine/sgl_engine_decode.py)、[同步条件](../../../torchspec/controller/loop.py)

- 教师：`nvidia/Kimi-K2.5-NVFP4`；引擎选择：`sgl`。
- 训练：1×2 rank，microbatch=2，累积=1，完整窗口=4条；最大序列长度 `8192`。
- 教师资源：总卡数 `4`，每引擎 `4`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[configs/draft_models/kimi_k25_eagle3.json](../../../configs/draft_models/kimi_k25_eagle3.json)。
- 阅读重点：[prefill/decode差异](teacher-inference-walkthrough.md)，completion计数与服务草稿更新。

### train_with_decode/sglang_qwen3_8b.yaml

[打开配置](../../../configs/train_with_decode/sglang_qwen3_8b.yaml)。SGLang 在线生成 completion，`weight_sync_interval=15` 按已完成的优化器步触发服务草稿同步。生成侧 `speculative_num_steps=5` 与训练侧 `ttt_length=5` 分别由 SGLang 和草稿训练器读取。 [生成适配器](../../../torchspec/inference/engine/sgl_engine_decode.py)、[同步条件](../../../torchspec/controller/loop.py)

- 教师：`Qwen/Qwen3-8B`；引擎选择：`sgl`。
- 训练：1×2 rank，microbatch=2，累积=1，完整窗口=4条；最大序列长度 `2048`。
- 教师资源：总卡数 `1`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。
- 阅读重点：[prefill/decode差异](teacher-inference-walkthrough.md)，completion计数与服务草稿更新。

### trtllm_qwen3_8b.yaml

[打开配置](../../../configs/trtllm_qwen3_8b.yaml)。TensorRT-LLM 用 `SaveHiddenStates` 补丁为训练供料。直接使用这份 YAML 是单卡 TP1，通用单节点启动脚本会覆盖为一份双卡 TP2 教师。`inference_first` 指在 placement 的稳定 GPU 顺序里为推理先分配卡。 [单节点启动脚本](../../../examples/qwen3-8b-single-node/run.sh)、[资源放置](../../../torchspec/ray/placement_group.py)、[TRT-LLM 适配器](../../../torchspec/inference/engine/trtllm_engine.py)

- 教师：`Qwen/Qwen3-8B`；引擎选择：`trtllm`。
- 训练：1×2 rank，microbatch=1，累积=1，完整窗口=2条；最大序列长度 `16384`。
- 教师资源：总卡数 `1`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。

### trtllm_qwen3_8b_dflash.yaml

[打开配置](../../../configs/trtllm_qwen3_8b_dflash.yaml)。TRT教师配DFlash，4个单卡教师与4卡训练；KV缓存显存比例不等于训练显存预算。

- 教师：`Qwen/Qwen3-8B`；引擎选择：`trtllm`。
- 训练：1×4 rank，microbatch=1，累积=2，完整窗口=8条；最大序列长度 `2048`。
- 教师资源：总卡数 `4`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[torchspec/config/dflash_draft_config.json](../../../torchspec/config/dflash_draft_config.json)。
- 阅读重点：[块位置演算](model-walkthrough.md)，首槽、块内可见性与有效目标分母。

### vllm_kimi_k3_dflash2_mla_swa_gb300.yaml

[打开配置](../../../configs/vllm_kimi_k3_dflash2_mla_swa_gb300.yaml)。K3 六层 MLA 草稿，前五层使用滑窗，第六层为全注意力。训练 block=8，开启 selector。`custom` 放置需要训练与推理节点约束，当前还包含网卡和日志配置占位。16 张教师卡组成两份 TP8×PP1 副本，每份跨两个节点。

- 教师：`???`；引擎选择：`vllm`。
- 训练：2×4 rank，microbatch=1，累积=8，完整窗口=64条；最大序列长度 `24000`。
- 教师资源：总卡数 `16`，每引擎 `8`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[configs/draft_models/kimi_k3_dflash2_mla_swa.json](../../../configs/draft_models/kimi_k3_dflash2_mla_swa.json)。
- 阅读重点：[DFlash2骨干与selector](draft-attention-walkthrough.md)，核对JSON层列表与YAML采集层。

### vllm_kimi_k3_dspark_stage1.yaml

[打开配置](../../../configs/vllm_kimi_k3_dspark_stage1.yaml)。K3 DSpark五层辅助特征、CE/L1/confidence目标；每教师16卡分为TP8×PP2，累积16提高完整更新窗口样本数。

- 教师：`???`；引擎选择：`vllm`。
- 训练：2×4 rank，microbatch=1，累积=16，完整窗口=128条；最大序列长度 `32768`。
- 教师资源：总卡数 `32`，每引擎 `16`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[configs/draft_models/kimi_k3_dspark_mla.json](../../../configs/draft_models/kimi_k3_dspark_mla.json)。
- 阅读重点：[DSpark目标](dspark-walkthrough.md)，尤其末层特征是L1/confidence标签来源。

### vllm_kimi_k3_eagle3.yaml

[打开配置](../../../configs/vllm_kimi_k3_eagle3.yaml)。K3 MLA 草稿可加载已有 serving-format 草稿权重继续训练，从零训练则把 `initial_draft_model_path` 设为 `null`。数据和目标模型路径需替换占位，禁用评估可把 `eval_data_path` 设为 `null`。教师 AttnRes 捕获方式见[补丁导读](patches-walkthrough.md#k3)。

- 教师：`???`；引擎选择：`vllm`。
- 训练：2×4 rank，microbatch=1，累积=1，完整窗口=8条；最大序列长度 `46000`。
- 教师资源：总卡数 `32`，每引擎 `16`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[configs/draft_models/kimi_k3_eagle3_mla.json](../../../configs/draft_models/kimi_k3_eagle3_mla.json)。

### vllm_qwen3_5_35b.yaml

[打开配置](../../../configs/vllm_qwen3_5_35b.yaml)。Qwen3.5显式给embedding/head/norm键；数据路径写??而非OmegaConf的???，不会自动成为缺失值哨兵。

- 教师：`Qwen/Qwen3.5-35B-A3B`；引擎选择：`vllm`。
- 训练：1×2 rank，microbatch=1，累积=1，完整窗口=2条；最大序列长度 `65536`。
- 教师资源：总卡数 `2`，每引擎 `1`；这是配置声明，不替代工厂的拓扑校验。

### vllm_qwen3_8b.yaml

[打开配置](../../../configs/vllm_qwen3_8b.yaml)。两卡TP教师基线；last hidden默认按pre-norm处理，辅助层捕获通过vLLM connector发布。

- 教师：`Qwen/Qwen3-8B`；引擎选择：`vllm`。
- 训练：1×2 rank，microbatch=1，累积=1，完整窗口=2条；最大序列长度 `16384`。
- 教师资源：总卡数 `2`，每引擎 `2`；这是配置声明，不替代工厂的拓扑校验。

### vllm_qwen3_8b_anchored.yaml

[打开配置](../../../configs/vllm_qwen3_8b_anchored.yaml)。MLA草稿配512个训练anchor；anchor数量是训练采样预算，不是在线一次接受512个token。

- 教师：`Qwen/Qwen3-8B`；引擎选择：`vllm`。
- 训练：1×2 rank，microbatch=1，累积=1，完整窗口=2条；最大序列长度 `16384`。
- 教师资源：总卡数 `2`，每引擎 `2`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[configs/draft_models/qwen3_8b_eagle3_mla.json](../../../configs/draft_models/qwen3_8b_eagle3_mla.json)。

### vllm_qwen3_8b_dflash.yaml

[打开配置](../../../configs/vllm_qwen3_8b_dflash.yaml)。教师换成 TP2 vLLM，DFlash 默认损失仍使用硬标签。该 YAML 给出 `store_last_hidden_states=false`，但当前 `VllmEngine` 仍会追加最终 pre-norm 捕获槽，connector 将其作为清单的一层发布。SGLang 和 TRT-LLM 适配器会按同名开关省掉末层写入。 [vLLM 捕获入口](../../../torchspec/inference/engine/vllm_engine.py)、[逐层发布](../../../torchspec/inference/engine/mooncake_hidden_states_connector.py)

- 教师：`Qwen/Qwen3-8B`；引擎选择：`vllm`。
- 训练：1×2 rank，microbatch=1，累积=2，完整窗口=4条；最大序列长度 `2048`。
- 教师资源：总卡数 `2`，每引擎 `2`；这是配置声明，不替代工厂的拓扑校验。
- 草稿结构：[torchspec/config/dflash_draft_config.json](../../../torchspec/config/dflash_draft_config.json)。
- 阅读重点：[块位置演算](model-walkthrough.md)，首槽、块内可见性与有效目标分母。

### vllm_qwen3_8b_pp2.yaml

[打开配置](../../../configs/vllm_qwen3_8b_pp2.yaml)。一份两卡教师用 PP=2，实际 TP=每副本卡数/PP=1。当前架构须能在各阶段返回辅助层，适配器在启动时核对架构。 [vLLM 适配器](../../../torchspec/inference/engine/vllm_engine.py)

- 教师：`Qwen/Qwen3-8B`；引擎选择：`vllm`。
- 训练：1×2 rank，microbatch=1，累积=1，完整窗口=2条；最大序列长度 `16384`。
- 教师资源：总卡数 `2`，每引擎 `2`；这是配置声明，不替代工厂的拓扑校验。

## 3. 草稿JSON逐文件导读

先写出残差宽度H、Q/KV头数、每头维度、目标词表V与草稿词表Vd。Q投影总宽度不一定等于H；例如24×256=6144而残差H=5120完全可能由显式head_dim表达。裁剪Vd需要配套d2t/t2d，不能只缩head矩阵。

### configs/ci/qwen3_8_27b_dflash2_draft.json

[打开JSON](../../../configs/ci/qwen3_8_27b_dflash2_draft.json)：architecture=`DFlash2DraftModel`，残差H=5120，Q头=40，KV头=8，层数=5，V=248320，Vd=248320。

显式head_dim=128，Q投影宽度=5120；GQA每组共享5个Q头。不要直接按H/Q猜每头宽度。
明确采集层为 `[3, 15, 31, 47, 59]`，共5层；顺序决定拼接特征轴，不应仅检查列表长度。
DFlash2块大小=8、卷积核=2、卷积分组宽度=16、selector rank=256、top-k=16。这些控制不同子模块，不能都理解成注意力头数。
层类型顺序 `['full_attention', 'full_attention', 'full_attention', 'full_attention', 'full_attention']`；滑窗约束与block可见性需共同阅读，`is_causal=false`不表示可以跨任意训练块读取未来答案。

### configs/ci/qwen3_8_27b_dspark_draft.json

[打开JSON](../../../configs/ci/qwen3_8_27b_dspark_draft.json)：architecture=`Qwen3DSparkModel`，残差H=5120，Q头=40，KV头=8，层数=5，V=248320，Vd=248320。

显式head_dim=128，Q投影宽度=5120；GQA每组共享5个Q头。不要直接按H/Q猜每头宽度。
Markov秩=256，confidence开关=True；前驱embedding与投影约需2×V×R参数，输出偏置加在logits上。见[DSpark](dspark-walkthrough.md)。
明确采集层为 `[3, 15, 31, 47, 59]`，共5层；顺序决定拼接特征轴，不应仅检查列表长度。

### configs/ci/qwen3_8_27b_eagle3_draft.json

[打开JSON](../../../configs/ci/qwen3_8_27b_eagle3_draft.json)：architecture=`LlamaForCausalLMEagle3`，残差H=5120，Q头=40，KV头=8，层数=1，V=248320，Vd=248320。

显式head_dim=128，Q投影宽度=5120；GQA每组共享5个Q头。不要直接按H/Q猜每头宽度。

### configs/draft_models/kimi_k25_eagle3.json

[打开JSON](../../../configs/draft_models/kimi_k25_eagle3.json)：architecture=`LlamaForCausalLMEagle3`，残差H=7168，Q头=64，KV头=64，层数=1，V=163840，Vd=163840。

显式head_dim=128，Q投影宽度=8192；GQA每组共享1个Q头。不要直接按H/Q猜每头宽度。
位置配置保留本文件的 `rope_scaling`；YaRN频率与scale必须一起核对，不能只复制max_position_embeddings。

### configs/draft_models/kimi_k25_eagle3_mla.json

[打开JSON](../../../configs/draft_models/kimi_k25_eagle3_mla.json)：architecture=`Eagle3DeepseekV2ForCausalLM`，残差H=7168，Q头=64，KV头=64，层数=1，V=163840，Vd=163840。

Q低秩=1536，KV低秩=512；每头Q/K拆为nope 128+rope 64，V宽度128。训练仍展开K/V，不等于已经获得服务端压缩KV缓存的显存收益。
明确采集层为 `[1, 29, 57]`，共3层；顺序决定拼接特征轴，不应仅检查列表长度。
位置配置保留本文件的 `rope_scaling`；YaRN频率与scale必须一起核对，不能只复制max_position_embeddings。

### configs/draft_models/kimi_k3_dflash2_mla_swa.json

[打开JSON](../../../configs/draft_models/kimi_k3_dflash2_mla_swa.json)：architecture=`DFlash2DraftModel`，残差H=7168，Q头=64，KV头=64，层数=6，V=163840，Vd=163840。

Q低秩=1536，KV低秩=512；每头Q/K拆为nope 128+rope 64，V宽度128。训练仍展开K/V，不等于已经获得服务端压缩KV缓存的显存收益。
明确采集层为 `[19, 37, 54, 66, 78, 90]`，共6层；顺序决定拼接特征轴，不应仅检查列表长度。
DFlash2块大小=8、卷积核=2、卷积分组宽度=16、selector rank=256、top-k=16。这些控制不同子模块，不能都理解成注意力头数。
层类型顺序 `['sliding_attention', 'sliding_attention', 'sliding_attention', 'sliding_attention', 'sliding_attention', 'full_attention']`；滑窗约束与block可见性需共同阅读，`is_causal=false`不表示可以跨任意训练块读取未来答案。
位置配置保留本文件的 `rope_parameters`；YaRN频率与scale必须一起核对，不能只复制max_position_embeddings。

### configs/draft_models/kimi_k3_dspark_mla.json

[打开JSON](../../../configs/draft_models/kimi_k3_dspark_mla.json)：architecture=`K3DSparkModel`，残差H=7168，Q头=64，KV头=64，层数=5，V=163840，Vd=163840。

Q低秩=1536，KV低秩=512；每头Q/K拆为nope 128+rope 64，V宽度128。训练仍展开K/V，不等于已经获得服务端压缩KV缓存的显存收益。
Markov秩=256，confidence开关=True；前驱embedding与投影约需2×V×R参数，输出偏置加在logits上。见[DSpark](dspark-walkthrough.md)。
明确采集层为 `[7, 31, 47, 63, 87]`，共5层；顺序决定拼接特征轴，不应仅检查列表长度。
位置配置保留本文件的 `rope_parameters`；YaRN频率与scale必须一起核对，不能只复制max_position_embeddings。

### configs/draft_models/kimi_k3_eagle3_mla.json

[打开JSON](../../../configs/draft_models/kimi_k3_eagle3_mla.json)：architecture=`Eagle3DeepseekV2ForCausalLM`，残差H=7168，Q头=64，KV头=64，层数=1，V=163840，Vd=163840。

Q低秩=1536，KV低秩=512；每头Q/K拆为nope 128+rope 64，V宽度128。训练仍展开K/V，不等于已经获得服务端压缩KV缓存的显存收益。
明确采集层为 `[1, 45, 89]`，共3层；顺序决定拼接特征轴，不应仅检查列表长度。
位置配置保留本文件的 `rope_scaling`；YaRN频率与scale必须一起核对，不能只复制max_position_embeddings。

### configs/draft_models/minimax_m25_eagle3.json

[打开JSON](../../../configs/draft_models/minimax_m25_eagle3.json)：architecture=`LlamaForCausalLMEagle3`，残差H=3072，Q头=48，KV头=48，层数=1，V=200064，Vd=200064。

显式head_dim=128，Q投影宽度=6144；GQA每组共享1个Q头。不要直接按H/Q猜每头宽度。
`rope_scaling=null`，RoPE 底数 `rope_theta=5000000`。

### configs/draft_models/qwen3_8_27b_eagle4.json

[打开JSON](../../../configs/draft_models/qwen3_8_27b_eagle4.json)：architecture=`LlamaForCausalLMEagle4`，残差H=5120，Q头=24，KV头=4，层数=1，V=248320，Vd=248320。

显式head_dim=256，Q投影宽度=6144；GQA每组共享6个Q头。不要直接按H/Q猜每头宽度。
明确采集层为 `[3, 31, 59]`，共3层；顺序决定拼接特征轴，不应仅检查列表长度。
低秩head配置 `{'type': 'low_rank', 'rank': 128, 'num_candidates': 128}`；候选数量与秩是不同维度，权重导入和训练head路径还需读[模型测试](model-tests-walkthrough.md)。
`rope_parameters` 选 `rope_type=default`、`rope_theta=10000000`。

### configs/draft_models/qwen3_8_27b_eagle4_moe.json

[打开JSON](../../../configs/draft_models/qwen3_8_27b_eagle4_moe.json)：architecture=`LlamaForCausalLMEagle4`，残差H=5120，Q头=24，KV头=4，层数=1，V=248320，Vd=248320。

显式head_dim=256，Q投影宽度=6144；GQA每组共享6个Q头。不要直接按H/Q猜每头宽度。
明确采集层为 `[3, 31, 59]`，共3层；顺序决定拼接特征轴，不应仅检查列表长度。
本地 MoE 有 32 个 routed 专家，每 token 选 4 个。`n_shared_experts=8` 折叠为一个共享 MLP，使用合并后的中间宽度。 [MoE](moe-walkthrough.md)
低秩head配置 `{'type': 'low_rank', 'rank': 128, 'num_candidates': 128}`；候选数量与秩是不同维度，权重导入和训练head路径还需读[模型测试](model-tests-walkthrough.md)。
`rope_parameters` 选 `rope_type=default`、`rope_theta=10000000`。

### configs/draft_models/qwen3_8b_eagle3.json

[打开JSON](../../../configs/draft_models/qwen3_8b_eagle3.json)：architecture=`LlamaForCausalLMEagle3`，残差H=4096，Q头=32，KV头=8，层数=1，V=151936，Vd=32000。

显式head_dim=128，Q投影宽度=4096；GQA每组共享4个Q头。不要直接按H/Q猜每头宽度。
输出词表由151936缩为32000，输入embedding仍使用目标token ID；加载/统计映射必须与输出列一致。见[损失演算](loss-walkthrough.md)。
`rope_scaling=null`，RoPE 底数 `rope_theta=1000000`。

### configs/draft_models/qwen3_8b_eagle3_mla.json

[打开JSON](../../../configs/draft_models/qwen3_8b_eagle3_mla.json)：architecture=`Eagle3DeepseekV2ForCausalLM`，残差H=4096，Q头=32，KV头=32，层数=1，V=151936，Vd=151936。

Q低秩=1536，KV低秩=512；每头Q/K拆为nope 128+rope 64，V宽度128。训练仍展开K/V，不等于已经获得服务端压缩KV缓存的显存收益。
位置配置保留本文件的 `rope_scaling`；YaRN频率与scale必须一起核对，不能只复制max_position_embeddings。

### torchspec/config/dflash2_draft_config.json

[打开JSON](../../../torchspec/config/dflash2_draft_config.json)：architecture=`DFlash2DraftModel`，残差H=4096，Q头=32，KV头=8，层数=5，V=151936，Vd=151936。

明确采集层为 `[1, 9, 17, 25, 33]`，共5层；顺序决定拼接特征轴，不应仅检查列表长度。
DFlash2块大小=8、卷积核=2、卷积分组宽度=16、selector rank=256、top-k=16。这些控制不同子模块，不能都理解成注意力头数。
层类型顺序 `['full_attention', 'full_attention', 'full_attention', 'full_attention', 'full_attention']`；滑窗约束与block可见性需共同阅读，`is_causal=false`不表示可以跨任意训练块读取未来答案。
顶层num_target_layers=36在此类配置初始化中会根据dflash_config.target_layer_ids重设为5；不要直接把36当实际拼接层数。

### torchspec/config/dflash_draft_config.json

[打开JSON](../../../torchspec/config/dflash_draft_config.json)：architecture=`DFlashDraftModel`，残差H=4096，Q头=32，KV头=8，层数=5，V=151936，Vd=151936。

明确采集层为 `[1, 9, 17, 25, 33]`，共5层；顺序决定拼接特征轴，不应仅检查列表长度。

### torchspec/config/dspark_draft_config.json

[打开JSON](../../../torchspec/config/dspark_draft_config.json)：architecture=`Qwen3DSparkModel`，残差H=4096，Q头=32，KV头=8，层数=5，V=151936，Vd=151936。

Markov秩=256，confidence开关=True；前驱embedding与投影约需2×V×R参数，输出偏置加在logits上。见[DSpark](dspark-walkthrough.md)。
明确采集层为 `[1, 9, 17, 25, 33]`，共5层；顺序决定拼接特征轴，不应仅检查列表长度。

## 4. 从一个样例迁移时的核对顺序

先确定目标权重的embedding/head/norm键，再确认tokenizer与模板/renderer，随后选择草稿架构与层列表，最后安排GPU与buffer。不要先把卡数改到“能启动”再处理张量语义。

训练YAML不是硬件支持认证。示例中的RDMA设备名、cache目录、模型路径和WandB项目均有环境依赖；本轮保留原值并解释，不替读者启动作业或下载权重。具体脚本如何覆盖这些字段见[部署脚本](deployment-scripts-walkthrough.md)。
