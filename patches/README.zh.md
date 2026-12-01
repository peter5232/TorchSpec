# 外部补丁中文索引

这些补丁用于给指定版本的推理后端增加教师特征捕获，或修补依赖导入。需要追踪一次 `forward` 的特征怎么变成训练样本时，从[逐 hunk 导读](../docs/reading-guide/zh/patches-walkthrough.md)开始。

| 基准版本 | 补丁或应用顺序 | 改动与阅读入口 |
|---|---|---|
| vLLM `v0.22.1` | [`vllm.patch`](vllm/v0.22.1/vllm.patch) | FA4 存在但缺少 Triton rotary 模块时保留导入回退。[稳定版 rotary 导读](../docs/reading-guide/zh/patches-walkthrough.md#rotary) |
| vLLM nightly `7794b1e08bf5` | [`series`](vllm/nightly-7794b1e08bf505ff28664515ffaaeeec955ab796/series) 第 1 项 [`vllm_k3.patch`](vllm/nightly-7794b1e08bf505ff28664515ffaaeeec955ab796/vllm_k3.patch) | Kimi K3 AttnRes 捕获语义、阶段边界权重和交接时的零 delta。[Kimi K3 导读](../docs/reading-guide/zh/patches-walkthrough.md#k3) |
| 同一夜版 | `series` 第 2 项 [`vllm_pp_hidden_states.patch`](vllm/nightly-7794b1e08bf505ff28664515ffaaeeec955ab796/vllm_pp_hidden_states.patch) | 全局捕获槽分给各个流水线阶段，旧版 runner 支持只跑 prefill。[旧版 runner 导读](../docs/reading-guide/zh/patches-walkthrough.md#vllm-v1) |
| 同一夜版源码测试 | [`vllm_k3_tests.patch`](vllm/nightly-7794b1e08bf505ff28664515ffaaeeec955ab796/tests/vllm_k3_tests.patch) | 用替身检查 AttnRes 读取和交接输入。[Kimi K3 测试导读](../docs/reading-guide/zh/patches-walkthrough.md#k3-tests) |
| 同一夜版源码测试 | [`vllm_pp_hidden_states_tests.patch`](vllm/nightly-7794b1e08bf505ff28664515ffaaeeec955ab796/tests/vllm_pp_hidden_states_tests.patch) | 验证阶段局部槽、无采样分支，并保留一个曾由 runner 调用 barrier 的历史断言。[PP 测试导读](../docs/reading-guide/zh/patches-walkthrough.md#vllm-pp-tests) |
| vLLM nightly `e9d1398d9edf` | [`series`](vllm/nightly-e9d1398d9edfd90fcc1cf783805240e3effec013/series) 第 1 项 [`vllm_pp_hidden_states.patch`](vllm/nightly-e9d1398d9edfd90fcc1cf783805240e3effec013/vllm_pp_hidden_states.patch) | 将共享的模型、调度器和旧版 runner 改动移植到该基准。[两个版本对照](../docs/reading-guide/zh/patches-walkthrough.md#vllm-v1) |
| 同一夜版 | `series` 第 2 项 [`vllm_v2_pp_hidden_states.patch`](vllm/nightly-e9d1398d9edfd90fcc1cf783805240e3effec013/vllm_v2_pp_hidden_states.patch) | 新版 runner 逐阶段缓存，完成与错误同步交给 connector。[新版 runner 导读](../docs/reading-guide/zh/patches-walkthrough.md#vllm-v2) |
| SGLang `v0.5.14`，提交 `49e384ce9d` | [`sglang.patch`](sglang/v0.5.14/sglang.patch) | 训练请求 ID、全序列 prefill 捕获、Mooncake 写入与元数据回传。[SGLang 导读](../docs/reading-guide/zh/patches-walkthrough.md#sglang) |
| TensorRT-LLM `v1.3.0rc18` | [`trtllm.patch`](trtllm/v1.3.0rc18/trtllm.patch) | 按请求切出 `SaveHiddenStates` 缓冲区，用公开请求号关联 Mooncake 对象。[TensorRT-LLM 导读](../docs/reading-guide/zh/patches-walkthrough.md#trtllm) |
| `flash-attn-4` beta7 与 CUTLASS DSL `>=4.4.2` | [`flash_attention.patch`](custom/flash_attention.patch) | 为 FA4 补 `cutlass.utils.ampere_helpers.SMEM_CAPACITY`。[FA4 导读](../docs/reading-guide/zh/patches-walkthrough.md#fa4) |

两个 vLLM 夜版镜像按各自 `series` 从上到下应用运行补丁，跳过空行与注释。`7794b1e08bf5` 的两个运行补丁都改 Kimi K3 模型，PP 补丁的上下文以先应用 K3 补丁为基准。`tests/` 下的两份只面向有上游测试源码的 checkout，镜像发行包不含这棵测试目录。`e9d1398d9edf` 镜像固定基准摘要、默认选 V2 runner，并用 `--fuzz=0` 应用清单。 [7794 镜像构建](../docker/vllm/nightly-7794b1e08bf505ff28664515ffaaeeec955ab796/Dockerfile)、[e9d 镜像构建](../docker/vllm/nightly-e9d1398d9edfd90fcc1cf783805240e3effec013/Dockerfile)

SGLang 镜像对源码树执行 `git apply --3way`，本地工具按提交和版本解析补丁。vLLM `v0.22.1` 与 TensorRT-LLM 镜像则对对应的已安装包应用版本目录里的补丁。FA4 文件在 `custom/`，手工兼容方式写在补丁头部。 [SGLang 镜像构建](../docker/sglang/v0.5.14/Dockerfile)、[SGLang 本地工具](../tools/sglang_lib.sh)、[vLLM 稳定版镜像构建](../docker/vllm/v0.22.1/Dockerfile)、[TensorRT-LLM 镜像构建](../docker/trtllm/v1.3.0rc18/Dockerfile)

补丁保持上游路径、hunk 行号和上下文原样。本导读以仓库里的补丁、构建文件与 TorchSpec 源码为依据，应用效果和 GPU 数值依赖对应基准环境。
