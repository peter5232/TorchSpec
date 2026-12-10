# 工程链路：从 Python 环境到 GPU 验证与镜像发布

对于熟悉 PyTorch 训练的读者，先区分四件事：安装可导入的 Python 包、准备教师推理
所需的二进制环境、运行短训练检查、发布可复用的镜像。这里没有一个工作流把四件事
串成“测试通过后自动部署服务”的流水线。源码、镜像、模型快照有各自的版本标识；
排查一次训练失败时，要把三者一同记录。

## 1. 从哪里读起

| 入口 | 负责什么 | 不负责什么 |
| --- | --- | --- |
| [environment.yml](../../../environment.yml) | Conda 的 Python 3.12 和 uv 引导环境 | 不安装完整项目、GPU PyTorch 或教师后端 |
| [pyproject.toml](../../../pyproject.toml) | 包元数据、公共依赖、可选 extras、Ruff 配置 | 不锁定整套 CUDA/驱动/后端 ABI |
| [.pre-commit-config.yaml](../../../.pre-commit-config.yaml) | 文件、Python 与工作流的静态检查 | 不执行 GPU 训练或测收敛 |
| [docker/justfile](../../../docker/justfile) | 选择构建文件与标签，构建或推送 | 不加载模型、不启动训练 |
| [容器逐文件说明](../../../docker/README.zh.md) | 五份 Dockerfile、两份版本文件的来源与差异 | 不声称各后端补丁可以互换 |

Python 包要求 `>=3.11`，Conda 和 CPU CI 选用 3.12，Ruff 仍以 `py311` 为语法目标；
这些分别是允许的最低版本、具体测试环境、静态语法规则。`megatron` extra 带
`python_version >= '3.12'` 条件，不能因为安装包支持 3.11 就假设每个 extra 都会
在 3.11 安装同样的依赖。

`dev` 安装 pytest、Ruff 和 pre-commit；`vllm`、`trtllm` 为后端 extra；`fa` 提供
可选 FlashAttention 相关依赖；`megatron` 提供特定训练后端依赖。源码的公共依赖里
有 Ray、Mooncake、Transformers 等，但没有把 PyTorch 列为直接依赖。CPU 工作流
因此先装 CPU torch，再装 `.[dev]`；容器则利用基础镜像提供的 GPU 栈。把 CPU
工作流的安装命令拿到 GPU 节点直接用，不会自动得到正确的 CUDA PyTorch。

## 2. 构建输入如何变成可运行环境

以新版 vLLM nightly 为例，构建期调用顺序是：

1. [Dockerfile](../../../docker/vllm/nightly-e9d1398d9edfd90fcc1cf783805240e3effec013/Dockerfile)
   用 tag 和 digest 选择基础镜像，设置 `VLLM_USE_V2_MODEL_RUNNER=1`。
2. 把对应 [series](../../../patches/vllm/nightly-e9d1398d9edfd90fcc1cf783805240e3effec013/series)
   与补丁复制进去，对已安装的 vLLM 按顺序应用，再对指定文件执行 `compileall`。
3. `COPY . /root/torchspec` 后 editable 安装当前源码；不选择 `[fa]`，避免该镜像内
   TVM FFI 版本约束冲突。
4. 最后重新安装 CUDA 13 Mooncake 变体，并通过 `ldd` 检查 master 二进制链接的
   CUDA runtime。最终工作目录是 `/root/torchspec`。

这里没有训练循环，更没有执行 `loss.backward()`。补丁是为了让教师侧能够把所需
中间层隐藏状态经 PP stage 汇总并交给传输链；PyTorch 训练侧消费它们之后才计算
草稿 loss。即使补丁语法编译成功，张量是否按请求、层与 token 对齐仍需真实运行验证。

版本兼容策略必须逐文件读：

- [SGLang v0.5.14](../../../docker/sglang/v0.5.14/Dockerfile) 用源码上的
  `git apply --3way`，随后重新安装 SGLang，并检查补丁增加的接口。
- [TensorRT-LLM v1.3.0rc18](../../../docker/trtllm/v1.3.0rc18/Dockerfile) 对固定
  `dist-packages` 目录应用补丁，避免构建时 import 导致加载不存在的 GPU 驱动。
- [vLLM v0.22.1](../../../docker/vllm/v0.22.1/Dockerfile) 安装 `[fa]` 并保留基础
  镜像 Mooncake；它是 release 工作流选择的版本。
- [vLLM 7794 nightly](../../../docker/vllm/nightly-7794b1e08bf505ff28664515ffaaeeec955ab796/Dockerfile)
  不装 `[fa]`，沿用基础 Mooncake；补丁顺序由自己的 series 决定。
- [vLLM e9d1398 nightly](../../../docker/vllm/nightly-e9d1398d9edfd90fcc1cf783805240e3effec013/Dockerfile)
  也不装 `[fa]`，但最后替换 Mooncake，不能照抄旧 nightly 的保留策略。

五份文件都是单阶段镜像扩展。CPU 架构、CUDA runtime、glibc、PyTorch 与第三方
扩展 ABI 都可能影响同一个 wheel 能否加载，版本号满足 Python 依赖下限不代表
二进制必然兼容。这里的说明只描述仓库记录的选择，不代替各平台的实际验证。

## 3. 版本号、commit 与标签不是一回事

| 标识 | 消费者 | 应怎样理解 |
| --- | --- | --- |
| [根 version.txt](../../../version.txt) | setuptools dynamic version | Python 包版本 |
| [docker/version.txt](../../../docker/version.txt) | just 配方 | 未指定 IMAGE_TAG 时的镜像标签前缀，当前为 `0.1.0` |
| [SGLANG_COMMIT](../../../docker/sglang/v0.5.14/SGLANG_COMMIT) | `tools/sglang_lib.sh` 及本地安装/补丁脚本 | 记录 `49e384ce9d304648e9959666ecb8ce8cd98d0deb`，本地脚本用作源码基线；Dockerfile 并不读取或 checkout 此值 |
| Dockerfile 路径中的后端版本 | just 或 workflow 的 file 选择 | 选择具体配方与补丁目录 |
| `FROM ...@sha256:...` | Docker | 固定基础镜像内容，不固定后续 apt/pip 下载结果 |
| `TORCHSPEC_SOURCE_REV` 与 OCI LABEL | 镜像元数据 | 标记构建来源，不负责下载或切换源码 |
| GPU CI 模型 revision | 模型缓存与运行脚本 | 固定教师权重快照，与 TorchSpec commit 独立 |

`just build` 的默认后端是 SGLang，默认镜像仓库是
`ghcr.io/torchspec-project/torchspec`；release 工作流显式改用
`lightseekorg/torchspec` 与 vLLM。选择后端不自动给标签加后缀，具体命令及工作目录
见[容器构建入口](../../../docker/README.zh.md#构建入口与路径)。两份纯文本版本文件
保持原字节，不向机器消费的内容附加中文注释。

## 4. 六个工作流的分工

| 文件 | 触发入口 | 产物或结论 |
| --- | --- | --- |
| [lint.yml](../../../.github/workflows/lint.yml) | main push、目标 main 的 PR | 整仓静态 hook 结果 |
| [tests.yml](../../../.github/workflows/tests.yml) | `run-tests` 标签事件或手动 PR 编号，再验 admin/write | CPU pytest HTML/JUnit、`cpu-tests` 提交状态 |
| [gpu-integration.yml](../../../.github/workflows/gpu-integration.yml) | `run-gpu-tests` 标签或手动 PR 编号，再验 admin/write | 两卡标准短训练、四卡 TP/PP 对比，各自状态与产物 |
| [gpu-nightly.yml](../../../.github/workflows/gpu-nightly.yml) | 每天 UTC 09:00 或手动 | 与 GPU PR 流程相同的两类任务；定时运行前过滤近 24 小时相关路径变更 |
| [docker-nightly.yml](../../../.github/workflows/docker-nightly.yml) | 仅手动 | amd64/arm64 digest 与多架构镜像标签 |
| [docker-release.yml](../../../.github/workflows/docker-release.yml) | release published | 带 release tag 与 `-vllm-v0.22.1` 后缀的镜像 |

Lint 的命令是 `SKIP=no-commit-to-branch pre-commit run --all-files --show-diff-on-failure`，
只跳过 CI 场景下的本地保护分支检查。Ruff 的 `--fix` 与 formatter 会改文件；patches
只从空白修整的两个 hook 排除，并不是跳过整个 pre-commit。actionlint 补充 GitHub
表达式与工作流规则检查；一般 YAML 解析成功无法替代它。

CPU pytest 明确忽略需要 CUDA 驱动、真实后端或 GPU 操作的测试。
`test_placement_group.py` 因导入时改变模块状态而在独立进程运行。CPU 层通过意味着
所选 CPU 测试通过，不能推导出所有被忽略的路径都已在某次 GPU 作业中逐项验证。

## 5. PR 的源码身份与回写身份

CPU/GPU 按需工作流都先取得 PR 当前 head SHA，再解析 PR merge ref，并验证 merge
commit 的 parent 包含该 head。若取到的 merge commit 不含已记录的 head，流程失败并
要求重跑；校验不保证跟随随后发生的 PR 更新。真正执行的是已记录的 merge SHA，
验证“与基线合并后的代码”；提交状态则
写到 head SHA，让 PR 界面显示对应 head 的验证结果。

`pull_request_target` 只是入口，标签可能由权限更低的用户添加，因此 authorize
显式验证事件操作者具有 `admin` 或 `write` 权限。训练 job 与状态回写 job 分开；
报告 job 不需要执行 PR 源码。GPU job 另将可信工作流版本放进 `trusted`，待测 merge
代码放进 `source`，由前者的调度脚本提交后者。报告结束后移除标签，再添加标签可
再次触发；手动入口不做此移除。

## 6. GPU 验证如何真正到达训练循环

具体调用链是：

```text
GPU workflow
  → trusted/tools/ci/dispatch_slurm.sh SOURCE_DIR REPORT_DIR
  → trusted/tools/ci/gpu_2gpu.sbatch
  → srun + 预先准备的 sqsh 容器
  → /workspace/tools/ci/run_2gpu_training_smoke.sh
  → python3 -m torchspec.train_entry --config ... + dotlist 覆盖
  → TRAIN_STEP 日志 / 每步 loss JSON / TP-PP 对比结果
```

[dispatch_slurm.sh](../../../tools/ci/dispatch_slurm.sh) 检查镜像文件、固定模型快照
及必要文件，再把源码复制到独立运行目录。它等待 Slurm 退出、取得 `sacct` 状态并
复制产物，以 `COMPLETED` 为成功条件；`sbatch` 返回 job ID 本身不是测试通过。
源码 SHA 主要用于标记报告，实际运行内容来自复制的 source 目录。

[gpu_2gpu.sbatch](../../../tools/ci/gpu_2gpu.sbatch) 将源码和模型缓存只读挂载，
产物与临时目录可写；`PYTHONPATH=/workspace...` 让容器内运行待测源码。它检查
vLLM build commit、基础 image tag、V2 runner 开关及补丁标记。PP 对比模式还先调用
[运行时 overlay 脚本](../../../tools/ci/apply_pp_runtime_overlays.sh)，因此不能把
这个模式的运行环境简单等同于仅执行 Docker build 后的文件状态。

[训练脚本](../../../tools/ci/run_2gpu_training_smoke.sh) 使用固定教师模型快照与
样例数据。标准模式顺序跑 Eagle3、DSpark、DFlash2 三个 lane；每个 lane 有独立
日志和 cache，并调用统一 `train_entry`。它从日志读取训练步数，要求 `TRAIN_STEP`
序号完整连续、loss 有限且为正。有限正 loss 是短链路健康检查，不是 loss 必须下降
的断言，也不是长期训练质量或部署接受率的证明。

四卡 `pp_convergence` 模式复用同一脚本，两次运行的教师 GPU 数都是 2：先
`pp_size=1`，再 `pp_size=2`，不是将全部四张卡都设为教师 PP。训练与教师资源分配
继续由对应配置决定。随后[比较脚本](../../../tools/ci/compare_eagle3_convergence.py)
对两条逐步 loss 轨迹应用 `0.01` 的最大相对差阈值。它覆盖固定模型、输入和短训练
步数下的 TP/PP 一致性，不应泛化为所有模型、精度和并行规模都等价。

## 7. 发布、镜像准备与部署之间的边界

Docker nightly 工作流只允许原仓库执行构建，两个平台先分别按 digest 推送，再由
`merge` job 建立多平台 manifest。默认标签 `nightly-<短 SHA>-vllm-pp` 标记源码，
`nightly-vllm-pp` 是移动标签。输入可自定义第一个标签，因此即使变量名叫
`immutable_tag`，也不能据此宣称注册表禁止覆盖该标签。

Docker release 工作流从 `docker` 目录调用 `just build`，固定选择 vLLM v0.22.1，
再独立 push release 后缀标签。它没有调用 `release-primary`，没有更新 `latest`，
也没有等待本仓库测试 job 的 `needs` 依赖。这六个工作流里没有 PyPI 发布步骤。

GPU workflow 通过 secret 引用已有 ARM64 `.sqsh` 文件，构建并推送 Docker 镜像
不会自动在集群生成或替换该文件。准备集群镜像、模型缓存和调度 runner 是运行前提；
训练测试没有提供生产服务滚动部署流程。出现旧镜像/新源码混用时，要核对实际
sqsh 内容与运行日志中的 build commit，而不能只看移动标签名称。

## 8. 阅读与验证范围

本章依据本地文件串联配置与调用链。对注释维护，可比较 YAML/TOML 解析结果、完整
`run`/`script` 字符串、Docker 指令与版本文件字节，证明解释性改动未改变配置内容。
这类静态等价检查与真正执行 CPU/GPU、Docker build、Slurm 或镜像发布属于不同证据，
不能互相替代。继续深入时，从上面的训练入口和 CI 脚本进入源码，而不是从镜像构建
成功推断训练算法正确。
