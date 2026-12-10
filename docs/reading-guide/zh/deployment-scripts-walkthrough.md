# 从启动命令读懂资源与生命周期

[返回阅读路线](README.md) · [配置逐文件索引](configuration-catalog.md) · [资源装配](startup-resources-walkthrough.md)

## 1. 先分清三层命令

对于熟悉 PyTorch 的读者，`python train.py` 往往意味着一个本地训练进程。这里启动脚本还需要决定“谁提供 teacher 特征、谁训练 draft、进程放在哪台机器”。按以下顺序追踪：shell 的默认值和环境变量 → YAML 与末尾命令行覆盖 → Python 的配置派生 → Ray actor 和后端并行组。脚本声明 GPU 数并不保证硬件真实存在，也不证明权重、网络和补丁已经准备好。

TP 将一个模型的张量计算分到多卡；PP 将模型层分到多个阶段；teacher 副本各自处理样本；训练 rank 则共同更新 draft。例：24 张 teacher 卡、每副本 4 卡，意味着 6 个副本，不是一个 TP24 模型。训练侧的梯度累积也不能乘到 teacher 副本数上计算训练 batch。

## 2. 单机：先读最终命令，再倒推默认值

| 脚本 | 应追踪的行为与边界 |
|---|---|
| [HF quickstart](../../../examples/hf-quickstart/run.sh) | 默认暴露 3 卡，分配 2 张训练卡和 1 张 HF teacher 卡。没有完整的最小卡数预检；启动前仍需对照实际可见设备。 |
| [Qwen 单机](../../../examples/qwen3-8b-single-node/run.sh) | 默认可见 8 卡，但默认申请 2 张训练卡、2 张推理卡；teacher 是 TP2 的一个副本。这里两张卡共同执行一个 teacher，而不是两个独立副本。脚本用文本匹配识别 YAML 引擎，不是完整配置解析。 |
| [Qwen decode](../../../examples/train-with-decode/run_qwen3_8b.sh) | 在生成 completion 后构造训练样本；teacher 的执行精度与 draft 训练精度是两个配置维度。热更新周期还需查 YAML。 |
| [Kimi decode](../../../examples/train-with-decode/run_kimi_k25_nvfp4.sh) | 在相同生产—消费框架中使用量化 teacher。量化 teacher 不等于把训练梯度改成量化梯度；模型位置与依赖必须单独满足。 |

注意最终命令中的 `"$@"`：放在末尾的用户参数可以覆盖脚本此前写出的训练/推理数值。阅读默认值后，应再读实际命令行；否则可能解释的是没有运行的拓扑。若脚本没有切换仓库根目录，相对路径按调用时工作目录解析。

## 3. 多机：Ray 集群与推理服务不是同一层

| 脚本 | 角色与关键检查 |
|---|---|
| [Kimi 2 节点 Ray](../../../examples/kimi-k25-2node-h200/setup_ray_cluster.sh) | 启动 head/worker，显式声明每节点 8 卡；脚本停止的是本机 Ray。head 的地址应让其他节点可达。 |
| [Kimi 3 节点 Ray](../../../examples/kimi-k25-3node-h100/setup_ray_cluster.sh) | 同样登记 Ray 资源；head/worker 都设置临时目录。Ray head 不是推理模型的 `node_rank=0` 的同义词。 |
| [Kimi 2 节点训练](../../../examples/kimi-k25-2node-h200/run.sh) | 没有 `RAY_ADDRESS` 时会尝试读取临时地址文件；随后交给 Python 创建训练和 teacher actor。 |
| [Kimi 3 节点训练](../../../examples/kimi-k25-3node-h100/run.sh) | 不具备上述地址文件回退，应显式核对 Ray 连接来源，不能照搬 2 节点的启动假设。 |
| [Kimi 2 节点 SGLang 服务](../../../examples/kimi-k25-2node-h200/launch_sglang_server.sh) | 启动独立 HTTP 推理服务；不是 TorchSpec 内部 actor 提取 teacher 特征的入口。 |
| [Kimi 3 节点 SGLang 服务](../../../examples/kimi-k25-3node-h100/launch_sglang_server.sh) | 目录名指三节点示例，独立服务脚本实际默认 `NNODES=2`、TP16。覆盖节点数时 TP16 仍固定，需核对每节点卡数与并行配置。 |
| [MiniMax 5 节点训练](../../../examples/minimax-m25-5node-h200/run.sh) | 默认 16 卡训练、24 卡 teacher；teacher TP4 对应 6 副本。脚本从配置推导检查点目录，并传入恢复路径；是否真正恢复仍取决于目录中的有效检查点和加载逻辑。 |

先画两张图：一张标注节点与 Ray 可用卡数；一张标注训练 rank、teacher 副本及其 TP/PP rank。只有第二张图能解释参数同步与特征生产，第一张图只说明调度资源。具体装配见[启动与资源](startup-resources-walkthrough.md)。

## 4. 安装与补丁：读清“会修改哪里”

| 脚本 | 实现契约 |
|---|---|
| [环境构建](../../../tools/build_conda.sh) | 默认 `MODE=1` 通过 micromamba 或 conda 创建 Python 3.12 环境。`MODE=current` 使用当前 Python/pip；`MODE=0` 跳过安装，选择 SGLang 时仍会执行 checkout/reset 和补丁操作。`both` 指 SGLang 与 vLLM。vLLM 版本范围安装并不等于自动应用仓库内所有 vLLM 补丁。TokenSpeed 路径检查 Python 3.12，依次安装 kernel、scheduler、runtime。 |
| [SGLang 公共参数](../../../tools/sglang_lib.sh) | 统一解析源码位置、固定提交与补丁位置。把它视为其他脚本共享的路径契约，不是独立训练入口。 |
| [应用 SGLang 补丁](../../../tools/apply_sglang_patch.sh) | 通过 `SGLANG_FOLDER_NAME` 和公共脚本解析 checkout 路径，不读取位置参数；会 hard reset 和 clean 后再应用补丁。应用失败没有自动恢复此前工作区。 |
| [更新 SGLang 补丁](../../../tools/update_sglang_patch.sh) | 要求工作区干净、固定基线存在且与 HEAD 不相同，再用两棵提交树的 diffstat 和 diff 重写补丁文件。脚本没有验证基线是 HEAD 的祖先，也没有在另一版本上试用补丁。 |

补丁改变的是外部后端的能力；TorchSpec 适配层依赖这些能力，但无法替代它们。逐 hunk 阅读见[补丁导读](patches-walkthrough.md)。本次注释工作没有执行安装、重置或应用补丁。

## 5. CI 与诊断：成功条件到底检查什么

| 脚本 | 应如何解释结果 |
|---|---|
| [运行测试集合](../../../tools/run_all_tests.sh) | 切到仓库根目录调用 `pytest tests/ "$@"`，额外参数原样传给 pytest。各测试的依赖和 skip 条件决定本次实际覆盖。 |
| [传输路径对比](../../../tools/test_transfer_paths.sh) | 实际默认 `STEPS=30`。每条路径训练前先停止本机 Ray，并记录训练退出码。PASS 分支只检查匹配的 worker 日志计数；多文件 `grep -c` 可带文件名前缀，零匹配时追加的 `echo 0` 也可能产生多行，导致整数比较失败。 |
| [Slurm 分发](../../../tools/ci/dispatch_slurm.sh) | rsync 代码到新运行目录，排除 `.git`，拒绝复用目录。默认 run id `manual` 与数字/连字符校验不一致，实际调用需传合法值。仅 INT/TERM trap 取消作业，不是任意退出都取消；最终检查 sacct 的 COMPLETED 状态。 |
| [双卡 smoke / PP 对照](../../../tools/ci/run_2gpu_training_smoke.sh) | 普通路径覆盖三个算法的短运行，PP 对照比较两条曲线及最差步相对差异。有限、正数、连续 step 的 loss 是基本运行证据，不等于模型质量或长期收敛。fixture 的长上下文和唯一标记用于暴露切块/请求混淆。 |
| [PP 运行时覆盖](../../../tools/ci/apply_pp_runtime_overlays.sh) | 对已安装代码做字符串替换，检查标记并 compileall；这是针对特定源码形态的适配，不是任意 vLLM 版本兼容保证。内嵌 Python 才是真正改写逻辑，应与 shell 外层一起读。 |
| [清理残留进程](../../../tools/kill_all_torchspec.sh) | 无参数也会按进程模式清理。非 `rocm` 分支传入任意参数后还会安装 lsof，并尝试强制结束匹配到的 NVIDIA GPU 进程。进程筛选没有本次训练的作业 ID 条件。 |

## 6. 阅读练习

以 Qwen 单机为例，在纸上填写：可见 GPU 数、训练卡数、teacher 卡数、TP、teacher 副本数、micro batch、累积次数。再把最后一个命令行参数改为不同的训练卡数，检查哪些量由 Python 派生，哪些 shell 默认值不会自动变化。最后对照[配置索引](configuration-catalog.md)及[训练步骤](training-step-walkthrough.md)，解释一次 optimizer step 为什么不等于一次 teacher 请求。
