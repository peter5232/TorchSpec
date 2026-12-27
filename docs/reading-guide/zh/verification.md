# 注释范围与验证记录

本阅读分支基于 `a4e5c1085bfc5990ddcae6cf5832bb26380b38d3`，给现有 Python 文件增加中文 `#` 注释并应用注释相关格式调整，并增加阅读教程与 README 入口。保留原有许可证、英文 docstring、算法、函数签名和默认值。

## 覆盖范围

- `torchspec/` 的 106 个 Python 模块：1048 个函数/方法定义（包含嵌套函数）均有中文讲解，复杂实现另有步骤、形状、生命周期和边界说明。
- `tools/` 与 `scripts/` 的 12 个 Python 文件：118 个函数/方法，覆盖转换、数据生成、基准和诊断工具。
- 测试、Shell 与 YAML 的本轮补注释，以及 JSON/外部补丁的逐文件配套解释，见[覆盖台账](coverage.md)。保留测试行为和补丁字节；原有文档增加阅读入口。
- [源码地图](source-map.md)列出全部生产模块；[主阅读路线](README.md)组织从模型张量到分布式系统的学习顺序。

注释覆盖不等于正确性证明。交叉复核重点包括 token 对齐、loss 分母、生产端 USP 分片、Mooncake 接收区复用、异步 H2D 与后台保存的完成时机；发现的歧义已按实际调用链修订。源码现有的不一致仅说明，不在注释分支中修改算法，例如[转换工具的边界](tools.md)。

## 静态验证

前六轮全部 118 个修改过的 Python 文件均通过语法编译，并与基线比较（后续轮次见文末记录）：

1. `ast.dump(ast.parse(...))` 完全一致，确认语法树、常量及 docstring 没有改变。
2. 去除 COMMENT、NL、ENCODING 后的 `(token.type, token.string)` 序列完全一致；保留 NEWLINE、INDENT、DEDENT 的检查，防止注释编辑误改可执行语句与缩进。
3. 函数前中文注释覆盖与教程本地文件链接检查通过；`git diff --check` 通过。

在仓库根目录可用标准库复核核心等价性，不需要导入 PyTorch：

```python
import ast
import io
import subprocess
import tokenize
from pathlib import Path

baseline = "a4e5c1085bfc5990ddcae6cf5832bb26380b38d3"
ignored = {tokenize.COMMENT, tokenize.NL, tokenize.ENCODING}

def tokens(source):
    return [(t.type, t.string)
            for t in tokenize.generate_tokens(io.StringIO(source).readline)
            if t.type not in ignored]

files = subprocess.check_output(
    ["git", "diff", "--name-only", baseline], text=True
).splitlines()
for name in files:
    if not name.endswith(".py"):
        continue
    before = subprocess.check_output(
        ["git", "show", f"{baseline}:{name}"], text=True
    )
    after = Path(name).read_text()
    assert ast.dump(ast.parse(before)) == ast.dump(ast.parse(after)), name
    assert tokens(before) == tokens(after), name
    compile(after, name, "exec")
print("Python AST、有效 token 和语法编译检查通过")
```

这证明本次 Python 修改不改变可执行内容，不证明原项目算法无缺陷，也不等于运行过 GPU 训练或推理。

## 环境限制与未完成的运行检查

尝试执行以下现有测试，但进程在收集阶段前退出，退出码为 134：

```sh
python3 -m pytest tests/test_ci_convergence.py tests/test_target_hidden.py tests/test_conversation_normalization.py tests/test_partition_results.py tests/test_vocab_mapping.py -q
```

单独执行 `python3 -X faulthandler -c 'import torch; print(torch.__version__)'` 即可复现：`OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.` 因此不能报告这些测试通过。没有通过绕过 OpenMP 检查来掩盖环境冲突，没有运行 GPU、分布式训练或需要下载权重的测试。

2026-11-04 补充验证：通过 uv 隔离工具环境运行完整的 `pre-commit run --all-files`（命令为 `uv tool run --from pre-commit pre-commit run --all-files`）。首次运行修正了两处注释相关格式，修正后重新运行，全部适用 hooks 通过（无符号链接可检查的 hook 跳过）；AST、有效 token、语法编译和 535 个本地链接再次验证通过。未安装全局依赖。

另以 `python3 -m unittest discover -s tests -p test_ci_convergence.py -v` 执行不依赖 PyTorch 的现有收敛轨迹测试，2 项通过。该结果不替代上面受阻的 PyTorch 测试。

## 第二轮：实现内部的深入演算

在首轮提交 `f51a04a` 上继续深化 15 个核心 Python 文件，增加 257 行中文注释，重点是函数体内的张量变换、坐标与字节布局、梯度通路和异步完成边界。新增三篇配套演算：监督与损失、模型小张量、跨进程传输时序；入口均在主阅读指南。

本轮修改与 `f51a04a` 的 AST、有效 token 完全相同，15 个修改文件均可编译；全部教程的 556 个本地链接有效。完整 pre-commit hooks 通过，两个现有收敛轨迹测试再次通过。手算例子的 CE、熵、KL、概率重合质量和锚点回绕结果另以标准库复算，并交叉核对源码。

这些例子是帮助理解实现的推导，不是 GPU kernel 或真实网络传输的运行结果。本轮未重新运行此前受 OpenMP 环境冲突阻塞的 PyTorch 测试，也未改变预取结束、缓存 padding 或异步错误处理等现有行为。

## 第三轮：调度、恢复与离线数据（2026-11-11）

在 `e912c2e` 上深化 10 个 Python 文件，净增加 205 行注释，并修正清理函数适用范围的旧描述。新增控制器、主循环、checkpoint、离线数据四篇演算，分别追踪逻辑样本/分片计数、累积窗口、训练状态与文件发布，以及 manifest 和回放 key 的生命周期。

10 个文件与本轮基线的 AST、有效 token 完全一致，语法编译通过；教程全部 586 个本地链接有效。完整 pre-commit hooks 与 `git diff --check` 通过，两个既有收敛轨迹测试再次通过。交叉审阅补明了 RPC 组异常返回不代表其他调用已结束，以及 try 之前的提交失败不经过 finally。

checkpoint、异步队列和离线磁盘故障场景均为依据源码的推演；没有运行 GPU/分布式恢复、网络故障注入或断电测试。现有实现的非事务边界仅加以解释，本轮不修改其行为。

## 第四轮：attention、张量布局与分布式（2026-11-18）

在 `d7caf0e` 上深化 8 个 Python 文件，净增加 179 行注释，另新增布局、EAGLE attention、DFlash/DFlash2 骨干、八 rank 分布式四篇演算。修正了原先将 USP 补齐 mask 标零直接等同于 attention 已屏蔽的过强表述；实际是否读取 mask 取决于后端。

本轮文件的 AST、有效 token 与基线一致，语法编译通过；另外对初始基线 a4e5c108 的全部 Python 改动复核也保持等价。全部教程的 612 个本地链接有效，完整 pre-commit hooks 与 diff 空白检查通过。两个既有收敛轨迹测试通过，标准库另复算了切片坐标、通信形状元素数、梯度除数、动态卷积和 selector 数值例子。交叉复核了 Flash 合并前反向、GQA 组维求和以及 USP 的通信前后坐标。

本轮不新增或修改运行逻辑。前向/反向 GPU kernel、多卡通信和不同 attention 后端的数值对照未实际运行；文档只说明当前实现的契约及可手算推导，不宣称所有 padding、空洞 mask、mRoPE 或 FSDP/USP 组合都等价。

## 第五轮：DSpark、MTP、MoE 与模型选择（2026-12-01）

在 `4887981` 上深化 11 个 Python 文件，净增加 111 行注释，新增模型路由、DSpark、MTP、MoE 四篇演算。重点是训练目标与骨干选择的区别、真实 token 的两种位移、Markov/confidence 梯度、QKV 权重布局，以及本地专家计算与 EP 参数所有权的区别。修正了将冻结教师权重数值复用描述成 Parameter 共享的旧注释。

11 个文件对本轮基线的 AST、有效 token 与语法编译检查通过；相对初始基线 a4e5c108 的全部 118 个 Python 文件仍保持等价。全部教程的 647 个本地链接有效，完整 `pre-commit run --all-files`（通过 uv 隔离工具运行）与 diff 空白检查通过，两个现有收敛轨迹测试通过。标准库复算了 DSpark 分布重合、累积分母、MoE 路由排序/梯度/范数及 MTP QKV 排列例子。

本轮没有修改运行逻辑，也没有执行 PyTorch/GPU、原生 Megatron、权重下载或多卡 EP 测试。文档明确区分训练接口与服务生成流程、本地 grouped GEMM 与专家通信、导入审计报告与 HF 导出，并保留当前 mask、词表及归一化接口的限制。手算与静态等价检查不替代上述运行验证。

## 第六轮：批量贯通配置、数据、教师与训练（2026-12-01）

在 `d8d9a7e` 上连续深化 30 个 Python 文件，净增加 294 行实现旁注释；新增八篇链路章节和一篇全程阅读练习。范围包括配置优先级/路径/环境传播、Ray 设备坐标与容量、对话规范化与多模态、五类在线教师适配、引擎生命周期、优化更新与指标口径。README 给出连续阅读顺序，练习要求从实际分支推导行为，而非只识别类名。

本轮 30 文件的 AST、有效 token 与语法编译检查通过；相对初始基线 a4e5c108 的全部 118 个 Python 文件也保持等价。教程全部 744 个本地链接有效；完整 `pre-commit run --all-files`（通过 uv 隔离工具环境执行）及 diff 空白检查通过，两项既有收敛轨迹测试通过。标准库复算了 buffer 字节/对齐、DP/SP batch、累积梯度、指标权重、mask 段长与词表差值例子。

分模块交叉审阅核对了数据截断/缓存/matcher、HF 捕获与 SGL decode、vLLM follower 和失败释放边界，以及零梯度、学习率时序、逐深度统计等说明。根据复核修正了容量手算数字及文本/token 分支筛选 mask 的表述。所有源代码修改均为注释，不新增行为测试去检验注释文本。

本轮未执行真实 tokenizer/模型权重、GPU forward/backward、Ray/NCCL/MPI、多节点引擎、媒体展开或存储故障注入。部分现有测试以替身验证协议，章节明确限制其可证明的范围；静态等价与手算不能替代真实服务和数值验证，也没有修复本轮指出的既有实现限制。


## 第七轮：测试、配置、部署与外部补丁（2026-12-01）

以 `016128b` 为本轮基线，补充 66 个测试 Python 文件、21 个 Shell 脚本、29 份 YAML 配置的中文注释；新增模型测试、系统测试、配置目录、部署脚本、外部补丁五篇专题及覆盖台账。16 份 JSON 和 10 份 patch、2 份 series 采用配套说明，内容逐字节保持不变。8 篇原有文档和配置 README 增加中文入口，106 个生产模块的索引改为具体专题。

测试组按数学契约与系统生命周期分别编排，交叉核查了 EAGLE 可见性、DFlash2 selector、DSpark 目标、MTP 位移、PP 逐片读取、异步发布和指标分母。明确记录了测试名称与实际断言不完全对应的情况，以及 EAGLE3 聚合 fixture 缺少 `draft_model` 的既有问题。该问题由静态调用路径发现，本轮没有修复行为或声称相关测试通过。

验证包括：本轮 66 个测试文件和相对初始基线的全部 184 个 Python 文件 AST/有效 token/语法编译等价；21 份 Shell 的 `bash -n` 与非注释内容一致；29 份 YAML 解析值一致；16 份 JSON 与 12 份 patch/series 字节一致。新增/修改文档的本地文件引用已检查，教程共 1078 个本地文件链接有效。完整 `pre-commit run --all-files` 通过 uv 隔离工具运行，两个既有 CI 收敛轨迹测试通过，diff 空白检查通过。

本轮未执行 GPU、权重加载、真实 Ray/Mooncake、上游补丁应用、安装、Slurm 或清理进程脚本。静态不变性验证说明注释没有改变逻辑，不能替代这些运行验证。未逐文件深化的容器、发布和工作流范围列在[覆盖台账](coverage.md)，不将主阅读链路补齐表述为全仓无遗漏。

## 第八轮：工程外围、原文档与全文一致性收尾（2026-12-10）

本轮基线为 `7284807`。按独立范围编排工程注释、原文档校订与中文教程审阅，再由协调者对照源码整合。6 个工作流、5 份 Dockerfile、justfile、3 个依赖/检查配置补充关键段说明；docker 的 2 份版本文件保持字节，以新增容器索引解释。沿 CI 调用链补充了此前 `.sh` 统计未包含的 `gpu_2gpu.sbatch`，保持 Slurm 指令与容器命令载荷原样。

8 篇原有 docs 文档与 5 篇示例 README 均按当前实现校订正文，不只追加入口。根 README、CONTRIBUTING 与配置 README 同步修正：实际 vLLM 捕获协议、开发依赖的安装范围、schema/base/YAML/CLI 合并顺序，以及模板占位符、示例路径和恢复限制。部分旧 Shell/YAML 注释中的卡数、默认步数与补丁 usage 也已校正，命令和配置值不变。

### 全文一致性验收

既有 39 篇中文导读全部通读，新工程章另经交叉审阅，共 40 篇。审阅重点及修订如下；“一致”指源码对照与章节间表述的一致，不是实际运行证明。

| 主题 | 核对依据与收口结果 |
|---|---|
| 输入、目标与监督 | EAGLE、DFlash、DSpark、MTP 位移算例对照各自 forward；补出 EAGLE 槽位的原 mask 来源，避免套用 MTP 的目标 token mask |
| 训练与并行 | DP/SP 样本单位、TP/PP 教师拓扑、累积窗口分母、非有限梯度跳过与 checkpoint 恢复边界分别核对，不把调用 optimizer 等同参数必然变化 |
| 教师与传输 | 修正 `max_tokens=1` 被解释为实际生成一个 token 的错误；本仓夜版 vLLM 补丁可零采样完成 prefill-only；PP 等待明确为每次 GET 的字段键，逐片读取后再组装 |
| 模型后端支持 | 源码索引不再称多种注意力实现无条件等价；mask、padding、USP 与后端支持范围回指专章 |
| 测试与指标 | 区分真实值比较、替身、历史测试 fixture 问题；accuracy 的比较对象随算法而异，指标 alpha 与配置 alpha 权重不混用 |
| 工程与文档 | 对照镜像、补丁顺序、标签与 CI 命令；明确 merge/head 快照校验不能保证跟随之后的 PR 更新；SGLANG_COMMIT 被本地脚本消费但不被 Dockerfile checkout |
| 阅读连贯性 | 根入口、源码地图、配置/测试/补丁/工程专题相互连接；总入口新增术语与单位表，覆盖台账更新为收尾状态 |

### 本轮验证与边界

本轮修改的 1 个 Python 文件（vLLM 适配器的两处中文注释）与基线的 AST、非注释 token 和语法编译一致；相对最初基线 `a4e5c108` 的全部 184 个 Python 文件仍保持等价。全仓 37 份 YAML 解析值与非注释内容、1 份 TOML 数据、21 个 Shell 与 1 个 Slurm 作业的执行内容、5 份 Dockerfile 与 justfile 指令均对照通过。工程组另以 BaseLoader 保留 `on` 字符串键，精确比较 8 份工程 YAML 的完整树和 run/script 内容。Slurm 的 `#SBATCH` 与完整 srun 容器载荷、Docker heredoc 载荷、JSON/patch/series/版本文件原字节也保持不变。

全仓 Markdown 的本地文件引用、图片路径及章节锚点完成检查；完整 `pre-commit run --all-files` 经 uv 隔离工具运行通过，两个既有 CI 收敛轨迹测试通过，diff 空白检查通过。外部网址未逐一访问；旧实验结论、缺失临时 harness 和上游状态明确限定为历史记录。

没有执行 Docker build、安装、GPU 前反向、真实 Ray/Mooncake、Slurm 提交、上游补丁应用或发布部署。它们不属于本次注释与阅读交付的运行验收。约定的外围解释、文档校订和全文一致性检查已收尾；后续源码与版本变化应同步维护对应章节。


## 第九轮：全部 Python 函数的源码中文深化

以 `ea67cef` 为本轮基线，按源码职责并行逐函数复核，再按 Git 跟踪清单查漏。范围包括 106 个生产模块的 1048 个函数、12 个工具/脚本文件的 118 个函数、66 个测试文件的 1292 个函数，以及此前统计遗漏的根目录 `conftest.py` 的 5 个函数：共 185 个 Python 文件、2463 个函数/方法定义（含嵌套定义，不含 lambda）。本轮实际修改其中 164 个 Python 文件，净增 2928 行注释及相关空白；其余保留已有充分说明或无函数的模块结构。

说明直接写在源码 `#` 中。生产函数补实际调用者、下游接口、张量形状/坐标、分支前提、状态所有权和失败边界；复杂段保留并补充具体算例。测试逐函数解释夹具/替身、输入构造、断言目标及不能推出的结论，不把测试名或英文概述当作已完成的局部中文解释。最终清单扫描在每个函数前的连续注释或函数体内均找到中文注释；这个机械检查只用于排除遗漏，深度仍由源码阅读与交叉审阅确认。

交叉复核修正了三个事实性表述：`estimate_tensor_bytes` 的调用者是 `push_inference_results`；USP mesh 的训练入口是 `_setup_device_mesh`；HF 转换工具并没有分析/裁剪开关互斥检查，同时打开时分析分支优先。另对 DFlash 全局分母、EAGLE 反向与日志权重区别、延迟指标的事件等待、Mooncake 提交/完成与 buffer 生命周期作独立抽查。测试与当前协议的既有偏差同步补到[系统测试说明](system-tests-walkthrough.md)，未改变测试或算法行为。

### 本轮验收

- 全部 185 个 Python 文件分别与本轮基线、最初基线 `a4e5c108` 比较：AST（包含 docstring）一致；去除 COMMENT、NL、ENCODING 后的 token 类型/内容序列一致，保留 NEWLINE、INDENT、DEDENT；语法编译通过。
- 当前 Markdown 的 1215 个本地文件链接存在性检查通过；本轮没有修改原章节锚点。
- 完整 `pre-commit run --all-files` 通过 uv 隔离工具环境执行；格式化器调整一处相关空白后复跑通过。`git diff --check` 通过。
- `python3 -m unittest discover -s tests -p test_ci_convergence.py -v` 的两项既有 CPU 测试通过。

这些检查证明注释没有改动 Python 执行内容，不是全部测试运行通过。没有执行 GPU 前反向、真实 tokenizer/模型下载、推理服务、分布式存储或多机训练；根 conftest 的 MagicMock 也不能提供这些数值证据。
