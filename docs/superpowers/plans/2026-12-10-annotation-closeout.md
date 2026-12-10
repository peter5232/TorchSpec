# TorchSpec Annotation Closeout Implementation Plan

> **For agentic workers:** Use superpowers:dispatching-parallel-agents for independent scopes; coordinator integrates and verifies. User explicitly authorizes automatic execution without confirmation.

**Goal:** 补齐工程外围解释、校订原文档，并完成中文阅读体系的一致性验收。

**Architecture:** 复用现有注释分支。CI、容器、依赖只增注释；版本文件保持原字节，以旁注解释。原文档按当前本地实现修正，导读按读者学习顺序整合。

**Tech Stack:** YAML/TOML 数据等价、非注释行比较、Python AST/token、Markdown 链接、完整 pre-commit。

**Spec:** 本会话用户确认的“外围注释 + 文档校订 + 全文一致性验收”，不改变运行行为、不要求用户参与。

## Global Constraints

- 不改变工作流触发器、命令、依赖值、镜像版本、源代码或测试行为。
- 不安装依赖、不执行 Docker/CI/部署/服务/GPU 作业。
- 不把阅读覆盖写成运行正确性证明；上游实现仅按本仓库接口与补丁解释。
- 子任务不提交、不推送、不执行全仓格式化；各自负责的文件互不重叠。

## Review Focus

- YAML 中 on、表达式、run 块与 heredoc 的内容必须保持一致。
- Docker 多阶段、构建参数、补丁应用和版本标签不能混同。
- 旧示例命令的工作目录、配置覆盖、并行数须与现有脚本一致。
- 中文术语和张量形状必须跟实际分支对应，不能把某一算法泛化为全部算法。
- 覆盖台账区分历史状态与最终状态，链接检查覆盖原文档与新导读。

## Tasks

- [x] 工程组：为 `.github/workflows/` 6 文件、`docker/` 8 文件、3 个元数据配置及 `tools/ci/gpu_2gpu.sbatch` 建立注释或旁注文档；新增 `engineering-walkthrough.md`。
- [x] 文档组：校订 `examples/` 5 个 README 与 docs 下8篇原文档，核查具体命令/路径/默认值，保留英文主体并补中文解释。
- [x] 一致性组：通读39篇中文导读，核对关键术语、跨文件契约、算例及源代码；提交有证据的修订清单。
- [x] 协调者：整合复核、修正文档冲突、更新阅读入口/覆盖台账/验证记录。
- [x] 校验 YAML/TOML/非注释内容等价、全分支 Python AST/token、全部本地文档链接，运行轻量测试及完整 pre-commit。
- [x] 签署提交、推送个人注释分支，核对工作区与远端。
