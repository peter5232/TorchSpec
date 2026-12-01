# TorchSpec 注释缺口补全 Implementation Plan

> **For agentic workers:** Use superpowers:dispatching-parallel-agents for the disjoint annotation tasks below; the coordinator integrates and verifies all changes. Steps use checkbox syntax for tracking.

**Goal:** 为熟悉 PyTorch 训练的读者补全测试、外部补丁、部署脚本及具体配置的中文阅读路径。

**Architecture:** 继续现有 codex/torchspec-annotated-zh 分支；Python/Shell/YAML 只加注释，JSON 与外部 patch 用逐文件配套文档，保留机器可用性。各组阅读真实实现后写解释，最后独立交叉核对并统一链接。

**Tech Stack:** Python AST/tokenize、Shell bash -n、JSON/YAML 数据等价、Markdown 相对链接、完整 pre-commit。

**Spec:** 用户本会话已批准的详尽中文注释与分层阅读教程，以及本轮明确要求自动编排执行、不需用户参与。

## Global Constraints

- 不改变运行代码、测试断言、docstring、配置值或 patch 内容；仅解释实际实现，不把理论保证冒充当前行为。
- 不安装全局依赖；不运行 GPU/网络服务或破坏性部署脚本。
- 不以覆盖计数代替深度：说明输入例子、shape/单位、断言目的、设计原因与测试不能证明的边界。
- 独立文件范围内并行；各 worker 不 stage/commit/push、不执行全仓 formatter、不派生子 agent。
- 用户已授权自动执行，省略逐任务人工确认；注释任务不新增镜像实现的行为测试，以 AST/token/配置等价验证不改逻辑。

## Review Focus

- 测试替身与真实运行范围不得混淆，参数化与 test 函数数量不同。
- patch 解释必须区分版本和层号/请求身份，不能改 hunk 数导致补丁不可应用。
- Shell 注释不得进入 heredoc 数据或破坏续行/shebang；不实际执行安装、杀进程或集群操作。
- YAML/JSON 仅解释当前值，配置名称不能替代实际路径选择。
- 旧文档保持原有信息，补中文阅读入口与经核实的范围说明；索引链接指向最具体章节。

### Task 1: 模型与数学测试教材

Files:
- tests/test_anchored_eagle3.py
- tests/test_build_eagle3_block_mask.py
- tests/test_deepseek_eagle.py
- tests/test_dflash.py
- tests/test_dflash2.py
- tests/test_draft_from_pretrained.py
- tests/test_draft_model_config.py
- tests/test_draft_rope.py
- tests/test_dspark.py
- tests/test_eagle3_loss.py
- tests/test_eagle4_moe.py
- tests/test_fa4.py
- tests/test_flash_attn_fwd_compat.py
- tests/test_flex_attention.py
- tests/test_freeze_lm_head.py
- tests/test_initial_dflash_weights.py
- tests/test_initial_draft_model_path.py
- tests/test_initial_draft_upgrades.py
- tests/test_low_rank_lm_head.py
- tests/test_mtp.py
- tests/test_target_hidden.py
- tests/test_target_lm_head.py
- tests/test_usp_attention.py
- tests/test_vocab_mapping.py
Create: docs/reading-guide/zh/model-tests-walkthrough.md
- [x] 逐文件读测试和相关实现，为 fixtures/主要测试/复杂断言补中文说明及可手算例子。
- [x] 编写按数学契约组织的阅读教程，不只列函数名。
- [x] AST/token 与 HEAD 等价，记录覆盖文件及未运行的 GPU 测试。

### Task 2: 数据、调度与系统测试教材

Files:
- tests/__init__.py
- tests/test_capacity_handling.py
- tests/test_ci_convergence.py
- tests/test_connector_slot_mapping.py
- tests/test_continual_training_checkpoint.py
- tests/test_conversation_normalization.py
- tests/test_data_fetcher.py
- tests/test_data_utils.py
- tests/test_dynamic_last_turn_loss.py
- tests/test_eagle3_trainer.py
- tests/test_env.py
- tests/test_glm45_parser.py
- tests/test_hf_engine.py
- tests/test_hf_runner.py
- tests/test_kimi_k25_integration.py
- tests/test_kimi_k25_parser.py
- tests/test_kimi_k3_renderer.py
- tests/test_length_grouping.py
- tests/test_loop_cleanup.py
- tests/test_loss_mask.py
- tests/test_loss_mask_cross_validation.py
- tests/test_minimax_parser.py
- tests/test_mooncake_async_publish.py
- tests/test_mooncake_connector_finished.py
- tests/test_mooncake_force_delete.py
- tests/test_mooncake_master.py
- tests/test_offline_replay.py
- tests/test_optimizer.py
- tests/test_optimizer_state_keys.py
- tests/test_partition_results.py
- tests/test_placement_group.py
- tests/test_pretokenized_dataset.py
- tests/test_renderer_registry.py
- tests/test_save_config.py
- tests/test_sgl_engine_decode.py
- tests/test_sgl_engine_factory.py
- tests/test_sglang_engine_integration.py
- tests/test_training_config_validation.py
- tests/test_vllm_engine.py
- tests/test_vllm_engine_integration.py
- tests/test_vllm_pp_equivalence.py
- tests/utils.py
Create: docs/reading-guide/zh/system-tests-walkthrough.md
- [x] 逐文件解释正常/异常路径、替身范围和断言保护的不变量。
- [x] 串联数据规范化、队列、checkpoint、并行布局及发布/删除时序测试。
- [x] AST/token 与 HEAD 等价，不改断言或执行依赖服务的脚本。

### Task 3: 外部补丁与捕获协议

Files: patches/**/*.patch、patches/**/series（只读）；Create patches/README.zh.md、docs/reading-guide/zh/patches-walkthrough.md。
- [x] 为全部10份patch建立版本、作用点、调用链、数据布局和生命周期说明。
- [x] 举例解释关键 hunk 的原因及与TorchSpec适配器的连接；明确测试patch的证明范围。
- [x] 比较 patch/series 字节与 HEAD，检查本地引用，不宣称在外部上游应用通过。

### Task 4: 脚本、配置与部署教材

Files: 全部21份已有 *.sh；configs/**/*.yaml；configs/README.md、configs/draft_models/README.md；原有 docs/*.md、docs/dflash/README.md；Create docs/reading-guide/zh/deployment-scripts-walkthrough.md、configuration-catalog.md。
- [x] 为21份脚本按实际阶段补中文契约与边界，不改变命令或payload。
- [x] 为每份YAML补使用目标和关键组合；JSON在目录导读/逐配置目录解释，不添加非法注释。
- [x] 连接原有文档与新版导读，修正已核实的冲突而不推断外部版本行为。
- [x] 校验Shell语法、非注释内容/配置数据等价。

### Task 5: 阅读导航、复核与交付

Files: docs/reading-guide/zh/README.md、source-map.md、tests-and-tools.md、verification.md、coverage.md。
- [x] 全文件导航改为最具体章节，新增明确的覆盖与深度账本。
- [x] 独立交叉审阅各组语义，修正误导说明。
- [x] 验证全部Python AST/token、Shell/YAML/JSON/patch内容与Markdown链接；运行现有轻量测试和完整pre-commit。
- [x] 更新计划状态，签署提交，推送现有个人注释分支并核对远端及干净工作区。
