# 用五个问题串起整条训练链

下面的练习不要求安装推理引擎。目标是根据源码预测行为，再解释这个行为由哪个组件负责。先独立写答案，再对照“推导”。它们连接 [配置](configuration-walkthrough.md)、[数据](data-construction-walkthrough.md)、[教师](teacher-inference-walkthrough.md)、[训练](training-step-walkthrough.md) 与 [评估](evaluation-metrics-walkthrough.md)。

## 练习一：同一份 YAML，为什么取到了不同数据

假设 YAML 位于 `/work/configs/train.yaml`，其中 train_data_path 为 `./data.jsonl`、output_dir 为 `./out`。第一次在 `/work/run1` 启动；第二次在 `/work/run2` 启动，并用 CLI 覆盖 `dataset.train_data_path=./data.jsonl`。两次路径看起来一样，结果是否相同？

**推导：**第一次数据路径按 YAML 目录解析，为 `/work/configs/data.jsonl`；第二次 CLI 提供的新值在合并后按 CWD 解析，为 `/work/run2/data.jsonl`。输出目录分别为 `/work/run1/out`、`/work/run2/out`。应追 [load_config 的两次解析](../../../torchspec/config/train_config.py)，不是从训练 loss 开始猜模型不稳定。

即使两次最终数据路径相同，缓存键也不是所有数据处理语义的内容哈希。改变 prompt_key、同名模板正文或同路径 tokenizer 后，需继续核对缓存是否反映了变化。

## 练习二：明明保留了一轮回答，为什么样本被过滤

完整样本有两个 assistant 回答，token 区间分别为 `[10,15)`、`[90,95)`。最大长度 80，设置只监督最后一轮。前 80 个 token 包含第一轮回答，是否还应得到五个监督 token？

**推导：**本地 parser/renderer 先在完整序列选最后一轮，随后裁到最大长度。最后一轮完全被截去，保留的 mask 全零；不会自动退回第一轮。预处理至少要求一个监督 token，所以过滤该样本。定位到 [parser](../../../torchspec/data/parse.py) 的区间选择及 [preprocessing](../../../torchspec/data/preprocessing.py) 的阈值检查，才能区分“原始数据有回答”和“当前训练样本有监督”。

延迟分词、动态 matcher 和预分词入口不是这个流程的简单复制：它们的选择时点与校验不同，必须重新沿实际分支推导。

## 练习三：token 数相同、hidden shape 相同，能否互换教师缓存

两份缓存都声明 `input_ids=[S]`、aux `[S,3H]`、last `[S,H]`，是否足以证明它们能直接互换？

**推导：**至少还需比较以下实际语义：

| 需要追踪的量 | shape 无法说明的问题 |
| --- | --- |
| token ID 内容及顺序 | 媒体展开、截断或模板是否相同 |
| 三个辅助层的身份及拼接顺序 | block 输出、捕获槽与 final 槽是否混用 |
| last 的 norm 边界 | 是否需要在训练端补 final norm |
| mask | 选的是哪些目标 token；是否仍沿用展开前坐标 |
| dtype/存储描述 | tensor 是否与接收端声明一致 |

例如 HF hook 捕获 post-norm last，而 vLLM 集成的 final 捕获槽为 pre-norm。漏补或重复补 norm 都会改变教师分布，却不改变 `[S,H]`。查看 [捕获边界](../../../torchspec/models/target_hidden.py) 和 [后端逐步演算](teacher-inference-walkthrough.md)，不要用“能 reshape 成同一形状”代替数据语义验证。

## 练习四：一次远程调用成功，发生了一次参数更新吗

Trainer 请求 K=2 个 microbatch，只收到第一批就遇到流结束；另一次收到了完整两批，但梯度非有限。它们与正常更新有什么不同？

**推导：**当前公共训练循环在前一种情况没有命中最后一批的 optimizer.step，global_step 仍递增，已有梯度也没有在此清除。后一种进入 BF16Optimizer，found_inf 要求 AdamW 跳过参数更新，但 scheduler 仍推进。正常窗口则按当前 lr 执行更新，再推进 scheduler。

因此至少记录“实际收到的 microbatch 数、optimizer.step 是否调用、是否因 found_inf 跳过、scheduler 计数、Trainer.global_step”。RPC 正常返回和某个整数增加，都不是全部状态同步推进的证明。相关实现见 [Trainer](../../../torchspec/training/trainer.py) 和 [优化器](../../../torchspec/training/optimizer.py)。

若一个完整窗口监督全零，还需区分 grad=0 与 grad=None；有限零梯度并不阻止历史动量和 weight decay 改参数。不要把这第三种情况混进非有限跳过。

## 练习五：准确率从 0.89 变成 0.70，一定退化了吗

预测深度 0 的 correct/count 为 90/100，深度 1 为 1/2。如果先把所有 token 混池，得到 `91/102≈0.8922`；先求各深度准确率再平均，得到 0.7。哪一个正确？

**推导：**要按被读代码的指标定义回答。Eagle 对每个深度内部按 count 合并，然后跨深度等权，所以 avg_acc=0.7；DFlash 的位置汇总还有 count 权重，并需先考虑 anchor offset。两条曲线若来自不同模型路径、配置或索引起点，不能只按同名字段对比。

即使统计口径没变，固定 teacher 缓存也不固定 DFlash 每轮随机 anchor。先核对有效计数和 RNG，再讨论模型变化。最后，simulated_acc_len 只是逐位置准确率的组合，不是实际服务接受 token 的逐请求计数，更没有包含运行时间。

## 把练习变成自己的阅读笔记

对新函数只记四列就能把局部注释连成全局理解：输入对象与坐标、输出对象与所有权、完成边界、下一个依赖它的调用。遇到一条过强结论，例如“缓存命中所以输入相同”“健康检查成功所以存储可读”，找到支持它的实际检查；若源码没有该检查，就把结论收窄到已经证实的范围。

以上推导只依赖当前实现，不是运行故障注入或 GPU 数值测试。配套 [验证记录](verification.md) 区分了源码等价检查、已有轻量测试以及未执行的服务/多卡验证。
