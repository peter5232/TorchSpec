# 一个训练步的检查点：输入、梯度、参数与计数

[训练总览](training.md) 已介绍完整数据流，[loss 导读](loss-walkthrough.md) 解释目标函数，[循环导读](loop-walkthrough.md) 解释 driver 投递。本章把视角缩到 Trainer 内一个更新窗口，回答“此刻这份张量属于谁、这个数计了什么”。分布式组的推导继续参见 [distributed 导读](distributed-walkthrough.md)。

## 1. 用一个小 batch 对齐观察位置

取普通非 USP 路径、每副本 batch_size=2、累积 K=2，并开启 CPU 预取。每个副本的一次完整更新消费四条样本，先组成 batch A，再组成 batch B。举例 A 中两条真实长度为 6、4，辅助层数 L=3、隐藏宽度 H=4（仅作形状示意）。

| 观察位置 | A 的代表形状/值 | 已完成的工作 |
| --- | --- | --- |
| Ray Queue | 两份 TrainSample 的 key/shapes/dtypes | 发布存储地址，未把全部特征放进队列 |
| Dataset GET | 每条 `[S,12]` 辅助特征、`[S,4]` 末层、`[S]` token | 读取并处理 mask；多样本 batch 复制接收视图 |
| Dataset yield | 每条 `[1,S,12]`、`[1,S]` | 补 batch 维 |
| collator 后 CPU 队列 | 普通长度分桶得到 `[2,128,12]`、`[2,128]` | padding/组 batch；真实监督范围仍由 loss mask 决定 |
| `PrefetchedDataFetcher.__next__` | 同形状 CUDA 张量 | 当前 batch 的 H2D 已发起 |
| 子类 `_forward` | 多深度 loss 或 block 统计 | GPU 执行目标构造和 draft 前向 |
| A backward 后 | 参数 `.grad` 非空 | 只积累，不执行 AdamW |
| B backward 后 | A+B 的窗口梯度 | 最后一次同步，并按具体目标完成归一化 |
| `BF16Optimizer.step` 后 | 新 master/模型权重、`.grad=None` | 裁剪、更新、推进 scheduler、清梯度 |

源码入口：[data_fetcher.py](../../../torchspec/training/data_fetcher.py)、[Trainer](../../../torchspec/training/trainer.py)。预取线程负责 GET/collate，H2D 在消费者线程发起；这里没有独立 CUDA stream 把下一批预搬到 GPU 的协议。`non_blocking=True` 也不保证来源总为 pinned，更不代表复制在 Python 返回前已经完成。

**两种“最后一批不足”要分开。** DataLoader 没有设置 `drop_last`，B 若只剩一条样本仍可产出一个 B=1 microbatch；若 Trainer 确实收到 A、B 两批，仍能命中 `is_last`。若只收到 A 就流结束，要求的第二个 microbatch 根本不存在，循环不会执行 optimizer.step，也不会补造一批；但当前 `global_step` 仍增加，已有梯度没有在这里清除。[读取器测试](../../../tests/test_data_fetcher.py) 有不足一个 batch 仍产出的用例。

## 2. loss 日志不能直接反推参数变化

[Eagle3Trainer](../../../torchspec/training/eagle3_trainer.py) 每份 microbatch 反向 `sum(w_i*ploss_i)/K`。例如两深度 loss 为 2、3，权重 1、0.8，K=2，该次 backward 的标量是 2.2；展示的按深度加权均值是 `4.4/1.8`。即使梯度缩放正确，日志也不会显示 2.2。

[DFlashTrainer](../../../torchspec/training/dflash_trainer.py) 反向原始分子/K，累积 detached 分母，最后一次同步后乘 `R*K/D`。用单副本 R=1、K=2 的最小例：A 分子梯度为 6、分母为 2；B 分子梯度为 3、分母为 1。两次 backward 后梯度为 `6/2+3/2=4.5`，乘 `2/3` 得到 3。这里的分母可以是权重之和，不一定是整数 token 数。

这两条训练路径的统计契约不同。不要仅因都叫 `total_loss`，就把 dump 字段解释成同一个数学量：Eagle 保存本次已经除 K 的反向标量；DFlash 返回用于展示的本批 loss，而真正 backward 使用的是分子/K。

**全零监督也不保证参数完全不变。** DFlash 全零窗口将梯度缩放成零，保持 collective 的参与结构；它不把梯度变为 None，也不要求 fused AdamW 跳过。有限零梯度仍允许历史动量或 weight decay 改变参数。非有限梯度触发 `found_inf` 才是另一种明确的跳过更新条件；`grad=None` 又代表该参数不参与该步。排查“loss=0 但权重变了”时先分清这三种情况。

## 3. 同时记录三种计数，才能读懂 lr

[BF16Optimizer](../../../torchspec/training/optimizer.py) 的顺序是复制梯度到 FP32 master buffer、裁剪、设置 found_inf、AdamW.step、清 master 梯度、scheduler.step、回写模型并清模型梯度。学习率日志读取发生在这些动作之后。

| 事件 | Trainer.global_step | scheduler 计数 | AdamW 成功更新 |
| --- | --- | --- | --- |
| 正常完成一个窗口 | +1 | +1 | 执行（各参数还取决于是否有 grad） |
| 完整窗口出现非有限梯度 | +1 | +1 | found_inf 要求跳过 |
| 队列在最后一个 microbatch 前结束 | +1 | 不推进 | 未调用 optimizer.step |

例如进入 optimizer.step 时参数组 lr=1e-4，AdamW 使用 1e-4；scheduler 随后写成 9e-5，`train/lr` 显示 9e-5，表示下一次更新准备使用的值。它不是这次参数差分应使用的学习率。

[LRSchedulerWithWarmup](../../../torchspec/training/lr_scheduler.py) 按自身 `last_epoch` 求曲线。恢复时需要把 optimizer/scheduler/训练进度作为相关但独立的状态核对。不能仅凭 global_step 为 10 就推断发生过十次有效参数更新，也不能把零学习率更新与 found_inf 跳过等同：前者仍可推进优化器状态。

该模块还留有 `get_lr_scheduler_from_args`：它按样本数除每个 DP microbatch 大小估计 train_iters，没有除累积 K。例如 120 条、每轮 DP microbatch 共 12 条，估计为 10；K=2 时完整窗口只有 5 次。**当前 Eagle/DFlash 主入口直接将 lr_total_steps 传给 BF16Optimizer，并不调用这一辅助工厂**，因此这个观察不能直接据此判定主训练路径的 schedule 出错。

[优化器测试](../../../tests/test_optimizer.py) 在 CUDA 上覆盖有限更新、非有限跳过、模拟远端非有限信号；不能把这些测试理解为已覆盖所有恢复和 scheduler 计数情形。

## 4. dump 是边界快照，不是完整窗口回放包

公共 Trainer 仅在最后一批执行 `_maybe_dump`，位置在子类归一化之后、optimizer 裁剪和更新之前。K=2 时这份快照的组成是：

| 字段 | 时间/范围 |
| --- | --- |
| batch、逐位置 loss、total_loss | 最后一批 B |
| gradients | 本窗口 A+B 的累计、同步后梯度；DFlash 已重标定分母 |
| model_weights | optimizer 更新前的计算用模型参数 |
| 缺少的内容 | A 的全部输入、master/Adam 完整状态、完整 RNG/异步队列状态 |

所以拿 B 单独 backward 不会复现 A+B 的梯度。文件名建议带 `{step}`、`{batch_idx}`、`{rank}`，例如 `batch_{step}_{batch_idx}_rank{rank}.pt`；工具只展开模板，不自动保证唯一。

使用 [train_dump.py](../../../torchspec/utils/train_dump.py) 时先比较输入 token/mask，再看同边界权重、loss、梯度。比较器对白名单字段逐项检查，并非递归比较整个文件：`position_ids`、`last_hidden_states` 不在 batch 比较清单中；可选顶层字段也不全检查。目录比较 `match=True` 还必须核对 files_compared>0、独有文件列表和共同字段。它适合定位最早分歧，不是运行等价性的自动证明。
