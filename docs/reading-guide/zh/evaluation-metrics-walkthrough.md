# 评估曲线到底平均了什么

[训练步骤导读](training-step-walkthrough.md) 追踪参数更新；本章只解释曲线的分母、模式和归属步。teacher 缓存的准备/选优机制见 [循环导读](loop-walkthrough.md)，模型损失公式见 [loss 导读](loss-walkthrough.md)。

## 1. 相同的 avg_acc 名字，不同的跨位置规则

先区分两个方向：沿 microbatch/rank 汇总同一个预测深度；再把多个预测深度压成一个标量。[Eagle3Trainer](../../../torchspec/training/eagle3_trainer.py) 第一个方向按 count 加权，第二个方向等权平均。

例如深度 0 累计正确 90、有效 100；深度 1 累计正确 1、有效 2：

| 数值 | Eagle 结果 |
| --- | --- |
| acc_0 | 90/100=0.9 |
| acc_1 | 1/2=0.5 |
| avg_acc | (0.9+0.5)/2=0.7 |
| 把所有深度 token 混池所得值 | 91/102≈0.8922，**不是该实现的 avg_acc** |

一个深度完全没有监督时，分母用至少 1 防零，其 accuracy 为 0；这个深度仍参与后续等权均值。读低准确率曲线时应同时看逐深度计数，而不能把“无监督”当作“有样本但全预测错”。Eagle 的 alpha 同样先按有效数池化再跨深度等权平均。

[DFlashTrainer](../../../torchspec/training/dflash_trainer.py) 跨 batch/rank 同样保留 count，但跨预测位置仍按 count 加权，因此上述两位置会得到 91/102。DFlash 先去掉原始索引 0 的 anchor 槽，再把原始槽 1 命名为 `acc_0`；DSpark 的 offset 为 0。对照曲线时要同时核对模型、索引起点和分母，不能只对齐字符串名称。

## 2. loss 又是一套统计口径

Eagle 的 vloss 先对 microbatch/eval chunk 求均值，再跨 rank AVG，最后按位置权重生成 avg_loss。它没有照 accuracy 那样先恢复各深度的 token 分子。更改 eval_micro_batch_size 会改变 chunk 划分，特别是小尾批，因此可能改变 loss 汇总的权重，即使缓存样本完全相同。

DFlash 逐位置 loss 先乘 count 恢复分子，跨批/rank 求和后除 count。再跨位置时，accuracy 只看 count；loss 还看位置权重。例如预测位置 loss 为 `[2,4]`、count 为 `[2,1]`、衰减权重 `[1,0.5]`：

```text
avg_loss = (2*2*1 + 4*1*0.5) / (2*1 + 1*0.5) = 2.4
```

这些权重可由 `exp(-k/gamma)` 生成，其中 k 是去掉 anchor 后的预测位置索引。附加组件如 selector/CE/L1/confidence 另存 `(numerator,denominator)`，只在最后相除，不复用主 loss 的 count。D-PACE 或派生模型的实际优化目标可能与这条展示 loss 不同；应以 `_train_step` 使用的 loss_terms 为准。

[Eagle 指标测试](../../../tests/test_eagle3_trainer.py) 明确检查 train/eval 的 count 加权和跨深度均值，测试中的 all_reduce 是替身，不证明多进程通信已经验证。这里的数值例用来阅读源码，未声称执行过 GPU 评估。

## 3. eval()、no_grad() 和固定数据分别保证什么

| 机制 | 保证的内容 | 仍需另行检查 |
| --- | --- | --- |
| CPU teacher 特征缓存 | 不必每轮重新请求 teacher | 缓存语义、padding、当前模型权重 |
| `model.eval()` | 模块进入评估模式 | 自定义随机采样是否仍执行 |
| `torch.no_grad()` | 此次前向不建立反向图 | 模块是否已切 eval，随机数状态是否固定 |

两个 Trainer 的 `eval_from_cache` 都负责切 eval、重新 collate 缓存、搬 GPU、调用 eval_forward，再切回 train。**单独调用 eval_forward 只使用 no_grad，不自行切 eval。** 例如 Eagle4 的负载计数依赖模块 training 标志，不能把 no_grad 理解成所有 buffer 都停止变化。

base [DFlashModel](../../../torchspec/models/dflash.py) 在 `_draft_backbone` 仍调用 [anchor 采样器](../../../torchspec/models/ops/anchors.py)，没有因 eval 自动绕过随机采样。缓存相同 teacher 特征不保证每轮采中相同 anchors；评估会消耗随机数，也可能影响随后训练的随机序列。比较两次分数之前，需核对 RNG、采样范围及有效 count。

`eval_from_cache` 正常结束会无条件调用 train，并非恢复调用前任意模式；这里也没有 try/finally 在异常时恢复模式。空缓存直接返回 `{}`，后续指标归约需要参与 rank 都进入兼容的调用流程。普通缓存可能已带长度分桶 padding，重新 collate 并不会自动还原成原始未 padding 样本。

## 4. simulated_acc_len 是逐位置准确率的组合

令三深度准确率 `[0.8,0.5,0.25]`，得到 `0.8 + 0.8*0.5 + 0.8*0.5*0.25 = 1.3`。它把各深度边际准确率的乘积用作连续正确概率近似，不是在每条实际候选路径上数连续接受 token。路径相关性、采样分布以及服务端验收算法都会影响真实接受数。

这里没有额外加一个保证输出的 token，也没有除以执行时间，所以 1.3 既不能直接解释成服务端每轮总输出 token 数，也不能作为 tokens/s。训练/评估比较时，至少保持预测深度、anchor offset 和数据分布可比。

## 5. 指标何时收到，不等于它来自哪一步

Eagle 把 loss、correct/count、alpha、grad_norm 打包成 `4*depth+1` 个 FP32 数，经双 pinned buffer 异步复制到 CPU。`DeferredTrainMetrics` 持有 CUDA 源引用和完成事件；兑现时先等事件，再转 Python 数。

第一轮可以没有可返回指标，第二轮 RPC 返回上一轮指标；结束还要 flush。以 `_metrics_step` / 保存的 metric_step 认领这份统计，不能用当前 RPC 编号重新标注。lr 也在创建延迟对象时快照；它是 optimizer 内 scheduler 已推进后的学习率，不会等到兑现时再读取下一步的值。

DFlash 当前即时聚合会通过 `.item()` 等读取同步设备，与 Eagle 的返回节奏不同。性能日志也要按覆盖范围解释：最后一段 compute_time 已包含 optimizer，optimizer_time 是子区间，二者不能再次相加；data_time 是 CPU 取数等待，与 GPU 时间轴也不天然互斥。

若曲线突然变化，按“缓存/采样 → count 与索引 → 统计分母 → 归属步 → 模型参数”的顺序排查。这样能先排除统计口径变化，再判断是否真的发生学习退化。
