# 配置怎样变成一次实际训练

从普通 PyTorch 脚本迁移过来，容易把 YAML 当作传给 `model(**config)` 的字典。TorchSpec 的配置还描述数据、训练 rank、推理引擎、远程存储和通信，所以需要逐层追踪。阅读顺序是 [load_config](../../../torchspec/config/train_config.py) → `config_to_flat_args` → [parse_config](../../../torchspec/train_entry.py) → `train_async_no_generation`。

## 1. 合并优先级和路径基准

加载优先级为 `schema < base_config < YAML < CLI`，后者按字段覆盖前者。例如 YAML 设置学习率 0.0001、micro-batch=2，CLI 只写 `training.learning_rate=0.0002`，合并后 batch 仍为 2。这里只解释当前解析器接收的 dotlist，不需要启动 GPU 来理解覆盖关系。

路径需要跟着它来自哪里推导。设 CWD 为 `/work/run`，YAML 为 `/work/configs/train.yaml`：

| 配置来源和字段 | 输入值 | 解析结果 |
| --- | --- | --- |
| YAML 的 `dataset.train_data_path` | `./data.jsonl` | `/work/configs/data.jsonl` |
| CLI 覆盖同一数据字段 | `./other.jsonl` | `/work/run/other.jsonl` |
| YAML 的 `output_dir` | `./out` | `/work/run/out` |
| YAML 的 `inference.offline.data_path` | `./records` | `/work/run/records` |

原因是文件级解析暂时跳过 `_ALWAYS_LOCAL_PATH_KEYS`，这些字段在合并后统一按 CWD 处理。数据路径只有被 `is_local_data_path` 识别为本地路径时才转绝对路径；Hub 数据集 ID 保持原意。不要将这张表扩展成“所有带 path 的字段都会处理”：代码只遍历显式白名单。

## 2. 扁平化保留什么，派生什么

主段通常去掉段名，例如 `training.learning_rate` 成为 `args.learning_rate`；后端和存储段加前缀，例如 `inference.sglang.tp_size` 成为 `sglang_tp_size`。遇到重复键立即报错，因此新增配置字段不能只检查它在 YAML 中是否重名，还要检查扁平化后是否冲突。

展开不是无限递归。`sglang.extra_args` 作为一个字典值保留在 `sglang_extra_args`，由引擎适配器继续解释。公共同名字段也未必具有相同含义：[推理配置](../../../torchspec/config/inference_config.py) 中 TRT 的显存比例作用于 KV cache，不能直接套用其他引擎的内存预算。

派生参数包含训练 world size、日志后端开关、checkpoint 目录和 `dynamic_loss_mask`。例如媒体 placeholder 在引擎里从一个位置展开成多个 token，数据端旧 mask 的位置不再有效，需基于最终 token ID 重建监督范围。当前派生规则是：非 offline、存在 deferred tokenization 或 renderer、且非 decode 训练时开启；offline 使用物化记录的 mask，decode 路径单独构造生成段监督。

`last_hidden_states_prenorm` 默认将 vLLM 视为 norm 前；offline 延后从数据记录恢复。它决定是否需要补 final norm，影响教师分布的数值，而非仅影响日志。

## 3. 一次 batch 的单位在哪里确定

普通路径的完整更新窗口示例：4 个训练 rank、每 rank micro-batch=2、累积=3，计划消费 `4*2*3=24` 条样本。USP 中 8 个 rank、SP=4、累积=3，则只有 DP=2 份独立数据流，每份 batch=1，计划窗口为 `2*1*3=6` 条样本。

这些是配置推导出的完整窗口容量，不是每次调用无条件执行 optimizer.step 的证明。队列提前结束、实际取到的 batch 数、步计数之间的区别应继续读 [主循环边界](loop-walkthrough.md)。`micro_batch_size`、训练 `global_batch_size`、教师 `inference_batch_size` 和每次存储 get 的 batch 属于不同阶段，不能只因都叫 batch 就设成同一个数字。

## 4. 自动草稿配置不等于自动转换模型

[generate_draft_model_config](../../../torchspec/config/utils.py) 读取目标 text_config 和 tokenizer，复制残差宽度、头数、词表和 RoPE 等共有字段，最终设成单层草稿。模板中的对应字段会被目标覆盖；它不复制整个目标模型或视觉塔，也不加载权重。

若 tokenizer 长度大于目标声明的 vocab_size，这里扩大配置尺寸；并没有在此扩展 checkpoint embedding/head。后续加载仍需匹配真实权重。

RoPE 同时检查旧顶层 `rope_theta` 与嵌套 `rope_parameters.rope_theta`。两者分别为 10000 和 1000000 时会报冲突，而不是猜测新旧优先级：频率随 theta 改变，Q/K 的形状虽完全相同，位置旋转后的数值却不同。YaRN 只为缺失或 None 的指定字段补默认值，显式配置仍保留。

## 5. 保存的配置为什么不是全部运行状态

`load_config(save_snapshot=True)` 尝试保存 `output_dir/config.yaml`，随后才进行扁平化、batch 推导、offline 元数据合并、目标层选择和自动训练步数计算。因此该 YAML 是加载阶段的配置依据，不能单独证明后续所有 actor 收到的最终参数。

`--print-config-only` 在 actor 创建前退出，但之前已经尝试保存 YAML，而且尚未执行后面的全部运行期校验。它适合查看合并结果，不能当作“完全无副作用且检查了全部组合”的启动验证。

另一个跨进程区别：driver 后续修改 `args` 不会自动更新已创建 actor 持有的对象。入口创建 controller 后，又显式把更新后的 `args` 传给 `load_dataset.remote`；理解这次传参，才能看懂为什么设置目标层与异步加载的先后顺序有意义。

## 6. 存储配置有三个入口，不是无损往返

[MooncakeConfig](../../../torchspec/config/mooncake_config.py) 可以直接构造、从 flat args 白名单构造、或从环境构造。`from_flat_args` 不自动透传所有 `mooncake_*`；例如重试字段不能仅凭名字推断会被读取。环境入口和直接构造在未配置时还存在不同 get 重试默认值，需按实际入口查证。

`export_env` 修改当前进程环境，后续子进程/客户端可读到它；它不把配置对象完整序列化。`gpu_buffer_size`、`get_batch_size`、`max_seq_len`、`hidden_dim`、`replica_num` 等没有通过此方法全部往返。直接调用 `from_env` 时未传的字段会采用默认值，再计算相应容量。

排查配置时按以下顺序留下证据：原始 YAML/CLI → 合并配置 → flat 字段 → 入口派生 → actor 构造实参 → 引擎最终 kwargs 或存储入口。这样能区分“写了某个值”“解析保留了它”和“实际组件使用了它”。资源落地过程见 [启动与容量演算](startup-resources-walkthrough.md)。
