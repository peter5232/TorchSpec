# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# 直接调用 HFTargetModel 提取 teacher 输出，再按样本写入 EagleMooncakeStore。
# 模型在 no_grad 下工作；这里的 generate 是一次已知序列前向，不是逐 token 采样循环。

"""
HF inference runner for generating training data from pre-tokenized inputs.

Uses HFTargetModel with HuggingFace backend. Accepts pre-tokenized input_ids
and packed_loss_mask, runs inference to extract hidden states and logits,
then stores tensors in mooncake and returns keys.
"""

import os
import uuid
from typing import Any, Optional

import torch
import torch.distributed as dist

from torchspec.config.inference_config import HFInferenceConfig
from torchspec.config.mooncake_config import MooncakeConfig
from torchspec.models.target import HFTargetModel
from torchspec.transfer.mooncake.eagle_store import EagleMooncakeStore
from torchspec.utils.logging import logger


# 持有目标模型与可选存储客户端；没有 Mooncake 时可直接返回张量，便于理解数据契约。
class HFRunner:
    """Inference engine that generates training data from pre-tokenized inputs.

    This engine wraps HFTargetModel and produces training data
    (hidden_states, last_hidden_states, etc.) from pre-tokenized input_ids and loss_mask.
    Supports distributed inference with tensor parallelism.

    When mooncake_store is provided, tensors are stored there and keys are returned.
    This is the recommended mode for async training.
    """

    # 接收模型配置及可复用的存储实例，显式记录未加载模型的初始状态。
    def __init__(
        self,
        config: HFInferenceConfig,
        mooncake_store: Optional[EagleMooncakeStore] = None,
    ):
        """
        Args:
            config: HFInferenceConfig with model and backend settings.
            mooncake_store: Optional pre-initialized mooncake store for tensor storage.
                           If provided, uses this store directly.
                           If None and config.mooncake_config is set, initializes store during setup().
        """
        # HFEngine.init 通过 from_pretrained 构造这里；注入 store 与配置里待创建 store 是两种来源，
        # 但 shutdown 统一关闭当前引用，调用方需避免多个 runner 共享同一客户端后分别关闭。
        self.config = config
        self.mooncake_store = mooncake_store
        self.target_model: Optional[HFTargetModel] = None
        self._initialized = False

    # 优先使用传入配置，否则读取 runner 配置；在当前 CUDA 设备初始化存储并保存引用。
    def init_mooncake_store(
        self,
        mooncake_config: Optional[MooncakeConfig] = None,
    ) -> EagleMooncakeStore:
        """Initialize and setup an EagleMooncakeStore.

        Args:
            mooncake_config: Optional config. If None, uses config.mooncake_config.

        Returns:
            Initialized EagleMooncakeStore instance.
        """
        # setup 使用当前 CUDA 设备而非配置中的远端 rank；先完成 setup 才赋给 self，
        # 若 setup 抛错，runner 还没接管这个局部 store 的引用。
        if mooncake_config is None:
            mooncake_config = self.config.mooncake_config

        if mooncake_config is None:
            raise ValueError(
                "mooncake_config must be provided either in HFInferenceConfig "
                "or as argument to init_mooncake_store()"
            )

        store = EagleMooncakeStore(mooncake_config)
        store.setup(device=torch.cuda.current_device())
        self.mooncake_store = store

        tp_rank = self._get_tp_rank()
        logger.info(f"[Rank {tp_rank}] EagleMooncakeStore initialized")

        return store

    # 把路径、精度和捕获层转成 HFInferenceConfig，再立即 setup。
    # 阅读时注意这里接收的 kwargs 未继续传给 setup，实际模型加载参数以 _setup_target_model 为准。
    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        torch_dtype: torch.dtype = None,
        max_seq_length: int = 8192,
        trust_remote_code: bool = False,
        aux_hidden_states_layers: Optional[list[int]] = None,
        mooncake_config: Optional[MooncakeConfig] = None,
        mooncake_store: Optional[EagleMooncakeStore] = None,
        **kwargs,
    ) -> "HFRunner":
        """Create HFRunner from a pretrained model path.

        Args:
            pretrained_model_name_or_path: Path to pretrained model.
            torch_dtype: Data type for model weights.
            max_seq_length: Maximum sequence length.
            trust_remote_code: Whether to trust remote code.
            aux_hidden_states_layers: Layers to capture auxiliary hidden states from.
            mooncake_config: Optional MooncakeConfig for initializing mooncake store.
            mooncake_store: Optional pre-initialized mooncake store for tensor storage.
            **kwargs: Additional arguments passed to HFTargetModel.from_pretrained.

        Returns:
            Initialized HFRunner instance.
        """
        # HFEngine 将远程配置收口到此处；torch_dtype=None 与未识别的 dtype 都保留初值 BF16，
        # 不是自动沿用模型文件 dtype。额外 kwargs 当前仅被签名接收，不影响加载。
        dtype_str = "bfloat16"
        if torch_dtype == torch.float16:
            dtype_str = "float16"
        elif torch_dtype == torch.float32:
            dtype_str = "float32"

        config = HFInferenceConfig(
            model_path=pretrained_model_name_or_path,
            max_seq_length=max_seq_length,
            torch_dtype=dtype_str,
            trust_remote_code=trust_remote_code,
            aux_hidden_states_layers=aux_hidden_states_layers,
            mooncake_config=mooncake_config,
        )

        engine = cls(config=config, mooncake_store=mooncake_store)
        engine.setup()
        return engine

    # 替换后续样本使用的存储实例；此方法本身不初始化或关闭被替换的客户端。
    def set_mooncake_store(self, mooncake_store) -> None:
        """Set or update the mooncake store for tensor storage."""
        # 此注入入口不调用 flush；替换前的在途写入仍由原 store 管理，
        # 调用方应保存旧引用并完成其收尾，不能期望赋值自动转移后台 Future。
        self.mooncake_store = mooncake_store

    # 通过初始化标志避免重复加载；先准备模型，再按配置补建存储，最后宣告就绪。
    def setup(self) -> None:
        """Initialize target model and mooncake store."""
        # from_pretrained、generate 首次调用及 __enter__ 都经过这个入口；
        # 只有模型和可选存储都成功才置位，所以模型已加载但存储失败时下一次 setup 会重新进模型加载。
        if self._initialized:
            return

        self._setup_target_model()
        self._init_mooncake_store_if_configured()
        self._initialized = True

    # 只有配置了 Mooncake 且没有外部提供 store 时才建立连接，保留调用方注入的实例。
    def _init_mooncake_store_if_configured(self) -> None:
        """Initialize mooncake store if config is provided but store doesn't exist."""
        # setup 调用此函数时目标模型已准备好；没有 Mooncake 配置是明确的本地张量返回路径，
        # 不在这里强制启动 master 或补造默认连接。
        if self.mooncake_store is None and self.config.mooncake_config is not None:
            self.init_mooncake_store()

    # 已初始化分布式时使用进程组 rank，否则读取 LOCAL_RANK，最后退到单进程 rank 0。
    def _get_tp_rank(self) -> int:
        """Get tensor parallel rank from distributed context or environment."""
        # 这里 dist.get_rank() 未传 group，取的是默认进程组 rank，不保证等于某个 TP 子组的 rank；
        # 当前主要用于存储初始化/关闭日志，不能据函数名推断它已建立 TP 并行。
        if dist.is_initialized():
            return dist.get_rank()
        local_rank = os.environ.get("LOCAL_RANK")
        if local_rank is not None:
            return int(local_rank)
        return 0

    # 按本类 rank 解析规则判断是否为通信主 rank；这不是额外建立的并行进程组。
    def _is_main_rank(self) -> bool:
        """Check if this is the main rank (rank 0) for communication."""
        # 这是对 _get_tp_rank 的布尔封装；当前 generate/put 并未以此过滤非零 rank，
        # 因此不要把本辅助函数的存在当作只由主 rank 发布样本的实现依据。
        return self._get_tp_rank() == 0

    # 将配置中的精度字符串转成 torch.dtype，加载 HFTargetModel 并设置辅助层捕获点。
    def _setup_target_model(self) -> None:
        """Initialize HFTargetModel."""
        # setup 唯一在这里创建 HFTargetModel；from_pretrained 的 max_seq_length 和
        # trust_remote_code 没有在这次调用透传，数据长度和加载信任策略须以目标模型实际实现为准。
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.config.torch_dtype, torch.bfloat16)

        # 贯穿样本｜HFEngine.init 没传 torch_dtype，所以上面的映射得到 torch.bfloat16。
        # Qwen3-8B 按此精度加载。下面的 None 让教师根据自身层数选层，与草稿模型层数无关。
        self.target_model = HFTargetModel.from_pretrained(
            pretrained_model_name_or_path=self.config.model_path,
            torch_dtype=torch_dtype,
        )
        # 层号是 decoder block 的零基输出位置，而不是 HF output_hidden_states tuple 下标。
        # 例如选 [1,3,5] 就 hook 三个 block 的输出并按此顺序拼接；final norm 另设 hook。
        self.target_model.set_aux_hidden_states_layers(self.config.aux_hidden_states_layers)

    # 同时更新配置和已加载目标模型，让后续前向使用同一组捕获层。
    def set_aux_hidden_states_layers(self, layers: Optional[list[int]]) -> None:
        """Update the auxiliary hidden states layers to capture."""
        # 未 setup 时只保存配置，已 setup 时重新配置目标模型 hook；
        # 不是从已生成的 hidden 张量里重新切列，后续前向结果才采用新层集合。
        self.config.aux_hidden_states_layers = layers
        if self.target_model is not None:
            self.target_model.set_aux_hidden_states_layers(layers)

    # 先把输入搬到 CUDA，再逐样本收集 hidden_states、target、input_ids 和最后隐状态。
    # 有存储时每条样本使用 UUID，返回真实写入后的 shape/dtype；末尾 flush 后才把键交给消费者。
    @torch.no_grad()
    def generate(
        self,
        data_id: str,
        input_ids_list: list[torch.Tensor],
        packed_loss_mask_list: list[str],
    ) -> list[dict[str, Any]]:
        """Generate training data from pre-tokenized inputs.

        Args:
            input_ids_list: List of input_ids tensors, one per sample.
            packed_loss_mask_list: List of packed loss_mask strings, one per sample (passed through).

        Returns:
            If mooncake_store is set:
                List of dicts with mooncake_key, tensor_shapes, tensor_dtypes, packed_loss_mask.
            Otherwise:
                List of dicts with "tensors" key containing tensor data.
        """
        # InferenceManager 经 HFEngine 到此处；_run_inference 先返回所有样本结果，随后才逐个 put，
        # 因此批内 GPU 输出会同时存活一段时间，并不是前向一条立即释放一条的流式流水线。
        assert input_ids_list is not None, "input_ids_list must not be None"
        assert packed_loss_mask_list is not None, "packed_loss_mask_list must not be None"

        if not self._initialized:
            self.setup()

        # “批次”在此是请求列表：长5和长3的两条输入不会合成[2,5]再补padding。
        # 原来已在 CUDA 的张量不会迁移设备；调用方仍需让它与当前模型的设备安排一致。
        # 贯穿样本｜local_000000 的 124 个 ID 一起复制到教师卡，包含已经写好的整段回答。
        # 下面先跑完列表里所有前向，再逐条 put，所以第一条的输出会在后续前向期间留在显存。
        input_ids_list = [ids.cuda() if not ids.is_cuda else ids for ids in input_ids_list]

        # 先取得完整 teacher 输出；这里不做优化器更新，也不为 teacher 构建梯度图。
        inference_outputs = self._run_inference(
            input_ids=input_ids_list,
        )

        results = []
        for i, sample in enumerate(inference_outputs):
            if self.mooncake_store is not None:
                # 每次发布用新 UUID，即使同一 data_id 重放也不覆盖尚未消费的旧样本。
                key = str(uuid.uuid4())
                # 无存储分支保留 [1,S,...]；Mooncake 分支应以 put 返回的真实 shape 为准，
                # 不把 runner 局部 batch 维硬编码进网络协议，也不把 None 的 target 当作已写字段。
                # 贯穿样本｜用 K 代指本次 UUID。跟到 EagleMooncakeStore.put 看 K_hs、K_ids、K_lhs。
                # 回包只携带 K、形状、类型和原串 "28,96"。下游用 i 配回 data_id，flush 成功后才返回整批。
                store_meta = self.mooncake_store.put(
                    key=key,
                    hidden_states=sample["hidden_states"],
                    target=sample["target"],
                    input_ids=sample["input_ids"],
                    last_hidden_states=sample["last_hidden_states"],
                )

                results.append(
                    {
                        "mooncake_key": key,
                        "tensor_shapes": store_meta["shapes"],
                        "tensor_dtypes": store_meta["dtypes"],
                        "packed_loss_mask": packed_loss_mask_list[i],
                    }
                )
            else:
                # 无远端 store 时保留原张量，便于单进程调用；此分支没有 Mooncake 键。
                results.append({"tensors": sample, "packed_loss_mask": packed_loss_mask_list[i]})

        if self.mooncake_store is not None:
            # 批次内多个 put 可先异步进行，到这里统一等待并暴露错误，再让控制端看到可消费的键。
            self.mooncake_store.flush()

        return results

    # 把一维 token 补成 [1, S]，每条独立前向，因此这里不需要跨样本 padding。
    # attention_mask 和内部 loss_mask 都为全一；用户提供的训练 mask 由外层作为元数据保留。
    def _run_inference(
        self,
        input_ids: list[torch.Tensor],
    ) -> list[dict[str, torch.Tensor]]:
        """Run inference using HFTargetModel.

        Args:
            input_ids: List of input token ID tensors, one per sample.

        Returns:
            List of dicts, one per sample, each containing tensors at original length.
        """
        # 返回列表保持输入顺序且不截断；本入口不会根据 packed_loss_mask 跳过 teacher 计算，
        # mask 只限制后续训练 loss，而每个已知 token 的上下文仍需参与因果前向。
        # 贯穿样本｜preprocess_conversations 早已用 [None, :] 补出 [1,124]，这里跳过 unsqueeze。
        # ids[0,32:36] 是实测的 [21396,3405,911,25185]。下文教师特征形状由模型配置推算。
        input_ids = [ids.unsqueeze(0) if ids.dim() == 1 else ids for ids in input_ids]

        results = []
        for ids in input_ids:
            # 贯穿样本｜两个 ones_like 都是 int64[1,124]，包括不计损失的前 28 位。
            # 只有 attention_mask 随 ID 送进 HF 模型。临时 loss_mask 扩成 [1,124,1] 后未选入下方 results，
            # 训练用的 28 个 0、96 个 1 仍由外层 packed_loss_mask_list 提供。
            attention_mask = torch.ones_like(ids)
            loss_mask = torch.ones_like(ids)

            # 例 S=5、H=16、捕获3层：aux=[1,5,48]，last=[1,5,16]，token=[1,5]。
            # 全一 attention_mask 只是没有 padding；实际因果性由目标模型实现，不是这里改成双向。
            # 这里的 generate_eagle3_data 只跑一次教师 forward。use_cache=False 省去为下一步
            # 保留 K/V，注意力在这一次计算中仍然使用 K/V。output_hidden_states=False 也不妨碍
            # forward hook 读取选定 block 的输出，例如索引 1 就挂到 layers[1]，即第二个 block。
            output = self.target_model.generate_eagle3_data(
                input_ids=ids,
                attention_mask=attention_mask,
                loss_mask=loss_mask,
            )

            # 当前 HFTargetModel 返回的 target 默认为 None；模型内部可能算过 logits，
            # 但这里不会把它们保存为监督分布。消费者需要时用 post-norm last_hidden_states 接教师 head。
            results.append(
                {
                    "input_ids": output.input_ids,
                    "hidden_states": output.hidden_states,
                    "target": output.target,
                    "last_hidden_states": output.last_hidden_states,
                }
            )

        return results

    # 关闭拥有的存储、放开模型引用并重置初始化标志；再次 setup 可以重新加载。
    def shutdown(self) -> None:
        """Clean up resources including mooncake store."""
        # 即使 store 是构造时注入的现有实例，也会在这里 close；没有“借用不拥有”的独立分支。
        # 释放本地连接并不遍历删除之前写出的 UUID 对象，样本回收属于消费端生命周期。
        # 释放模型引用不会主动销毁进程组，也不调用 torch.cuda.empty_cache；
        # 已经返回给本地调用方的张量仍可持有独立存储，shutdown 不会撤销它们。
        if self.mooncake_store is not None and hasattr(self.mooncake_store, "close"):
            self.mooncake_store.close()
            tp_rank = self._get_tp_rank()
            logger.info(f"[Rank {tp_rank}] EagleMooncakeStore closed")
            self.mooncake_store = None

        if self.target_model is not None:
            self.target_model = None

        self._initialized = False

    # 进入上下文时确保模型和存储已准备好，并返回当前 runner。
    def __enter__(self):
        """Context manager entry."""
        # with HFRunner(...) as runner 的绑定值就是 self；setup 的异常会在进入 with 体之前传播，
        # Python 此时不会调用本对象的 __exit__。
        self.setup()
        return self

    # 离开上下文总是回收资源；返回 False 表示不吞掉上下文中的原始异常。
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        # 调用 shutdown 若自己抛错会覆盖 with 体的异常传播；只有正常返回 False 才明确不吞原异常。
        self.shutdown()
        return False
