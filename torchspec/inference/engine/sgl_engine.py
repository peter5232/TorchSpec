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

# SGLang 适配器依赖带 spec_training 支持的后端：它执行前向并直接写 Mooncake，本层只整理请求和键。
# 普通 generate 仅做 prefill；真正生成 completion 的训练数据入口位于 sgl_engine_decode.py。

"""
Sgl Ray actor engine for distributed deployment across multiple nodes.

This wraps sgl.Engine (patched sglang) as a Ray actor with placement group support,
parallel to HFEngine. Uses sglang's spec_training mode with mooncake storage.

Accepts pre-tokenized input_ids and loss_mask from batch preprocessing.
"""

import os
import socket
from typing import Any

import ray
import sglang as sgl
import torch
from omegaconf import DictConfig, OmegaConf

from torchspec.inference.engine.base import InferenceEngine
from torchspec.inference.engine.sgl_engine_decode import SglDecodeEngineMixin
from torchspec.ray.ray_actor import RayActor
from torchspec.transfer.mooncake.eagle_store import HIDDEN_STATES_STORAGE_DTYPE
from torchspec.utils.logging import logger, setup_file_logging
from torchspec.utils.misc import get_default_eagle3_aux_layer_ids

# Keys that users might plausibly put in extra_args but are managed by
# TorchSpec.  Used only to emit a warning — the actual protection comes
# from the .update() ordering in init() which overwrites extra_args.
_PROTECTED_ENGINE_KEYS = frozenset(
    {
        "model_path",
        "tp_size",
        "mem_fraction_static",
        "nnodes",
        "port",
        "nccl_port",
        "dist_init_addr",
        "dist_timeout",
        "enable_multimodal",
        "allow_auto_truncate",
        "context_length",
    }
)


_USP_SHARDED_MOONCAKE_ENV_KEYS = (
    "TORCHSPEC_USP_SHARDED_MOONCAKE",
    "TORCHSPEC_USP_SP_SIZE",
    "TORCHSPEC_USP_RING_SIZE",
    "TORCHSPEC_USP_TTT_LENGTH",
    "TORCHSPEC_USP_MAX_SEQ_LENGTH",
)


# 把训练的序列并行布局传给后端写入端；切回非 USP 时清除旧环境变量，避免复用进程残留错误分片配置。
def _configure_usp_sharded_mooncake_env(args: Any, max_seq_length: int | None) -> None:
    # SglEngine.init 必须在 sgl.Engine 创建子进程前调用；例如 Ulysses=2、ring=4
    # 会导出 SP_SIZE=8，而不是 TP 大小，写入端据此生成八个训练 SP rank 的分片键。
    values: dict[str, str] = {}
    if getattr(args, "attention_backend", None) == "usp":
        sp_ring_size = getattr(args, "sp_ring_size", 1)
        values = {
            "TORCHSPEC_USP_SHARDED_MOONCAKE": "1",
            "TORCHSPEC_USP_SP_SIZE": str(getattr(args, "sp_ulysses_size", 1) * sp_ring_size),
            "TORCHSPEC_USP_RING_SIZE": str(sp_ring_size),
            "TORCHSPEC_USP_TTT_LENGTH": str(getattr(args, "ttt_length", 1)),
        }
        if max_seq_length is not None:
            values["TORCHSPEC_USP_MAX_SEQ_LENGTH"] = str(max_seq_length)

    for name in _USP_SHARDED_MOONCAKE_ENV_KEYS:
        if name in values:
            os.environ[name] = values[name]
        else:
            os.environ.pop(name, None)


# 通过 RayActor 部署 SGLang，同时混入 decode 辅助能力；两种数据生产方式共享模型与传输配置。
class SglEngine(SglDecodeEngineMixin, InferenceEngine, RayActor):
    """Ray actor wrapper for sgl.Engine with distributed deployment support.

    Uses patched sglang's spec_training mode to generate training data and store
    it in mooncake. Returns mooncake keys instead of tensors for efficient
    distributed training.

    Accepts pre-tokenized input_ids and loss_mask instead of raw prompts.
    """

    # 保存本节点 GPU 数及跨节点 rank；模型、存储和维度信息都延迟到 init 创建。
    def __init__(
        self,
        args,
        rank: int,
        base_gpu_id: int | None = None,
        num_gpus_per_engine: int = 1,
        node_rank: int = 0,
        engine_group: int = 0,
    ):
        """Store configuration but don't load model yet.

        Args:
            args: Configuration arguments.
            rank: Engine rank for distributed setup.
            base_gpu_id: Base GPU ID from placement group.
            num_gpus_per_engine: Number of GPUs this engine uses (for TP).
            node_rank: Node rank for multi-node TP (0 = head).
            engine_group: Group index to disambiguate multiple engine groups on the same node.
        """
        # 工厂跨节点时一份副本对应多个 actor；本实例 rank 是全 actor 编号，
        # node_rank 才是副本内部节点号，日志身份与 NCCL 拓扑不能混用。
        self.args = args
        self.rank = rank
        self.base_gpu_id = base_gpu_id
        self.num_gpus_per_engine = num_gpus_per_engine
        self.node_rank = node_rank
        self._engine = None
        self._mooncake_config = None
        self._mooncake_store = None
        self._hidden_size = None
        self._store_last_hidden_states = True
        self.local_gpu_id = None
        setup_file_logging("inference", self.rank, group=engine_group)

    # 配置 Mooncake、辅助层和 TP 拓扑后启动 SGLang；普通 prefill 禁用 CUDA graph，decode 分支加入采样相关配置。
    # 端口由工厂预分配，多节点的非零节点参与模型通信但不作为外部请求入口。
    def init(
        self,
        mooncake_config=None,
        dist_init_addr: str | None = None,
        pre_allocated_port: int | None = None,
    ) -> None:
        """Initialize the sgl.Engine on the allocated GPU.

        This is called after the Ray actor is scheduled on a node.

        Args:
            mooncake_config: MooncakeConfig object for distributed storage.
            dist_init_addr: Address for sglang cross-node NCCL init (auto-negotiated by factory).
            pre_allocated_port: Base port pre-allocated by the factory. Required for
                single-node setups; multi-node engines fall back to local scan.
        """
        # 初始化正常返回才可分发请求；_engine 赋值后仍要读配置取得 H，
        # 因此后半段失败可能留下已启动子进程，调用方仍需通过 shutdown 收尾。
        if self.base_gpu_id is not None:
            self.local_gpu_id = self.setup_gpu(self.base_gpu_id)
            logger.info(
                f"SglEngine rank {self.rank}: base_gpu_id={self.base_gpu_id}, "
                f"using local GPU {self.local_gpu_id}"
            )

        self._mooncake_config = mooncake_config
        if mooncake_config is not None:
            logger.info(f"SglEngine rank {self.rank}: received mooncake_config={mooncake_config}")

            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.connect(("8.8.8.8", 80))
                local_ip = s.getsockname()[0]
                s.close()
            except Exception:
                local_ip = "localhost"
                logger.warning(
                    f"SglEngine rank {self.rank}: failed to get local IP, using localhost"
                )

            mooncake_config.local_hostname = local_ip
            mooncake_config.export_env()

            logger.info(
                f"SglEngine rank {self.rank}: mooncake env vars set - "
                f"local_hostname={local_ip}, "
                f"master_server={mooncake_config.master_server_address}, "
                f"metadata_server={mooncake_config.metadata_server}, "
                f"protocol={mooncake_config.protocol}, "
                f"device_name={mooncake_config.device_name}"
            )

            from torchspec.transfer.mooncake.utils import (
                check_mooncake_master_available,
            )

            check_mooncake_master_available(
                mooncake_config.master_server_address,
                mooncake_config.metadata_server,
            )

        # 此开关必须同时影响后端写入和本类返回的字段，否则消费者会等待一个从未写出的 _lhs。
        # 此启动配置决定是否写 last_hidden_states；单次 generate 的 return_last_hidden_states 不改它。
        self._store_last_hidden_states = getattr(self.args, "store_last_hidden_states", True)

        # Get configuration
        mem_fraction = getattr(self.args, "sglang_mem_fraction_static", 0.8)
        pp_size = getattr(self.args, "sglang_pp_size", 1)
        if self.args.aux_hidden_states_layers is not None:
            self.aux_hidden_state_layer_ids = self.args.aux_hidden_states_layers
        else:
            self.aux_hidden_state_layer_ids = get_default_eagle3_aux_layer_ids(
                self.args.target_model_path
            )
            if self.rank == 0:
                logger.info(
                    f"Using default aux hidden state layer ids: {self.aux_hidden_state_layer_ids}"
                )

        assert pp_size == 1, f"pp_size must be 1, got {pp_size}"

        # tp_size: sglang tp_size is the TOTAL TP degree across all nodes
        # e.g. 3 nodes × 8 GPUs → tp_size=24
        nnodes = getattr(self.args, "sglang_nnodes", 1)
        # SGLang 使用整个跨节点副本的 TP 总度数；这里不是单节点 GPU 数。
        tp_size = nnodes * self.num_gpus_per_engine
        configured_tp_size = getattr(self.args, "sglang_tp_size", None)
        if configured_tp_size is not None:
            assert configured_tp_size == tp_size, (
                f"sglang_tp_size ({configured_tp_size}) must equal "
                f"nnodes * num_gpus_per_engine ({nnodes} * {self.num_gpus_per_engine} "
                f"= {tp_size})"
            )

        logger.info(
            f"SglEngine rank {self.rank}: BEFORE init - "
            f"base_gpu_id={self.base_gpu_id}, num_gpus={self.num_gpus_per_engine}, "
            f"tp_size={tp_size}, pp_size={pp_size}, nnodes={nnodes}, node_rank={self.node_rank}, "
            f"aux_hidden_state_layer_ids={self.aux_hidden_state_layer_ids}"
        )

        # Build engine kwargs - base config for spec_training mode.
        # Overridable defaults (e.g. log_level) are set first so that
        # extra_args can override them; protected keys are set after
        # extra_args and cannot be overridden.
        engine_kwargs = {
            "log_level": "warning",
        }

        # Apply extra_args (can override defaults above, but not protected keys)
        extra_args = getattr(self.args, "sglang_extra_args", None)
        if extra_args:
            if isinstance(extra_args, DictConfig):
                extra = OmegaConf.to_container(extra_args, resolve=True)
            else:
                extra = dict(extra_args) if not isinstance(extra_args, dict) else extra_args
            blocked = extra.keys() & _PROTECTED_ENGINE_KEYS
            if blocked:
                logger.warning(
                    f"sglang extra_args contains protected keys that will be ignored: "
                    f"{sorted(blocked)}. These are managed internally by TorchSpec."
                )
                extra = {k: v for k, v in extra.items() if k not in _PROTECTED_ENGINE_KEYS}
            engine_kwargs.update(extra)

        # SGLang's patched scheduler reads these process env vars when writing
        # Mooncake training tensors.
        max_seq_length = getattr(self.args, "max_seq_length", None)
        _configure_usp_sharded_mooncake_env(self.args, max_seq_length)

        # 先接收可覆盖的普通选项，再写集成必需配置，防止外部设置破坏辅助层捕获协议。
        engine_kwargs.update(
            {
                "model_path": self.args.target_model_path,
                "disable_radix_cache": True,
                "enable_return_hidden_states": True,
                # 特征回流｜Qwen3 的 set_eagle3_layers_to_capture 把 [2,4,6] 映射到 [3,5,7]。
                # 它沿用 Qwen2Model.forward，在执行第 i 个块之前采 hidden_states + residual，
                # 所以 i=3 正好拿到块 2 的输出。三个 [127,4096] 沿通道拼成 [127,12288]。
                # 最终 norm 后的 [127,4096] 是另一路。开启辅助层和允许返回特征并不负责筛选有效行。
                "enable_aux_hidden_states": True,
                "aux_hidden_state_layer_ids": self.aux_hidden_state_layer_ids,
                "enable_spec_training_mooncake": True,
                "tp_size": tp_size,
                "pp_size": pp_size,
                "base_gpu_id": self.local_gpu_id,
                "gpu_id_step": 1,
                "mem_fraction_static": mem_fraction,
                "enable_multimodal": getattr(self.args, "sglang_enable_multimodal", False),
                "trust_remote_code": getattr(self.args, "trust_remote_code", True),
                "chunked_prefill_size": -1,
                "allow_auto_truncate": True,
                **({"context_length": max_seq_length} if max_seq_length else {}),
                **(
                    {"spec_training_store_last_hidden_states": False}
                    if not self._store_last_hidden_states
                    else {}
                ),
            }
        )

        # Decode mode: add speculative decoding and performance tuning params
        self._train_with_decode = getattr(self.args, "train_with_decode", False)
        if self._train_with_decode:
            self._build_decode_engine_kwargs(engine_kwargs)
        else:
            engine_kwargs["disable_cuda_graph"] = True

        assert pre_allocated_port is not None, (
            f"SglEngine rank {self.rank}: pre_allocated_port is required "
            "(ports must be pre-allocated by the factory)"
        )
        # HTTP/调度相关端口与 NCCL 端口使用相邻一对；每个 actor 使用工厂分配的不同候选。
        engine_kwargs["port"] = pre_allocated_port
        engine_kwargs["nccl_port"] = pre_allocated_port + 1

        # Multi-node TP support — always set nnodes/node_rank
        engine_kwargs["nnodes"] = nnodes
        engine_kwargs["node_rank"] = self.node_rank
        if nnodes > 1:
            # dist_init_addr: prefer parameter (auto-negotiated by factory), fallback to config
            effective_addr = dist_init_addr or getattr(self.args, "sglang_dist_init_addr", None)
            if effective_addr:
                engine_kwargs["dist_init_addr"] = effective_addr
            sglang_dist_timeout = getattr(self.args, "sglang_dist_timeout", 60)
            engine_kwargs["dist_timeout"] = sglang_dist_timeout
            logger.info(
                f"SglEngine rank {self.rank}: multi-node TP enabled - "
                f"nnodes={nnodes}, node_rank={self.node_rank}, "
                f"dist_init_addr={effective_addr}, dist_timeout={sglang_dist_timeout}"
            )

        # Worker nodes (node_rank >= 1) block forever in _launch_subprocesses
        # unless this env var is set. See sglang's engine.py.
        if self.node_rank >= 1:
            os.environ["SGLANG_BLOCK_NONZERO_RANK_CHILDREN"] = "0"

        # 启动真实引擎及子进程后再取得模型维度；多节点 worker 的非阻塞启动由上方环境开关控制。
        self._engine = sgl.Engine(**engine_kwargs)

        # Get hidden size from model config
        self._hidden_size = self._get_hidden_size_from_engine()

        if hasattr(self._engine, "model_config"):
            model_config = self._engine.model_config
            logger.info(
                f"SglEngine rank {self.rank}: model_config attributes: "
                f"{[attr for attr in dir(model_config) if not attr.startswith('_')]}"
            )
            logger.info(
                f"SglEngine rank {self.rank}: model_config.hidden_size = "
                f"{getattr(model_config, 'hidden_size', 'NOT_FOUND')}"
            )
            logger.info(
                f"SglEngine rank {self.rank}: model_config.num_hidden_layers = "
                f"{getattr(model_config, 'num_hidden_layers', 'NOT_FOUND')}"
            )

        logger.info(
            f"SglEngine rank {self.rank}: initialized from {self.args.target_model_path} "
            f"(tp_size={tp_size}, aux_layers={self.aux_hidden_state_layer_ids}, "
            f"hidden_size={self._hidden_size})"
        )

    # 为每个请求保留一层列表，没有图像的条目用 [] 占位；整批都无图像才返回 None。
    # 例如 [无图, 两张图] 转成 [[], [图甲, 图乙]]，避免后端按首项误判整个批次格式。
    @staticmethod
    def _extract_image_data(multimodal_inputs: list[dict] | None) -> list | None:
        """Extract image_data list from multimodal_inputs for sgl.Engine.

        Returns a list-of-lists so that SGLang's _normalize_image_data always
        takes the "already a list of lists" branch.  Using [] instead of None
        for imageless requests prevents the normalizer from misdetecting the
        format when the first request in the batch has no images.
        """
        # prefill 与 decode 共同调用该转换；这里只读取 images，不转换 videos，
        # 也不验证列表长度，调用方必须让 multimodal_inputs 与当前活动请求顺序保持一致。
        if not multimodal_inputs:
            return None
        image_data = []
        has_images = False
        for mm_input in multimodal_inputs:
            if mm_input and mm_input.get("images"):
                image_data.append(mm_input["images"])
                has_images = True
            else:
                image_data.append([])
        return image_data if has_images else None

    # 解析唯一的文本或 token 输入，为后端传入 max_new_tokens=0，并从返回值读取真实序列长度和发布键。
    # 文本模式无法自行可靠推断 token 数，必须依赖 prompt_tokens；无键时此实现跳过该结果。
    def generate(
        self,
        data_id: str | list[str],
        input_ids_ref: ray.ObjectRef | list[torch.Tensor] | None = None,
        packed_loss_mask_list: list[str] | None = None,
        formatted_prompts: list[str] | None = None,
        return_last_hidden_states: bool = False,
        return_logits: bool = True,
        multimodal_inputs: list[dict] | None = None,
    ) -> list[dict[str, Any]]:
        """Generate training data using spec_training mode.

        Accepts either pre-tokenized input_ids or formatted prompt strings.
        Exactly one of input_ids_ref or formatted_prompts must be set.

        Args:
            data_id: Data ID(s) for the batch.
            input_ids_ref: Ray ObjectRef or list of input_ids tensors.
            packed_loss_mask_list: List of packed loss_mask strings (e.g. "2,3,2,2,1").
            formatted_prompts: List of already chat-template-formatted prompt strings.
            return_last_hidden_states: Whether to return last hidden states (ignored, always in mooncake).
            return_logits: Whether to return target logits (ignored, always in mooncake).

        Returns:
            List of dicts with mooncake_key and tensor metadata.
        """
        # 模型内部写入 Mooncake，本 actor 不调用 put/get；原始 packed_loss_mask 在 token
        # 模式传给后端，但返回字典未直接复制它，不能按 HFRunner 的 mask 透传行为理解此分支。
        if self._engine is None:
            raise RuntimeError("SglEngine not initialized. Call init() first.")

        if (input_ids_ref is None) == (formatted_prompts is None):
            raise ValueError("Exactly one of input_ids_ref or formatted_prompts must be set")

        use_prompts = formatted_prompts is not None

        # 两种输入都转成批次请求，但分词发生位置不同：文本延迟到后端，token 列表已确定长度。
        if use_prompts:
            batch_size = len(formatted_prompts)
        else:
            if isinstance(input_ids_ref, ray.ObjectRef):
                input_ids_list = ray.get(input_ids_ref)
            else:
                input_ids_list = input_ids_ref
            batch_size = len(input_ids_list)

        # 单个批次 ID 展开成带下标的样本 ID；显式 ID 列表必须与批次等长。
        if isinstance(data_id, str):
            data_ids = [f"{data_id}_{i}" for i in range(batch_size)]
        elif len(data_id) == batch_size:
            data_ids = data_id
        else:
            raise ValueError(
                f"data_id length {len(data_id)} does not match batch size {batch_size}"
            )

        if use_prompts:
            logger.debug(
                f"SglEngine rank {self.rank}: prompt mode processing data_ids={data_ids}, "
                f"num_prompts={len(formatted_prompts)}"
            )
            # loss mask is computed during training time based on input_ids.
            engine_kwargs = {
                "prompt": formatted_prompts,
                "spec_training_data_id": data_ids,
                "sampling_params": {"max_new_tokens": 0},
                "return_hidden_states": True,
            }
        else:
            input_ids_list_of_lists = []
            for ids in input_ids_list:
                if ids.dim() == 2 and ids.shape[0] == 1:
                    ids = ids.squeeze(0)
                elif ids.dim() > 2:
                    raise ValueError(f"Unexpected input_ids shape: {ids.shape}")
                input_ids_list_of_lists.append(ids.tolist())

            logger.debug(
                f"SglEngine rank {self.rank}: processing data_ids={data_ids}, "
                f"seq_lengths={[len(ids) for ids in input_ids_list_of_lists]}"
            )
            engine_kwargs = {
                "input_ids": input_ids_list_of_lists,
                "spec_training_data_id": data_ids,
                "packed_loss_mask": packed_loss_mask_list,
                "sampling_params": {"max_new_tokens": 0},
                "return_hidden_states": True,
            }

        # 图像列表保留与文本相同的批次位置，不能只收集有图样本而改变顺序。
        image_data = self._extract_image_data(multimodal_inputs)
        if image_data is not None:
            engine_kwargs["image_data"] = image_data

        # prefill 的 token 是完整已知训练文本，例如 [a,b,c,d] 只捕获这四个位置；
        # max_new_tokens=0 不表示省略 forward，表示此入口没有新增 completion 的训练监督。
        # 以因果模型为例，给定 [a,b,c,d]，可以并行计算四行表示，因为每个输入 token 都已知。
        # 因果掩码让 b 行只能看 a、b，故即使 c、d 也在同一次前向里，b 行仍可用于预测 c。
        # 仓库的 SGLang v0.5.14 补丁在训练用 extend 分支保留所有行，跳过词表投影和采样，
        # 给调度器一个占位 EOS。它不属于 origin_input_ids，也不会给训练特征多加一行。
        results = self._engine.generate(**engine_kwargs)

        # Extract mooncake keys and construct shapes based on actual sequence length
        outputs = []
        for i, result in enumerate(results):
            # 看补丁的 _append_prefill_hidden_states：若两条完整请求长度为 3、2，且从偏移 0 开始，
            # 拼在一起的五行先切 [0:3]、再切 [3:5]，末层特征也沿用相同偏移。这里的 i=1 对应
            # 第二条请求的键，不能拿它当作隐藏张量的起始行。键由后端在 data_id 后追加随机串生成。
            store_keys = result["meta_info"].get("spec_training_mooncake_store_keys", [])
            # 缺键会少返回一项；InferenceManager 随后发现数量不等，整批标失败。
            # 若未来改写这里，不能只删除 B 的回包却让 [A,C] 与输入 [A,B,C] 按位置配对。
            if not store_keys:
                logger.error(
                    f"SglEngine rank {self.rank}: ERROR: No mooncake keys returned for "
                    f"data_id={data_ids[i]}. Training may be corrupted."
                )
                continue

            logger.debug(
                f"SglEngine rank {self.rank}: result meta_info keys: {list(result['meta_info'].keys())}"
            )

            # 当前实现允许一个后端结果返回多个存储键；普通 prefill 路径缺键会跳过，与 decode 保留 None 的行为不同。
            for key in store_keys:
                seq_len = result["meta_info"].get("prompt_tokens")
                if seq_len is None:
                    if use_prompts:
                        raise RuntimeError(
                            f"SglEngine rank {self.rank}: 'prompt_tokens' missing from "
                            f"meta_info for data_id={data_ids[i]}. The engine must report "
                            f"prompt_tokens when using formatted_prompts (defer_tokenization mode)."
                        )
                    else:
                        seq_len = len(input_ids_list_of_lists[i])

                # 以后端实际 prompt_tokens 为准，避免自动截断或图像展开后仍按原输入长度声明字节数。
                tensor_shapes = self._get_tensor_shapes(seq_len)
                logger.debug(
                    f"SglEngine rank {self.rank}: mooncake_key={key}, seq_len={seq_len}, "
                    f"tensor_shapes={tensor_shapes}"
                )

                # 这里按配置推导 shape，并未读回或校验物理对象；元数据正确依赖已安装的后端捕获补丁。
                output = {
                    "mooncake_key": key,
                    "tensor_shapes": tensor_shapes,
                    "tensor_dtypes": self._get_tensor_dtypes(),
                }
                if getattr(self.args, "attention_backend", None) == "usp":
                    output["metadata"] = {"usp_sharded": True}
                outputs.append(output)

        logger.debug(
            f"SglEngine rank {self.rank}: generated {len(outputs)} mooncake keys "
            f"for data_ids={data_ids}"
        )
        return outputs

    # 只检查 SGLang 实例是否存在，并未验证子进程是否还能执行前向。
    def health_check(self, timeout: float = 5.0) -> bool:
        """Check if the engine is healthy."""
        # 此处不查询 tokenizer_manager、worker PID 或存储服务；timeout 接口参数没有参与计算。
        return self._engine is not None

    # 关闭存储与 SGLang 子进程，再清空引用，避免 actor 退出后继续占用设备。
    def shutdown(self) -> None:
        """Clean up resources."""
        # 本文件的 init 并不赋值 _mooncake_store，主要存储在补丁子进程内；
        # 通常该第一分支为空，真正关闭子进程及其资源依赖后面的 sgl.Engine.shutdown。
        if self._mooncake_store is not None:
            self._mooncake_store.close()
            self._mooncake_store = None
        # 顺序是调用后端退出，再置空引用；shutdown 若抛错，下行不会执行，health 仍可能看到旧对象。
        if self._engine is not None:
            self._engine.shutdown()
            self._engine = None
        logger.info(f"SglEngine rank {self.rank}: shutdown complete")

    # 返回 rank、GPU 基址和 hidden_size 等小型状态，供控制端诊断。
    def get_status(self) -> dict:
        """Get engine status."""
        # 状态字段中没有 node_rank，因此多节点诊断仍需结合工厂拓扑；
        # 非 head actor 也可 initialized=True，但不会被返回给 InferenceManager 分发请求。
        return {
            "rank": self.rank,
            "initialized": self._engine is not None,
            "base_gpu_id": self.base_gpu_id,
            "hidden_size": self._hidden_size,
        }

    # 从模型配置读取隐藏维度；多模态配置若把文本模型嵌在 text_config 内则向内查找。
    def _get_hidden_size_from_engine(self) -> int:
        """Get hidden size from the model config using AutoConfig.

        Returns:
            Hidden size dimension.
        """
        # 函数名虽提 engine，实际重新读取 AutoConfig，不访问 GPU 上的权重；
        # 找不到 H 会返回 None，_get_tensor_shapes 才给出明确的未初始化错误。
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            self.args.target_model_path,
            trust_remote_code=getattr(self.args, "trust_remote_code", True),
        )
        hidden_size = getattr(config, "hidden_size", None)
        if hidden_size is None:
            text_config = getattr(config, "text_config", None)
            if text_config is not None:
                hidden_size = getattr(text_config, "hidden_size", None)
        return hidden_size

    # 为单样本构造 [S, K×H] 辅助隐状态、[S] token 和可选 [S, H] 最后隐状态。
    # 例如三层、H=4096 时最后一维为 12288，而不是新增一个大小为 3 的层轴。
    def _get_tensor_shapes(self, seq_len: int) -> dict:
        """Get tensor shapes for mooncake metadata.

        Args:
            seq_len: Sequence length for this sample (prompt length in prefill mode,
                or prompt + completion - 1 in decode mode).

        Returns:
            Dict mapping tensor names to shapes.
        """
        # prefill 与 decode 都复用此函数，区别只在上游传入的 seq_len；
        # 它不检查物理对象，也不根据 USP 分片缩短 S，分片解释还需返回 metadata 中的 usp_sharded 标记。
        aux_hidden_state_layer_ids = self.aux_hidden_state_layer_ids
        num_aux_layers = len(aux_hidden_state_layer_ids)
        if self._hidden_size is None:
            raise ValueError(
                f"SglEngine rank {self.rank}: hidden_size not initialized. Call init() first."
            )
        hidden_size = self._hidden_size

        # Concatenated hidden states from all aux layers
        # Sglang concatenates hidden states from all specified layers along the last dimension
        # S=5、K=3、H=16、BF16：aux 有5*48*2=480字节，last另占5*16*2=160字节。
        # 这只计算字段payload，不含协议开销；错误地多加batch或层轴会改变消费者分配/解释的形状。
        # 推理样本｜P=127、C=9，调用方报 S=135，需要 135×12288 个辅助特征元素。
        # 核对写端时先看 patches/sglang/v0.5.14/sglang.patch 的 _append_prefill_hidden_states，
        # 那里按 origin_input_ids 取 127 行。若只写了这部分就少 8×12288×2=196608 字节（BF16）。
        # 下方只构造读端期望，无法补出生成段。不能凭返回了键就断言当前后端支持完整 decode 落盘。
        concat_hidden_size = num_aux_layers * hidden_size

        # IMPORTANT: Sglang stores tensors WITHOUT batch dimension in mooncake
        # We must request the SAME shapes that sglang stored, otherwise we get size mismatch
        # The collator will add batch dimension when needed
        shapes = {
            "hidden_states": (seq_len, concat_hidden_size),  # 2D without batch dim
            "input_ids": (seq_len,),  # 1D without batch dim
        }
        if self._store_last_hidden_states:
            shapes["last_hidden_states"] = (seq_len, hidden_size)
        return shapes

    # 按存储协议声明隐状态 BF16、token int64；是否包含最后隐状态与 shape 开关保持一致。
    def _get_tensor_dtypes(self) -> dict:
        """Get tensor dtypes for mooncake metadata."""
        # 本方法只声明 wire dtype，没有执行张量转换；
        # 后端补丁必须实际按 BF16 写入，模型权重为 FP16 并不能改变这里的读取协议。
        dtypes = {
            "hidden_states": HIDDEN_STATES_STORAGE_DTYPE,
            "input_ids": torch.long,
        }
        if self._store_last_hidden_states:
            dtypes["last_hidden_states"] = HIDDEN_STATES_STORAGE_DTYPE
        return dtypes
