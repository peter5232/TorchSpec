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

# 训练端只加载冻结教师 LM head，以及输入为 pre-norm 时需要的 final norm，避免复制整台教师模型。
# 分布式加载先达成全 rank 成功/失败共识，再广播同构参数；缺 norm 属于正确性错误。
import glob
import json
import logging
import os
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig

logger = logging.getLogger(__name__)


class _TargetRMSNorm(nn.Module):
    """Weight-only RMSNorm used when remote model construction is unavailable."""

    # 为无法从完整架构提取 norm 的教师建立等价 weight-only RMSNorm，eps 来自教师配置。
    # TargetLMHead._create_norm_module 无法提取原生 norm 时的后备结构；这里只初始化 gamma，真实教师参数仍需后续加载或广播。
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    # float32 求均方并归一化，回输入 dtype 后乘缩放权重，保持教师 RMSNorm 的运算顺序。
    # trainer 显式读取 verifier_norm 才调用；输入须是 pre-norm 状态，TargetLMHead.forward 不会隐式执行该归一化。
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(dim=-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class TargetLMHead(nn.Module):
    """
    Efficiently loads only the lm_head from a pretrained model.
    Used for computing logits from last_hidden_states in the trainer.

    When ``load_norm=True``, also loads the final RMSNorm weights so the
    trainer can normalise pre-norm hidden states before the lm_head projection.
    That load fails closed: an unavailable norm is an error rather than a
    warning, since silently skipping it trains against the wrong targets.
    """

    # 保留完整多模态配置用于架构重建，另取 text_config 决定 H/V，并初始化可选 norm=None。
    # from_pretrained 或同步加载的非零 rank 构造；只分配 head，norm 初始为 None，不代表当前教师一定没有最终 norm。
    def __init__(self, config):
        super().__init__()
        # Both configs are kept: ``model_config`` is what ``AutoModelForCausalLM``
        # needs to rebuild multimodal architectures (whose remote code expects the
        # outer wrapper), while ``config`` is the text sub-config carrying the
        # hidden/vocab sizes this module actually allocates against.
        self.model_config = config
        self.config = getattr(config, "text_config", config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.norm: nn.Module | None = None

    # 解析配置、定位本地/Hub 权重，加载 head 和按需 norm，再转设备/dtype、eval 并冻结全部参数。
    # load_synced_target_lm_head 仅在 rank0 调用；返回 eval 且冻结的模块，加载 norm 的选择由存储特征边界决定。
    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        lm_head_key: str = "lm_head.weight",
        norm_key: str = "model.norm.weight",
        load_norm: bool = False,
        cache_dir: Optional[str] = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        trust_remote_code: bool = False,
    ) -> "TargetLMHead":
        config = AutoConfig.from_pretrained(
            model_path, cache_dir=cache_dir, trust_remote_code=trust_remote_code
        )
        instance = cls(config)

        local_model_path = model_path
        if not os.path.exists(local_model_path):
            try:
                local_model_path = snapshot_download(repo_id=model_path, cache_dir=cache_dir)
            except Exception:
                pass

        instance._load_lm_head(local_model_path, lm_head_key)

        if load_norm:
            instance._init_and_load_norm(local_model_path, norm_key)

        instance.to(device=device, dtype=dtype)
        instance.eval()
        instance.requires_grad_(False)

        return instance

    # 优先从索引定位指定 head key 的分片，无索引则选单文件；缺键/文件直接报错。
    # from_pretrained 调用以定位包含 head 的分片；不做 tied embedding 的自动替代，所给 lm_head_key 必须真实存在。
    def _load_lm_head(self, model_path: str, lm_head_key: str):
        index_files = glob.glob(os.path.join(model_path, "*.index.json"))

        if index_files:
            with open(index_files[0], "r") as f:
                index = json.load(f)
            weight_map = index.get("weight_map", {})
            if lm_head_key in weight_map:
                file_path = os.path.join(model_path, weight_map[lm_head_key])
                self._load_key_from_file(file_path, lm_head_key)
            else:
                raise KeyError(
                    f"lm_head_key '{lm_head_key}' not found in weight_map. "
                    f"Available keys: {list(weight_map.keys())[:10]}..."
                )
        else:
            safetensors = glob.glob(os.path.join(model_path, "*.safetensors"))
            bins = glob.glob(os.path.join(model_path, "*.bin"))
            target_file = safetensors[0] if safetensors else (bins[0] if bins else None)
            if target_file:
                self._load_key_from_file(target_file, lm_head_key)
            else:
                raise FileNotFoundError(f"No checkpoint file found in {model_path}")

    # 读取 safetensors 单张量或 bin 字典中的 key，copy 到 head 参数；不允许保留随机初始化头继续训练。
    # _load_lm_head 完成文件选择后调用；参数以 copy_ 原地覆盖，缺键直接报错，不把初始随机 head 当成成功恢复。
    def _load_key_from_file(self, file_path: str, key: str):
        tensor = None
        if file_path.endswith(".safetensors"):
            with safe_open(file_path, framework="pt") as f:
                if key in f.keys():
                    tensor = f.get_tensor(key)
        else:
            state_dict = torch.load(file_path, map_location="cpu")
            if key in state_dict:
                tensor = state_dict[key]
                del state_dict

        if tensor is not None:
            self.lm_head.weight.data.copy_(tensor)
        else:
            raise KeyError(f"Key {key} not found in {file_path}")

    # 非 rank0 构建与加载 rank 相同的 norm 参数结构，分配 CPU 空存储后填 1，等待广播真正权重。
    # 同步加载中非零 rank 使用；这里只建与 rank0 同形的容器，ones 是广播前占位，不能拿来代表教师 norm 权重。
    def _init_norm_structure(self) -> None:
        """Create the norm module structure (no weights loaded).

        Used by non-rank-0 processes so that ``parameters()`` yields the
        same count as rank 0 before the broadcast sync. A rank that silently
        ends up with fewer parameters than rank 0 deadlocks that broadcast
        loop, so a missing norm is fatal here rather than a warning.
        """
        norm_module = self._create_norm_module()
        if norm_module is None:
            raise RuntimeError(
                "No final norm structure is available for "
                f"model_type={getattr(self.config, 'model_type', 'unknown')}"
            )
        self.norm = norm_module.to_empty(device="cpu")
        torch.nn.init.ones_(self.norm.weight)

    # 创建真实 norm 模块并载入指定权重；任何失败都清空 norm 后抛错，避免对 pre-norm 状态直接投影。
    # from_pretrained(load_norm=True) 调用；失败清空 self.norm 并抛错，同步外层随后把失败状态通知其他 rank。
    def _init_and_load_norm(self, model_path: str, norm_key: str) -> None:
        """Create the final norm module and load its checkpoint weight.

        ``load_norm=True`` is a correctness requirement for pre-norm hidden
        states — training against unnormalised ones silently learns against the
        wrong targets — so any construction or weight-loading failure is fatal.
        """
        try:
            norm_module = self._create_norm_module()
            if norm_module is None:
                raise RuntimeError(
                    "No final norm found for "
                    f"model_type={getattr(self.config, 'model_type', 'unknown')}"
                )

            self.norm = norm_module.to_empty(device="cpu")
            self._load_key_into(model_path, norm_key, self.norm.weight)

        except Exception as e:
            self.norm = None
            raise RuntimeError(
                f"Failed to load verifier norm key {norm_key!r} from {model_path!r}"
            ) from e

    # 优先从完整模型架构提取 norm，失败时仅在配置含 hidden_size/rms_norm_eps 时构造 RMSNorm 替代。
    # 真实加载与结构占位两个入口共用；返回模块结构或 None，不在这里读取 checkpoint，meta 参数由外层 to_empty 物化。
    def _create_norm_module(self) -> "nn.Module | None":
        """Create the model final norm, with a config-driven RMSNorm fallback.

        Architecture introspection needs the full model to be constructible,
        which fails for targets whose remote code cannot be instantiated from
        config alone. Every such architecture seen so far still ends in a plain
        RMSNorm, so rebuild it from ``hidden_size``/``rms_norm_eps`` instead of
        dropping normalisation entirely.
        """
        architecture_error = None
        # 优先使用模型原生 norm 类型，meta 构造失败时记录异常供 fallback 日志或最终错误使用。
        try:
            norm_module = self._extract_norm_from_architecture()
        except Exception as exc:
            architecture_error = exc
            norm_module = None

        if norm_module is not None:
            return norm_module

        hidden_size = getattr(self.config, "hidden_size", None)
        rms_norm_eps = getattr(self.config, "rms_norm_eps", None)
        # 只有配置给出 RMSNorm 所需关键信息时才可重建，不能对未知归一化结构随意假设。
        if hidden_size is not None and rms_norm_eps is not None:
            # 没有合法 fallback 时传播架构构造失败原因；静默不做 norm 会训练错误教师分布。
            if architecture_error is not None:
                logger.warning(
                    "Final-norm architecture extraction failed; using a "
                    "config-driven RMSNorm fallback (hidden_size=%s, eps=%s): %s",
                    hidden_size,
                    rms_norm_eps,
                    architecture_error,
                )
            return _TargetRMSNorm(hidden_size=hidden_size, eps=rms_norm_eps)

        if architecture_error is not None:
            raise RuntimeError(
                "Failed to construct the target model final norm"
            ) from architecture_error

        return None

    # 在 meta 设备只建立结构，逐层解开 model/language_model 包装并寻找 norm，不分配完整模型权重。
    # _create_norm_module 的优先路径；返回的 norm 持有自身模块引用，删除 skeleton 不会删除这个被返回的子模块。
    def _extract_norm_from_architecture(self) -> "nn.Module | None":
        """Instantiate the model on meta device and return the final norm module."""
        from transformers import AutoModelForCausalLM

        with torch.device("meta"):
            skeleton = AutoModelForCausalLM.from_config(
                self.model_config,
                trust_remote_code=True,
                attn_implementation="eager",
            )

        inner = skeleton
        for attr in ("model", "language_model", "model"):
            inner = getattr(inner, attr, inner)
        norm_module = None
        for name in ("norm", "ln_f", "final_layer_norm"):
            norm_module = getattr(inner, name, None)
            if norm_module is not None:
                break

        del skeleton
        return norm_module

    # 按索引或单文件定位任意 norm 参数 key，并 copy 到目标 Parameter；读取与赋值分离可复用到不同 norm。
    # _init_and_load_norm 用它向 norm.weight 写入；与 head 单键读取相似，但目标 Parameter 由调用者明确指定。
    def _load_key_into(self, model_path: str, key: str, param: torch.nn.Parameter) -> None:
        """Load a single key from safetensors/bin files into a parameter."""
        index_files = glob.glob(os.path.join(model_path, "*.index.json"))
        if index_files:
            with open(index_files[0], "r") as f:
                index = json.load(f)
            weight_map = index.get("weight_map", {})
            if key in weight_map:
                file_path = os.path.join(model_path, weight_map[key])
            else:
                raise KeyError(f"Key '{key}' not found in weight_map")
        else:
            safetensors = glob.glob(os.path.join(model_path, "*.safetensors"))
            bins = glob.glob(os.path.join(model_path, "*.bin"))
            file_path = safetensors[0] if safetensors else (bins[0] if bins else None)
            if file_path is None:
                raise FileNotFoundError(f"No checkpoint file found in {model_path}")

        tensor = None
        if file_path.endswith(".safetensors"):
            with safe_open(file_path, framework="pt") as f:
                if key in f.keys():
                    tensor = f.get_tensor(key)
        else:
            state_dict = torch.load(file_path, map_location="cpu")
            if key in state_dict:
                tensor = state_dict[key]
                del state_dict

        if tensor is not None:
            param.data.copy_(tensor)
        else:
            raise KeyError(f"Key {key} not found in {file_path}")

    # 这里只执行 lm_head(hidden_states)，不会自动调用 self.norm；pre-norm 输入的归一化由训练调用方显式负责。
    # 输出 [*,V] 仅经过 lm_head；Eagle3/DFlash trainer 如需 pre→post norm，会在形成教师分布之前单独处理。
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute logits from hidden states."""
        return self.lm_head(hidden_states)


# rank0 读取检查点，其余 rank 建同样 head/norm；先 all_reduce(MIN) 确认每个 rank 初始化成功。
# 只在全体成功后逐参数 broadcast，避免一个 rank 抛错、其他 rank 永久等权重；最终各 rank 均为冻结教师头。
# Eagle3Trainer/DFlashTrainer 初始化教师监督头调用；需要进程组已初始化，各 rank 先统一成功标志，再按相同参数顺序 broadcast。
def load_synced_target_lm_head(
    model_path: str,
    *,
    load_norm: bool,
    lm_head_key: str = "lm_head.weight",
    norm_key: str = "model.norm.weight",
    trust_remote_code: bool = True,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> "TargetLMHead":
    """Build a frozen ``TargetLMHead`` on every rank, reading the checkpoint once.

    Rank 0 loads the weights and broadcasts them; the other ranks allocate a
    matching structure to receive them. ``load_norm`` therefore has to resolve the
    same way on all of them: each rank either ends up with the final norm or raises,
    which is what keeps the parameter lists aligned across the broadcast.
    """
    rank = dist.get_rank()

    head: Optional[TargetLMHead] = None
    local_error: Optional[Exception] = None
    try:
        # 只让一个 rank 读大词表权重，减少共享存储压力；其他 rank 只读配置并分配目标结构。
        if rank == 0:
            head = TargetLMHead.from_pretrained(
                model_path=model_path,
                lm_head_key=lm_head_key,
                norm_key=norm_key,
                load_norm=load_norm,
                device=device,
                dtype=dtype,
                trust_remote_code=trust_remote_code,
            )
        else:
            config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
            head = TargetLMHead(config)
            if load_norm:
                head._init_norm_structure()
            head.to(device=device, dtype=dtype)
            head.eval()
            head.requires_grad_(False)

        # 所有 rank 必须对是否包含 norm 达成相同结构；少一个参数就会使后续广播循环失配。
        if load_norm and head.norm is None:
            raise RuntimeError(
                "last_hidden_states_prenorm=True requires a loaded verifier norm, "
                f"which is unavailable for {model_path!r}"
            )
    except Exception as e:
        local_error = e

    # Raising straight out of the block above would strand the other ranks in the
    # parameter broadcast below until the process-group timeout, so agree on failure
    # first and let every rank report it.
    # 此 collective 必须由失败与成功的 rank 都参加；本地异常先保存在变量中，不能提前 raise 跳出。
    initialized = torch.tensor([local_error is None], dtype=torch.int32, device=device)
    dist.all_reduce(initialized, op=dist.ReduceOp.MIN)
    if not initialized.item():
        if local_error is not None:
            raise local_error
        raise RuntimeError(
            f"[Rank {rank}] TargetLMHead initialization failed on another rank; "
            "see that rank's traceback for the root cause"
        )

    # 此时已确认初始化全体成功，同一参数顺序逐项广播，从而复用 rank0 实际加载的冻结数值。
    for param in head.parameters():
        dist.broadcast(param.data, src=0)

    logger.info(
        "[Rank %s] TargetLMHead initialized and synced from %s (verifier norm: %s)",
        rank,
        model_path,
        "loaded" if head.norm is not None else "not requested",
    )
    return head
