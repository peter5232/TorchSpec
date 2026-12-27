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

# Qwen3.5 MoE MTP 的 Megatron 构造与 HF 权重导入。
# 主要难点是 Q/gate/K/V 的分组布局、RMSNorm 的 gamma-1 存储和专家并行所有权，而非普通同名 load_state_dict。
"""Qwen3.5 MoE MTP on Megatron-Core: construction and Hugging Face checkpoint import."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Union

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

from torchspec.megatron import require_megatron_version
from torchspec.models.mtp import MegatronMTPModel

MCORE_VERSION = "0.18.0"
_EXPERT_PREFIX = "mtp.layers.0.mlp.experts."


@dataclass(frozen=True)
class Qwen35MTPConfig:
    hidden_size: int
    vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    partial_rotary_factor: float
    attention_output_gate: bool

    # 从外层或 text_config 提取模型维度和 RoPE 字段，验证 Q 头数整除 KV 头数以支持 GQA 分组。
    # from_json_file 委托此处提取文本配置；返回冻结 dataclass，build_qwen35_mtp_model 和权重打包器共同依赖其 head 分组尺寸。
    @classmethod
    def from_dict(cls, raw_config: Mapping[str, Any]) -> "Qwen35MTPConfig":
        config = raw_config.get("text_config", raw_config)
        rope = config.get("rope_parameters", {})
        result = cls(
            hidden_size=int(config["hidden_size"]),
            vocab_size=int(config["vocab_size"]),
            num_attention_heads=int(config["num_attention_heads"]),
            num_key_value_heads=int(config["num_key_value_heads"]),
            head_dim=int(config["head_dim"]),
            num_experts=int(config["num_experts"]),
            num_experts_per_tok=int(config["num_experts_per_tok"]),
            moe_intermediate_size=int(config["moe_intermediate_size"]),
            shared_expert_intermediate_size=int(config["shared_expert_intermediate_size"]),
            rms_norm_eps=float(config["rms_norm_eps"]),
            rope_theta=float(rope.get("rope_theta", 10_000.0)),
            partial_rotary_factor=float(rope.get("partial_rotary_factor", 1.0)),
            attention_output_gate=bool(config.get("attn_output_gate", False)),
        )
        if result.num_attention_heads % result.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        return result

    # 读取 JSON 后复用字典解析，保持文件和程序配置的类型转换/约束一致。
    # 供独立 MTP 构造调用读取 checkpoint config.json；只解析配置，不触发教师权重读取或分布式初始化。
    @classmethod
    def from_json_file(cls, path: Union[str, Path]) -> "Qwen35MTPConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))


# 校验 Megatron 版本与专家数可整除 EP，构造单层原生 MTP+MoE；TP 固定 1，专家分发用 alltoall。
# 路由只对 top-k logits softmax，对应 Qwen 全 softmax→top-k→重归一化；关闭额外负载平衡 loss。
# 这是原生 MTP 的独立构造入口，需调用者先建立 groups；返回模型随后交 load_qwen35_mtp_weights，构造成功不等于已装入教师参数。
def build_qwen35_mtp_model(
    config: Qwen35MTPConfig, groups, *, dtype: torch.dtype = torch.float32
) -> MegatronMTPModel:
    """Build the Qwen3.5 MTP layer from native Megatron modules (local spec)."""

    require_megatron_version(MCORE_VERSION)
    from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.transformer.multi_token_prediction import get_mtp_layer_spec
    from megatron.core.transformer.spec_utils import build_module
    from megatron.core.transformer.transformer_config import TransformerConfig

    ep_size = dist.get_world_size(groups.ep)
    if config.num_experts % ep_size:
        raise ValueError(f"num_experts={config.num_experts} is not divisible by EP={ep_size}")
    # 阶段一：把 HF 的模型维度显式翻译成 Megatron TransformerConfig，避免两库默认值不一致。
    core_config = TransformerConfig(
        num_layers=1,
        mtp_num_layers=1,
        mtp_use_repeated_layer=True,
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        num_query_groups=config.num_key_value_heads,
        kv_channels=config.head_dim,
        ffn_hidden_size=config.moe_intermediate_size,
        moe_ffn_hidden_size=config.moe_intermediate_size,
        num_moe_experts=config.num_experts,
        # 每 token 选 k 个专家后对所选分数归一化；router 的 FP32 有助于保持离散 top-k 选择的数值稳定。
        moe_router_topk=config.num_experts_per_tok,
        # Softmax over the top-k logits equals Qwen's softmax -> top-k -> renormalize.
        moe_router_score_function="softmax",
        moe_router_pre_softmax=False,
        moe_router_dtype="fp32",
        # Train on hard-label CE only.
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_token_dispatcher_type="alltoall",
        moe_shared_expert_intermediate_size=config.shared_expert_intermediate_size,
        moe_shared_expert_gate=True,
        gated_linear_unit=True,
        activation_func=F.silu,
        normalization="RMSNorm",
        layernorm_epsilon=config.rms_norm_eps,
        qk_layernorm=True,
        attention_output_gate=config.attention_output_gate,
        add_bias_linear=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        # 当前构造把稀疏专家分到 EP rank，未同时启用 attention/专家内部 TP；这些并行概念不应混为一项。
        tensor_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        expert_model_parallel_size=ep_size,
        bf16=dtype == torch.bfloat16,
        params_dtype=dtype,
        use_cpu_initialization=not torch.cuda.is_available(),
    )
    # 阶段二：使用原生 local spec 构造真实 MTP 模块，随后权重导入按其参数结构映射，不模拟一个近似 PyTorch 层。
    layer_spec = get_gpt_layer_local_spec(
        num_experts=config.num_experts, qk_layernorm=True, normalization="RMSNorm"
    )
    mtp_layer = build_module(
        get_mtp_layer_spec(layer_spec, use_transformer_engine=False),
        config=core_config,
        layer_number=1,
        pg_collection=groups,
    )
    # Standalone construction does not propagate the layer number to the router.
    mtp_layer.mtp_model_layer.mlp.set_layer_number(1)

    # 阶段三：配置冻结的 embedding/head 容器和部分旋转 RoPE，输出包装为 batch-first 训练接口。
    # 此处只建模型、不执行 HF 导入；embedding/head 是独立分配的两个权重矩阵，冻结不代表已加载。
    # 必须再调用 load_qwen35_mtp_weights；这里也没有把教师模型对象或它的显存引用接进来。
    model = MegatronMTPModel(
        mtp_layer=mtp_layer,
        embedding=torch.nn.Embedding(config.vocab_size, config.hidden_size),
        lm_head=torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False),
        rotary_embedding=RotaryEmbedding(
            kv_channels=config.head_dim,
            rotary_percent=config.partial_rotary_factor,
            rotary_interleaved=False,
            rotary_base=config.rope_theta,
            use_cpu_initialization=not torch.cuda.is_available(),
            cp_group=groups.cp,
        ),
    )
    if torch.cuda.is_available():
        model = model.cuda()
    return model.to(dtype=dtype)


# HF 的每头 [query,gate] 行改排为每 KV 组 [本组所有 Q,本组所有 gate,K,V]。
# 例如 4 个 Q 头/2 个 KV 头，组0拼 Q0,Q1,G0,G1,K0,V0，组1再同样拼，不能简单 cat(q,k,v)。
# load_qwen35_mtp_weights 的 grouped_qkv 分支调用，tests/test_mtp.py 用小头数核对排列；输入 Q 包含 gate，两者不能按普通 Q/K/V 三段直接拼接。
def pack_qwen35_qkv(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    *,
    num_attention_heads: int,
    num_key_value_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Reorder Qwen's per-head ``[query, gate]`` rows plus K/V into Megatron's
    per-KV-group ``[queries, gates, key, value]`` layout."""

    hidden_size = q_proj.shape[1]
    if q_proj.shape[0] != 2 * num_attention_heads * head_dim:
        raise ValueError(f"unexpected q_proj shape {tuple(q_proj.shape)}")
    if k_proj.shape[0] != num_key_value_heads * head_dim or k_proj.shape != v_proj.shape:
        raise ValueError(f"unexpected k/v_proj shapes {tuple(k_proj.shape)}, {tuple(v_proj.shape)}")
    # 例如 H=16、Q头=4、KV头=2、D=4：q=[32,16]，k/v 各 [8,16]，输出 [48,16]。
    # 每个 KV 组有 2 个 Q 头；保持每个头内部 D 行的顺序，仅改变头/门控/键值的拼接顺序。
    # 当前导入始终要求 q_proj 带 gate（2*Q*D 行），不能据 config 的布尔字段推断支持无 gate 权重。
    q_and_gate = q_proj.view(num_attention_heads, 2, head_dim, hidden_size)
    key = k_proj.view(num_key_value_heads, head_dim, hidden_size)
    value = v_proj.view(num_key_value_heads, head_dim, hidden_size)
    per_group = num_attention_heads // num_key_value_heads
    blocks = []
    for group in range(num_key_value_heads):
        heads = slice(group * per_group, (group + 1) * per_group)
        blocks += [
            q_and_gate[heads, 0],
            q_and_gate[heads, 1],
            key[group : group + 1],
            value[group : group + 1],
        ]
    return torch.cat(blocks).reshape(-1, hidden_size)


# 先将全部参数填 NaN，再逐项加载 embedding/head、norm、attention 和本 rank 专家，记录映射报告。
# 最终检查每个目的参数均已加载且有限、所有相关源键均被消费；其他 EP rank 的专家键可合法跳过。
# 接收 build_qwen35_mtp_model 的模型并原地覆盖参数；返回导入核对信息，不返回新模型，异常后原对象可能已部分写入。
@torch.no_grad()
def load_qwen35_mtp_weights(
    model: MegatronMTPModel, config: Qwen35MTPConfig, checkpoint_dir: Union[str, Path]
) -> dict[str, Any]:
    """Load the frozen embedding/head and this rank's MTP shard from an HF checkpoint.

    Parameters are NaN-filled first, so anything left unloaded is caught.
    Returns a per-tensor mapping report and raises if a parameter is not loaded
    or a checkpoint MTP key is left unconsumed (other than experts owned by
    another EP rank).
    """

    # 当前读入契约是带索引的 HF safetensors 分片，且必须有显式 lm_head.weight；
    # 不会为省略 head 的 tied-embedding checkpoint 自动补键，也不接受任意模型系列的键名。
    # 本函数会先破坏旧参数值再写新值；失败后的 model 不能继续当作加载前的可用模型。
    root = Path(checkpoint_dir)
    weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    handles: dict[str, Any] = {}

    # 按索引找到分片并缓存 safe_open handle，重复读同分片多个 key 时复用文件入口。
    # 内层 load 按源键调用；handles 按分片文件名复用 safe_open，返回 CPU tensor，后续 copy_ 才负责目标设备/dtype 转换。
    def read(key: str) -> torch.Tensor:
        filename = weight_map[key]
        if filename not in handles:
            handles[filename] = safe_open(root / filename, framework="pt", device="cpu")
        return handles[filename].get_tensor(key)

    layer = model.mtp_layer
    transformer = layer.mtp_model_layer
    attention = transformer.self_attention
    moe = transformer.mlp
    # 目的参数用对象 id 映射到路径，报告即使跨多层封装也能指出实际写入了哪一个 Parameter。
    names = {id(p): name for name, p in model.named_parameters()}
    # NaN 是加载覆盖率哨兵：若遗漏任何目的参数，末尾 isfinite 检查可识别，而随机初值会掩盖遗漏。
    for parameter in model.parameters():
        parameter.fill_(float("nan"))

    rank = dist.get_rank()
    ep_rank = dist.get_rank(moe.ep_group)
    entries: list[dict[str, Any]] = []

    # 按 transform 执行恒等、norm+1、gate/up 拼接或 grouped QKV 重排，形状匹配后才 copy。
    # 记录源/目标形状 dtype、所属 rank 和转换后误差，支持核对复杂 checkpoint 导入。
    # 外层每个参数映射均通过此处；形状校验在 copy_ 之前，entries 在写入之后记录，便于最终检查遗漏目标和未消费源键。
    def load(parameter, keys, transform="identity"):
        tensors = [read(key) for key in keys]
        if transform == "identity":
            value = tensors[0]
        # HF Qwen 存的是 delta=gamma-1，而 Megatron 存 gamma；遗漏 +1 会改变全部归一化层缩放。
        elif transform == "rmsnorm_one_plus_delta":  # Qwen RMSNorm stores gamma - 1
            value = tensors[0].float() + 1.0
        elif transform == "concat_gate_up":
            value = torch.cat(tensors)
        else:
            value = pack_qwen35_qkv(
                *tensors,
                num_attention_heads=config.num_attention_heads,
                num_key_value_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
            )
        if parameter.shape != value.shape:
            raise ValueError(f"{keys}: shape {tuple(value.shape)} != {tuple(parameter.shape)}")
        # copy_ 复制数值并转换到目的 dtype/device，不把源 tensor 与 Parameter 绑定共享存储。
        parameter.copy_(value)
        expected = value.to(device=parameter.device, dtype=parameter.dtype)
        entries.append(
            {
                "source": keys,
                "destination": names[id(parameter)],
                "source_shape": [list(t.shape) for t in tensors],
                "source_dtype": [str(t.dtype) for t in tensors],
                "destination_shape": list(parameter.shape),
                "destination_dtype": str(parameter.dtype),
                "transform": transform,
                "owning_rank": rank,
                "ep_rank": ep_rank,
                "expert_parallel": getattr(parameter, "allreduce", True) is False,
                "max_abs_diff_vs_transformed_source": float((parameter - expected).abs().max()),
                "result": "loaded",
            }
        )

    # 复用教师的 embedding/head 权重数值，与 MTP 内部参数分开加载；这里不是 Parameter 级共享。
    # MTP 的 embedding/hidden norm 都要执行 Qwen 的 +1 转换，例如 HF 的 0 对应 Megatron 的 1。
    norm = "rmsnorm_one_plus_delta"
    attn = "mtp.layers.0.self_attn."
    load(model.embedding.embedding.weight, ["model.language_model.embed_tokens.weight"])
    load(model.lm_head.weight, ["lm_head.weight"])
    load(layer.enorm.weight, ["mtp.pre_fc_norm_embedding.weight"], norm)
    load(layer.hnorm.weight, ["mtp.pre_fc_norm_hidden.weight"], norm)
    load(layer.eh_proj.weight, ["mtp.fc.weight"])
    load(transformer.input_layernorm.weight, ["mtp.layers.0.input_layernorm.weight"], norm)
    load(attention.q_layernorm.weight, [attn + "q_norm.weight"], norm)
    load(attention.k_layernorm.weight, [attn + "k_norm.weight"], norm)
    load(attention.linear_qkv.weight, [attn + f"{p}_proj.weight" for p in "qkv"], "grouped_qkv")
    load(attention.linear_proj.weight, [attn + "o_proj.weight"])
    load(
        transformer.pre_mlp_layernorm.weight, ["mtp.layers.0.post_attention_layernorm.weight"], norm
    )
    load(moe.router.weight, ["mtp.layers.0.mlp.gate.weight"])
    # 只加载当前 EP rank 所有的专家，源键仍用全局 expert_index，目的列表用 local_index。
    for local_index, expert_index in enumerate(moe.local_expert_indices):
        expert = moe.experts.local_experts[local_index]
        prefix = f"{_EXPERT_PREFIX}{expert_index}."
        load(
            expert.linear_fc1.weight,
            [prefix + "gate_proj.weight", prefix + "up_proj.weight"],
            "concat_gate_up",
        )
        load(expert.linear_fc2.weight, [prefix + "down_proj.weight"])
    shared = moe.shared_experts
    prefix = "mtp.layers.0.mlp.shared_expert."
    load(
        shared.linear_fc1.weight,
        [prefix + "gate_proj.weight", prefix + "up_proj.weight"],
        "concat_gate_up",
    )
    load(shared.linear_fc2.weight, [prefix + "down_proj.weight"])
    load(shared.gate_weight, ["mtp.layers.0.mlp.shared_expert_gate.weight"])
    load(layer.final_layernorm.weight, ["mtp.norm.weight"], norm)

    local_experts = {int(i) for i in moe.local_expert_indices}
    # 源键消费集合检查与目的参数覆盖检查互补：前者抓漏读的 checkpoint 内容，后者抓未初始化的模型参数。
    consumed = {key for entry in entries for key in entry["source"]}
    required = {k for k in weight_map if k.startswith("mtp.")}
    required |= {"model.language_model.embed_tokens.weight", "lm_head.weight"}
    other_rank, unexpected = [], []
    for key in sorted(required - consumed):
        is_expert = key.startswith(_EXPERT_PREFIX)
        if is_expert and int(key[len(_EXPERT_PREFIX) :].split(".")[0]) not in local_experts:
            other_rank.append(key)
        else:
            unexpected.append(key)
    missing = sorted(set(names.values()) - {entry["destination"] for entry in entries})
    nonfinite = sorted(name for name, p in model.named_parameters() if not p.isfinite().all())
    # 三类错误任一出现都拒绝完成导入，避免 checkpoint 看似成功但部分参数仍随机或布局错误。
    if unexpected or missing or nonfinite:
        raise RuntimeError(
            f"MTP import failed: unexpected={unexpected}, missing={missing}, nonfinite={nonfinite}"
        )
    # 这是导入审计报告，不含模型权重，也不是 HF 导出结果；误差比较基准已转到目的 dtype，
    # 因而为 0 只说明 copy 正确，不能证明 BF16 无量化误差或 Megatron/HF 前向数值等价。
    return {
        "checkpoint_root": str(root),
        "owning_rank": rank,
        "ep_rank": ep_rank,
        "local_expert_indices": sorted(local_experts),
        "entries": entries,
        "consumed_keys": sorted(consumed),
        "keys_owned_by_other_ep_ranks": other_rank,
        "unexpected_unconsumed_keys": unexpected,
        "missing_destinations": missing,
    }
