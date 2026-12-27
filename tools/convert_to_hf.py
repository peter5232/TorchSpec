# 将训练 DCP 权重整理成推理可加载的 safetensors/config，并可分析或裁剪 draft 输出词表。
# 转换不跑训练前向，但会完整加载模型权重、写文件；目标模型或数据集可触发下载和缓存。

"""
Convert FSDP checkpoint to HuggingFace format with optional vocabulary pruning.

Usage:
    # Basic conversion (no vocab pruning):
    python tools/convert_to_hf.py --input-dir <checkpoint_dir>

    # With target model (loads correct embed_tokens + auto-generates config):
    python tools/convert_to_hf.py --input-dir <checkpoint_dir> \
        --target-model-path moonshotai/Kimi-K2.5 --trust-remote-code

    # Analyze token coverage to choose draft vocab size:
    python tools/convert_to_hf.py \
        --input-dir <checkpoint_dir> \
        --target-model-path moonshotai/Kimi-K2.5 --trust-remote-code \
        --analyze-vocab \
        --dataset-path <your_dataset> \
        --tokenizer moonshotai/Kimi-K2.5 \
        --chat-template kimi-k25-vlm \
        --prompt-key messages

    # With vocab pruning (reuses tokenized dataset cache from training):
    python tools/convert_to_hf.py \
        --input-dir <checkpoint_dir> \
        --prune-vocab \
        --dataset-path Aeala/ShareGPT_Vicuna_unfiltered \
        --draft-vocab-size 32000 \
        --tokenizer Qwen/Qwen3-8B \
        --chat-template qwen \
        --prompt-key conversations

Options:
    --input-dir     Path to FSDP checkpoint directory (required)
    --output-dir    Output directory (default: {input_dir}_hf)
    --config        Path to draft model config.json (default: {input_dir}/config.json)
    --target-model-path  Target model (HF hub id or path) — auto-generates config.json if missing
    --dtype         Output dtype (float16, bfloat16, float32). Use float16 for FP8 target models
    -f, --force     Overwrite output directory if exists
    --analyze-vocab Analyze token coverage at various draft vocab sizes (no conversion)
    --prune-vocab   Enable vocabulary pruning (requires --dataset-path and --draft-vocab-size)
    --dataset-path  Dataset for vocabulary pruning
    --draft-vocab-size  Draft vocabulary size
"""

import argparse
import json
import logging
import os
import pickle
import time
from collections import Counter
from typing import Optional

import numpy as np
import torch
import torch.distributed.checkpoint as dist_cp
from safetensors.torch import save_file
from tqdm import tqdm
from typing_extensions import override

from torchspec.models.draft import AutoDraftModelConfig, AutoEagle3DraftModel
from torchspec.models.draft.dflash2 import dflash2_config_for_serving
from torchspec.models.draft.eagle4_moe import split_latent_experts
from torchspec.models.draft.keymap import DRAFT_WEIGHT_KEY_REMAP

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

_VERSION_FILE = os.path.join(os.path.dirname(__file__), "..", "version.txt")


# 读取仓库版本文本作为导出元数据，文件不可读时使用 unknown，不阻止权重转换。
# 两条保存分支将结果同时写入safetensors元数据和config；找不到文件用unknown表明来源未知，而非拒绝导出。
def _get_torchspec_version() -> str:
    try:
        with open(_VERSION_FILE) as f:
            return f.read().strip()
    except OSError:
        return "unknown"


# ── FSDP loading helpers ─────────────────────────────────────────────────────


# 读取历史 DCP 元数据时兼容不可用的旧类路径；不是任意不可信 pickle 的安全加载器。
class _UnpicklerWrapper(pickle.Unpickler):
    # 对 megatron/glm 开头的模块返回占位类，其余仍走普通 pickle 类解析，保留必要的标准元数据类型。
    # DCP的read_metadata经此兼容反序列化旧类引用；只对指定模块前缀返回占位类，其他类沿标准pickle解析。
    # 这里恢复的是元数据形状/布局信息，不构建Megatron模型或转换其计算结构。
    @override
    def find_class(self, mod_name, name):
        # 旧框架类的无行为占位，作用是允许解释检查点元数据而无需安装对应框架。
        class DummyClass:
            # 接受任意历史构造参数但不执行逻辑，实际张量内容由 DCP storage reader 读取。
            # 仅承接旧metadata类构造参数，不模拟原类功能；下游只使用DCP需要的元数据字段，不能把它当原模型实例。
            def __init__(self, *args, **kwargs):
                pass

        if mod_name.startswith("megatron") or mod_name.startswith("glm"):
            return DummyClass
        return super().find_class(mod_name, name)


# 替换 DCP 元数据反序列化，并补齐不同 PyTorch 版本间可能缺失的存储/规划字段。
class _WrappedStorageReader(dist_cp.FileSystemReader):
    # 读取 .metadata 后设置本次 load_id；没有 planner_data 时补空字典，交给后续 planner 分配张量。
    # _load_fsdp_state_dict与反向导入工具都使用此reader；补齐旧格式缺失字段后交给DCP planner定位分片。
    # load_id是本次读取会话身份，不是训练iteration，也不改变张量内容。
    @override
    def read_metadata(self):
        path = self.fs.concat_path(self.path, ".metadata")
        with self.fs.create_stream(path, "rb") as metadata_file:
            metadata = _UnpicklerWrapper(metadata_file).load()
        if getattr(metadata, "storage_meta", None) is None:
            metadata.storage_meta = dist_cp.StorageMeta()
        metadata.storage_meta.load_id = self.load_id
        if metadata.planner_data is None:
            metadata.planner_data = {}
        return metadata


# 无需先构造模型 state_dict，按检查点元数据建立目标容器；跳过 optimizer 降低不必要的主机内存占用。
class _EmptyStateDictLoadPlanner(dist_cp.default_planner.DefaultLoadPlanner):
    # 每个 TensorStorageMetadata 按原 shape/dtype 分配完整 CPU 张量，再交父类制定分片加载计划。
    # DCP加载器在读字节前调用；没有预建完整模型时，根据metadata.size/dtype分配CPU目标张量。
    # 跳过键中含optimizer的记录减少无用加载，但筛选依赖键名；该函数不做模型架构校验。
    @override
    def set_up_planner(
        self,
        state_dict: dist_cp.metadata.STATE_DICT_TYPE,
        metadata: dist_cp.metadata.Metadata | None = None,
        is_coordinator: bool = False,
    ) -> None:
        for k, v in metadata.state_dict_metadata.items():
            if "optimizer" in k:
                continue
            logger.debug("Found %s in torch_dist ckpt", k)
            if isinstance(v, dist_cp.metadata.TensorStorageMetadata):
                v = torch.empty(v.size, dtype=v.properties.dtype)  # type: ignore[assignment]
            state_dict[k] = v
        super().set_up_planner(state_dict, metadata, is_coordinator)


# ── Export fixups ────────────────────────────────────────────────────────────

# vLLM / SGLang supports a different naming convention for some weight keys.


# 按共享前缀映射改成服务端键名，之后拆分 latent experts；重命名与专家权重结构转换是两个步骤。
# _prepare_export_tensors在模型未提供专用serving导出接口时调用；前缀只改首个匹配，再拆分MoE潜在专家布局。
# 键名转换与tensor重排是两层责任，不能仅看新key存在就断定服务权重几何正确。
def _remap_weight_keys(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    remapped = {}
    for k, v in tensors.items():
        new_key = k
        # 例如 context_proj.weight→fc.weight，midlayer.self_attn.*→layers.0.self_attn.*。
        # 只是键名变化，线性层 [out_features, in_features] 的维度方向不因此转置。
        for old_prefix, new_prefix in DRAFT_WEIGHT_KEY_REMAP:
            if k.startswith(old_prefix):
                new_key = new_prefix + k[len(old_prefix) :]
                break
        remapped[new_key] = v
    return split_latent_experts(remapped)


_MODEL_TYPE_REMAP = {
    "qwen3_dflash2": "qwen3",
    "qwen3_dspark": "qwen3",
}


# 深拷贝配置后处理 Kimi 的 vLLM 层索引、DFlash2 服务配置和模型类型别名，不修改调用方原字典。
# 保存两种分支都调用，对JSON深拷贝做服务兼容修正，避免修改仍被模型构造使用的raw_config。
# Kimi层号+1仅在export_for_vllm生效，DFlash2另有自身转换函数，不能对所有模型统一加1。
def _fixup_export_config(raw_config: dict, export_for_vllm: bool = False) -> dict:
    """Apply model-type-specific fixups to the exported config."""
    config = json.loads(json.dumps(raw_config))

    if export_for_vllm and config.get("model_type") == "kimi_k2":
        # vLLM uses 1-indexed layer IDs for kimi_k2
        key = "eagle_aux_hidden_state_layer_ids"
        if key in config:
            config[key] = [x + 1 for x in config[key]]
        eagle_cfg = config.get("eagle_config")
        if eagle_cfg and key in eagle_cfg:
            eagle_cfg[key] = [x + 1 for x in eagle_cfg[key]]

    if config.get("architectures") == ["DFlash2DraftModel"]:
        config = dflash2_config_for_serving(config, export_for_vllm=export_for_vllm)

    if config["model_type"] in _MODEL_TYPE_REMAP:
        config["model_type"] = _MODEL_TYPE_REMAP[config["model_type"]]

    return config


# ── Core conversion ─────────────────────────────────────────────────────────


# 如果输入目录下存在 model 子目录就进入它，否则把输入本身当 DCP 目录。
# CLI接受iter目录或model目录；只有子目录确实存在才下钻，不读取latest tracker或寻找最高iteration。
def _detect_model_dir(input_dir: str) -> str:
    model_dir = os.path.join(input_dir, "model")
    return model_dir if os.path.isdir(model_dir) else input_dir


# 从 teacher 配置生成 draft 配置，关闭 embedding 绑定并补齐 draft 词表大小，再写到指定位置。
# _resolve_config_path在无config时回退生成并写到input_dir/config.json；此步骤会修改输入目录，不是纯查询。
# 形参trust_remote_code当前没有传入生成器，实际行为由generate_draft_model_config内部决定。
def _generate_config_from_target(
    target_model_path: str, output_path: str, trust_remote_code: bool = False
) -> str:
    from torchspec.config.utils import generate_draft_model_config

    logger.info("Auto-generating draft model config from %s", target_model_path)
    config_dict = generate_draft_model_config(
        target_model_path=target_model_path,
        template_config_path=None,
        cache_dir=None,
    )
    config_dict["tie_word_embeddings"] = False
    if not config_dict.get("draft_vocab_size"):
        config_dict["draft_vocab_size"] = config_dict.get("vocab_size")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(config_dict, f, indent=2)
    logger.info("Saved generated config to %s", output_path)
    return output_path


# 优先显式配置，其次输入目录 config.json，再尝试从 target 自动生成；缺少全部来源则报错。
# CLI先于DCP读取调用；显式--config最高优先，其次输入目录现有config，最后由目标模型推导。
# 返回显式路径时不立即检查文件存在，真正打开失败将在下游发生。
def _resolve_config_path(
    input_dir: str,
    config_arg: Optional[str],
    target_model_path: Optional[str],
    trust_remote_code: bool = False,
) -> str:
    if config_arg:
        return config_arg
    config_path = os.path.join(input_dir, "config.json")
    if os.path.isfile(config_path):
        return config_path
    if target_model_path:
        return _generate_config_from_target(target_model_path, config_path, trust_remote_code)
    raise FileNotFoundError(
        f"config.json not found in {input_dir}. "
        "Provide --config or --target-model-path to auto-generate one."
    )


# 用自定义 reader/planner 在单进程 CPU 上合并 DCP 分片；no_dist 不等于无需足够主机内存。
# 转换主流程调用，reader负责元数据兼容，planner负责空state的张量分配，DCP负责聚合磁盘分片。
# no_dist=True避免要求训练时相同world size；输出仍是训练包装的扁平键，下一步才提取draft。
def _load_fsdp_state_dict(input_dir: str) -> dict[str, torch.Tensor]:
    state_dict: dict[str, torch.Tensor] = {}
    dist_cp.state_dict_loader._load_state_dict(
        state_dict,
        storage_reader=_WrappedStorageReader(input_dir),
        planner=_EmptyStateDictLoadPlanner(),
        no_dist=True,
    )
    return state_dict


# 只保留含 draft_model. 的张量并去包装前缀，排除 t2d/d2t；非 draft tensor 记数供检查。
# _convert_fsdp_to_hf用它过滤DCP中的draft参数；多个包装层以最后一个draft_model.之后的键为准。
# 丢弃t2d/d2t意味着原映射不会随checkpoint直接保留；裁剪模型的导出限制必须结合后续分支阅读。
def _extract_model_weights(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    model_state = {}
    skipped_keys = []

    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor):
            continue
        if "draft_model." not in k:
            skipped_keys.append(k)
            continue
        new_key = k.split("draft_model.")[-1]
        if new_key in ("t2d", "d2t"):
            continue
        model_state[new_key] = v

    logger.info(
        "Extracted %d model weight keys (skipped %d non-draft keys)",
        len(model_state),
        len(skipped_keys),
    )
    for k, v in model_state.items():
        logger.debug("  %s: shape=%s, dtype=%s", k, list(v.shape), v.dtype)

    return model_state


# 优先调用模型自带的服务权重导出方法，否则使用通用前缀映射和专家拆分；不同架构可能需要不同权重布局。
# 把已加载模型交给其state_dict_for_serving优先导出；专用接口拥有模型特有的键布局处理，通用前缀映射只是回退。
def _prepare_export_tensors(hf_model) -> dict[str, torch.Tensor]:
    tensors = hf_model.state_dict()
    if hasattr(hf_model, "state_dict_for_serving"):
        logger.info("Exporting serving checkpoint keys")
        return hf_model.state_dict_for_serving(tensors)
    logger.info("Exporting native checkpoint keys")
    return _remap_weight_keys(tensors)


# 保存完整词表权重和修正后的 config，记录真实 dtype 与代码版本，不新建词表映射。
# 主转换在全词表分支调用，先保存张量再写config，标记实际tensor dtype；没有原子目录替换。
# 若后续config写失败，输出可能只有权重文件，不能由目录存在判定完整导出成功。
def _save_without_vocab_pruning(
    hf_model, output_dir: str, raw_config: dict, vocab_size: int, export_for_vllm: bool = False
) -> None:
    version = _get_torchspec_version()
    export_config = _fixup_export_config(raw_config, export_for_vllm=export_for_vllm)
    tensors = _prepare_export_tensors(hf_model)
    save_file(
        tensors,
        os.path.join(output_dir, "model.safetensors"),
        metadata={"torchspec_version": version},
    )

    export_config["draft_vocab_size"] = vocab_size
    export_config["_torchspec_version"] = version
    actual_dtype = next(iter(tensors.values())).dtype
    export_config["torch_dtype"] = str(actual_dtype).replace("torch.", "")
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(export_config, f, indent=2)

    logger.info(
        "Model saved to %s (no vocab pruning, draft_vocab_size=%d)",
        output_dir,
        vocab_size,
    )


# 意图保存 t2d/d2t 并按 d2t 选择完整 lm_head 的行，拒绝因子化头和已裁剪头被重新裁剪。
# 当前调用 _prepare_export_tensors 多传一个参数，与其定义不一致；这是既有路径限制，此注释不改变行为。
# 主流程由数据频率得到d2t/t2d后调用；已有注释指出当前调用签名与d2t行索引的实现问题，以下逻辑不是通过运行验证的保证。
# 预期边界是稠密全词表head才能裁行，factorized或已裁head不重裁；这避免用新token排序错配旧权重。
def _save_with_vocab_pruning(
    hf_model,
    output_dir: str,
    raw_config: dict,
    vocab_size: int,
    draft_vocab_size: int,
    d2t: torch.Tensor,
    t2d: torch.Tensor,
    export_for_vllm: bool = False,
) -> None:
    tensors = _prepare_export_tensors(hf_model, export_for_vllm)
    # 映射编码应以预处理实现为准：t2d 是完整词表的布尔成员表，d2t 是目标 ID 减 draft 列号的偏移。
    tensors["t2d"] = t2d
    tensors["d2t"] = d2t

    if "lm_head.up.weight" in tensors:
        raise ValueError(
            "Post-training vocabulary pruning is not supported for a factorized lm_head "
            "(lm_head_rank). The head is stored as lm_head.down / lm_head.up, so trimming rows "
            "would mean re-factorizing it. Train with a dense head to use --prune-vocab."
        )

    lm_head_key = "lm_head.weight"
    if lm_head_key in tensors:
        current_size = tensors[lm_head_key].shape[0]
        if current_size == vocab_size and current_size != draft_vocab_size:
            # lm_head is full vocab — prune to draft vocab using d2t mapping
            logger.info(
                "Trimming lm_head from %d to %d using d2t mapping",
                current_size,
                draft_vocab_size,
            )
            # 注意当前代码把 d2t 直接当行号，但生成函数返回的是偏移编码。
            # 例如目标 ID [2,5,9] 对应 d2t=[2,4,7]，直接索引将选错行；此处保留原行为，仅提示阅读时核对契约。
            tensors[lm_head_key] = tensors[lm_head_key][d2t]
        # 已裁剪头的每行语义绑定训练时映射；不能换一份数据重算 token 频次后只改映射而不重新对应权重。
        elif current_size == draft_vocab_size:
            raise ValueError(
                f"lm_head is already pruned to draft_vocab_size ({current_size}). "
                f"This model was trained with vocabulary pruning, so the lm_head weight "
                f"ordering is tied to the training data's token mapping. "
                f"Post-training re-pruning with a different dataset is not supported. "
                f"Retrain with draft_vocab_size == vocab_size (full vocab) for post-training pruning."
            )
        else:
            logger.warning(
                "lm_head size (%d) matches neither vocab_size (%d) nor draft_vocab_size (%d), skipping trim",
                current_size,
                vocab_size,
                draft_vocab_size,
            )

    version = _get_torchspec_version()
    save_file(
        tensors,
        os.path.join(output_dir, "model.safetensors"),
        metadata={"torchspec_version": version},
    )

    export_config = _fixup_export_config(raw_config, export_for_vllm=export_for_vllm)
    # 配置的输出列数必须与实际保存头的行数一致；权重文件和映射/config 是一组不可独立替换的产物。
    export_config["draft_vocab_size"] = draft_vocab_size
    export_config["_torchspec_version"] = version
    actual_dtype = next(iter(tensors.values())).dtype
    export_config["torch_dtype"] = str(actual_dtype).replace("torch.", "")
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(export_config, f, indent=2)

    logger.info(
        "Model saved to %s  (draft_vocab_size=%d, vocab_size=%d, d2t=%s, t2d=%s)",
        output_dir,
        draft_vocab_size,
        vocab_size,
        list(d2t.shape),
        list(t2d.shape),
    )


# 只统计 loss mask 为 1 的 token，优先使用展开 mask，其次解码 packed mask，否则统计所有位置。
# 分析词表覆盖与后处理裁剪都调用；把有效监督token展平后用Numba直方图，统计的是出现次数，不是teacher概率质量。
# 数组大小按最大观察ID+1，而非config.vocab_size；空prompts/空token会在concatenate或max处失败。
def _count_token_frequencies(prompts: list[dict]) -> Counter:
    """Count token frequencies from tokenized prompts using packed_loss_mask."""
    import numba
    import numpy as np

    from torchspec.data.utils import unpack_loss_mask

    # Numba 循环对每个有效监督位置累加 token 计数；同一 token 多次出现按次数计，不是只计存在与否。
    # 外层将CPU数组交给此内核，原位累加counts以避免每token创建Python对象；只统计mask恰好为1的项。
    # 例如ids=[2,2,5],mask=[1,0,1]只给2和5各加1，prompt中重复的2不计入。
    @numba.njit(cache=True)
    def _histogram(ids, mask, counts):
        for i in range(len(ids)):
            if mask[i] == 1:
                counts[ids[i]] += 1

    all_ids = []
    all_masks = []
    for item in tqdm(prompts, desc="Preparing token data"):
        input_ids = item["input_ids"].squeeze()

        # 只统计监督位置：例如 token=[2,5,2]、mask=[0,1,1]，计数是 5→1、2→1，而非 2→2。
        if "loss_mask" in item and item["loss_mask"] is not None:
            loss_mask = item["loss_mask"].squeeze()
        elif "packed_loss_mask" in item and item["packed_loss_mask"] is not None:
            loss_mask = unpack_loss_mask(item["packed_loss_mask"])
        else:
            loss_mask = torch.ones_like(input_ids)

        all_ids.append(input_ids.numpy().astype(np.int64))
        all_masks.append(loss_mask.numpy().astype(np.int64))

    # 把所有样本展平成主机数组后一次统计，速度较快但会额外占用与 token 总数成正比的 CPU 内存。
    flat_ids = np.concatenate(all_ids)
    flat_masks = np.concatenate(all_masks)

    counts = np.zeros(int(flat_ids.max()) + 1, dtype=np.int64)
    _histogram(flat_ids, flat_masks, counts)

    nonzero = np.nonzero(counts)[0]
    return Counter(dict(zip(nonzero.tolist(), counts[nonzero].tolist())))


# 构造与训练加载器兼容的参数并复用其分词缓存，统计的长度和模板应与实际训练一致。
# 主转换/词表分析借用训练数据预处理，确保聊天模板和loss mask与训练同源；返回的是处理后的样本列表。
# train_with_decode=False使已有回答参与统计，不会在转换过程中请求teacher生成新回答。
def _load_tokenized_prompts(
    dataset_path: str,
    tokenizer: str,
    chat_template: str,
    prompt_key: str,
    max_seq_length: int,
    cache_dir: Optional[str],
) -> list:
    from torchspec.data.dataset import load_conversation_dataset

    args_ns = argparse.Namespace(
        train_data_path=dataset_path,
        target_model_path=tokenizer,
        chat_template=chat_template,
        prompt_key=prompt_key,
        max_seq_length=max_seq_length,
        cache_dir=cache_dir or "./cache",
        train_with_decode=False,
    )
    return load_conversation_dataset(args_ns)


# 把频次降序累加，报告前 N 个 token 覆盖的监督位置比例；覆盖率不是 speculative decoding 接受率。
# CLI analyze分支只打印累计频率曲线，不改checkpoint；top-N覆盖99%表示数据里99%监督token出现次数落在集合内。
# 它不是所有上下文中teacher概率质量的99%，也不是投机解码接受率保证。
def _analyze_vocab_coverage(
    token_dict: Counter,
    vocab_size: int,
    candidate_sizes: Optional[list[int]] = None,
) -> None:
    total_freq = sum(token_dict.values())
    unique_tokens = len(token_dict)
    sorted_freqs = [freq for _, freq in token_dict.most_common()]

    if candidate_sizes is None:
        candidate_sizes = sorted(
            set([4096, 8192, 16384, 32000, 48000, 64000, 96000, unique_tokens, vocab_size])
        )

    from itertools import accumulate

    cumsum = list(accumulate(sorted_freqs))

    print(f"\n{'=' * 65}")
    print("  Vocab Coverage Analysis")
    print(f"{'=' * 65}")
    print(f"  Target vocab size:  {vocab_size:>10,}")
    print(f"  Unique tokens seen: {unique_tokens:>10,}")
    print(f"  Total token count:  {total_freq:>10,}")
    print(f"{'─' * 65}")
    print(f"  {'draft_vocab_size':>18s}  {'coverage':>10s}  {'tokens dropped':>15s}")
    print(f"{'─' * 65}")

    for size in candidate_sizes:
        if size < 1:
            continue
        idx = min(size, len(cumsum)) - 1
        coverage = cumsum[idx] / total_freq if total_freq > 0 else 0.0
        dropped = max(0, unique_tokens - size)
        marker = " ◄" if size == unique_tokens else ""
        print(f"  {size:>18,}  {coverage:>9.2%}  {dropped:>15,}{marker}")

    print(f"{'=' * 65}")
    print(
        "\n  Tip: pick the smallest size with acceptable coverage (≥99% is typical).\n"
        "  Tokens not in the top-N are unmatchable during speculative decoding.\n"
    )


# 加载模型与 DCP、匹配 draft 权重、可选替换 teacher embedding 和精度，再选择全词表或裁剪导出。
# weighted_low_rank 还生成逐 token 频次数组；DFlash2 的 selector 依赖完整 token ID，拒绝词表裁剪。
# 这是CLI导出的主调用链：读config/DCP→提draft→按checkpoint dtype装载→可选补embedding/转换dtype→保存或算词表映射。
# DFlash2缺键检查较严格，其他架构只warning，故“导出完成”不自动证明所有权重都来自输入checkpoint。
# weighted_low_rank频率文件可能在后续校验报错前已经写出；输出目录同样不具备事务性。
def _convert_fsdp_to_hf(
    config_path: str,
    input_dir: str,
    output_dir: str,
    target_model_path: Optional[str] = None,
    embedding_key: str = "model.embed_tokens",
    export_for_vllm: bool = False,
    output_dtype: Optional[torch.dtype] = None,
    prune_vocab: bool = False,
    dataset_path: Optional[str] = None,
    draft_vocab_size: Optional[int] = None,
    tokenizer: Optional[str] = None,
    chat_template: Optional[str] = None,
    prompt_key: str = "conversations",
    max_seq_length: int = 32768,
    cache_dir: Optional[str] = None,
) -> None:
    config = AutoDraftModelConfig.from_file(config_path)
    if prune_vocab and config.model_type == "qwen3_dflash2":
        raise ValueError(
            "DFlash2 vocabulary pruning is not supported because selector codebooks "
            "use target-vocabulary token IDs."
        )

    logger.info("Loading FSDP model from %s", input_dir)
    t = time.time()
    state_dict = _load_fsdp_state_dict(input_dir)
    logger.info("FSDP model loaded in %.2f sec", time.time() - t)

    model_state = _extract_model_weights(state_dict)
    if not model_state:
        raise ValueError(
            "No model weights found in checkpoint. "
            "Please pass the checkpoint directory (e.g. iter_xxx or iter_xxx/model)."
        )

    hf_model = AutoEagle3DraftModel.from_config(config)

    # 先按检查点主精度实例化目标模型，再 load 权重，最后按用户要求转输出精度，避免过早降精度。
    ckpt_dtype = Counter(v.dtype for v in model_state.values()).most_common(1)[0][0]
    final_dtype = output_dtype or ckpt_dtype
    logger.info("Checkpoint dtype: %s, output dtype: %s", ckpt_dtype, final_dtype)
    hf_model = hf_model.to(ckpt_dtype)

    if config.model_type == "qwen3_dflash2":
        missing, unexpected = hf_model.load_state_dict(model_state, strict=False)
        # DFlash2 对缺失键更严格；只有计划从 teacher 补 embedding 时才允许这一项缺失。
        allowed_missing = {"embed_tokens.weight"} if target_model_path else set()
        invalid_missing = sorted(set(missing) - allowed_missing)
        if invalid_missing or unexpected:
            raise RuntimeError(
                "DFlash2 checkpoint state does not match the configured model: "
                f"missing={invalid_missing}, unexpected={sorted(unexpected)}"
            )
    else:
        missing, unexpected = hf_model.load_state_dict(model_state, strict=False)
        if missing:
            logger.warning("Missing keys: %s", missing)
        if unexpected:
            logger.warning("Unexpected keys: %s", unexpected)

    # Optionally override embed_tokens from target model.
    # Useful for older checkpoints where embed_tokens may not have been saved correctly.
    # 从 teacher 补回 embedding 会覆盖模型已有 embedding；不是单纯转换文件格式而保持所有值不变。
    if target_model_path:
        logger.info("Loading embed_tokens from target model: %s", target_model_path)
        embed_key = embedding_key + ".weight"
        try:
            hf_model.load_embedding(target_model_path, embedding_key=embed_key)
        except KeyError as e:
            raise ValueError(
                f"Embedding key '{embed_key}' not found in target model. "
                f"Use --embedding-key to specify the correct key prefix."
            ) from e
        logger.info(
            "Loaded embed_tokens: shape=%s, dtype=%s",
            list(hf_model.embed_tokens.weight.shape),
            hf_model.embed_tokens.weight.dtype,
        )

    if output_dtype and output_dtype != ckpt_dtype:
        logger.info("Casting model from %s to %s", ckpt_dtype, output_dtype)
        hf_model = hf_model.to(output_dtype)

    os.makedirs(output_dir, exist_ok=True)

    with open(config_path) as f:
        raw_config = json.load(f)
    vocab_size = raw_config["vocab_size"]
    config_draft_vocab_size = raw_config.get("draft_vocab_size") or vocab_size

    # 低秩加权头需要频率权重，保存 token_frequency.npy 供服务端按训练数据分布处理 SVD。
    if (raw_config.get("efficient_lm_head_config") or {}).get("type") == "weighted_low_rank":
        # SGLang's EAGLE-4 loader weights the efficient lm_head SVD by per-token counts it
        # reads from token_frequency.npy beside the weights.

        if not (dataset_path and tokenizer and chat_template):
            raise ValueError(
                "weighted_low_rank needs --dataset-path, --tokenizer and --chat-template"
            )
        prompts = _load_tokenized_prompts(
            dataset_path, tokenizer, chat_template, prompt_key, max_seq_length, cache_dir
        )
        counts = np.zeros(vocab_size, dtype=np.int64)
        for token, count in _count_token_frequencies(prompts).items():
            if token < vocab_size:
                counts[token] = count
        np.save(os.path.join(output_dir, "token_frequency.npy"), counts)

    if not prune_vocab:
        if config_draft_vocab_size != vocab_size:
            raise ValueError(
                f"draft_vocab_size ({config_draft_vocab_size}) != vocab_size ({vocab_size}) "
                f"in {config_path}. This model was trained with vocabulary pruning. "
                f"Use --prune-vocab to generate t2d/d2t token mappings during conversion."
            )
        _save_without_vocab_pruning(
            hf_model, output_dir, raw_config, vocab_size, export_for_vllm=export_for_vllm
        )
        return

    if raw_config.get("efficient_lm_head_config"):
        raise ValueError(
            "efficient_lm_head_config needs the full-vocab lm_head; drop --prune-vocab"
        )

    # ── Vocab pruning ────────────────────────────────────────────────────
    assert dataset_path is not None and draft_vocab_size is not None
    assert tokenizer is not None and chat_template is not None
    from torchspec.data.preprocessing import process_token_dict_to_mappings

    logger.info(
        "Vocab pruning: vocab_size=%d, draft_vocab_size=%d",
        vocab_size,
        draft_vocab_size,
    )

    prompts = _load_tokenized_prompts(
        dataset_path, tokenizer, chat_template, prompt_key, max_seq_length, cache_dir
    )
    logger.info("Loaded %d tokenized samples", len(prompts))

    token_dict = _count_token_frequencies(prompts)
    logger.info(
        "Found %d unique tokens from %d total tokens",
        len(token_dict),
        sum(token_dict.values()),
    )

    # 频次决定入选集合，再按 token ID 排列；读者需确认下游索引理解了成员表/偏移编码，不能只照变量名猜。
    d2t, t2d = process_token_dict_to_mappings(token_dict, draft_vocab_size, vocab_size)
    _save_with_vocab_pruning(
        hf_model,
        output_dir,
        raw_config,
        vocab_size,
        draft_vocab_size,
        d2t,
        t2d,
        export_for_vllm=export_for_vllm,
    )


# 声明输入输出、服务后端格式、精度、词表分析/裁剪及数据分词参数；这里只解析，不加载权重。
# CLI只把命令行转结构化参数，不做模型/数据加载；额外必需字段由_validate_args及转换分支补查。
# analyze_vocab与prune_vocab没有互斥检查，同时为真时分析分支优先并退出，不继续导出。
# --vllm决定服务配置约定，--dtype决定最终权重精度，与原训练checkpoint使用的dtype是不同选择。
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert FSDP checkpoint to HuggingFace format with optional vocabulary pruning"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Path to FSDP checkpoint directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: {input_dir}_hf)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to the draft model config JSON. Defaults to {input_dir}/config.json",
    )
    parser.add_argument(
        "--target-model-path",
        type=str,
        default=None,
        help="Target model (HF hub id or local path). "
        "Used to load embed_tokens and auto-generate config.json if missing",
    )
    parser.add_argument(
        "--embedding-key",
        type=str,
        default="model.embed_tokens",
        help="Key prefix for embedding weights in target model (default: model.embed_tokens)",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code when loading target model config/tokenizer",
    )
    parser.add_argument(
        "--vllm",
        action="store_true",
        help="Export vLLM-compatible checkpoint keys. Defaults to native keys for sglang.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        choices=["float16", "bfloat16", "float32"],
        help="Output dtype for model weights. If not set, uses the checkpoint's native dtype. "
        "Use float16 when the target model runs FP8 inference (hidden states are float16)",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite output directory if exists",
    )

    vocab = parser.add_argument_group("vocab pruning (requires --prune-vocab)")
    vocab.add_argument(
        "--analyze-vocab",
        action="store_true",
        help="Analyze token coverage at various draft vocab sizes and exit (no conversion). "
        "Requires --dataset-path, --tokenizer, --chat-template",
    )
    vocab.add_argument(
        "--prune-vocab",
        action="store_true",
        help="Enable vocabulary pruning. "
        "Requires --dataset-path, --draft-vocab-size, --tokenizer, --chat-template",
    )
    vocab.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Dataset for vocabulary pruning (HuggingFace hub id, local directory, or jsonl file)",
    )
    vocab.add_argument(
        "--draft-vocab-size",
        type=int,
        default=None,
        help="Draft vocabulary size",
    )
    vocab.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="HuggingFace tokenizer name/path for tokenizing conversations",
    )
    vocab.add_argument(
        "--chat-template",
        type=str,
        default=None,
        help="Chat template name (e.g. qwen, llama3, llama4)",
    )
    vocab.add_argument(
        "--prompt-key",
        type=str,
        default="conversations",
        help="Column name for conversations in dataset (default: conversations)",
    )
    vocab.add_argument(
        "--max-seq-length",
        type=int,
        default=32768,
        help="Max sequence length for tokenization (default: 32768). "
        "Should match training config to reuse tokenization cache",
    )
    vocab.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Cache directory for tokenized dataset (reuses training cache if available)",
    )

    return parser.parse_args()


# 分析/裁剪必须提供数据、tokenizer、模板，裁剪另需目标大小；模板名必须已注册。
# 主入口在读取输入前调用，先核对分析/裁剪依赖的dataset/tokenizer/template，再确认模板已注册。
# 该检查不验证GPU、权重shape或数据内容；例如draft_vocab_size非零即可过此处，合法范围仍由后续处理决定。
def _validate_args(args: argparse.Namespace) -> None:
    if args.analyze_vocab or args.prune_vocab:
        if not args.dataset_path:
            raise ValueError(
                "--dataset-path is required when --prune-vocab or --analyze-vocab is set"
            )
        if not args.tokenizer:
            raise ValueError("--tokenizer is required when --prune-vocab or --analyze-vocab is set")
        if not args.chat_template:
            raise ValueError(
                "--chat-template is required when --prune-vocab or --analyze-vocab is set"
            )

    if args.prune_vocab and not args.draft_vocab_size:
        raise ValueError("--draft-vocab-size is required when --prune-vocab is set")

    if args.chat_template:
        from torchspec.data.template import TEMPLATE_REGISTRY

        available = TEMPLATE_REGISTRY.get_all_template_names()
        if args.chat_template not in available:
            raise ValueError(
                f"Chat template '{args.chat_template}' not found. Available: {available}"
            )


if __name__ == "__main__":
    args = _parse_args()
    _validate_args(args)

    input_dir = args.input_dir.rstrip("/")

    if args.analyze_vocab:
        config_path = _resolve_config_path(
            input_dir, args.config, args.target_model_path, args.trust_remote_code
        )
        with open(config_path) as f:
            raw_config = json.load(f)
        vocab_size = raw_config["vocab_size"]

        prompts = _load_tokenized_prompts(
            args.dataset_path,
            args.tokenizer,
            args.chat_template,
            args.prompt_key,
            args.max_seq_length,
            args.cache_dir,
        )
        logger.info("Loaded %d tokenized samples", len(prompts))

        token_dict = _count_token_frequencies(prompts)
        _analyze_vocab_coverage(token_dict, vocab_size)
        raise SystemExit(0)

    output_dir = args.output_dir or f"{input_dir}_hf"
    config_path = _resolve_config_path(
        input_dir, args.config, args.target_model_path, args.trust_remote_code
    )

    if os.path.exists(output_dir) and not args.force:
        raise ValueError(f"Output directory {output_dir} already exists. Use -f to overwrite.")

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    output_dtype = dtype_map[args.dtype] if args.dtype else None

    model_dir = _detect_model_dir(input_dir)
    _convert_fsdp_to_hf(
        config_path=config_path,
        input_dir=model_dir,
        output_dir=output_dir,
        target_model_path=args.target_model_path,
        embedding_key=args.embedding_key,
        export_for_vllm=args.vllm,
        output_dtype=output_dtype,
        prune_vocab=args.prune_vocab,
        dataset_path=args.dataset_path,
        draft_vocab_size=args.draft_vocab_size,
        tokenizer=args.tokenizer,
        chat_template=args.chat_template,
        prompt_key=args.prompt_key,
        max_seq_length=args.max_seq_length,
        cache_dir=args.cache_dir,
    )
