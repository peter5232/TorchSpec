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

# 配置 architecture 名称到具体 draft 类的路由；服务配置、训练构造和权重加载共享这个入口。
# EAGLE 名称不意味着只支持 Llama，映射同时包括 MLA 和块预测家族。
import json
import os
from typing import Union

from transformers import AutoModelForCausalLM as AutoModelForCausalLMBase
from transformers import LlamaConfig, PretrainedConfig, modeling_utils
from transformers.models.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config

from torchspec.models.draft.deepseek_eagle import Eagle3DeepseekV2ForCausalLM
from torchspec.models.draft.dflash import DFlashConfig, DFlashDraftModel
from torchspec.models.draft.dflash2 import DFlash2Config, DFlash2DraftModel
from torchspec.models.draft.dspark import (
    DSparkConfig,
    DSparkDraftModel,
    K3DSparkConfig,
    K3DSparkModel,
)
from torchspec.models.draft.llama3_eagle import LlamaForCausalLMEagle3
from torchspec.utils.logging import logger


class EagleLlamaConfig(LlamaConfig):
    """LlamaConfig whose drafts may size attention by an explicit head_dim."""

    # 跳过 Llama 专有的 hidden_size 整除 head 数校验，保留通用配置校验。
    # 显式 head_dim 可使注意力宽度独立于残差宽度，例如 24*256 不必等于 hidden_size。
    # Transformers 配置校验钩子，由 EagleLlamaConfig 构造/加载调用；只替换该项架构校验，模型投影仍按显式 head_dim 建权重。
    def validate_architecture(self):
        # Skip only LlamaConfig's hidden_size % num_attention_heads check, which explicit
        # head_dim drafts break (Qwen3.8: 24 heads x 256 over hidden_size 5120).
        PretrainedConfig.validate_architecture(self)


class AutoEagle3DraftModel(AutoModelForCausalLMBase):
    _model_mapping = {
        LlamaConfig: LlamaForCausalLMEagle3,
        EagleLlamaConfig: LlamaForCausalLMEagle3,
        DeepseekV3Config: Eagle3DeepseekV2ForCausalLM,
        DFlashConfig: DFlashDraftModel,
        DFlash2Config: DFlash2DraftModel,
        DSparkConfig: DSparkDraftModel,
        K3DSparkConfig: K3DSparkModel,
    }

    # 按配置的精确类型选择模型类，再按需转换浮点 dtype；不会自动加载预训练权重。
    # Eagle3Trainer.init_model 的参数构造入口；AutoDraftModelConfig 先决定配置类型，这里再决定模型类，返回尚未加载 checkpoint 的对象。
    @classmethod
    def from_config(cls, config: PretrainedConfig, torch_dtype=None, **config_kwargs):
        # 这是精确 type 查表，不是 isinstance 分派；新增配置子类必须显式登记，
        # 否则即便继承了 LlamaConfig 也会 KeyError。配置合法不等于此工厂已支持。
        # config_kwargs 进入模型构造器；torch_dtype 的转换发生在构造之后，
        # 所以它不承诺消除构造时默认 dtype 的峰值内存，也不指定模型所在设备。
        _model_cls = cls._model_mapping[type(config)]
        model = _model_cls(config, **config_kwargs)

        if torch_dtype is not None:
            model = model.to(dtype=torch_dtype)
        return model

    # 临时过滤 embedding 未初始化提示，让基类完成权重加载；finally 必须恢复全局 logger 方法。
    # 供 HF 风格草稿 checkpoint 恢复，tests/test_draft_from_pretrained.py 检查往返；临时改的是模块全局 logger，作用范围不局限于该实例。
    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, os.PathLike[str]],
        *model_args,
        **kwargs,
    ):
        original_warn = modeling_utils.logger.warning

        # 只吞掉涉及 embed_tokens.weight 的初始化提示，其余 warning 原样转发。
        # 基类加载期间替代 modeling_utils.logger.warning；匹配到 embedding 初始化提示才早退，finally 恢复后本闭包不再接收日志。
        def filtered_warning(msg):
            if "embed_tokens.weight" in str(msg) and "initialized" in str(msg):
                return
            original_warn(msg)

        modeling_utils.logger.warning = filtered_warning

        try:
            model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        finally:
            modeling_utils.logger.warning = original_warn

        return model


class AutoDraftModelConfig:
    _config_mapping = {
        "LlamaForCausalLMEagle3": EagleLlamaConfig,
        "LlamaForCausalLMEagle4": EagleLlamaConfig,
        "Eagle3DeepseekV2ForCausalLM": DeepseekV3Config,
        "DFlashDraftModel": DFlashConfig,
        "DFlash2DraftModel": DFlash2Config,
        "Qwen3DSparkModel": DSparkConfig,
        "DSparkDraftModel": DSparkConfig,
        "K3DSparkModel": K3DSparkConfig,
    }

    # 复制字典后强制显式出现的 tie_word_embeddings=False，验证唯一 architecture 并选择配置类。
    # 未提供 draft_vocab_size 时补成 target 词表尺寸，避免把缺省误认为裁剪。
    # train_entry 的自动配置生成和 from_file 共用；其结果再交 AutoEagle3DraftModel，名称映射不是读取权重的过程。
    @classmethod
    def from_dict(cls, config: dict):
        config = dict(config)

        if "tie_word_embeddings" in config:
            logger.info("Set draft model tie_word_embeddings to False")
            config["tie_word_embeddings"] = False

        architectures = config.get("architectures", None)

        if architectures is None:
            raise ValueError("No architectures found in the config file")

        if len(architectures) != 1:
            raise ValueError("Only one architecture is supported")

        # architecture 字符串先决定配置类，随后配置的精确类型决定骨干类：
        # Eagle3/Eagle4 两个名字都变成 EagleLlamaConfig，最终都是 LlamaForCausalLMEagle3。
        # 是否启用 Eagle4 的 MoE 还取决于 enable_moe；不能仅凭 architecture 名判断算子。
        architecture = architectures[0]

        if architecture not in cls._config_mapping:
            raise ValueError(f"Architecture {architecture} not supported")

        # 这里只补尺寸，不创建 d2t/t2d 映射，也不验证 checkpoint 的输出 head 形状。
        # 例如 V=100、draft_vocab_size=20 仍需要后续加载与这 20 列对应的词表映射。
        if "draft_vocab_size" not in config or config["draft_vocab_size"] is None:
            config["draft_vocab_size"] = config.get("vocab_size", None)

        return cls._config_mapping[architecture].from_dict(config)

    # 从 JSON 读取配置，再走与字典入口完全相同的架构与词表校验。
    # TrainerActor/init 配置入口读取 JSON；与 train_entry 内存字典路径统一经 from_dict，避免两种入口出现不同架构规则。
    @classmethod
    def from_file(cls, config_path: str):
        with open(config_path, "r") as f:
            config = json.load(f)
        return cls.from_dict(config)
