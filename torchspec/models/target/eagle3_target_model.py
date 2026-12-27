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

# 教师数据生成协议与 Hugging Face 实现。用少量 hook 捕获指定层而不返回全部层激活，节约显存。
# auxiliary hidden 与 final-norm 后 hidden 分开传递：前者训练特征融合，后者用于生成教师词表分布。
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from torchspec.utils.distributed import get_tp_device_mesh, get_tp_group


@dataclass
class Eagle3TargetOutput:
    hidden_states: torch.Tensor
    input_ids: torch.Tensor
    target: Optional[torch.Tensor] = None
    last_hidden_states: Optional[torch.Tensor] = None
    loss_mask: Optional[torch.Tensor] = None
    # Pre-copied CPU tensor for loss mask computation, avoids GPU→CPU round trip
    # when mooncake uses the TCP/host-buffer path (data already passes through CPU).
    input_ids_cpu: Optional[torch.Tensor] = None

    # 只导出非 None 的可选张量，加上必须的 hidden/input_ids，形成传输或存储使用的扁平字段字典。
    # input_ids_cpu 是可复用 CPU 副本，用于 loss mask 扫描避免 GPU→CPU 再搬一次。
    # 把采集结果转换成传输/缓存能接收的 tensor 字典；可选字段为 None 时省略，保留的值不 clone，不会顺便移动设备。
    def to_tensor_dict(self) -> dict[str, torch.Tensor]:
        tensors = {
            "hidden_states": self.hidden_states,
            "input_ids": self.input_ids,
        }
        if self.loss_mask is not None:
            tensors["loss_mask"] = self.loss_mask
        if self.target is not None:
            tensors["target"] = self.target
        if self.last_hidden_states is not None:
            tensors["last_hidden_states"] = self.last_hidden_states
        if self.input_ids_cpu is not None:
            tensors["input_ids_cpu"] = self.input_ids_cpu
        return tensors


class Eagle3TargetModel(ABC):
    """
    Abstract interface for the target model backend used to generate Eagle3 training data.
    """

    # 初始化待配置的辅助层列表，后续设置后才能知道要捕获哪几路教师特征。
    # HFTargetModel 的构造器先调用；aux_hidden_states_layers=None 表示尚未选层，生成数据前需 set_aux_hidden_states_layers。
    def __init__(self):
        self.aux_hidden_states_layers = None

    # 抽象后端构造契约：接受模型位置、dtype、device 与缓存参数，具体后端负责加载策略。
    # 教师后端的抽象加载接口；具体 HFTargetModel 决定设备/TP 布局，调用方通过返回对象设置捕获层并生成特征。
    @classmethod
    @abstractmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        torch_dtype: torch.dtype = None,
        device: str = None,
        cache_dir: Optional[str] = None,
        **kwargs,
    ) -> "Eagle3TargetModel":
        """
        Initialize the target model backend from a pretrained model path.
        """

    # 抽象数据生成契约：输入 token/attention/loss mask，输出隐藏态与监督所需元数据。
    # HFRunner 依赖此抽象采集契约；返回 Eagle3TargetOutput 而不是 token 生成结果，生产数据供后续训练包装器消费。
    @abstractmethod
    def generate_eagle3_data(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> Eagle3TargetOutput:
        """
        Generate the eagle3 data from the target model.
        """

    # 未指定时选 [1,L//2-1,L-4] 三路教师层；显式列表支持 DFlash 等更多路特征。
    # 拒绝空列表，层号表示实际 decoder block 索引，不是 HF hidden_states 中含 embedding 的索引。
    # HFRunner 初始化教师后设置捕获层；保存列表顺序就是后续拼接 hidden 的通道顺序，不能只当无序集合。
    def set_aux_hidden_states_layers(
        self, aux_hidden_states_layers: Optional[List[int]] = None
    ) -> None:
        """Set the layers to capture aux hidden states from the target model.

        Generalized to support any number of layers: Eagle3 uses 3, DFlash uses 5.
        When called with None, defaults to 3 Eagle3-style layers for backward compat.
        """
        if aux_hidden_states_layers is None:
            if hasattr(self.model.config, "num_hidden_layers"):
                num_layers = self.model.config.num_hidden_layers
            else:
                raise ValueError(
                    f"Failed to set aux hidden states layers as model config {self.model.config} does not have num_hidden_layers"
                )
            # 贯穿样本｜Qwen3-8B 有 36 个 block。代入得到 [1,17,32]，即第 2、18、33 个 block。
            # 这里的 32 选网络深度。下文 t=32 选句中第 33 个 token，两者可以独立变化。
            aux_hidden_states_layers = [
                1,
                num_layers // 2 - 1,
                num_layers - 4,
            ]
        self.aux_hidden_states_layers = aux_hidden_states_layers
        if not self.aux_hidden_states_layers:
            raise ValueError("aux_hidden_states_layers must be a non-empty list")


class HFTargetModel(Eagle3TargetModel):
    # 包装已构造的 HF 模型并继承辅助层配置字段，不重新加载或复制模型参数。
    # from_pretrained 用加载好的完整教师构造适配对象；此类不是 nn.Module，参数/eval/设备操作仍针对 self.model。
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    # TP>1 时传 auto tp_plan 和指定 device_mesh，单卡则使用 device_map，再交 HF 完成加载。
    # HFRunner 的 HF 后端加载入口；TP>1 时交 HF 自动切分并传 mesh，单卡/非 TP 才使用 device_map。
    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        torch_dtype: torch.dtype = None,
        device: str = None,
        cache_dir: Optional[str] = None,
        **kwargs,
    ) -> "HFTargetModel":
        """
        Initialize the HuggingFace target model backend from a pretrained model path.
        """
        tp_group = get_tp_group()
        tp_size = tp_group.size() if tp_group is not None else 1

        if tp_size > 1:
            device_kwargs = {
                "tp_plan": "auto",
                "tp_size": tp_size,
                "device_mesh": get_tp_device_mesh(),
            }
        else:
            device_kwargs = {
                "device_map": device or "auto",
            }

        target_model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path,
            torch_dtype=torch_dtype,
            cache_dir=cache_dir,
            **device_kwargs,
            **kwargs,
        )
        return cls(target_model)

    # 按常见模型包装层定位 decoder blocks，找不到时显式报错以防 hook 注册在错误模块。
    # generate_eagle3_data 注册辅助层 hook 前调用；返回真实 block 列表，索引对应 block 输出而非 HF hidden_states 中含 embedding 的偏移编号。
    def _get_transformer_layers(self):
        """
        Helper to find the module list containing the transformer layers.
        Adapts to common architectures (Llama, Qwen, Mistral, OPT, etc.)
        """
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        elif hasattr(self.model, "layers"):
            return self.model.layers
        elif hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h
        else:
            raise ValueError(
                "Could not locate transformer layers in the model architecture to register hooks."
            )

    # 定位 norm/ln_f 等 final norm 模块，捕获其输出才能直接接教师 LM head。
    # generate_eagle3_data 单独注册末层 hook；必须找到实际 norm，不能将最后 block 输出误当 post-norm 教师目标。
    def _get_final_norm(self) -> nn.Module:
        """
        Helper to find the final norm layer (post-transformer, pre-lm_head).
        Its output is the last hidden states before projection to vocab logits.
        """
        if hasattr(self.model, "model") and hasattr(self.model.model, "norm"):
            return self.model.model.norm
        elif hasattr(self.model, "norm"):
            return self.model.norm
        elif hasattr(self.model, "transformer") and hasattr(self.model.transformer, "ln_f"):
            return self.model.transformer.ln_f
        else:
            raise ValueError(
                "Could not locate final norm layer in the model architecture to register hook."
            )

    # 在 no_grad 下注册指定 block 和 final norm hook，关闭 cache/全层返回后执行一次 teacher forward。
    # finally 移除 hook，验证捕获数量，再按配置顺序拼成 [B,S,K*H]；last_hidden_states 是 post-norm。
    # HFRunner 调用后将返回特征送缓存/训练；output_hidden_states=False 只保留选定 hook 输出，避免整模型每层激活列表常驻。
    @torch.no_grad()
    def generate_eagle3_data(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> Eagle3TargetOutput:
        """
        Optimized HF backend:
        Instead of returning all hidden states (memory heavy), we use forward hooks
        to capture only the specific layers required by Eagle3.
        """
        captured_states = {}
        last_hidden = {}
        handles = []

        # 为每个 layer_idx 创建独立闭包，避免循环变量晚绑定导致多层覆盖同一字典项。
        # 返回的闭包交给对应层 register_forward_hook；layer_idx 是该闭包自己的绑定，捕获值以 block 编号作字典键。
        def get_hook(layer_idx):
            # 兼容 block 的 Tensor/tuple 返回，将首个隐藏态保存到对应层号，不拷贝所有层激活。
            # 对应 block 的 forward 完成后触发；写本次 captured_states，不拼接、不转设备，统一搬运在模型 forward 结束之后。
            def hook(module, input, output):
                if isinstance(output, tuple):
                    hidden = output[0]
                else:
                    hidden = output
                # 贯穿样本｜每次保存整个 [1,124,4096]。例如 hidden[0,32] 的 4096 个数描述
                # 读到 Great 为止的上下文。同一个 token 经过不同深度会得到三份不同的表示。
                captured_states[layer_idx] = hidden

            return hook

        # 保存 final norm 的输出供教师 head 使用，避免重复 norm 或误用最后 block 的 pre-norm 状态。
        # final norm 完成时保存其输出，作为 last_hidden_states；aux hook 可能抓到同一末层 block，但那仍是 norm 之前的另一种特征。
        def norm_hook(module, input, output):
            # 贯穿样本｜全部 36 个 block 之后再过最终 RMSNorm，另存 [1,124,4096]。
            # 第 32 行接教师 lm_head 可为下一词打分。原文下一词是 question（3405），未必是教师首选。
            last_hidden["value"] = output

        layers = self._get_transformer_layers()
        target_indices = self.aux_hidden_states_layers

        # 注册阶段位于 try 之前：若后续层号越界或 final norm 定位失败，已注册 hook 不会进入下方 finally 清理。
        # 因而配置层号与模型结构应在采集前确认；这里并不是覆盖所有初始化异常的资源管理器。
        for idx in target_indices:
            if 0 <= idx < len(layers):
                handles.append(layers[idx].register_forward_hook(get_hook(idx)))
            else:
                raise ValueError(
                    f"Layer index {idx} out of bounds for model with {len(layers)} layers."
                )

        final_norm = self._get_final_norm()
        handles.append(final_norm.register_forward_hook(norm_hook))

        try:
            # 贯穿样本｜一次前向处理全部 124 个位置。因果注意力让 t=32 只能读 0..32，
            # 即使 question 已在输入里，也不能提前看到它。模型返回值丢弃，四个 hook 的记录留下。
            self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
                output_attentions=False,
                output_router_logits=False,
                use_cache=False,
            )
        finally:
            for handle in handles:
                handle.remove()

        expected = len(target_indices)
        if len(captured_states) != expected:
            raise RuntimeError(
                f"Expected to capture {expected} layers, but captured {len(captured_states)}"
            )
        assert "value" in last_hidden, "Failed to capture last hidden states from final norm layer"

        device = input_ids.device
        # 贯穿样本｜沿通道拼成 [1,124,12288]。固定 [0,32] 后，切片 [:4096]、[4096:8192]、
        # [8192:] 依次来自 block 1、17、32。序列仍有 124 行，final norm 单独返回，target 默认为 None。
        hidden_states = torch.cat(
            [captured_states[idx].to(device) for idx in target_indices], dim=-1
        )

        loss_mask = loss_mask[..., None].to(device)

        return Eagle3TargetOutput(
            hidden_states=hidden_states,
            last_hidden_states=last_hidden["value"].to(device),
            loss_mask=loss_mask,
            input_ids=input_ids,
        )
