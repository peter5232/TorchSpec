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

# 中文导读：注册各模型的角色头、结束符、系统提示和 parser 类型。
# 这些常量是训练样本协议，不是供人阅读的排版；多一个换行也可能改变 tokenizer 输出。
# 下面的各注册项由 parse.create_parser 消费；复杂 K3 协议另走 renderer 注册表。

from typing import List

from pydantic import BaseModel


# Pydantic 校验的模板数据；描述分隔符和选择哪个 parser，不直接执行编码。
# None 能通过数据模型校验，不代表每个 parser 都能消费：GeneralParser 会 re.escape(end_of_turn_token)，
# 而 Harmony 自己生成协议，不依赖这些分隔符。选择 parser_type 后还需满足该实现的字段要求。
class ChatTemplate(BaseModel):
    assistant_header: str | None
    user_header: str | None
    system_prompt: str | None
    end_of_turn_token: str | None
    parser_type: str = "general"
    enable_thinking: bool = False
    image_placeholder: str = "<image>"


# 集中维护模型模板名，避免训练入口为每种模型复制数据处理代码。
class TemplateRegistry:
    # 初始化空模板字典，随后本文件逐项注册内置模板。
    def __init__(self):
        # 模块加载后通过下方register填充同一个TEMPLATE_REGISTRY；
        # 构造器本身不导入tokenizer，也不选择当前训练将使用哪个模板。
        self.templates = {}

    # 默认禁止同名模板重复注册，override=True 才允许明确替换。
    def register(self, name: str, template: ChatTemplate, override: bool = False):
        # 存入的是ChatTemplate实例而非类，与RendererRegistry存类的契约不同；
        # 覆盖只改未来查询结果，已经构造的parser仍可能持有旧实例引用。
        assert override or name not in self.templates, (
            f"Chat template for the model type {name} has already been registered"
        )
        self.templates[name] = template

    # 获取模板对象供 parser 使用；不存在名称直接失败。
    def get(self, name: str) -> ChatTemplate:
        # 返回注册对象本身而非副本；就地改它会影响之后创建的 parser，但不会自动更新磁盘缓存 key。
        # dataset worker与build_eagle3_dataset按配置名查询；
        # 不检查这个模板是否匹配当前tokenizer，分隔符和实际编码的一致性仍由配置/测试保证。
        return self.templates[name]

    # 返回已注册名称，用于输入校验及错误提示。
    def get_all_template_names(self) -> List[str]:
        # build_eagle3_dataset用它验证配置；返回独立名称列表，不暴露内部字典，
        # 名称存在只证明注册过，不证明该parser所需的可选字段都非None。
        return list(self.templates.keys())


TEMPLATE_REGISTRY = TemplateRegistry()

TEMPLATE_REGISTRY.register(
    name="llama3",
    template=ChatTemplate(
        assistant_header="<|start_header_id|>assistant<|end_header_id|>\n\n",
        user_header="<|start_header_id|>user<|end_header_id|>",
        system_prompt="You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.",
        end_of_turn_token="<|eot_id|>",
    ),
)

TEMPLATE_REGISTRY.register(
    name="llama4",
    template=ChatTemplate(
        assistant_header="<|header_start|>assistant<|header_end|>\n\n",
        user_header="<|header_start|>user<|header_end|>",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|eot|>",
    ),
)

TEMPLATE_REGISTRY.register(
    name="qwen",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant\n",
        user_header="<|im_start|>user\n",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|im_end|>\n",
    ),
)

TEMPLATE_REGISTRY.register(
    name="qwen2-vl",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant\n",
        user_header="<|im_start|>user\n",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|im_end|>\n",
    ),
)

TEMPLATE_REGISTRY.register(
    name="phi3",
    template=ChatTemplate(
        assistant_header="<|assistant|>\n",
        user_header="<|user|>\n",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|end|>\n",
    ),
)

TEMPLATE_REGISTRY.register(
    name="phi4",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant<|im_sep|>",
        user_header="<|im_start|>user<|im_sep|>",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|im_end|>",
    ),
)

TEMPLATE_REGISTRY.register(
    name="phi4-mini",
    template=ChatTemplate(
        assistant_header="<|assistant|>",
        user_header="<|user|>",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|end|>",
    ),
)

TEMPLATE_REGISTRY.register(
    name="gpt-oss-naive",
    template=ChatTemplate(
        assistant_header="<|start|>assistant<|channel|>analysis<|message|>",
        user_header="<|start|>user<|message|>",
        system_prompt=None,
        end_of_turn_token="<|end|>",
    ),
)


TEMPLATE_REGISTRY.register(
    name="gpt-oss",
    template=ChatTemplate(
        assistant_header=None,
        user_header=None,
        system_prompt=None,
        end_of_turn_token=None,
        parser_type="openai-harmony",
    ),
)

TEMPLATE_REGISTRY.register(
    name="deepseek-r1-distill",
    template=ChatTemplate(
        assistant_header="<｜Assistant｜>",
        user_header="<｜User｜>",
        end_of_turn_token=None,
        system_prompt=None,
    ),
)

TEMPLATE_REGISTRY.register(
    name="qwen3-thinking",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant\n",
        user_header="<|im_start|>user\n",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|im_end|>\n",
        parser_type="thinking",
        enable_thinking=True,
    ),
)


TEMPLATE_REGISTRY.register(
    # 空 think 区块在 assistant_header 内，所以该区块不属于 GeneralParser 的正文捕获组；
    # 与把 <think> 放在正文里并监督它的模板，训练目标边界不同。
    name="qwen3-instruct",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant\n<think>\n\n</think>\n",
        user_header="<|im_start|>user\n",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|im_end|>\n",
    ),
)

TEMPLATE_REGISTRY.register(
    name="qwen3-next-thinking",
    template=ChatTemplate(
        assistant_header="<|im_start|>assistant\n<think>\n",
        user_header="<|im_start|>user\n",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|im_end|>\n",
        parser_type="thinking",
        enable_thinking=True,
    ),
)

TEMPLATE_REGISTRY.register(
    name="kimi-k2-thinking",
    template=ChatTemplate(
        assistant_header="<|im_assistant|>assistant<|im_middle|>",
        user_header="<|im_start|>user\n",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|im_end|>",
        parser_type="thinking",
        enable_thinking=True,
    ),
)

TEMPLATE_REGISTRY.register(
    name="kimi-k2-instruct",
    template=ChatTemplate(
        assistant_header="<|im_assistant|>assistant<|im_middle|>",
        user_header="<|im_start|>user\n",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|im_end|>",
    ),
)

TEMPLATE_REGISTRY.register(
    # image_placeholder 是展平结构化 content 后的文本标记，不是图片 URL，也不是视觉 patch 数。
    # KimiK25Parser 再决定是否展开为 media token 结构；实际图片编码仍在推理侧完成。
    name="kimi-k25-vlm",
    template=ChatTemplate(
        assistant_header="<|im_assistant|>assistant<|im_middle|>",
        user_header="<|im_user|>user<|im_middle|>",
        system_prompt=None,
        end_of_turn_token="<|im_end|>",
        parser_type="kimi-k25",
        image_placeholder="<|image|>",
    ),
)

TEMPLATE_REGISTRY.register(
    name="deepseek-v3",
    template=ChatTemplate(
        assistant_header="<｜Assistant｜>",
        user_header="<｜User｜>",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<｜end▁of▁sentence｜>",
    ),
)

TEMPLATE_REGISTRY.register(
    name="ling-flash-2.0",
    template=ChatTemplate(
        assistant_header="<role>ASSISTANT</role>",
        user_header="<role>HUMAN</role>",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|role_end|>",
    ),
)

TEMPLATE_REGISTRY.register(
    name="deepseek-v32",
    template=ChatTemplate(
        assistant_header="<｜Assistant｜>",
        user_header="<｜User｜>",
        system_prompt="",
        end_of_turn_token="<｜end▁of▁sentence｜>",
        parser_type="thinking",
        enable_thinking=True,
    ),
)

TEMPLATE_REGISTRY.register(
    name="minimax-m2",
    template=ChatTemplate(
        assistant_header="]~b]ai\n",
        user_header="]~b]user\n",
        system_prompt="You are a helpful assistant. Your name is MiniMax-M2.5 and is built by MiniMax.",
        end_of_turn_token="[e~[",
        parser_type="minimax-m2",
        image_placeholder="<image>",
    ),
)

TEMPLATE_REGISTRY.register(
    name="glm45",
    template=ChatTemplate(
        assistant_header="<|assistant|>",
        user_header="<|user|>",
        system_prompt=None,
        end_of_turn_token="<|user|>",
    ),
)
