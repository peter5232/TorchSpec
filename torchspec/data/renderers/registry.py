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

# 中文导读：名称到 renderer 类的注册表，把模型特定格式与通用数据加载器解耦。
# 缓存版本也是契约的一部分：相同消息在新规则下产生不同 ID/mask 时应使旧缓存失效。

from typing import Any, List

from torchspec.data.renderers.base import DEFAULT_CACHE_VERSION, ConversationRenderer


# 存放类而非实例；每个 worker 可用自己的 tokenizer 构造 renderer。
class RendererRegistry:
    """Registry of renderer classes instantiated with a model tokenizer."""

    # 建立空的名称→实现类映射，具体注册由包初始化完成。
    def __init__(self):
        # 包__init__把K3Renderer注册进模块级实例；新建Registry不会自动带这些内置项，
        # 注册动作属于包装配阶段，而非这个构造器。
        self.renderers: dict[str, type[ConversationRenderer]] = {}

    # 默认拒绝同名覆盖；只有明确 override 才替换，避免导入顺序悄悄改变渲染规则。
    def register(
        self,
        name: str,
        renderer_cls: type[ConversationRenderer],
        override: bool = False,
    ) -> None:
        # 保存实现类供每个worker传自己的tokenizer实例化；不会当场检查Protocol或运行render，
        # 重复名称保护使用assert，Python优化模式下不能把它当作不可绕过的配置校验。
        assert override or name not in self.renderers, (
            f"Renderer for the model type {name} has already been registered"
        )
        self.renderers[name] = renderer_cls

    # 按名称取类，不实例化；不存在的名字会触发 KeyError。
    def get(self, name: str) -> type[ConversationRenderer]:
        # cache_version与create都依赖此查询；返回类对象，不触发tokenizer加载或缓存文件读写。
        return self.renderers[name]

    # 取得类后传入 tokenizer 创建独立实例。
    def create(self, name: str, tokenizer: Any) -> ConversationRenderer:
        # 没有复用实例缓存：每次 create 都重新构造，K3 的协议探测也会再执行。
        # 数据 worker 把实例留在 _worker_state，才避免对每行重复做初始化探测。
        # dataset._init_tokenize_worker每进程调用一次；实例生命周期在worker_state，
        # 注册表自身只保存类，不拥有renderer内部tokenizer的释放职责。
        return self.get(name)(tokenizer)

    # 读取实现声明的缓存版本，未声明则使用协议默认版本。
    def cache_version(self, name: str) -> str:
        # override 换实现但沿用同名/同版本时，数据缓存 key 仍可能相同；注册表不会自动清旧缓存。
        # load_conversation_dataset将它拼进tokenization缓存参数；
        # 缺少CACHE_VERSION采用v1是兼容约定，不会自动检测代码是否改变。
        return getattr(self.get(name), "CACHE_VERSION", DEFAULT_CACHE_VERSION)

    # 列举可选名称，供配置校验和错误提示使用。
    def get_all_renderer_names(self) -> List[str]:
        # 配置错误提示使用这个列表；保持字典插入顺序，不按名称排序，
        # 调用方修改返回列表不会增删注册表项。
        return list(self.renderers.keys())


RENDERER_REGISTRY = RendererRegistry()
