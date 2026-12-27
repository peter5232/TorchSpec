# Copyright (c) 2026 LightSeek Foundation
# MIT License

"""Root conftest: stubs heavy dependencies when they are not installed.

When torch is not available (e.g. Mac dev machine), installs:
1. A meta-path finder that mocks torch/mooncake/transformers/etc.
2. A lightweight ``torchspec`` package stub so submodule imports don't
   trigger ``torchspec/__init__.py``'s eager model imports.
"""

# pytest 在收集测试前加载本文件，尝试导入真实 torch；仅 ImportError 才启用下方导入替身。
# 这让部分纯 Python 协议测试可被收集，不提供真实 Tensor 运算，更不能把替身运行当作 GPU 数值验证。

import importlib.abc
import importlib.machinery
import os
import sys
from types import ModuleType
from unittest.mock import MagicMock


# 模块顶层用它决定是否安装整套导入替身；__import__ 会执行模块初始化，而不是只检查文件存在。
# 只捕获 ImportError，其他初始化异常或原生库 abort 不会变成 False；例如已有但损坏的 torch 不会自动安全回退。
def _is_available(name):
    try:
        __import__(name)
        return True
    except ImportError:
        return False


class _MockFinder(importlib.abc.MetaPathFinder):
    """Returns mock modules for missing heavy deps."""

    PREFIXES = (
        "torch",
        "mooncake",
        "transformers",
        "flash_attn",
        "triton",
        "vllm",
        "sglang",
        "numba",
        "ray",
        "omegaconf",
        "openai",
        "huggingface_hub",
        "safetensors",
        "accelerate",
        "peft",
        "wandb",
        "datasets",
        "tokenizers",
        "sentencepiece",
        "pyzmq",
        "zmq",
    )

    # Python 导入系统遍历 sys.meta_path 时调用，白名单顶层名或其子模块命中后交本对象作为 loader。
    # 只有 torch 导入失败时才安装 finder；一旦安装，白名单所有未缓存模块都可能被接管，并不逐项判断每个依赖是否真实存在。
    def find_spec(self, fullname, path, target=None):
        for prefix in self.PREFIXES:
            if fullname == prefix or fullname.startswith(prefix + "."):
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    # import machinery 用返回的 ModuleType 代理登记 sys.modules；设置空 __path__ 让它可继续承载子模块导入。
    # 代理只满足属性访问/导入形态，不实现 torch、Ray 或模型计算语义。
    def create_module(self, spec):
        class _Proxy(ModuleType):
            # 未知属性每次返回一个新的 MagicMock，不因名称相同就缓存相同对象，也没有真实张量 shape/dtype 约束。
            # 因此仅验证返回对象存在的断言可能失去意义；数值测试必须依赖真实库运行。
            def __getattr__(self, name):
                return MagicMock()

        proxy = _Proxy(spec.name)
        proxy.__path__ = []
        proxy.__package__ = spec.name
        return proxy

    # 导入协议在 create_module 后调用；此处空操作，因为代理没有需要执行的模块源代码。
    # 区别于真实扩展初始化：没有建立CUDA上下文、网络连接或任何生产资源。
    def exec_module(self, module):
        pass


if not _is_available("torch"):
    # 1. Install the mock finder for heavy deps
    sys.meta_path.insert(0, _MockFinder())

    # 2. Pre-seed torchspec as a namespace package so that
    #    ``from torchspec.config.mooncake_config import ...`` does NOT
    #    trigger torchspec/__init__.py (which eagerly imports models → torch).
    _root = os.path.dirname(os.path.abspath(__file__))
    _pkg = ModuleType("torchspec")
    _pkg.__path__ = [os.path.join(_root, "torchspec")]
    _pkg.__package__ = "torchspec"
    _pkg.__file__ = os.path.join(_root, "torchspec", "__init__.py")
    sys.modules["torchspec"] = _pkg
