from types import SimpleNamespace

import pytest
import torch

from torchspec.data import dataset as dataset_module
from torchspec.data.renderers import DEFAULT_CACHE_VERSION, RENDERER_REGISTRY
from torchspec.data.utils import unpack_loss_mask

USER_HEADER = 101
ASSISTANT_HEADER = 102
END_OF_TURN = 103
MEDIA_PLACEHOLDER = 104


def _content_tokens(content):
    """Renderers see multimodal content unflattened, so handle both shapes."""
    # 结构化消息只展开 text 项，媒体用一个哨兵代替；该长度不代表视觉模型展开后的 patch token 数。
    if isinstance(content, str):
        return [ord(char) for char in content]
    tokens = []
    for item in content:
        if item.get("type") == "text":
            tokens.extend(ord(char) for char in item["text"])
        else:
            tokens.append(MEDIA_PLACEHOLDER)
    return tokens


class StubTokenizer:
    """Records what the renderer was handed so tests can assert plumbing."""

    def __init__(self):
        # 只记录 render 参数；它不实现真实分词，token 由测试 renderer 的字符映射生成。
        self.calls = []


# 字符 ord 充当 token 一个字符一位，媒体使用单独占位。可手算 assistant 正文的 mask，避开模型 tokenizer 和真实图片。
class StubRenderer:
    """Character-level renderer: one token per content character."""

    CACHE_VERSION = "stub-v3"

    def __init__(self, tokenizer):
        # 保留注入 tokenizer 的身份，后续透传测试从它的 calls 读取 tools 与 generation_config。
        self.tokenizer = tokenizer

    def get_assistant_token_ids(self):
        # 102/103 是替身中的助手边界，skip=0 让 matcher 从头标记后第一个正文 token 开始。
        return [ASSISTANT_HEADER], [END_OF_TURN], 0

    def render(
        self,
        messages,
        tools=None,
        *,
        max_seq_length,
        last_turn_only=False,
        generation_config=None,
    ):
        # 先按语义消息选择助手轮次，再同时截断 IDs 和 mask；这避免裁剪后误把旧助手轮当成最后轮。
        self.tokenizer.calls.append(
            {
                "messages": messages,
                "tools": tools,
                "max_seq_length": max_seq_length,
                "last_turn_only": last_turn_only,
                "generation_config": generation_config,
            }
        )
        assistant_indices = [
            index for index, msg in enumerate(messages) if msg["role"] == "assistant"
        ]
        # 按消息索引选择最后一条或全部助手消息。角色和轮末 token 仍记 0，正文才按该集合置位。
        supervised = set(assistant_indices[-1:] if last_turn_only else assistant_indices)

        input_ids, loss_mask = [], []
        for index, msg in enumerate(messages):
            is_assistant = msg["role"] == "assistant"
            input_ids.append(ASSISTANT_HEADER if is_assistant else USER_HEADER)
            loss_mask.append(0)
            body = _content_tokens(msg["content"])
            input_ids.extend(body)
            loss_mask.extend([1 if index in supervised else 0] * len(body))
            input_ids.append(END_OF_TURN)
            loss_mask.append(0)
        return input_ids[:max_seq_length], loss_mask[:max_seq_length]


class MinimalRenderer:
    def __init__(self, tokenizer):
        # 刻意不声明 CACHE_VERSION，让 registry 测默认版本协议，而非继承具体 renderer 的实现。
        self.tokenizer = tokenizer

    def get_assistant_token_ids(self):
        # 最小边界实现只满足 registry 所需接口，本例不使用它构造复杂对话监督。
        return [ASSISTANT_HEADER], [END_OF_TURN], 0

    def render(self, messages, tools=None, **_kwargs):
        # 单 token 与单个监督位是缓存版本测试的最小返回，不模拟模板与媒体渲染。
        return [1], [1]


# 临时注册带 CACHE_VERSION 的假 renderer，退出时清理全局注册表，避免后续测试误命中同名实现。
@pytest.fixture
def stub_renderer():
    # 注册表是全局可变状态，yield 后 finally 移除测试项，使成功或失败均不会污染其他注册测试。
    RENDERER_REGISTRY.register("stub", StubRenderer, override=True)
    try:
        yield StubRenderer
    finally:
        RENDERER_REGISTRY.renderers.pop("stub", None)


def _body_indices(input_ids, text):
    # 以字符片段定位正文而非写死绝对偏移；用户头长度变化后仍能核对监督区域。
    body = [ord(char) for char in text]
    for start in range(len(input_ids) - len(body) + 1):
        if input_ids[start : start + len(body)] == body:
            return list(range(start, start + len(body)))
    raise AssertionError(f"{text!r} not found in rendered token ids")


def _messages():
    # 两轮回答内容不同，调用者能分别定位旧回答和末轮回答，避免重复子串造成 mask 断言歧义。
    return [
        {"role": "user", "content": "ask one"},
        {"role": "assistant", "content": "first"},
        {"role": "user", "content": "ask two"},
        {"role": "assistant", "content": "second"},
    ]


# 检查注册表提供正确实现与同一 tokenizer 对象。下面覆盖重名错误及实现只提供协议最小方法时走默认缓存版本。
def test_registry_creates_renderers_with_the_target_tokenizer(stub_renderer):
    tokenizer = StubTokenizer()

    renderer = RENDERER_REGISTRY.create("stub", tokenizer)

    assert isinstance(renderer, StubRenderer)
    assert renderer.tokenizer is tokenizer
    assert "stub" in RENDERER_REGISTRY.get_all_renderer_names()


# fixture 已注册 stub，再用默认 override=False 注册同名类，真实注册表必须报重复错误。
# 全局注册项由 fixture 清理，不创建 tokenizer 或执行渲染。
def test_registry_rejects_duplicate_registration(stub_renderer):
    with pytest.raises(AssertionError, match="already been registered"):
        RENDERER_REGISTRY.register("stub", StubRenderer)


# 同一次查询比较显式 CACHE_VERSION=stub-v3 与未声明版本的 MinimalRenderer，验证真实注册表的版本回退。
# finally 移除临时最小实现，避免后续缓存键测试误命中测试注册项。
def test_cache_version_falls_back_to_the_protocol_default(stub_renderer):
    RENDERER_REGISTRY.register("stub-minimal", MinimalRenderer, override=True)
    try:
        assert RENDERER_REGISTRY.cache_version("stub") == "stub-v3"
        assert RENDERER_REGISTRY.cache_version("stub-minimal") == DEFAULT_CACHE_VERSION
    finally:
        RENDERER_REGISTRY.renderers.pop("stub-minimal", None)


# 替换 tokenizer 加载但保留真实 worker 入口，看 tools 与生成配置对象是否完整传到选中的 renderer。
def test_tokenize_worker_forwards_tools_and_generation_config(stub_renderer, monkeypatch):
    tokenizer = StubTokenizer()
    monkeypatch.setattr(dataset_module, "load_tokenizer", lambda *_a, **_kw: tokenizer)
    dataset_module._worker_state.clear()
    dataset_module._init_tokenize_worker(
        "stub-model",
        True,
        None,
        last_turn_loss_only=True,
        min_loss_tokens=1,
        renderer_name="stub",
    )
    tools = [{"type": "function", "function": {"name": "search"}}]
    generation_config = {"temperature": 0.7}

    result = dataset_module._tokenize_single((_messages(), tools, generation_config, 1024, False))

    assert result is not None
    assert result["formatted_prompt"] is None
    assert tokenizer.calls[-1]["tools"] is tools
    assert tokenizer.calls[-1]["generation_config"] is generation_config
    assert tokenizer.calls[-1]["last_turn_only"] is True

    input_ids = result["input_ids"].tolist()
    # 解包后先检查 token/mask 长度一致，再定位两轮助手正文。first 全零、second 全一证明末轮开关贯穿数据流。
    loss_mask = unpack_loss_mask(result["packed_loss_mask"]).tolist()
    assert len(loss_mask) == len(input_ids)
    assert all(loss_mask[i] == 0 for i in _body_indices(input_ids, "first"))
    assert all(loss_mask[i] == 1 for i in _body_indices(input_ids, "second"))


# renderer 这条预分词路径与 train_with_decode 不兼容，异常必须提到冲突的开关。
def test_tokenize_worker_rejects_train_with_decode(stub_renderer, monkeypatch):
    monkeypatch.setattr(dataset_module, "load_tokenizer", lambda *_a, **_kw: StubTokenizer())
    dataset_module._worker_state.clear()
    dataset_module._init_tokenize_worker("stub-model", True, None, renderer_name="stub")

    with pytest.raises(ValueError, match="train_with_decode"):
        dataset_module._tokenize_single((_messages(), None, None, 1024, True))


# 仅有用户消息时替身 renderer 返回全零监督，真实 worker 应丢弃该条。
def test_tokenize_worker_skips_samples_with_no_supervision(stub_renderer, monkeypatch):
    monkeypatch.setattr(dataset_module, "load_tokenizer", lambda *_a, **_kw: StubTokenizer())
    dataset_module._worker_state.clear()
    dataset_module._init_tokenize_worker("stub-model", True, None, renderer_name="stub")
    prompt_only = [{"role": "user", "content": "ask one"}]

    assert dataset_module._tokenize_single((prompt_only, None, None, 1024, False)) is None


def _renderer_args(tmp_path, source, **overrides):
    # 固定单进程处理避免本地临时 renderer 注册在 worker 子进程不可见；这不是多进程传播测试。
    args = dict(
        cache_dir=str(tmp_path / "cache"),
        chat_template=None,
        defer_tokenization=False,
        last_turn_loss_only=True,
        max_seq_length=1024,
        min_loss_tokens=1,
        num_proc=1,
        prompt_key="conversations",
        renderer="stub",
        target_model_path="stub-model",
        train_data_path=str(source),
        train_with_decode=False,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


# HF 数据读取替换为一条内存 ShareGPT 记录，实际文件仅用来模拟本地输入。生产数据入口仍负责规范化与 renderer 路由。
def test_dataset_loading_routes_sharegpt_rows_through_the_renderer(
    stub_renderer, tmp_path, monkeypatch
):
    tokenizer = StubTokenizer()
    source = tmp_path / "rows.jsonl"
    source.write_text("{}\n")
    sample = {
        "data_id": "row-1",
        "conversations": [
            {"from": "human", "value": "ask one"},
            {"from": "gpt", "value": "first"},
            {"from": "human", "value": "ask two"},
            {"from": "gpt", "value": "second"},
        ],
        "tools": [{"type": "function", "function": {"name": "search"}}],
        "generation_config": {"temperature": 0.2},
    }
    monkeypatch.setattr(dataset_module, "load_hf_dataset", lambda _path: [sample])
    monkeypatch.setattr(dataset_module, "load_tokenizer", lambda *_a, **_kw: tokenizer)

    prompts = dataset_module.load_conversation_dataset(_renderer_args(tmp_path, source))

    assert len(prompts) == 1
    assert prompts[0]["data_id"] == "row-1"
    assert prompts[0]["formatted_prompt"] is None
    assert tokenizer.calls[-1]["tools"] == sample["tools"]
    assert tokenizer.calls[-1]["generation_config"] == sample["generation_config"]
    input_ids = prompts[0]["input_ids"].tolist()
    loss_mask = unpack_loss_mask(prompts[0]["packed_loss_mask"]).tolist()
    assert all(loss_mask[i] == 0 for i in _body_indices(input_ids, "first"))
    assert all(loss_mask[i] == 1 for i in _body_indices(input_ids, "second"))


# 后面三条从数据入口分别拒绝未知 renderer、缺少 renderer 与 chat_template、以及 renderer 配 deferred tokenize。
# 这些配置错误应在加载模型前定位。
def test_dataset_loading_rejects_an_unknown_renderer(tmp_path):
    args = _renderer_args(tmp_path, tmp_path / "rows.jsonl", renderer="no-such-renderer")

    with pytest.raises(ValueError, match="Unknown dataset renderer"):
        dataset_module.load_conversation_dataset(args)


# 真实临时 JSONL 中的空对象代表原始行，配置同时缺 renderer/template，load_conversation_dataset 应报选择缺失。
# 预分词数据不需要这两项，本例不把限制泛化为所有数据源，也不下载模型。
def test_dataset_loading_requires_a_renderer_or_a_chat_template(tmp_path):
    # Raw conversations only: a pretokenized corpus needs neither setting, so
    # the requirement can only be enforced once the schema is known.
    source = tmp_path / "rows.jsonl"
    source.write_text("{}\n")
    args = _renderer_args(tmp_path, source, renderer=None)

    with pytest.raises(ValueError, match="Either renderer or chat_template"):
        dataset_module.load_conversation_dataset(args)


# 注册 stub 后配置 defer_tokenization=True，真实数据入口必须在渲染前拒绝，保证 renderer 生成的 token/mask 对齐。
# 测试未创建源文件，覆盖的是前置配置检查而非 JSONL 读取。
def test_renderer_rejects_deferred_tokenization(stub_renderer, tmp_path):
    args = _renderer_args(tmp_path, tmp_path / "rows.jsonl", defer_tokenization=True)

    with pytest.raises(ValueError, match="defer_tokenization=False"):
        dataset_module.load_conversation_dataset(args)


def _multimodal_sample():
    # 媒体 URL 留作元数据，预处理阶段只决定是否丢弃旧 mask；没有下载或视觉编码。
    return {
        "data_id": "row-mm",
        "conversations": [
            {
                "from": "human",
                "value": [
                    {"type": "image", "image": "example.png"},
                    {"type": "text", "text": "describe"},
                ],
            },
            {"from": "gpt", "value": "answer"},
        ],
    }


# 示例图片仅有路径，无像素与编码过程。渲染后的 token 和媒体列表仍要输出，扩展前的 mask 应留待训练端按最终序列重算。
def test_multimodal_rows_defer_their_mask_to_the_training_matcher(
    stub_renderer, tmp_path, monkeypatch
):
    monkeypatch.setattr(dataset_module, "load_hf_dataset", lambda _path: [_multimodal_sample()])
    monkeypatch.setattr(dataset_module, "load_tokenizer", lambda *_a, **_kw: StubTokenizer())
    source = tmp_path / "rows-mm.jsonl"
    source.write_text("{}\n")

    prompts = dataset_module.load_conversation_dataset(
        _renderer_args(tmp_path, source, dynamic_loss_mask=True)
    )

    assert len(prompts) == 1
    assert "input_ids" in prompts[0]
    assert "packed_loss_mask" not in prompts[0]
    assert prompts[0]["multimodal_inputs"] == {"images": ["example.png"], "videos": None}


# 新读出的多模态 renderer 样本若无法动态重算，应报错阻止使用错误对齐的静态掩码。
def test_multimodal_rows_fail_closed_without_a_dynamic_mask(stub_renderer, tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_module, "load_hf_dataset", lambda _path: [_multimodal_sample()])
    monkeypatch.setattr(dataset_module, "load_tokenizer", lambda *_a, **_kw: StubTokenizer())
    source = tmp_path / "rows-mm.jsonl"
    source.write_text("{}\n")

    with pytest.raises(ValueError, match="dynamic_loss_mask=True"):
        dataset_module.load_conversation_dataset(_renderer_args(tmp_path, source))


# 同批缓存包含多模态和纯文本：动态模式只剥前者；下面辅助函数测试关闭动态时保持输入，未经过新读样本的拒绝检查。
def test_cached_multimodal_rows_drop_their_pre_expansion_mask():
    # 缓存 mask 使用媒体展开前坐标，不能直接套到展开后的序列；动态 matcher 必须按新的 token 流重算。
    prompts = [
        {
            "input_ids": torch.tensor([1, 2, 3]),
            "packed_loss_mask": "2,1",
            "multimodal_inputs": {"images": ["example.png"]},
        },
        {
            "input_ids": torch.tensor([4, 5, 6]),
            "packed_loss_mask": "1,2",
            "multimodal_inputs": None,
        },
    ]

    dataset_module._drop_stale_multimodal_masks(prompts, dynamic_loss_mask=True)

    assert "packed_loss_mask" not in prompts[0]
    assert prompts[1]["packed_loss_mask"] == "1,2"


# 多模态行已有三 token 对应 RLE 2,1，但动态重算关闭，真实清理函数应保留旧监督串。
# 仅操作样本字典，不加载图片或展开视觉 token。
def test_cached_masks_survive_when_dynamic_masking_is_off():
    prompts = [
        {
            "input_ids": torch.tensor([1, 2, 3]),
            "packed_loss_mask": "2,1",
            "multimodal_inputs": {"images": ["example.png"]},
        }
    ]

    dataset_module._drop_stale_multimodal_masks(prompts, dynamic_loss_mask=False)

    assert prompts[0]["packed_loss_mask"] == "2,1"


# 同时配置了 renderer 与 llama3 模板，匹配 token 必须用 renderer 所描述的协议。
def test_assistant_matcher_comes_from_the_renderer(stub_renderer, monkeypatch):
    from torchspec.utils import processing

    monkeypatch.setattr(processing, "load_tokenizer", lambda *_a, **_kw: StubTokenizer())
    args = SimpleNamespace(renderer="stub", chat_template="llama3", target_model_path="stub-model")

    header_ids, end_ids, skip_after_header = processing.get_assistant_token_ids(args)

    assert header_ids == [ASSISTANT_HEADER]
    assert end_ids == [END_OF_TURN]
    assert skip_after_header == 0


# 配置解析器会给 renderer 在线路径打开动态 mask，不推迟分词。离线路径的输入和 mask 已配对，因此下一例校验动态关闭。
def test_renderer_config_enables_the_dynamic_loss_mask():
    from torchspec.config.train_config import config_to_flat_args, load_config

    args = config_to_flat_args(load_config(cli_args=["dataset.renderer=stub"]))

    assert args.renderer == "stub"
    assert args.dynamic_loss_mask is True
    assert args.defer_tokenization is False


# 真实 CLI 配置合并同时选择 renderer 与 offline 引擎，再转 flat args，断言 dynamic_loss_mask 仍为 False。
# 回放必须使用持久化监督，不能因 renderer 的在线默认行为而重新动态计算；本例不读取离线文件。
def test_renderer_config_keeps_offline_replay_masks_static(tmp_path):
    from torchspec.config.train_config import config_to_flat_args, load_config

    args = config_to_flat_args(
        load_config(
            cli_args=[
                "dataset.renderer=stub",
                "inference.inference_engine_type=offline",
                f"inference.offline.data_path={tmp_path}",
            ]
        )
    )

    assert args.dynamic_loss_mask is False
