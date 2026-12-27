"""Integration tests for Kimi-K2.5 dataset parsing end-to-end flow."""

import json
import os
import tempfile

import pytest
import torch

from torchspec.data.parse import KimiK25Parser
from torchspec.data.preprocessing import preprocess_conversations
from torchspec.data.template import TEMPLATE_REGISTRY
from torchspec.data.utils import (
    DataCollatorWithPadding,
    deserialize_packed_loss_mask,
    unpack_loss_mask,
)


@pytest.fixture
def kimi_template():
    # 预处理和直接 parser 共用注册模板，便于把差异限定在批处理/压缩 mask 管线。
    return TEMPLATE_REGISTRY.get("kimi-k25-vlm")


# 用字典模拟多模态转换器的输出格式。URL 只是元数据，本例不运行转换器，也不访问图片链接。
@pytest.fixture
def sample_converted_data():
    """Sample data in the format produced by convert_multimodal_dataset.py"""
    return {
        "id": "test_sample_001",
        "conversations": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/1200px-Cat03.jpg"
                        },
                    },
                    {"type": "text", "text": "What is in this image?"},
                ],
            },
            {
                "role": "assistant",
                "content": "<think>I can see a furry animal with whiskers and pointed ears. It appears to be a domestic cat.</think>This image shows a cat.",
            },
        ],
        "image_urls": [
            "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/1200px-Cat03.jpg"
        ],
        "metadata": {"source": "test"},
    }


# 几轮对话具有不同图像、历史 reasoning 与回答字符串，便于定位格式化后哪一段保留。
@pytest.fixture
def sample_multi_turn_data():
    """Multi-turn conversation sample."""
    return {
        "id": "test_multi_turn",
        "conversations": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4d/Cat_November_2010-1a.jpg/1200px-Cat_November_2010-1a.jpg"
                        },
                    },
                    {"type": "text", "text": "What is this?"},
                ],
            },
            {"role": "assistant", "content": "<think>Analyzing the image...</think>A cat."},
            {"role": "user", "content": "What color is it?"},
            {
                "role": "assistant",
                "content": "<think>Looking at the fur color...</think>Orange and white.",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/2/26/YellowLabradorLooking_new.jpg/1200px-YellowLabradorLooking_new.jpg"
                        },
                    },
                    {"type": "text", "text": "And this one?"},
                ],
            },
            {
                "role": "assistant",
                "content": "<think>This appears to be a different animal...</think>A dog.",
            },
        ],
        "image_urls": [
            "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4d/Cat_November_2010-1a.jpg/1200px-Cat_November_2010-1a.jpg",
            "https://upload.wikimedia.org/wikipedia/commons/thumb/2/26/YellowLabradorLooking_new.jpg/1200px-YellowLabradorLooking_new.jpg",
        ],
    }


# 将模型专用控制符映射成固定 ID、为普通片段动态编号。大部分集成测试只集成 TorchSpec 预处理，tokenizer 是本地替身。
class MockKimiTokenizer:
    """Mock tokenizer for testing without real model."""

    def __init__(self):
        # 普通片段编号从 1000 起，和 100 起的控制符分开；每个 fixture 新建词表避免用例间动态编号泄漏。
        self.pad_token_id = 0
        self.unk_token_id = 0
        self._vocab = {}
        self._next_id = 1000

        special_tokens = [
            "<|im_user|>",
            "<|im_assistant|>",
            "<|im_system|>",
            "<|im_middle|>",
            "<|im_end|>",
            "<|media_begin|>",
            "<|media_content|>",
            "<|media_end|>",
            "<|media_pad|>",
            "<think>",
            "</think>",
            "user",
            "assistant",
            "system",
            "image",
            "\n",
        ]
        for i, tok in enumerate(special_tokens):
            self._vocab[tok] = i + 100

    def _get_token_id(self, token: str) -> int:
        # 首次遇到片段才递增编号；decode 反查同一实例词表，所以跨实例 ID 不保证同义。
        if token not in self._vocab:
            self._vocab[token] = self._next_id
            self._next_id += 1
        return self._vocab[token]

    def encode(self, text: str, add_special_tokens: bool = True) -> list:
        # 优先匹配最长已知词表项，再扫描到空白或尖括号；这能保留控制符，但不是模型的 BPE 分词。
        tokens = []
        i = 0
        while i < len(text):
            matched = False
            for special in sorted(self._vocab.keys(), key=len, reverse=True):
                if text[i:].startswith(special):
                    tokens.append(self._vocab[special])
                    i += len(special)
                    matched = True
                    break
            if not matched:
                word_end = i + 1
                while word_end < len(text) and text[word_end] not in " \n<>":
                    word_end += 1
                tokens.append(self._get_token_id(text[i:word_end]))
                i = word_end
        return tokens

    def __call__(
        self, text, max_length=None, truncation=False, return_tensors=None, add_special_tokens=True
    ):
        # 模拟 tokenizer 的 batch 维 [1,T]；只有 truncation 且 max_length 为真才裁剪，未实现 padding。
        tokens = self.encode(text, add_special_tokens)
        if truncation and max_length and len(tokens) > max_length:
            tokens = tokens[:max_length]

        class Result:
            pass

        result = Result()
        if return_tensors == "pt":
            result.input_ids = torch.tensor([tokens])
        else:
            result.input_ids = [tokens]
        return result

    def decode(self, token_ids: list) -> str:
        # 按原片段无分隔拼回，未知 ID 显示方括号；往返依赖同一词表，不等于真实 tokenizer 的文本归一化。
        id_to_token = {v: k for k, v in self._vocab.items()}
        return "".join(id_to_token.get(tid, f"[{tid}]") for tid in token_ids)


@pytest.fixture
def mock_tokenizer():
    # 词表会被 encode 修改，每例独立实例保证测试顺序不影响 token 编号。
    return MockKimiTokenizer()


# 从转换器风格的消息对象走真实 Kimi parser。解码返回 ID 后应看见媒体标记、助手 reasoning 和答案。
class TestEndToEndParsing:
    """End-to-end parsing tests."""

    def test_converted_data_to_parser(self, mock_tokenizer, kimi_template, sample_converted_data):
        # 转换器风格的图文列表直接交真实Kimi parse；检查ID/mask等长且非零监督，再反解确认媒体符、think和猫答案保留，未运行图像处理器。
        """Test parsing converted data with KimiK25Parser."""
        parser = KimiK25Parser(mock_tokenizer, kimi_template)

        input_ids, loss_mask = parser.parse(sample_converted_data["conversations"], max_length=2048)

        assert isinstance(input_ids, torch.Tensor)
        assert isinstance(loss_mask, torch.Tensor)
        assert len(input_ids) == len(loss_mask)
        assert loss_mask.sum() > 0

        decoded = mock_tokenizer.decode(input_ids.tolist())
        assert "<|media_begin|>" in decoded
        assert "<think>" in decoded
        assert "This image shows a cat." in decoded

    def test_multi_turn_parsing(self, mock_tokenizer, kimi_template, sample_multi_turn_data):
        """Test multi-turn conversation parsing strips historical thinking."""
        parser = KimiK25Parser(mock_tokenizer, kimi_template)

        formatted = parser.format(sample_multi_turn_data["conversations"])
        assert "<think>Analyzing the image...</think>" not in formatted
        assert "<think>Looking at the fur color...</think>" not in formatted
        assert "<think>This appears to be a different animal...</think>" in formatted
        assert "A cat." in formatted
        assert "Orange and white." in formatted
        assert "A dog." in formatted

        input_ids, loss_mask = parser.parse(
            sample_multi_turn_data["conversations"], max_length=4096
        )

        assert loss_mask.sum() > 0

        decoded = mock_tokenizer.decode(input_ids.tolist())
        # 三轮都还保有助手角色头；前面的字符串断言验证只移除前两轮的 thinking，不移除前两轮答案。
        assert decoded.count("<|im_assistant|>") == 3


# 从一条或两条样本调用真实 preprocess_conversations，验证一条输入对应一对 ID 与压缩 mask。
class TestPreprocessConversationsIntegration:
    """Integration tests for preprocess_conversations with kimi-k25 template."""

    def test_preprocess_single_sample(self, mock_tokenizer, kimi_template, sample_converted_data):
        """Test preprocess_conversations with single sample."""
        # 序列化压缩 mask 先解字符串再解游程；例如 3,2,1 表示三个 0、两个 1、一个 0，总长度 6。
        result = preprocess_conversations(
            mock_tokenizer,
            [sample_converted_data["conversations"]],
            kimi_template,
            max_length=2048,
            use_packed_loss_mask=True,
        )

        assert "input_ids" in result
        assert "packed_loss_mask" in result
        assert len(result["input_ids"]) == 1
        assert len(result["packed_loss_mask"]) == 1

        packed = deserialize_packed_loss_mask(result["packed_loss_mask"][0])
        loss_mask = unpack_loss_mask(packed)
        assert loss_mask.sum() > 0

    def test_preprocess_batch(
        self, mock_tokenizer, kimi_template, sample_converted_data, sample_multi_turn_data
    ):
        # 把单轮和三轮两个不同结构样本一起交preprocess_conversations，要求两份ID和压缩mask；只保护样本数对应，未比较逐token内容。
        """Test preprocess_conversations with batch of samples."""
        conversations = [
            sample_converted_data["conversations"],
            sample_multi_turn_data["conversations"],
        ]

        result = preprocess_conversations(
            mock_tokenizer,
            conversations,
            kimi_template,
            max_length=4096,
            use_packed_loss_mask=True,
        )

        assert len(result["input_ids"]) == 2
        assert len(result["packed_loss_mask"]) == 2

    def test_preprocess_to_collator(self, mock_tokenizer, kimi_template, sample_converted_data):
        """Test full flow: preprocess -> collator."""
        # 该链路仅一条样本，字段存在不能证明不同 T 的批次正确右补零；也没有经过真实视觉 token 展开。
        result = preprocess_conversations(
            mock_tokenizer,
            [sample_converted_data["conversations"]],
            kimi_template,
            max_length=2048,
            use_packed_loss_mask=True,
            include_attention_mask=True,
        )

        features = [
            {
                "input_ids": result["input_ids"][0],
                "attention_mask": result["attention_mask"][0],
                # 将压缩 mask 解为 T 维并加 [1, T] 的样本维度；collator 消费逐 token 的监督掩码和 attention 掩码。
                # 现有断言检查输出字段，未验证混合长度批次的 padding 内容。
                "loss_mask": unpack_loss_mask(result["packed_loss_mask"][0])[None, :],
            }
        ]

        collator = DataCollatorWithPadding()
        batch = collator(features)

        assert "input_ids" in batch
        assert "loss_mask" in batch
        assert "attention_mask" in batch


# 调试时显式选择也返回渲染字符串，默认关闭。批次用例比较文本列表与 token 样本列表长度，未逐条反解比较。
class TestReturnFormattedText:
    """Tests for return_formatted_text and add_generation_prompt parameters."""

    def test_return_formatted_text(self, mock_tokenizer, kimi_template, sample_converted_data):
        # 显式开启调试文本返回，检查一条字符串及助手头，保护预处理将渲染结果随token产物一起返回的接口。
        result = preprocess_conversations(
            mock_tokenizer,
            [sample_converted_data["conversations"]],
            kimi_template,
            max_length=2048,
            use_packed_loss_mask=True,
            return_formatted_text=True,
        )

        assert "formatted_text" in result
        assert len(result["formatted_text"]) == 1
        assert isinstance(result["formatted_text"][0], str)
        assert "<|im_assistant|>" in result["formatted_text"][0]

    def test_no_formatted_text_by_default(
        self, mock_tokenizer, kimi_template, sample_converted_data
    ):
        # 省略return_formatted_text时结果不得含该字段，避免普通训练缓存默认携带额外长文本。
        result = preprocess_conversations(
            mock_tokenizer,
            [sample_converted_data["conversations"]],
            kimi_template,
            max_length=2048,
            use_packed_loss_mask=True,
        )

        assert "formatted_text" not in result

    def test_formatted_text_batch_alignment(
        self, mock_tokenizer, kimi_template, sample_converted_data, sample_multi_turn_data
    ):
        # 以不同轮数的两样本开启文本返回，检查文本列表与ID列表长度相等；这是数量对齐，不验证逐项次序或反解相等。
        conversations = [
            sample_converted_data["conversations"],
            sample_multi_turn_data["conversations"],
        ]

        result = preprocess_conversations(
            mock_tokenizer,
            conversations,
            kimi_template,
            max_length=4096,
            use_packed_loss_mask=True,
            return_formatted_text=True,
        )

        assert len(result["formatted_text"]) == len(result["input_ids"])


# 真实读写临时 JSONL，再把样本交给 parser 或批量预处理。磁盘序列化是真实的，分词仍来自替身。
class TestJsonlFileIntegration:
    """Test reading from JSONL files (simulating converted dataset)."""

    def test_read_and_parse_jsonl(self, mock_tokenizer, kimi_template, sample_converted_data):
        """Test reading converted JSONL and parsing."""
        # delete=False 让重新打开文件可用；finally 在解析或断言失败时仍删掉临时文件。
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps(sample_converted_data) + "\n")
            temp_path = f.name

        try:
            with open(temp_path) as f:
                loaded = json.loads(f.readline())

            parser = KimiK25Parser(mock_tokenizer, kimi_template)
            input_ids, loss_mask = parser.parse(loaded["conversations"], max_length=2048)

            assert len(input_ids) > 0
            assert loss_mask.sum() > 0
        finally:
            os.unlink(temp_path)

    def test_batch_jsonl_processing(
        self, mock_tokenizer, kimi_template, sample_converted_data, sample_multi_turn_data
    ):
        # 真实临时JSONL写两行后逐行读conversations并批量预处理，要求两份ID；finally清文件，分词仍用替身而非远端模型。
        """Test batch processing multiple JSONL lines."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps(sample_converted_data) + "\n")
            f.write(json.dumps(sample_multi_turn_data) + "\n")
            temp_path = f.name

        try:
            conversations = []
            with open(temp_path) as f:
                for line in f:
                    data = json.loads(line)
                    conversations.append(data["conversations"])

            result = preprocess_conversations(
                mock_tokenizer,
                conversations,
                kimi_template,
                max_length=4096,
                use_packed_loss_mask=True,
            )

            assert len(result["input_ids"]) == 2
        finally:
            os.unlink(temp_path)


class TestRealTokenizerIntegration:
    """Integration tests with real Kimi tokenizer."""

    # 用实际 Kimi-K2.5 tokenizer 和自定义代码验证控制符出现在解码文本与 ID 流中。
    # 不可加载时跳过。这组没有权重、GPU 或真实媒体处理过程。
    @pytest.fixture
    def real_tokenizer(self):
        try:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained("moonshotai/Kimi-K2.5", trust_remote_code=True)
        except Exception:
            pytest.skip("Kimi-K2.5 tokenizer not available")

    def test_full_pipeline_real_tokenizer(
        self, real_tokenizer, kimi_template, sample_converted_data
    ):
        # 用可加载的真实Kimi tokenizer串起生产预处理，反解检查角色/媒体/think控制符；未加载模型权重，也不证明真实视觉展开后的mask正确。
        """Test full pipeline with real tokenizer."""
        result = preprocess_conversations(
            real_tokenizer,
            [sample_converted_data["conversations"]],
            kimi_template,
            max_length=2048,
            use_packed_loss_mask=True,
        )

        assert len(result["input_ids"]) == 1

        input_ids = result["input_ids"][0].squeeze()
        decoded = real_tokenizer.decode(input_ids.tolist())

        assert "<|im_user|>" in decoded
        assert "<|im_assistant|>" in decoded
        assert "<|media_begin|>" in decoded
        assert "<think>" in decoded

    def test_media_tokens_present(self, real_tokenizer, kimi_template, sample_converted_data):
        """Verify media tokens are properly encoded."""
        # 成员关系只证明控制符 ID 出现，不校验媒体块的完整次序、图像 patch 数量或视觉编码器输出。
        parser = KimiK25Parser(real_tokenizer, kimi_template)
        input_ids, loss_mask = parser.parse(sample_converted_data["conversations"], max_length=2048)

        media_begin_id = real_tokenizer.convert_tokens_to_ids("<|media_begin|>")
        media_end_id = real_tokenizer.convert_tokens_to_ids("<|media_end|>")
        think_id = real_tokenizer.convert_tokens_to_ids("<think>")

        ids_list = input_ids.tolist()
        assert media_begin_id in ids_list
        assert media_end_id in ids_list
        assert think_id in ids_list
