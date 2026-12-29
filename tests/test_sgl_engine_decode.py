from types import SimpleNamespace

import pytest

from torchspec.inference.engine.sgl_engine_decode import SglDecodeEngineMixin


# 替代原生 SGLang 引擎。按预设 token 长度、completion IDs 与样本键合成生成元数据，并记录 kwargs。
# 没有真实的采样、tokenizer 算法、视觉模型或 store。
# 特征回流｜替身直接交付键和计数，跳过真实 LogitsProcessor 及 Mooncake。
# 这些用例能核对 P+C−1、过滤和下标，不能证明 K_hs 的物理行数等于声明值。
# 完整核查和 127 行按 135 行读取的例子见 docs/reading-guide/zh/decode-hidden-states.md。
class FakeSglEngine:
    def __init__(self, completion_tokens: int = 3, output_ids=None, prompt_lengths=None):
        # prompt_lengths 的简化 tokenizer 仅接受位置参数，可让生产调用走 TypeError 后的兼容分词路径。
        self.completion_tokens = completion_tokens
        self.output_ids = output_ids if output_ids is not None else [11, 12, 13]
        self.generate_kwargs = None
        self.tokenizer_manager = SimpleNamespace(
            tokenizer=SimpleNamespace(
                encode=lambda prompt: [0] * (prompt_lengths or {}).get(prompt, 1)
            )
        )

    def generate(self, **kwargs):
        # 只记录 sampling 参数并拼接预设 completion；min_new_tokens 即使大于预设输出长度也不会改变这个替身的采样。
        self.generate_kwargs = kwargs
        if "prompt" in kwargs:
            batch_size = len(kwargs["prompt"])
        else:
            batch_size = len(kwargs["input_ids"])
        return [
            {
                "meta_info": {
                    "spec_training_mooncake_store_keys": [f"sample-key-{i}"],
                    "prompt_tokens": 5,
                    "completion_tokens": self.completion_tokens,
                },
                "output_ids": self.output_ids,
            }
            for i in range(batch_size)
        ]


# 保留 SglDecodeEngineMixin 的真实生成与掩码处理，提供最低限度的 tokenizer/shape/dtype 服务。
class FakeDecodeEngine(SglDecodeEngineMixin):
    def __init__(
        self,
        args,
        completion_tokens: int = 3,
        output_ids=None,
        prompt_lengths=None,
    ):
        # 混入真实 decode 处理逻辑，替换底层引擎；因此覆盖过滤和结果对齐，不覆盖 GPU 自回归。
        self.args = args
        self.rank = 0
        self._engine = FakeSglEngine(
            completion_tokens=completion_tokens,
            output_ids=output_ids,
            prompt_lengths=prompt_lengths,
        )

    def _extract_image_data(self, multimodal_inputs):
        # 固定无媒体让用例聚焦 token 长度与 mask；不会触发图像下载或视觉展开。
        return None

    def _get_tensor_shapes(self, seq_len):
        # 把每行特征宽度固定为 16；仅用于构造元数据，替身不分配相应 hidden-state 张量。
        return {
            "input_ids": (seq_len,),
            "hidden_states": (seq_len, 16),
            "last_hidden_states": (seq_len, 16),
        }

    def _get_tensor_dtypes(self):
        # 返回传输协议所用字符串，而非 torch.dtype；训练读取端再转换类型。
        return {
            "input_ids": "torch.int64",
            "hidden_states": "torch.bfloat16",
            "last_hidden_states": "torch.bfloat16",
        }


def make_args(**overrides):
    # 每个测试从同一最小 decode 配置覆盖差异，max_seq_length 与 min_new_tokens 一起决定能否提交 prompt。
    values = {
        "decode_max_new_tokens": 16,
        "decode_min_new_tokens": 2,
        "decode_stop_token_ids": None,
        "decode_temperature": 1.0,
        "decode_top_p": 1.0,
        "decode_top_k": -1,
        "attention_backend": "flex_attention",
        "max_seq_length": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


# 透传 min 4、max 16 给引擎。假引擎回 3 个生成 token，RLE "5,2" 表示五个位置不监督、两个位置监督。
# 此例验证参数转发和 mask，只返回 3 项的替身无法证明采样器真的保证至少 4 项。
def test_generate_with_decode_passes_min_new_tokens():
    # 断言采样参数透传，不是最短输出长度保证；假引擎始终按预设 completion_tokens 返回。
    engine = FakeDecodeEngine(make_args(decode_min_new_tokens=4))

    outputs = engine.generate_with_decode(data_id=["row-1"], formatted_prompts=["prompt"])

    assert outputs[0]["packed_loss_mask"] == "5,2"
    assert engine._engine.generate_kwargs["sampling_params"]["max_new_tokens"] == 16
    assert engine._engine.generate_kwargs["sampling_params"]["min_new_tokens"] == 4


# 终止 ID 列表按原值交给采样参数。下一条先验证 min 大于 max 会在解码前报错。
def test_generate_with_decode_passes_stop_token_ids():
    engine = FakeDecodeEngine(make_args(decode_stop_token_ids=[163586]))

    engine.generate_with_decode(data_id=["row-1"], formatted_prompts=["prompt"])

    assert engine._engine.generate_kwargs["sampling_params"]["stop_token_ids"] == [163586]


def test_generate_with_decode_rejects_invalid_min_new_tokens():
    # 最少生成 3 大于最多生成 2 是不可满足的采样约束，应在提交 prompt 前抛 cannot exceed。
    engine = FakeDecodeEngine(make_args(decode_max_new_tokens=2, decode_min_new_tokens=3))

    with pytest.raises(ValueError, match="cannot exceed"):
        engine.generate_with_decode(data_id=["row-1"], formatted_prompts=["prompt"])


# 只有一个 completion token 无可监督位置，返回对应槽位的 None；相邻例在第一个生成 token 就遇到 stop 也返回 None。
def test_generate_with_decode_drops_zero_loss_completions():
    engine = FakeDecodeEngine(make_args(), completion_tokens=1)

    outputs = engine.generate_with_decode(data_id=["row-1"], formatted_prompts=["prompt"])

    assert outputs == [None]


def test_generate_with_decode_drops_leading_stop_token_completions():
    # completion 首 token 就是 stop，尽管后面还有 11/12，首个有效结束边界前没有可监督输出，应返回原行 None。
    engine = FakeDecodeEngine(
        make_args(decode_stop_token_ids=[163586]),
        completion_tokens=3,
        output_ids=[163586, 11, 12],
    )

    outputs = engine.generate_with_decode(data_id=["row-1"], formatted_prompts=["prompt"])

    assert outputs == [None]


# 上限 4，prompt 3，剩余 1 小于 min 2。整批只有这条时底层 generate 完全不调用。
def test_generate_with_decode_skips_prompts_without_min_new_token_room():
    engine = FakeDecodeEngine(
        make_args(max_seq_length=4, decode_min_new_tokens=2),
        prompt_lengths={"too-long": 3},
    )

    outputs = engine.generate_with_decode(
        data_id=["row-1"],
        formatted_prompts=["too-long"],
    )

    assert outputs == [None]
    assert engine._engine.generate_kwargs is None


def test_generate_with_decode_preserves_batch_positions_when_skipping_prompts():
    # 输入第 0 项预筛掉仍保留 None 占位，第 1 项对应第一个实际提交请求；避免训练样本 data_id 与返回行错配。
    engine = FakeDecodeEngine(
        make_args(max_seq_length=4, decode_min_new_tokens=2),
        prompt_lengths={"too-long": 3, "ok": 2},
    )

    outputs = engine.generate_with_decode(
        data_id=["row-1", "row-2"],
        formatted_prompts=["too-long", "ok"],
    )

    # 预过滤保留原批位置：row-1 缺空间，底层只看到 row-2，返回后仍在槽位 1 放它的键，槽位 0 为 None。
    assert outputs[0] is None
    assert outputs[1]["mooncake_key"] == "sample-key-0"
    assert engine._engine.generate_kwargs["prompt"] == ["ok"]
    assert engine._engine.generate_kwargs["spec_training_data_id"] == ["row-2"]
