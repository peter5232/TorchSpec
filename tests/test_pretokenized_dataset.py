from types import SimpleNamespace

import pytest
import torch

from torchspec.data.dataset import (
    _is_pretokenized_dataset,
    _load_pretokenized_dataset,
    load_conversation_dataset,
)

MAX_LENGTH = 4096


# 仅实现列名和迭代的 list 替身代替 HF Dataset，便于直接触发真实列检查和逐行验证。
# 文件入口另有真实临时 Parquet 用例。
class Rows(list):
    """Stands in for an HF dataset with a typed schema."""

    column_names = [
        "data_id",
        "input_ids",
        "loss_mask",
        "packed_loss_mask",
        "seq_len",
        "loss_tokens",
        "corpus",
    ]


# 五个 token 与二进制掩码一一对应。压缩串 "2,2,1" 从 0 开始交替计数，展开为 [0,0,1,1,0]。
# 统一构造五 token、两监督位的合法行，各负例仅覆盖一个字段，便于把错误归因到具体协议不一致。
def _row(**overrides):
    row = {
        "data_id": "row-1",
        "input_ids": [10, 11, 12, 13, 14],
        "loss_mask": [0, 0, 1, 1, 0],
        "packed_loss_mask": "2,2,1",
        "seq_len": 5,
        "loss_tokens": 2,
        "corpus": "example-corpus",
    }
    row.update(overrides)
    return row


# 验证两条不同长度与 ID 按原顺序进入训练数据。已经有 token 的行不需要 formatted_prompt 或多模态输入。
# 真实列检测和逐行 loader 接收两个不同长度行；断言 ID 顺序、CPU token 与压缩 mask 保留，文本/多模态入口为空。
def test_pretokenized_rows_are_loaded_without_rerendering():
    rows = Rows(
        [
            _row(),
            _row(
                data_id="row-2",
                input_ids=[20, 21, 22, 23],
                loss_mask=[0, 1, 0, 1],
                packed_loss_mask="1,1,1,1",
                seq_len=4,
                corpus="other-corpus",
            ),
        ]
    )
    assert _is_pretokenized_dataset(rows)

    loaded = _load_pretokenized_dataset(rows, max_length=MAX_LENGTH)

    assert [row["data_id"] for row in loaded] == ["row-1", "row-2"]
    assert torch.equal(loaded[0]["input_ids"], torch.tensor([10, 11, 12, 13, 14]))
    assert loaded[0]["packed_loss_mask"] == "2,2,1"
    assert loaded[0]["formatted_prompt"] is None
    assert loaded[0]["multimodal_inputs"] is None


# 普通 corpus 标量应进入 metadata，但协议字段不得泄漏进去；精确字典比较比只检查 corpus 存在更严格。
def test_producer_columns_are_carried_through_as_metadata():
    loaded = _load_pretokenized_dataset(Rows([_row()]), max_length=MAX_LENGTH)

    # Non-contract columns pass through untouched; contract columns do not leak.
    # 只把生产者的扩展标量 corpus 放进 metadata；ID、mask 与长度字段有正式协议字段。
    # 后一个测试用嵌套字典模拟大载荷，避免把任意非标量长期挂在行元数据。
    assert loaded[0]["metadata"] == {"corpus": "example-corpus"}


# 把 corpus 改成嵌套 dict，要求 metadata 为空，防止长期保留任意大对象作为训练描述。
def test_non_scalar_columns_are_not_pinned_in_metadata():
    loaded = _load_pretokenized_dataset(
        Rows([_row(corpus={"nested": "value"})]), max_length=MAX_LENGTH
    )

    assert loaded[0]["metadata"] == {}


# 只有显式 mask 时仍可以生成相同的压缩串，供后续取数端解包。
# 删去 packed 串但保留二进制 mask，真实 loader 应生成同一 RLE 串，验证两种输入协议可替代。
def test_an_explicit_mask_alone_is_enough():
    rows = Rows([_row(packed_loss_mask=None)])

    loaded = _load_pretokenized_dataset(rows, max_length=MAX_LENGTH)

    assert loaded[0]["packed_loss_mask"] == "2,2,1"


# 空数据集只给 schema 即可验证拒绝缺 mask 的预分词表；原始 conversations 表仍走文本渲染路径。
# 空 Rows 只含 input_ids 列却无 mask，列检测就要失败；无需构造坏行或触发 tokenizer。
def test_missing_ids_or_mask_is_rejected_before_any_row_is_read():
    class IdsOnly(list):
        column_names = ["data_id", "input_ids"]

    with pytest.raises(ValueError, match="input_ids together with"):
        _is_pretokenized_dataset(IdsOnly())


# 仅 id/conversations 列的空表返回 False，让主 loader 继续原始对话路径，不误触预分词验证。
def test_raw_conversation_datasets_are_not_mistaken_for_pretokenized():
    class Conversations(list):
        column_names = ["id", "conversations"]

    assert _is_pretokenized_dataset(Conversations()) is False


# 五个 token 超过上限 2 应报错。静默裁剪会使离线生成的特征或掩码与输入对不上。
# 五 token 配上限 2，异常需说明不能静默裁剪；输入与离线特征、监督掩码的对齐不可悄悄改变。
def test_pretokenized_rows_never_silently_truncate():
    with pytest.raises(ValueError, match="instead of truncating"):
        _load_pretokenized_dataset(Rows([_row()]), max_length=2)


# 相同 ID 的两行即使内容相同也会破坏离线索引身份，入口必须明确拒绝。
# 两份同 ID 合法行进入真实 loader，要求重复身份错误而非覆盖旧记录或去重后成功。
def test_duplicate_data_ids_are_rejected():
    with pytest.raises(ValueError, match="Duplicate pretokenized data_id"):
        _load_pretokenized_dataset(Rows([_row(), _row()]), max_length=MAX_LENGTH)


# 逐例只破坏一项：解包长度、监督数、序列长、两种掩码相容性、非空监督、ID 非空、ID 元素类型。
# 用错误消息区分触发的检查，避免样本在其他分支意外失败还算通过。
# 七组逐字段破坏长度/计数/掩码/ID 元素类型，使用对应错误消息区分验证阶段；不以任意异常代替协议检查。
@pytest.mark.parametrize(
    "row, message",
    [
        (_row(packed_loss_mask="1,1"), "length does not match"),
        (_row(loss_tokens=1), "loss_tokens metadata"),
        (_row(seq_len=4), "seq_len metadata"),
        (_row(loss_mask=[0, 1, 1, 0, 0]), "disagrees with packed mask"),
        (_row(packed_loss_mask="5", loss_mask=[0, 0, 0, 0, 0]), "no supervised tokens"),
        (_row(input_ids=[]), "empty input_ids"),
        (_row(input_ids=[1, 2, "three", 4, 5]), "invalid input_ids"),
    ],
)
def test_pretokenized_rows_validate_masks(row, message):
    with pytest.raises(ValueError, match=message):
        _load_pretokenized_dataset(Rows([row]), max_length=MAX_LENGTH)


# 真实写入临时 Parquet，缺 pyarrow 时跳过。下面是从文件读取到 prompts 的集成，仍无目标模型推理。
# 使用真实 pyarrow 写临时表，缺依赖才跳过；返回文件路径交 load_conversation_dataset，覆盖实际数据源入口。
def _write_parquet(tmp_path, rows):
    pytest.importorskip("pyarrow")
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = tmp_path / "pretokenized.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source)
    return source


# 设置不可加载的 teacher 路径作为绕过渲染的间接保护；overrides 用于关闭模板或打开非法 deferred 模式。
def _pretokenized_args(source, tmp_path, **overrides):
    args = dict(
        cache_dir=str(tmp_path / "cache"),
        chat_template="llama3",
        defer_tokenization=False,
        max_seq_length=MAX_LENGTH,
        prompt_key="conversations",
        target_model_path="unused-because-no-rendering-happens",
        train_data_path=str(source),
    )
    args.update(overrides)
    return SimpleNamespace(**args)


# 真实 Parquet 读到 prompts，核对 ID/metadata 且未创建渲染缓存；若误加载 tokenizer，不可用模型路径会暴露错误。
def test_parquet_dataset_bypasses_rendering_end_to_end(tmp_path):
    source = _write_parquet(tmp_path, [_row(), _row(data_id="row-2")])

    prompts = load_conversation_dataset(_pretokenized_args(source, tmp_path))

    # No tokenizer was loaded and no cache was written: nothing was rendered.
    assert [prompt["data_id"] for prompt in prompts] == ["row-1", "row-2"]
    assert prompts[0]["metadata"] == {"corpus": "example-corpus"}
    # 使用不可用的模型路径且不产生渲染缓存，配合原 ID 与 metadata 保存行为，约束预分词绕过 renderer 的路径。
    assert not (tmp_path / "cache").exists()


# 输入已经是 token，要求 defer_tokenization=False 以免引擎再次按文本分词。下面正例进一步去掉模板值。
# 已经有 token 的文件同时配置 defer=True，主 loader 必须拒绝，避免引擎再次把不存在的文本分词。
def test_pretokenized_dataset_rejects_deferred_tokenization(tmp_path):
    source = _write_parquet(tmp_path, [_row()])
    args = _pretokenized_args(source, tmp_path, defer_tokenization=True)

    with pytest.raises(ValueError, match="require defer_tokenization=False"):
        load_conversation_dataset(args)


# 把 chat_template 设 None 仍加载成功，验证预分词入口不依赖 renderer 注册或模板选择。
def test_pretokenized_dataset_needs_neither_renderer_nor_chat_template(tmp_path):
    source = _write_parquet(tmp_path, [_row()])
    args = _pretokenized_args(source, tmp_path, chat_template=None)

    prompts = load_conversation_dataset(args)

    assert [prompt["data_id"] for prompt in prompts] == ["row-1"]
