import os
from pathlib import Path

import pytest

from torchspec.data import utils as data_utils
from torchspec.data.utils import is_local_data_path

# ---------------------------------------------------------------------------
# is_local_data_path
# ---------------------------------------------------------------------------


# 这些相对路径、绝对路径、家目录形式和已知文件后缀只检查分类，不要求文件存在。
# 参数化路径语法与常见文件后缀，直接调用生产分类函数；不打开这些可能并不存在的文件。
@pytest.mark.parametrize(
    "path",
    [
        "./data.jsonl",
        "../data.jsonl",
        "/absolute/data.jsonl",
        "~/data.jsonl",
        "train.json",
        "train.parquet",
        "data.csv",
    ],
)
def test_is_local_data_path_true(path):
    assert is_local_data_path(path) is True


# 仓库 ID 也含有斜杠，不能单凭斜杠认定本地文件，否则会把 Hub 数据送给本地 loader。
# namespace/name 形式应留给 Hub loader，三组 ID 验证不能把所有含斜杠字符串都归成本地路径。
@pytest.mark.parametrize(
    "path",
    [
        "HuggingFaceH4/ultrachat_200k",
        "allenai/tulu-v2-sft-mixture",
        "namespace/dataset-name",
    ],
)
def test_is_local_data_path_false_for_hub_ids(path):
    assert is_local_data_path(path) is False


# 临时工作目录中的裸目录名没有后缀，确实存在时仍应选择本地路径。
# 在 pytest 临时目录创建无扩展名子目录，验证生产函数还根据真实存在性识别本地来源。
def test_is_local_data_path_existing_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "my_dataset").mkdir()
    assert is_local_data_path("my_dataset") is True


# ---------------------------------------------------------------------------
# load_hf_dataset
# ---------------------------------------------------------------------------


# 真实创建相对目录与 JSONL，再调用 load_hf_dataset；底层 datasets 加载替换为记录器，断言本地文件发现与参数转发。
def test_load_hf_dataset_treats_existing_relative_dir_as_local(tmp_path, monkeypatch):
    data_dir = tmp_path / "data" / "my_dataset"
    data_dir.mkdir(parents=True)
    (data_dir / "sample.jsonl").write_text('{"x": 1}\n')

    rel_path = Path(os.path.relpath(data_dir, Path.cwd()))

    called = {}

    # 保留真实目录和 JSONL 文件发现，替换 datasets.load_dataset 并记录参数。断言约束格式、split、streaming 和入选文件，
    # 不读取 JSONL 中的样本内容，也不访问 Hugging Face Hub。
    # 捕获格式、文件列表、split 和 streaming 并返回哨兵，验证上层分类不访问 Hub；不模拟 JSON 内容解析。
    def fake_load_dataset(fmt, data_files, split, streaming):
        called["fmt"] = fmt
        called["data_files"] = data_files
        called["split"] = split
        called["streaming"] = streaming
        return "LOCAL_DATASET"

    monkeypatch.setattr(data_utils, "load_dataset", fake_load_dataset)

    out = data_utils.load_hf_dataset(str(rel_path))

    assert out == "LOCAL_DATASET"
    assert called["fmt"] == "json"
    assert called["split"] == "train"
    assert called["streaming"] is True
    assert any(str(f).endswith("sample.jsonl") for f in called["data_files"])
