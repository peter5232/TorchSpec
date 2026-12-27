"""Tests for saving resolved config to output_dir."""

import os

import pytest
from omegaconf import MISSING, OmegaConf

from torchspec.config.train_config import Config, load_config, save_config

# ---------------------------------------------------------------------------
# Unit tests for save_config / load_config round-trip
# ---------------------------------------------------------------------------


# 使用真实临时 YAML 往返，验证输出目录、模型和 micro batch 保留。本地训练路径可能绝对化，只比末尾文件名。
# 真实 save_config/load_config 在临时 YAML 往返，字段检查覆盖嵌套模型、训练与输出路径；无训练服务启动。
def test_save_resolved_config_basic(tmp_path):
    """Config with output_dir saves to output_dir/config.yaml and round-trips correctly."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    config = OmegaConf.structured(Config)
    config.output_dir = str(output_dir)
    config.model.target_model_path = "test-model"
    config.dataset.train_data_path = "test-data"
    config.training.micro_batch_size = 8

    save_path = str(output_dir / "config.yaml")
    save_config(config, save_path)

    reloaded = load_config(config_path=save_path)
    assert reloaded.output_dir == str(output_dir)
    assert reloaded.model.target_model_path == "test-model"
    assert reloaded.dataset.train_data_path.endswith("test-data")
    assert reloaded.training.micro_batch_size == 8


# 将结构化默认值与命令行点路径合并后才落盘。重新读取必须看到 16 与 3e-5，未覆盖的模型字段仍保留。
# 先合并 CLI batch=16/lr=3e-5 再保存，重读要求覆盖值和未改模型名同时保留，验证快照是最终配置。
def test_save_resolved_config_with_cli_overrides(tmp_path):
    """CLI dotlist overrides are persisted in the saved config."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    base = OmegaConf.structured(Config)
    base.output_dir = str(output_dir)
    base.model.target_model_path = "base-model"
    base.dataset.train_data_path = "base-data"

    config = load_config(
        cli_args=["training.micro_batch_size=16", "training.learning_rate=3e-5"],
        base_config=base,
    )

    save_path = str(output_dir / "config.yaml")
    save_config(config, save_path)

    reloaded = load_config(config_path=save_path)
    assert reloaded.training.micro_batch_size == 16
    assert reloaded.training.learning_rate == 3e-5
    assert reloaded.model.target_model_path == "base-model"


# 这里及下一例只检查 OmegaConf.select 的门槛真值，不调用保存函数。实际不落盘见后面的 parse_config 测试。
# 只验证 OmegaConf.select 对空串为假，为 parse_config 保存门槛提供输入语义；本测试不直接写文件。
def test_save_resolved_config_empty_output_dir():
    """When output_dir is empty, the OmegaConf.select guard evaluates to falsy."""
    config = OmegaConf.structured(Config)
    config.output_dir = ""

    assert not OmegaConf.select(config, "output_dir")


# MISSING 通过 select 得 None，和空串区分；仍只是配置容器检查，不覆盖生产保存异常。
def test_save_resolved_config_missing_output_dir():
    """When output_dir is MISSING (???), OmegaConf.select returns None."""
    config = OmegaConf.structured(Config)
    config.output_dir = MISSING

    assert OmegaConf.select(config, "output_dir") is None


# Hub 数据集 ID 有斜杠，却不是文件系统路径，应保留原值供下游远程数据加载器识别。
# 临时 YAML 写 Hub ID，真实 load_config 后字符串原样保留，防止误用本地路径绝对化。
def test_load_config_hub_dataset_id_not_absolutized(tmp_path):
    """Hub dataset ids should remain unchanged after config load."""
    cfg = tmp_path / "hub.yaml"
    cfg.write_text(
        "\n".join(
            [
                "model:",
                "  target_model_path: test-model",
                "dataset:",
                "  train_data_path: HuggingFaceH4/ultrachat_200k",
                "training:",
                "  training_num_gpus_per_node: 1",
                "  training_num_nodes: 1",
            ]
        )
    )

    config = load_config(config_path=str(cfg))
    assert config.dataset.train_data_path == "HuggingFaceH4/ultrachat_200k"


# 同一 YAML 在默认解析时不应有文件副作用；显式 save_snapshot 才生成 config.yaml。
# 同一文件先默认解析不写快照，再 save_snapshot=True 要求实际文件出现，隔离读取与显式持久化副作用。
def test_load_config_no_snapshot_by_default(tmp_path):
    """load_config() should not write output_dir/config.yaml unless requested."""
    out_dir = tmp_path / "out"
    cfg = tmp_path / "nosnapshot.yaml"
    cfg.write_text(
        "\n".join(
            [
                "model:",
                "  target_model_path: test-model",
                "dataset:",
                "  train_data_path: test-data",
                "training:",
                "  training_num_gpus_per_node: 1",
                "  training_num_nodes: 1",
                f"output_dir: '{out_dir}'",
            ]
        )
    )

    load_config(config_path=str(cfg))
    assert not (out_dir / "config.yaml").exists()

    load_config(config_path=str(cfg), save_snapshot=True)
    assert (out_dir / "config.yaml").exists()


# 两次写入同一个路径，重读必须得到后一次的 micro batch 8。这里没有模拟写到一半失败或并发修改。
# 同一路径依次保存 batch4/8，重读必须8；只测正常覆盖，不模拟并发或中途掉电。
def test_save_config_overwrites_existing(tmp_path):
    """Saving config twice overwrites the previous file."""
    config = OmegaConf.structured(Config)
    config.output_dir = str(tmp_path)
    config.training.micro_batch_size = 4

    save_path = str(tmp_path / "config.yaml")
    save_config(config, save_path)

    config.training.micro_batch_size = 8
    save_config(config, save_path)

    reloaded = load_config(config_path=save_path)
    assert reloaded.training.micro_batch_size == 8


# ---------------------------------------------------------------------------
# Integration tests for parse_config()
# ---------------------------------------------------------------------------


# 创建可由真实入口解析的小 YAML。monkeypatch 只替换 sys.argv，无需启动 Ray、MoE 或训练。
# 写最少模型/数据/单卡拓扑供真实 parse_config，overrides 仅支持顶层字段，不模拟完整 dotlist 合并。
def _write_minimal_config(path, output_dir="", **overrides):
    """Write a minimal valid YAML config to *path*."""
    lines = [
        "model:",
        "  target_model_path: test-model",
        "dataset:",
        "  train_data_path: test-data",
        "training:",
        "  training_num_gpus_per_node: 1",
        "  training_num_nodes: 1",
        f"output_dir: '{output_dir}'",
    ]
    for dotkey, val in overrides.items():
        # Only supports top-level overrides for simplicity
        lines.append(f"{dotkey}: {val}")
    path.write_text("\n".join(lines))


# 实际命令行入口既返回扁平参数，又保存可重读的 schema 配置。下一例检验多级输出目录自动创建。
# 替换 sys.argv 后调用真实入口，既核对扁平模型名也重读已落盘嵌套配置，保护运行参数与快照一致。
def test_parse_config_saves_to_output_dir(tmp_path, monkeypatch):
    """parse_config() saves config.yaml into output_dir and returns valid flat_args."""
    output_dir = tmp_path / "out"
    config_file = tmp_path / "test.yaml"
    _write_minimal_config(config_file, output_dir=str(output_dir))

    monkeypatch.setattr("sys.argv", ["prog", "--config", str(config_file)])

    from torchspec.train_entry import parse_config

    args = parse_config()

    assert (output_dir / "config.yaml").exists()
    assert args.target_model_path == "test-model"

    reloaded = load_config(config_path=str(output_dir / "config.yaml"))
    assert reloaded.output_dir == str(output_dir)


# 输出 a/b/c 尚不存在，真实 parse_config 须创建路径并写 config.yaml；不用 mock mkdir 掩盖目录行为。
def test_parse_config_creates_nested_dir(tmp_path, monkeypatch):
    """parse_config() creates nested output_dir automatically."""
    output_dir = tmp_path / "a" / "b" / "c"
    config_file = tmp_path / "test.yaml"
    _write_minimal_config(config_file, output_dir=str(output_dir))

    monkeypatch.setattr("sys.argv", ["prog", "--config", str(config_file)])

    from torchspec.train_entry import parse_config

    parse_config()

    assert (output_dir / "config.yaml").exists()


# 不提供有效输出目录时仍能解析模型名，整个临时目录内找不到新 config.yaml。
# 空输出目录仍解析成功，递归搜索临时根没有快照，验证入口门槛而非仅容器真值。
def test_parse_config_no_save_when_empty_output_dir(tmp_path, monkeypatch):
    """parse_config() does not save config when output_dir is empty."""
    config_file = tmp_path / "test.yaml"
    _write_minimal_config(config_file, output_dir="")

    monkeypatch.setattr("sys.argv", ["prog", "--config", str(config_file)])

    from torchspec.train_entry import parse_config

    args = parse_config()

    assert args.target_model_path == "test-model"
    # No config.yaml should be created anywhere in tmp_path
    assert not list(tmp_path.glob("**/config.yaml"))


# 打印配置模式应以 SystemExit(0) 结束。这条断言没有检查打印的字节内容。
# 通过 CLI 开关触发真实 SystemExit(0)，不启动训练；没有捕获 stdout，不能证明打印格式正确。
def test_parse_config_print_config_only_exits(tmp_path, monkeypatch):
    """--print-config-only prints config and exits."""
    output_dir = tmp_path / "out"
    config_file = tmp_path / "test.yaml"
    _write_minimal_config(config_file, output_dir=str(output_dir))

    monkeypatch.setattr("sys.argv", ["prog", "--config", str(config_file), "--print-config-only"])

    from torchspec.train_entry import parse_config

    with pytest.raises(SystemExit) as exc_info:
        parse_config()

    assert exc_info.value.code == 0


# 同一个 32 应出现在返回的扁平参数和保存的嵌套字段中，避免训练与可追溯配置分离。
# CLI batch=32 同时出现在 flat args 与保存 YAML，防止先保存再合并覆盖导致追溯配置过期。
def test_parse_config_cli_overrides_saved(tmp_path, monkeypatch):
    """CLI overrides are reflected in the saved config.yaml."""
    output_dir = tmp_path / "out"
    config_file = tmp_path / "test.yaml"
    _write_minimal_config(config_file, output_dir=str(output_dir))

    monkeypatch.setattr(
        "sys.argv",
        ["prog", "--config", str(config_file), "training.micro_batch_size=32"],
    )

    from torchspec.train_entry import parse_config

    args = parse_config()

    assert args.micro_batch_size == 32

    reloaded = load_config(config_path=str(output_dir / "config.yaml"))
    assert reloaded.training.micro_batch_size == 32


# 真实文件权限 0444 阻止写入。root 可绕过权限，故跳过；普通用户仍应获得有效 args，且没有生成 YAML。
# 真实权限拒写时 parse_config 仍返回 args，finally 恢复目录权限便于清理；root 跳过防止权限模型失真。
@pytest.mark.skipif(
    getattr(os, "getuid", lambda: -1)() == 0, reason="root ignores file permissions"
)
def test_parse_config_survives_readonly_output_dir(tmp_path, monkeypatch):
    """parse_config() logs warning but does not crash when output_dir is not writable."""
    output_dir = tmp_path / "readonly"
    output_dir.mkdir()
    os.chmod(str(output_dir), 0o444)

    config_file = tmp_path / "test.yaml"
    _write_minimal_config(config_file, output_dir=str(output_dir))

    monkeypatch.setattr("sys.argv", ["prog", "--config", str(config_file)])

    from torchspec.train_entry import parse_config

    try:
        args = parse_config()
        # Should succeed — config save failure is non-fatal
        assert args.target_model_path == "test-model"
    finally:
        os.chmod(str(output_dir), 0o755)
    # Verify no config.yaml was written (check after restoring permissions)
    assert not (output_dir / "config.yaml").exists()
