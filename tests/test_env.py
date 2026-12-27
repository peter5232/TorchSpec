"""Tests for the default environment forwarded to TorchSpec Ray actors."""

from torchspec.utils.env import get_torchspec_env_vars


# 暂时移除宿主进程的环境变量，读取准备下发给 Ray actor 的环境字典，验证缺省选 V2 runner。
# monkeypatch 隔离进程环境后调用真实 get_torchspec_env_vars，断言返回的是字符串 1，不启动任何 worker。
def test_vllm_v2_model_runner_is_enabled_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)

    env = get_torchspec_env_vars()

    assert env["VLLM_USE_V2_MODEL_RUNNER"] == "1"


# 用户显式设置字符串 "0" 时必须原样传递。这里只读字典，actor 与 vLLM 初始化都未启动。
# 显式 0 用来区分用户禁用与缺省启用；环境恢复由 pytest fixture 负责，生产函数只负责读取并生成字典。
def test_explicit_vllm_model_runner_value_is_forwarded(monkeypatch):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")

    env = get_torchspec_env_vars()

    assert env["VLLM_USE_V2_MODEL_RUNNER"] == "0"
