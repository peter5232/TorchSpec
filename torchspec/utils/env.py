# Ray actor 环境转发策略：传递明确白名单和设备可见性控制，不转发跨节点共享的 Inductor 缓存路径。

import os

# Environment variables that should be forwarded to all Ray actors.
# NOTE: TORCHINDUCTOR_CACHE_DIR is intentionally excluded — each node should
# use its own node-local default (/tmp/torchinductor_$USER/) to avoid
# cross-node triton kernel cache corruption over NFS.
_TORCHSPEC_ENV_KEYS = [
    "CUDA_LAUNCH_BLOCKING",
    "GLOO_SOCKET_IFNAME",
    "HF_HOME",
    "HF_TOKEN",
    "MC_LOG_LEVEL",
    "MODELOPT_MAX_TOKENS_PER_EXPERT",
    "NCCL_DEBUG",
    "NCCL_SOCKET_IFNAME",
    "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN",
    "SGLANG_DISABLE_CUDNN_CHECK",
    "SGLANG_VLM_CACHE_SIZE_MB",
    "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC",
    "TORCHINDUCTOR_FX_GRAPH_CACHE",
    "TORCHSPEC_LOG_DIR",
    "TORCHSPEC_LOG_LEVEL",
    "TP_SOCKET_IFNAME",
    "CUTE_DSL_CACHE_DIR",
    "TORCHSPEC_FLASH_ATTN_OPT_LEVEL",
    "VLLM_USE_V2_MODEL_RUNNER",
]

_TORCHSPEC_DEFAULT_ENV_VARS = {
    # TorchSpec's vLLM hidden-state extraction path requires Model Runner V2.
    # An explicit process environment value still takes precedence below.
    "VLLM_USE_V2_MODEL_RUNNER": "1",
}

# Prevent Ray from overriding VISIBLE_DEVICES so actors manage GPU assignment themselves.
# Reference: https://github.com/ray-project/ray/blob/161849364/python/ray/_private/accelerators/
_RAY_NOSET_VISIBLE_DEVICES_KEYS = [
    "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
    "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES",
    "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES",
    "RAY_EXPERIMENTAL_NOSET_HABANA_VISIBLE_MODULES",
    "RAY_EXPERIMENTAL_NOSET_NEURON_RT_VISIBLE_CORES",
    "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS",
    "RAY_EXPERIMENTAL_NOSET_ONEAPI_DEVICE_SELECTOR",
]


# 合并默认环境、禁止 Ray 重写设备可见性的标志和当前进程白名单，显式环境值最后覆盖默认值。
# 返回字典供 runtime_env 使用；本函数本身不修改当前 os.environ。
# 推理factory和训练Ray actor创建时把字典放入runtime_env.env_vars；启动后修改driver环境不会自动同步到已存在actor。
# 例如进程显式VLLM_USE_V2_MODEL_RUNNER=0会覆盖默认1；只有白名单键能覆盖，任意TORCHSPEC前缀并不会自动转发。
def get_torchspec_env_vars() -> dict[str, str]:
    """Return common environment variables for all Ray actors.

    Includes:
    - TORCHSPEC_* variables (e.g. log level) from the current process
    - RAY_EXPERIMENTAL_NOSET_*_VISIBLE_DEVICES = "1" to prevent Ray from
      overriding device visibility

    Intended for use with ``ray.remote(runtime_env={"env_vars": ...})``.
    Call-site env vars merged after this dict take higher priority.
    """
    env = {
        **_TORCHSPEC_DEFAULT_ENV_VARS,
        **{k: "1" for k in _RAY_NOSET_VISIBLE_DEVICES_KEYS},
    }
    env.update({k: os.environ[k] for k in _TORCHSPEC_ENV_KEYS if k in os.environ})
    return env
