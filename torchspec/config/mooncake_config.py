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

# 中文导读：分布式张量存储的容量与通信配置。
# global_segment 是本客户端贡献给存储池的空间；host_buffer 是写入暂存；local_buffer/GPU buffer 用于接收。
# 这些内存用途不同，不能把其中一个“设大”当作所有容量问题的解决方案。大小字符串按 1024 进制解析。
# 配置会在多个 actor 中实例化；local_hostname 必须是该 actor 所在节点地址。

import os
from dataclasses import dataclass
from typing import Tuple
from urllib.parse import urlparse

from torchspec.transfer.mooncake.helpers import calculate_eagle3_buffer_size


# 统一存储连接、buffer 大小、重试和异步写池设置；__post_init__ 会填充派生容量。
@dataclass
class MooncakeConfig:
    """
    Configuration for Mooncake Store client.

    Memory parameters (accept ``str`` like ``"4GB"`` or ``int`` in bytes):
        global_segment_size: Memory this client CONTRIBUTES to the distributed pool.
            Other clients can store objects in this space. Inference workers should
            set this large enough to hold multiple outputs (~2-4GB per batch
            for large models).

        local_buffer_size: Memory for RECEIVING data via Get() operations.
            This is the buffer for reading objects from other clients. Trainers
            should set this large enough to receive hidden states (~512MB-2GB).

        gpu_buffer_size: Memory for accepting tensors from store directly into GPU memory.
            This is auto determined based on the training config.

    Note: The metadata_server defaults to the Mooncake Master's built-in HTTP
    metadata server (same host as master, port 8090).
    """

    local_hostname: str = "localhost"
    metadata_server: str = "http://localhost:8090/metadata"
    master_server_address: str = "localhost:50051"
    global_segment_size: str | int = 4 * 1024 * 1024 * 1024
    local_buffer_size: str | int = 512 * 1024 * 1024
    protocol: str = "tcp"
    device_name: str = ""
    gpu_buffer_size: str | int | None = None
    enable_gpu_direct: bool = False
    replica_num: int = 1
    enable_hard_pin: bool = False
    host_buffer_size: str | int | None = None
    get_batch_size: int = 1
    max_seq_len: int = 8192
    hidden_dim: int = 4096
    num_aux_layers: int = 3
    async_put_pool_size: int | None = None
    store_full_error_codes: Tuple[int, ...] = (-200,)
    store_full_wait_seconds: float = 0.5
    store_full_log_interval_seconds: float = 5.0
    store_full_max_wait_seconds: float = 0.0
    get_retry_wait_seconds: float = 0.5
    get_retry_log_interval_seconds: float = 10.0
    get_retry_max_wait_seconds: float = 60.0
    kv_lease_ttl_s: float = 5.0  # Mooncake master lease TTL only; not used for deletion timing

    # 先将容量字符串变成字节，再为未指定的写入/接收缓冲计算容量。
    # 写入按单样本 staging，接收按 get_batch_size；GPU direct 关闭时不额外推导 GPU 接收区。
    # 所有 cls(...) 构造入口最终都会触发本方法；下游 store.setup 才真正注册/分配这些容量。
    # 容量估算依赖 BF16 特征、序列上限和采集层数，不是一次动态探测当前 batch 大小。
    def __post_init__(self):
        # Coerce size fields: accept str ("4GB") or int
        for field_name in (
            "global_segment_size",
            "local_buffer_size",
            "host_buffer_size",
            "gpu_buffer_size",
        ):
            val = getattr(self, field_name)
            if isinstance(val, str):
                setattr(self, field_name, self.parse_size(val))

        # dataclass 构造只计算数字，不在此分配 CPU/GPU 内存，也不验证总内存是否足够。
        # 手填较小 buffer 会跳过自动估算；后续实际传输才可能暴露容量不足。
        if self.host_buffer_size is None:
            # S=1024,H=4096,K=3 时，BF16 辅助24MiB+末层8MiB+token8192B，
            # raw=33562624B；发送余量2.0后为67125248B。接收默认余量1.1则对齐到36919040B。
            # 此估算不含模型、optimizer、KV cache 或媒体载荷；K 是采集层数，不是草稿深度。
            # put() stages one sample at a time, so batch_size=1
            self.host_buffer_size = calculate_eagle3_buffer_size(
                max_seq_len=self.max_seq_len,
                batch_size=1,
                hidden_dim=self.hidden_dim,
                num_aux_layers=self.num_aux_layers,
                safety_margin=2.0,
            )

        # host_buffer 是一个 staging 槽的大小；异步池有多个槽时不能只预算一份内存。
        # global_segment 是对象存储容量，两者都在主机侧但不是同一块可互相借用的空间。
        if self.async_put_pool_size is None:
            self.async_put_pool_size = 1

        if self.gpu_buffer_size is None and self.enable_gpu_direct:
            # Size for a single get() call: get_batch_size samples (typically
            # per_dp_rank_batch_size, defaults to 1).
            self.gpu_buffer_size = calculate_eagle3_buffer_size(
                max_seq_len=self.max_seq_len,
                batch_size=self.get_batch_size,
                hidden_dim=self.hidden_dim,
                num_aux_layers=self.num_aux_layers,
            )

    # 优先依据实际草稿配置的目标层列表/层数，再用输入配置，最后回退三层，避免 buffer 漏算特征层。
    # 仅供 from_flat_args 推导存储几何；优先读取入口已解析的 draft_model_config_obj，避免仍按默认三层估算 DFlash。
    # 判断用 truthy：空列表和零不会被当作显式选择零层，而会继续寻找下一来源。
    @staticmethod
    def _infer_num_aux_layers(args) -> int:
        draft_cfg = getattr(args, "draft_model_config_obj", None)
        if draft_cfg is not None:
            target_layer_ids = getattr(draft_cfg, "target_layer_ids", None)
            if target_layer_ids:
                return len(target_layer_ids)
            num_target_layers = getattr(draft_cfg, "num_target_layers", None)
            if num_target_layers:
                return int(num_target_layers)
        aux_layers = getattr(args, "aux_hidden_states_layers", None)
        if aux_layers:
            return len(aux_layers)
        return 3

    # 读取 mooncake_* 配置，补元数据地址并把 localhost 改成本机可通信 IP。
    # 异步写池默认跟推理批大小，接收 batch 默认跟训练 DP rank 批大小；二者服务不同阶段。
    # 训练/推理侧从扁平配置进入 Mooncake 的桥梁；最后 cls(**kwargs) 再统一转换字节容量。
    # local_hostname 是客户端本节点地址，master_server_address 是远端服务地址；多节点时二者通常不同。
    @classmethod
    def from_flat_args(cls, args) -> "MooncakeConfig":
        """Create config from a flat args namespace (mooncake_* prefixed fields).

        Handles:
        - metadata_server URL construction from metadata_port if metadata_server is not set
        - local_hostname auto-resolution via RayActor.get_node_ip()
        - Size string parsing (handled automatically by __post_init__)
        """
        from torchspec.ray.ray_actor import RayActor

        master_server_address = getattr(args, "mooncake_master_server_address", None)
        metadata_port = getattr(args, "mooncake_metadata_port", None)
        metadata_server = getattr(args, "mooncake_metadata_server", None)

        if metadata_server is None and master_server_address is not None:
            master_host = master_server_address.split(":")[0]
            port = metadata_port if metadata_port is not None else 8090
            metadata_server = f"http://{master_host}:{port}/metadata"

        local_hostname = getattr(args, "mooncake_local_hostname", None)
        if local_hostname is None or local_hostname == "localhost":
            local_hostname = RayActor.get_node_ip()

        # from_flat_args 是显式白名单，不会把所有 mooncake_* 字段自动透传到 dataclass。
        # 例如本函数没有读取 store_full/get_retry 参数；要核对它们是走构造器还是环境入口。
        # 另：getattr 的 fallback 只处理字段不存在；字段存在但为 None 会继续传 None。
        kwargs = {
            "local_hostname": local_hostname,
            "master_server_address": master_server_address or "localhost:50051",
            "global_segment_size": getattr(args, "mooncake_global_segment_size", "4GB"),
            "local_buffer_size": getattr(args, "mooncake_local_buffer_size", "512MB"),
            "host_buffer_size": getattr(args, "mooncake_host_buffer_size", None),
            "protocol": getattr(args, "mooncake_protocol", "tcp"),
            "device_name": getattr(args, "mooncake_device_name", ""),
            "gpu_buffer_size": getattr(args, "mooncake_gpu_buffer_size", None),
            "enable_gpu_direct": getattr(args, "mooncake_enable_gpu_direct", False),
            "async_put_pool_size": getattr(
                args, "mooncake_async_put_pool_size", getattr(args, "inference_batch_size", 1)
            ),
            "get_batch_size": getattr(
                args, "mooncake_get_batch_size", getattr(args, "per_dp_rank_batch_size", 1)
            ),
            "kv_lease_ttl_s": getattr(args, "mooncake_kv_lease_ttl_s", 5.0),
            "enable_hard_pin": getattr(args, "mooncake_enable_hard_pin", False),
            "max_seq_len": getattr(
                args,
                "mooncake_max_seq_len",
                getattr(args, "max_seq_length", 8192),
            ),
            "hidden_dim": getattr(args, "mooncake_hidden_dim", 4096),
            "num_aux_layers": cls._infer_num_aux_layers(args),
        }

        if metadata_server is not None:
            kwargs["metadata_server"] = metadata_server

        return cls(**kwargs)

    # 把配置导出为当前进程环境，供后端创建子进程/存储客户端时读取。
    # 调用者需先设置正确本机地址；这会修改 os.environ，是带副作用的配置传播。
    # 引擎在创建工作子进程前调用，子进程继承环境后可用 from_env 重建客户端配置。
    # 它修改当前进程环境而不远程广播；已经启动的 actor 不会因为 driver 随后修改环境而自动更新。
    def export_env(self) -> None:
        """Export mooncake configuration as environment variables.

        Sets the environment variables that sglang and other mooncake clients
        read during initialization. The caller is responsible for setting
        ``local_hostname`` to the correct value beforehand.
        """
        # 环境协议不是 dataclass 的无损序列化：这里未导出 gpu_buffer_size/get_batch_size/
        # max_seq_len/hidden_dim/replica_num，from_env 会用各自默认值重新推导未传容量。
        # 因此不能用 from_env(export_env(config)) 验证任意配置都原样往返。
        os.environ["MOONCAKE_LOCAL_HOSTNAME"] = self.local_hostname
        os.environ["MOONCAKE_METADATA_SERVER"] = self.metadata_server
        os.environ["MOONCAKE_MASTER_SERVER"] = self.master_server_address
        os.environ["MOONCAKE_GLOBAL_SEGMENT_SIZE"] = str(self.global_segment_size)
        os.environ["MOONCAKE_LOCAL_BUFFER_SIZE"] = str(self.local_buffer_size)
        os.environ["MOONCAKE_HOST_BUFFER_SIZE"] = str(self.host_buffer_size)
        os.environ["MOONCAKE_NUM_AUX_LAYERS"] = str(self.num_aux_layers)
        os.environ["MOONCAKE_PROTOCOL"] = self.protocol
        os.environ["MOONCAKE_DEVICE_NAME"] = self.device_name
        os.environ["MOONCAKE_ENABLE_GPU_DIRECT"] = "1" if self.enable_gpu_direct else "0"
        self.apply_env_defaults()
        if self.async_put_pool_size is not None:
            os.environ["MOONCAKE_ASYNC_PUT_POOL_SIZE"] = str(self.async_put_pool_size)
        os.environ["MOONCAKE_STORE_FULL_WAIT_SECONDS"] = str(self.store_full_wait_seconds)
        os.environ["MOONCAKE_STORE_FULL_LOG_INTERVAL_SECONDS"] = str(
            self.store_full_log_interval_seconds
        )
        os.environ["MOONCAKE_STORE_FULL_MAX_WAIT_SECONDS"] = str(self.store_full_max_wait_seconds)
        os.environ["MOONCAKE_GET_RETRY_WAIT_SECONDS"] = str(self.get_retry_wait_seconds)
        os.environ["MOONCAKE_GET_RETRY_LOG_INTERVAL_SECONDS"] = str(
            self.get_retry_log_interval_seconds
        )
        os.environ["MOONCAKE_GET_RETRY_MAX_WAIT_SECONDS"] = str(self.get_retry_max_wait_seconds)
        os.environ["MOONCAKE_ENABLE_HARD_PIN"] = "1" if self.enable_hard_pin else "0"

    # TCP 模式且用户未设置时禁用已知有问题的 memcpy 快路；显式用户设置保持不变。
    # export_env 和存储初始化可使用此入口；只在 TCP 且变量完全未设置时填值。
    # 显式空字符串也算“已设置”，不会被覆盖；它不是每次都强行禁用 memcpy。
    def apply_env_defaults(self) -> None:
        """Apply Mooncake process defaults that are needed before client setup."""
        # Fix: https://github.com/kvcache-ai/Mooncake/issues/1986
        if self.protocol.lower() == "tcp" and "MC_STORE_MEMCPY" not in os.environ:
            # Mooncake's TCP-only memcpy fast path can segfault in same-host
            # multi-process get paths. Preserve an explicit user override.
            os.environ["MC_STORE_MEMCPY"] = "0"

    # 从环境恢复客户端配置；数字容量变量期待字节整数，和 dataclass 的字符串容量入口有所区别。
    # 该入口的部分重试默认值与直接构造默认值不同，排查超时要确认用了哪个入口。
    # 面向引擎补丁/独立客户端，而非读取完整训练 YAML；布尔开关严格以字符串 "1" 为真。
    # 例如 MOONCAKE_GLOBAL_SEGMENT_SIZE=4GB 会在 int 转换失败，应传字节数字或走支持单位的 dataclass 构造。
    @classmethod
    def from_env(cls) -> "MooncakeConfig":
        """Create config from environment variables."""
        master_host = os.getenv("MOONCAKE_MASTER_HOST", "localhost")
        master_port = cls._env_port("MOONCAKE_MASTER_PORT", "50051")
        metadata_port = cls._env_port("MOONCAKE_METADATA_PORT", "8090")
        store_full_wait_seconds = float(os.getenv("MOONCAKE_STORE_FULL_WAIT_SECONDS", "0.5"))
        store_full_log_interval_seconds = float(
            os.getenv("MOONCAKE_STORE_FULL_LOG_INTERVAL_SECONDS", "5.0")
        )
        store_full_max_wait_seconds = float(
            os.getenv("MOONCAKE_STORE_FULL_MAX_WAIT_SECONDS", "0.0")
        )
        get_retry_wait_seconds = float(os.getenv("MOONCAKE_GET_RETRY_WAIT_SECONDS", "0.2"))
        get_retry_log_interval_seconds = float(
            os.getenv("MOONCAKE_GET_RETRY_LOG_INTERVAL_SECONDS", "5.0")
        )
        get_retry_max_wait_seconds = float(os.getenv("MOONCAKE_GET_RETRY_MAX_WAIT_SECONDS", "5.0"))

        host_buffer_env = os.getenv("MOONCAKE_HOST_BUFFER_SIZE")
        host_buffer_size = int(host_buffer_env) if host_buffer_env is not None else None

        pool_size_env = os.getenv("MOONCAKE_ASYNC_PUT_POOL_SIZE")
        async_put_pool_size = int(pool_size_env) if pool_size_env is not None else None

        num_aux_layers = int(os.getenv("MOONCAKE_NUM_AUX_LAYERS", "3"))

        return cls(
            local_hostname=os.getenv("MOONCAKE_LOCAL_HOSTNAME", "localhost"),
            metadata_server=os.getenv(
                "MOONCAKE_METADATA_SERVER",
                f"http://{master_host}:{metadata_port}/metadata",
            ),
            master_server_address=os.getenv(
                "MOONCAKE_MASTER_SERVER", f"{master_host}:{master_port}"
            ),
            global_segment_size=int(
                os.getenv("MOONCAKE_GLOBAL_SEGMENT_SIZE", str(4 * 1024 * 1024 * 1024))
            ),
            local_buffer_size=int(os.getenv("MOONCAKE_LOCAL_BUFFER_SIZE", str(512 * 1024 * 1024))),
            host_buffer_size=host_buffer_size,
            num_aux_layers=num_aux_layers,
            async_put_pool_size=async_put_pool_size,
            protocol=os.getenv("MOONCAKE_PROTOCOL", "tcp"),
            device_name=os.getenv("MOONCAKE_DEVICE_NAME", ""),
            enable_gpu_direct=os.getenv("MOONCAKE_ENABLE_GPU_DIRECT", "0") == "1",
            store_full_wait_seconds=store_full_wait_seconds,
            store_full_log_interval_seconds=store_full_log_interval_seconds,
            store_full_max_wait_seconds=store_full_max_wait_seconds,
            get_retry_wait_seconds=get_retry_wait_seconds,
            get_retry_log_interval_seconds=get_retry_log_interval_seconds,
            get_retry_max_wait_seconds=get_retry_max_wait_seconds,
            enable_hard_pin=os.getenv("MOONCAKE_ENABLE_HARD_PIN", "0") == "1",
        )

    # 兼容纯端口和容器注入的 URL/host:port，提取端口部分供组装服务地址。
    # 供 from_env 兼容容器服务变量：tcp://host:50051 提取 50051，纯 50051 原样返回。
    # 这不是完整地址校验器；非法 URL 端口仍可能由 urlparse.port 抛错，返回值也仍是字符串。
    @staticmethod
    def _env_port(name: str, default: str) -> str:
        value = os.getenv(name, default)
        parsed = urlparse(value)
        if parsed.scheme and parsed.port is not None:
            return str(parsed.port)
        return value.rsplit(":", 1)[-1] if ":" in value else value

    # 根据 master 主机和两类端口组装 RPC 与 HTTP metadata 地址，其余参数交给构造器。
    # 便捷构造器只合成两个服务端点，仍由 __post_init__ 计算容量；它不会启动 master。
    # local_hostname 如需跨节点通信应通过 kwargs 明确提供，不能把 master_host 当成本机地址。
    @classmethod
    def from_master_address(
        cls,
        master_host: str,
        master_port: int = 50051,
        metadata_port: int = 8090,
        **kwargs,
    ) -> "MooncakeConfig":
        """
        Create config from master address.

        Assumes the master is running with built-in HTTP metadata server enabled.
        """
        return cls(
            metadata_server=f"http://{master_host}:{metadata_port}/metadata",
            master_server_address=f"{master_host}:{master_port}",
            **kwargs,
        )

    # 先匹配较长后缀，再匹配较短后缀，避免 4GB 被误当成以 B 结尾的裸数字。
    # 例如 1.5GB → 1.5×1024³ 字节；无后缀字符串按整数字节解析。
    # 供 __post_init__ 处理容量字段；带单位允许小数并 int 截断，无单位只接受整数字符串。
    # 不检查正值，也不接受 GiB 拼写；例如 1.5KB 得 1536，最终是否够用还取决于 store 的实际载荷。
    @staticmethod
    def parse_size(size_str: str) -> int:
        """Parse size string like '4GB', '512MB', or '4G' to bytes."""
        size_str = size_str.upper().strip()
        # Ordered by suffix length (longest first) to avoid "4GB" matching "B".
        multipliers = [
            ("TB", 1024 * 1024 * 1024 * 1024),
            ("GB", 1024 * 1024 * 1024),
            ("MB", 1024 * 1024),
            ("KB", 1024),
            ("T", 1024 * 1024 * 1024 * 1024),
            ("G", 1024 * 1024 * 1024),
            ("M", 1024 * 1024),
            ("K", 1024),
            ("B", 1),
        ]
        for suffix, multiplier in multipliers:
            if size_str.endswith(suffix):
                return int(float(size_str[: -len(suffix)]) * multiplier)
        return int(size_str)
