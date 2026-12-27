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

# 运行环境辅助：节点地址、端口探测、GPU 可见性映射及默认 teacher 辅助层选择。

import os
import socket
from typing import List

import ray
from transformers import AutoConfig


# 调用 Ray 的当前节点地址解析，并去掉 IPv6 地址的方括号后返回字符串。
# RayActor.get_node_ip及文件日志调用此函数；返回的是当前进程所在节点的网络地址，而非driver或teacher固定地址。
# 去方括号只统一地址表示，不验证其他节点能否路由到它，连接失败仍由使用该地址的下游处理。
def get_current_node_ip():
    address = ray._private.services.get_node_ip_address()
    # strip ipv6 address
    address = address.strip("[]")
    return address


# 尝试 bind/listen 检查 IPv4 TCP 端口，离开 with 即关闭 socket；不负责长期预留端口。
# get_free_port为每个候选端口调用；SO_REUSEADDR帮助重用已关闭连接的地址，但不形成跨进程锁。
# OSError覆盖占用/权限等bind失败，OverflowError覆盖端口越界；当前函数把二者统一视为不可用。
def _is_port_available(port):
    """Return whether a port is available."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("", port))
            s.listen(1)
            return True
        except OSError:
            return False
        except OverflowError:
            return False


# 从起点线性扫描，寻找 consecutive 个连续可绑定端口；探测后仍可能被其他进程抢占。
# RayActor.find_free_port把结果用于分布式rendezvous或后端端口配置，consecutive用于成组分配。
# 例如10000空闲但10001占用、请求2个，不能返回10000；while继续检查完整连续区间。探测释放后存在竞争窗口。
def get_free_port(start_port=10000, consecutive=1):
    # find the port where port, port + 1, port + 2, ... port + consecutive - 1 are all available
    port = start_port
    while not all(_is_port_available(port + i) for i in range(consecutive)):
        port += 1
    return port


# 将物理 GPU 编号按 CUDA_VISIBLE_DEVICES 映射成进程局部索引，也接受已局部化编号。
# 例如可见列表 4,5,6,7 中物理 6 映射为 2；不在任一合法范围则报错。
# RayActor的设备映射入口复用它，再交给torch.cuda.set_device等局部设备API。
# 优先按物理ID匹配列表，再接受局部范围：可见[1,3]时传1会得到0，不能自行假定传入1一定表示第二张局部卡。
def _to_local_gpu_id(physical_gpu_id: int) -> int:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not cvd:
        return physical_gpu_id  # no remapping
    # CUDA_VISIBLE_DEVICES can be like "4,5,6,7"
    visible = [int(x) for x in cvd.split(",") if x.strip() != ""]
    # In a remapped process, valid torch device indices are 0..len(visible)-1
    if physical_gpu_id in visible:
        return visible.index(physical_gpu_id)
    # If we're already getting local IDs, allow them
    if 0 <= physical_gpu_id < len(visible):
        return physical_gpu_id
    raise RuntimeError(
        f"GPU id {physical_gpu_id} is not valid under CUDA_VISIBLE_DEVICES={cvd}. "
        f"Expected one of {visible} (physical) or 0..{len(visible) - 1} (local)."
    )


# 读取 teacher 配置的文本层数 L，返回 [1,L//2-1,L-4] 三个默认辅助层索引。
# SGLang/vLLM/TRT适配器未显式给辅助层时用它；这里只读取AutoConfig，不跑模型forward。
# 例如36层得到[1,17,32]；vLLM之后可能再加1转成捕获槽，不能在这里提前重复偏移。小层数合法性由后续路径决定。
def get_default_eagle3_aux_layer_ids(model_path: str) -> List[int]:
    """Get default auxiliary hidden state layer IDs for EAGLE3.

    Args:
        model_path: Path to the HuggingFace model checkpoint.

    Returns:
        List of 3 layer IDs: [1, num_layers // 2 - 1, num_layers - 4]
    """
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config = getattr(config, "text_config", config)
    num_layers = config.num_hidden_layers
    return [1, num_layers // 2 - 1, num_layers - 4]
