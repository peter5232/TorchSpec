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

# 纯容量辅助函数：把模型维度转成传输缓冲字节预算，供配置和错误信息使用。
# 预算基于辅助隐状态、token 和可选最后隐状态，不包含词表 logits 或任意额外张量。

from torchspec.utils.logging import logger


# 以 1024 为进位格式化字节数，负值保留原始 B 表示；只影响日志展示，不参与内存分配。
def _format_bytes(size: int) -> str:
    """Format bytes in a human-readable form."""
    # Eagle store 的同步写失败信息用此函数展示配置；例如 1536 显示 1.5KB，
    # 舍入只用于人读，不应把格式化结果转回来参与 offset 或网络长度计算。
    if size < 0:
        return f"{size}B"
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f}{unit}"
        value /= 1024


# 计算 B×S×(2KH+8+可选 2H)，乘安全余量后向上对齐 256 字节。
# 例如 B=1、S=4、H=8、K=3 且含最后隐状态，原始为 288 字节；余量 1.1 后对齐得到 512 字节。
def calculate_eagle3_buffer_size(
    max_seq_len: int,
    batch_size: int,
    hidden_dim: int,
    num_aux_layers: int = 3,
    include_last_hidden_states: bool = True,
    safety_margin: float = 1.1,
) -> int:
    """
    Calculate the required buffer size for receiving Eagle3 output tensors.

    Tensors actually transferred via Mooncake (without batch dim per sample):
    - hidden_states: (seq, hidden_dim * num_aux_layers), bfloat16
    - input_ids: (seq,), int64
    - last_hidden_states: (seq, hidden_dim), bfloat16 (optional)

    Note: target/logits are computed locally, not transferred.
    """
    # MooncakeConfig 用同一公式估算 host/gpu buffer；batch_size 表示同时打包的样本量，
    # 并非 host pool 块数。增加 pool_size 会额外成倍占用 pinned 内存，不包含在本返回值。
    bfloat16_size = 2
    int64_size = 8

    hidden_states_size = batch_size * max_seq_len * hidden_dim * num_aux_layers * bfloat16_size
    input_ids_size = batch_size * max_seq_len * int64_size

    total = hidden_states_size + input_ids_size

    if include_last_hidden_states:
        last_hidden_states_size = batch_size * max_seq_len * hidden_dim * bfloat16_size
        total += last_hidden_states_size

    total_with_margin = int(total * safety_margin)

    alignment = 256
    aligned_size = ((total_with_margin + alignment - 1) // alignment) * alignment

    logger.debug(
        "Calculated Eagle3 buffer size: %.1fMB (seq=%s, batch=%s, hidden=%s)",
        aligned_size / (1024**2),
        max_seq_len,
        batch_size,
        hidden_dim,
    )

    return aligned_size
