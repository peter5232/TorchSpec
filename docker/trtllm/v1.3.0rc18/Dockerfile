# 中文导读：基于 TensorRT-LLM release 镜像修补已安装包；当前只有一个 FROM，非多阶段构建。
ARG TRTLLM_IMAGE=nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc18
FROM ${TRTLLM_IMAGE} AS trtllm

WORKDIR /root/

RUN apt-get update && \
    apt-get install -y --no-install-recommends nvtop rsync dnsutils && \
    rm -rf /var/lib/apt/lists/*

# Patch the installed tensorrt_llm (dist-packages) for Mooncake hidden-state
# capture. Don't import tensorrt_llm at build time to locate it — its __init__
# loads libcuda.so.1, absent until container runtime; patch the path directly.
# 在 dist-packages 上按 glob 顺序 patch；构建期不能通过 import 定位包，因为它会加载 GPU 驱动库。
COPY patches/trtllm/v1.3.0rc18/*.patch /tmp/patches/
RUN cd /usr/local/lib/python3.12/dist-packages && \
    for p in /tmp/patches/*.patch; do patch -p1 < "$p"; done && \
    rm -rf /tmp/patches

# 把仓库源码放入镜像后 editable 安装；训练入口仍需运行时显式启动，本文件没有新增启动命令。
COPY . /root/torchspec
RUN cd /root/torchspec && pip install --no-cache-dir -e ".[fa]"

# 安装 TorchSpec 后将传输引擎替换为 CUDA 13 变体，避免公共依赖 wheel 与镜像运行库不匹配。
RUN pip uninstall -y mooncake-transfer-engine || true && \
    pip install --no-cache-dir --no-deps --force-reinstall \
        mooncake-transfer-engine-cuda13==0.3.11.post1

# 镜像中提前处理 Mooncake 二进制权限；这两步不是启动 Mooncake 服务。
RUN chmod 755 /usr/local/lib/python3.12/dist-packages/mooncake/mooncake_master || true
RUN if [ -f /usr/local/lib/python3.12/dist-packages/mooncake/cli.py ]; then \
      sed -i 's/os.chmod(bin_path, 0o755)/pass/' /usr/local/lib/python3.12/dist-packages/mooncake/cli.py; \
    fi

WORKDIR /root/torchspec
