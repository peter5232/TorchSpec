# 中文导读：单阶段扩展 vLLM 教师镜像；各版本补丁与依赖策略不同，详见 docker/README.zh.md。
FROM vllm/vllm-openai:v0.22.1@sha256:953d3a06d5e64ab582985cd7401289d3abf2a2c14ef2158e9a84313daeec77d7

WORKDIR /root/

RUN apt-get update && \
    apt-get install -y --no-install-recommends nvtop rsync dnsutils && \
    rm -rf /var/lib/apt/lists/*

# 基础镜像以 digest 固定，补丁按 glob 顺序应用到已安装 vLLM；并非从源码重新编译整个 vLLM。
COPY patches/vllm/v0.22.1/*.patch /tmp/patches/
RUN cd /usr/local/lib/python3.12/dist-packages && \
    for p in /tmp/patches/*.patch; do patch -p1 < "$p"; done && \
    rm -rf /tmp/patches

# NOTE: the base image ships its own CUDA-13-linked mooncake-transfer-engine
# (0.3.10.post2), which satisfies torchspec's >=0.3.10.post1 floor. Do NOT
# upgrade or reinstall mooncake from PyPI here: the generic wheel links
# libcudart.so.12 (broken on this CUDA 13 image) and the cuda13 variant's
# aarch64 wheel needs glibc >= 2.39 (this image is Ubuntu 22.04 / 2.35).
# 把仓库源码放入镜像后 editable 安装；训练入口仍需运行时显式启动，本文件没有新增启动命令。
COPY . /root/torchspec
RUN cd /root/torchspec && pip install --no-cache-dir -e ".[fa]"

WORKDIR /root/torchspec
