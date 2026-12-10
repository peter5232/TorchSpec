# 中文导读：基于 SGLang CUDA 13 镜像补齐教师 hidden-state 导出；AS 名称只是当前单阶段的别名。
ARG SGLANG_IMAGE=lmsysorg/sglang:v0.5.14-cu130
FROM ${SGLANG_IMAGE} AS sglang

WORKDIR /root/

# 版本匹配的补丁应用到镜像内 SGLang 源码，再重新 editable 安装；SGLANG_COMMIT 只作旁注基线记录。
COPY patches/sglang/v0.5.14/sglang.patch /sgl-workspace/
RUN cd /sgl-workspace/sglang && \
    git apply --3way /sgl-workspace/sglang.patch && \
    rm /sgl-workspace/sglang.patch && \
    cd python && pip install -e .

# 把仓库源码放入镜像后 editable 安装；训练入口仍需运行时显式启动，本文件没有新增启动命令。
COPY . /root/torchspec
RUN cd /root/torchspec && pip install --no-cache-dir -e ".[fa]"

# TorchSpec's dependency pulls the generic CUDA 12 Mooncake wheel. Replace it
# with the CUDA 13 wheel that matches this image family.
# 项目公共依赖可能带入 CUDA 12 wheel，最后替换为此镜像需要的 CUDA 13 Mooncake。
RUN pip uninstall -y mooncake-transfer-engine || true && \
    pip install --no-cache-dir --no-deps --force-reinstall \
        mooncake-transfer-engine-cuda13==0.3.11.post1

# 修整 Mooncake 可执行文件权限，并避免运行时 cli 重做 chmod；固定路径依赖基础镜像布局。
RUN chmod 755 /usr/local/lib/python3.12/dist-packages/mooncake/mooncake_master || true
RUN if [ -f /usr/local/lib/python3.12/dist-packages/mooncake/cli.py ]; then \
      sed -i 's/os.chmod(bin_path, 0o755)/pass/' /usr/local/lib/python3.12/dist-packages/mooncake/cli.py; \
    fi

# 构建期检查补丁导入及参数是否存在；不启动 GPU 推理，也不证明导出张量数值正确。
RUN python3 -c "from sglang.srt.server_args import ServerArgs; from sglang.srt.speculative.spec_training_info import SpecTrainingInfo; assert 'enable_spec_training_mooncake' in ServerArgs.__dataclass_fields__; assert 'enable_aux_hidden_states' in ServerArgs.__dataclass_fields__"

WORKDIR /root/torchspec
