# 容器版本与构建说明

这里的镜像为教师推理、Mooncake 传输与 PyTorch 草稿训练准备依赖。Dockerfile
描述构建期动作，训练进程、Ray actor 和模型权重加载发生在运行时。所有五份
Dockerfile 都只有一个 `FROM`；`AS sglang`、`AS trtllm` 只是阶段名称，没有后续
`COPY --from`，不能据此称为多阶段构建。

完整的构建、测试、发布关系见[工程链路导读](../docs/reading-guide/zh/engineering-walkthrough.md)。

## 文件与兼容边界

| 文件 | 基础环境与本仓库增量 | 需要注意的边界 |
| --- | --- | --- |
| [SGLang Dockerfile](sglang/v0.5.14/Dockerfile) | `v0.5.14-cu130`，`git apply --3way` 后 editable 安装 SGLang；再安装 TorchSpec `[fa]` | 最后替换 CUDA 13 Mooncake `0.3.11.post1`；导入检查只确认补丁接口存在 |
| [TensorRT-LLM Dockerfile](trtllm/v1.3.0rc18/Dockerfile) | `1.3.0rc18`，对已安装 `dist-packages` 应用补丁，再安装 TorchSpec `[fa]` | 不在构建时 import TensorRT-LLM 定位目录，因为 import 会依赖 `libcuda.so.1`；Mooncake 也替换为 CUDA 13 变体 |
| [vLLM release Dockerfile](vllm/v0.22.1/Dockerfile) | tag 加 digest 固定基础镜像，对安装包应用 glob 补丁，安装 `[fa]` | 文件刻意保留基础镜像自带的 Mooncake；不能把其他镜像的 reinstall 策略机械搬来 |
| [vLLM 7794 nightly Dockerfile](vllm/nightly-7794b1e08bf505ff28664515ffaaeeec955ab796/Dockerfile) | nightly tag，按 `series` 顺序补丁，安装 TorchSpec 核心包 | 不安装 `[fa]`，避免与基础栈的 Cutlass/TVM FFI 依赖冲突；保留基础 Mooncake |
| [vLLM e9d1398 nightly Dockerfile](vllm/nightly-e9d1398d9edfd90fcc1cf783805240e3effec013/Dockerfile) | tag 加 digest，V2 runner，`series`、`--fuzz=0` 补丁与指定文件 `compileall` | 不装 `[fa]`；最后装 CUDA 13 Mooncake `0.3.12.post1` 并用 `ldd` 检查 `libcudart.so.13` |
| [justfile](justfile) | 选择 Dockerfile、组成标签、构建或发布 | 默认 backend 是 SGLang；默认仓库与 GitHub release 工作流覆盖的仓库不同 |
| [version.txt](version.txt) | 镜像默认版本 `0.1.0` | 是纯文本标签输入，不是后端版本，也不自动跟随 GitHub release |
| [SGLANG_COMMIT](sglang/v0.5.14/SGLANG_COMMIT) | 记录 `49e384ce9d304648e9959666ecb8ce8cd98d0deb` | 本地 `tools/sglang_lib.sh` 会读取它供安装/补丁脚本使用；当前 Dockerfile 不读取或 checkout 它，基础内容来自 `SGLANG_IMAGE` |

两个版本文件供工具或人工按原格式读取，中文解释放在本页，不往纯文本里追加 `#`。
根目录的 [version.txt](../version.txt) 则由 [pyproject.toml](../pyproject.toml) 读取，
控制 Python 包版本，与这里的镜像标签输入分别维护。

## 构建入口与路径

从仓库根进入 `docker` 后执行以下命令会真实构建镜像；这些是使用示例，文档校验不会执行：

```bash
cd docker
BACKEND=vllm VLLM_VERSION=v0.22.1 just build
```

`just` 在 `docker` 目录读取配方，配方内的 `cd ..` 回到仓库根，再执行
`docker build -f docker/vllm/v0.22.1/Dockerfile . ...`。最后的 `.` 是构建上下文，
因此 `COPY patches/...` 与 `COPY . /root/torchspec` 都相对仓库根，而非 Dockerfile
所在目录。进入某个版本目录直接执行同样的配方，不是这里约定的入口。

标签组成是 `IMAGE_REPO:VERSION${ARG_TAG_POSTFIX}`。`VERSION` 优先使用环境变量
`IMAGE_TAG`，为空则读取 `docker/version.txt`。切换 `BACKEND` 不自动改变标签，
共存镜像要显式设置 `IMAGE_TAG` 或后缀。例如新 nightly 可选：

```bash
BACKEND=vllm \
VLLM_VERSION=nightly-e9d1398d9edfd90fcc1cf783805240e3effec013 \
ARG_TAG_POSTFIX=-vllm-pp just build
```

以上命令仍假定当前目录是 `docker`。`build` 只构建；`release-primary` 调用
`_release-raw`，构建后推送。当后缀为空且没有显式 `IMAGE_TAG` 时，它还更新
`latest`。GitHub release 工作流使用 `just build` 加独立 `docker push`，并未调用
该更新 `latest` 的配方。配方里的旧 nightly 示例仍指向 7794 版本；这与自动化
nightly 发布工作流选择 e9d1398 是两个可选入口，并非同一个默认值。

## 补丁与构建验证的含义

SGLang 对源码 checkout 使用 `git apply --3way`；其他镜像对已经安装的包用
`patch -p1`。`-p1` 去掉补丁路径的第一层，使补丁中的 `a/vllm/...` 等路径落到
当前 `dist-packages`。这要求基础版本及目录布局与补丁上下文匹配。

两个 nightly 的 [7794 series](../patches/vllm/nightly-7794b1e08bf505ff28664515ffaaeeec955ab796/series)
和 [e9d1398 series](../patches/vllm/nightly-e9d1398d9edfd90fcc1cf783805240e3effec013/series)
明确列出顺序。后者先补齐模型侧逐 PP stage 的辅助隐藏状态返回，再补 V2 runner
聚合与发布链。`--forward --batch --fuzz=0` 使不适用的补丁快速失败，而不是交互等待
或放宽上下文匹配。随后 `compileall` 检查指定 Python 文件的编译，不运行教师前向。

Docker build 成功只说明镜像层中的命令成功。它不证明 GPU 驱动可见、模型下载成功、
Mooncake 网络可达、PP 导出的隐藏状态正确或草稿模型收敛。基础镜像 digest 固定的是
基础内容；`pip install` 的未锁定依赖、apt 仓库与所用源码仍是影响最终构建的输入。
