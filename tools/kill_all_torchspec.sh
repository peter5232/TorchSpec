#!/bin/bash
# 按命令行模式强制终止进程，不按某次训练作业 ID 精确清理，也不保证匹配所有新版 actor。
# 无参数也会杀匹配的 worker/master；非 rocm 且带任意参数时还会安装 lsof 并尝试杀全部 GPU 使用进程。
# kill -9 不执行 Python finally 或 checkpoint 保存；这是紧急人工工具，不是正常训练退出协议。

if [ "$1" = "rocm" ]; then
    echo "Running in ROCm mode"

    echo "Killing torchspec inference workers..."
    pgrep -f 'torchspec\.target\.remote_backend' | xargs -r kill -9
    echo "Killing mooncake master..."
    pgrep -f 'mooncake_master' | xargs -r kill -9

else
    nvidia-smi

    echo "Killing torchspec inference workers..."
    pgrep -f 'torchspec\.target\.remote_backend' | xargs -r kill -9
    echo "Killing mooncake master..."
    pgrep -f 'mooncake_master' | xargs -r kill -9

    if [ $# -gt 0 ]; then
        if command -v sudo >/dev/null 2>&1; then
            sudo apt-get update
            sudo apt-get install -y lsof
        else
            apt-get update
            apt-get install -y lsof
        fi
        kill -9 $(nvidia-smi | sed -n '/Processes:/,$p' | grep "   [0-9]" | awk '{print $5}') 2>/dev/null
        lsof /dev/nvidia* | awk '{print $2}' | xargs kill -9 2>/dev/null
    fi

    nvidia-smi
fi
