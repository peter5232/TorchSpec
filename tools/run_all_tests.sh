#!/bin/bash
# 切换到仓库根目录后把额外参数原样交给 pytest；不是自动选择 CPU 可运行测试。
# tests 中部分文件需要 CUDA、权重、补丁引擎或分布式环境，全量收集/执行可能因依赖而失败。
# Run all tests in the tests/ directory.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

pytest tests/ "$@"
