#!/bin/bash
# 把已固定版本的 SGLang 源码恢复到基线，再应用 TorchSpec 的采集补丁；不是只读验证命令。
# 执行会丢弃该外部 checkout 的已跟踪修改，并删除未跟踪文件；不会为旧修改建立备份。
# 路径来自 sglang_lib.sh；用 SGLANG_FOLDER_NAME 指定其他 checkout，不读取位置参数。

# Apply the TorchSpec sglang patch onto a local sglang checkout.
#
# Usage:
#   SGLANG_FOLDER_NAME=/path/to/sglang ./tools/apply_sglang_patch.sh
#
# Please note that this will overwrite all local changes and delete untracked files.

set -e

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

# shellcheck source=tools/sglang_lib.sh
source "$SCRIPT_DIR/sglang_lib.sh"


if [ ! -d "$SGLANG_PATH" ]; then
    echo "Error: $SGLANG_PATH directory not found"
    exit 1
fi

cd "$SGLANG_PATH"

if ! git rev-parse --git-dir > /dev/null 2>&1; then
    echo "Error: $SGLANG_PATH is not a git repository"
    exit 1
fi

if ! git rev-parse "$SGLANG_COMMIT" > /dev/null 2>&1; then
    echo "Error: Commit $SGLANG_COMMIT not found in $SGLANG_PATH repository"
    exit 1
fi

echo "Resetting to base commit $SGLANG_COMMIT..."
# 先恢复tracked文件，再clean未跟踪内容，最后apply；apply失败也不会恢复清理前的工作区。
git reset --hard "$SGLANG_COMMIT"
git clean -fd

echo ""
echo "Applying patch..."
git apply "$SGLANG_PATCH_FILE"

echo ""
echo "✓ Patch applied successfully."
echo ""
echo "Files modified:"
git status --short
