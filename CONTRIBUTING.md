# Contributing to TorchSpec

Thank you for your interest in contributing to TorchSpec! This guide will help you get started.

## Development Setup

1. Clone the repository and create the conda environment:

```bash
git clone https://github.com/lightseekorg/TorchSpec.git
cd TorchSpec
./tools/build_conda.sh
micromamba activate torchspec
```

Or install into your current environment:

```bash
./tools/build_conda.sh current
```

2. Install the dev dependencies:

```bash
pip install -e ".[dev]"
```

3. (Optional) Install Flash Attention for full feature support:

```bash
pip install -e ".[fa]"
```

## Code Style

We use [Ruff](https://docs.astral.sh/ruff/) for linting and formatting. Pre-commit hooks enforce this automatically:

```bash
pre-commit install
```

Key style rules:
- Line length: 100 characters
- Package metadata: Python 3.11+; the environment builder defaults to 3.12, and some optional backends require 3.12. Ruff targets Python 3.11 syntax.
- Absolute imports only (no relative imports)
- Imports sorted with `isort` (via Ruff)

Run the complete repository checks before committing:

```bash
pre-commit run --all-files
```

For focused lint/format diagnostics:

```bash
ruff check .
ruff format --check .
```

## 中文开发阅读入口

先读[工程环境与 CI](docs/reading-guide/zh/engineering-walkthrough.md)，区分包元数据、开发环境与已打补丁的后端镜像。`pip install -e ".[dev]"` 安装本包、基础运行依赖与 dev 额外依赖，不能替代 CUDA、特定推理后端或模型权重。运行前按[模型测试](docs/reading-guide/zh/model-tests-walkthrough.md)和[系统测试](docs/reading-guide/zh/system-tests-walkthrough.md)确认各用例的设备与服务要求。

## Running Tests

Invoke pytest over the tests directory (this does not automatically launch standalone integration scripts with only a `main()` entry point):

```bash
./tools/run_all_tests.sh
```

Or run individual tests with pytest:

```bash
pytest tests/test_eagle3_loss.py -v
```

## Pull Requests

1. Fork the repository and create a feature branch from `main`.
2. Make your changes and ensure all tests pass.
3. Run `pre-commit run --all-files` before committing and include any formatter changes.
4. Write a clear PR description explaining what changed and why.
5. Link any related issues.

## Reporting Issues

When filing a bug report, please include:
- Python version and OS
- GPU type and driver version
- Steps to reproduce the issue
- Full error traceback
