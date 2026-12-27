"""Fast CPU tests for the TP/PP Eagle3 convergence comparator."""

import importlib.util
import unittest
from pathlib import Path

_MODULE_PATH = Path(__file__).parents[1] / "tools" / "ci" / "compare_eagle3_convergence.py"
_SPEC = importlib.util.spec_from_file_location("compare_eagle3_convergence", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


# 直接从文件加载 CI 比较器，把预先写好的 step/loss 行当成两套并行拓扑的训练结果。CPU 测试只检查比较逻辑。
class TestCompareTrajectories(unittest.TestCase):
    # 向真实 CI 比较器传两步轻微偏差的 CPU 字典；除容差通过外，还核对 worst 相对差选中第一步。
    def test_matching_trajectories_pass(self):
        # 前两条轨迹的绝对差分别为 0.05 与 0.02，第一步的相对差 0.05 / 10.05 略大。
        # 分母取该步两边损失的较大值，另行校验 worst 字段可发现结果虽然通过但选错了步。
        result = _MODULE.compare_trajectories(
            [{"step": 1, "loss": 10.0}, {"step": 2, "loss": 5.0}],
            [{"step": 1, "loss": 10.05}, {"step": 2, "loss": 5.02}],
        )
        self.assertAlmostEqual(result["worst"]["relative_diff"], 0.05 / 10.05, places=6)

    # 同一步的损失从 10 变成 12，超过比较器容差，应明确报告收敛轨迹分歧。
    # 固定同一步 10 对 12，要求 compare_trajectories 抛带 diverged 的 ValueError；没有实际训练或日志解析。
    def test_divergent_trajectory_fails(self):
        with self.assertRaisesRegex(ValueError, "diverged"):
            _MODULE.compare_trajectories(
                [{"step": 1, "loss": 10.0}],
                [{"step": 1, "loss": 12.0}],
            )


if __name__ == "__main__":
    unittest.main()
