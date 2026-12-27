#!/usr/bin/env python3
# 比较全位置 TTT attention 与锚点 attention 的 mask/计算成本，使用随机 CUDA 张量。
# 只测 attention 前向及 mask 构造，不测模型投影、反向或优化器；默认每策略单独子进程隔离编译状态。

"""Compare masking strategies for anchored Eagle3 attention.

    python tools/bench_anchored_attention.py --seq 384 4096 16384 --anchors 128 256

Anchored attention is small (Q = num_anchors), so the usual block-sparse machinery can cost
more than the density it removes. This measures that trade-off directly.
"""

import argparse
import subprocess
import sys
import time

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask

from torchspec.models.anchored_eagle3 import anchored_bool_mask
from torchspec.models.ops.flex_attention import (
    compile_friendly_create_block_mask,
    compile_friendly_flex_attention,
)

_compiled_create_block_mask = None


# 懒创建并缓存 dynamic=True 的 block-mask 编译器；当前主测量路径直接使用导入的 compile_friendly 包装。
# 本地提供懒编译构造器缓存；当前_step实际调用生产compile_friendly_create_block_mask，并未调用这个helper。
# 缓存函数对象只避免重复创建wrapper，不保证新形状不会触发新编译。
def _compiled_builder():
    global _compiled_create_block_mask
    if _compiled_create_block_mask is None:
        _compiled_create_block_mask = torch.compile(create_block_mask, dynamic=True)
    return _compiled_create_block_mask


DEPTHS, HEADS, KV_HEADS, HEAD_DIM = 7, 32, 8, 128  # DEPTHS overridden by --depths
QK_DIM, V_DIM = HEAD_DIM, HEAD_DIM  # MLA splits these: 192 for Q/K, 128 for V
B16 = torch.bfloat16


# 把锚点与 keep 捕获进闭包，生成供 FlexAttention 使用的逐位置可见性谓词。
# _step为本次anchors创建闭包交给Flex BlockMask；捕获原文本位置而非按查询槽号当位置。
def _mask_mod(anchors, keep, ctx_len, num_anchors):
    """BlockMask form of the anchored predicate, for the flex comparison only.

    The shipped model uses anchored_bool_mask; this exists so the benchmark can measure what
    the BlockMask path would cost.
    """

    # 上下文只看锚点及其之前，追加链只看属于同一锚点的列，再与有效锚点 mask 相交。
    # create_block_mask以张量索引调用这个谓词；例如ctx_len=8,N=2,q=1,anchor=4，可见上下文0..4及后缀9、11等同槽键。
    # keep=False屏蔽整个查询；h未参与条件，因此各attention头共享同一可见性。
    def mask_mod(b, h, q_idx, kv_idx):
        anchor = anchors[b, q_idx]
        context = (kv_idx < ctx_len) & (kv_idx <= anchor)
        chain = (kv_idx >= ctx_len) & (((kv_idx - ctx_len) % num_anchors) == q_idx)
        return (context | chain) & keep[b, q_idx]

    return mask_mod


# 每个展开深度调用一次 attention；SDPA 路径用布尔矩阵，Flex 路径把同一可见性转成 BlockMask。
# measure的run闭包每层调用；遍历预先构造的不同展开深度KV，分别测稠密bool mask或BlockMask加attention。
# 输出没有参与loss/backward，不能把这里的耗时当完整draft训练步；GQA让多Q头共享较少KV头。
def _step(kind, anchors, keep, seq, num_anchors, query, cache, device):
    """One TTT unroll: an attention call per depth over a KV cache that grows by num_anchors."""
    mask_mod = _mask_mod(anchors, keep, seq, num_anchors)
    for key, value in cache:
        kv_len = key.shape[2]
        if kind == "sdpa":
            mask = anchored_bool_mask(anchors, keep, seq, num_anchors, kv_len)
            F.scaled_dot_product_attention(query, key, value, attn_mask=mask, enable_gqa=True)
        else:
            block = compile_friendly_create_block_mask(mask_mod, 1, 1, num_anchors, kv_len, device)
            compile_friendly_flex_attention(
                query=query, key=key, value=value, block_mask=block, enable_gqa=True
            )


# 所有 S 个位置都是 query，按深度扩大 KV，并用 EAGLE3 block mask 表达历史展开位置。
# measure把它作为全序列TTT基线，也用于多层锚点模式的额外上下文工作；depth是展开轮数，不是Transformer层号。
# 每轮用key真实长度建eagle3_block_mask，Q始终长seq；没有锚点抽样带来的查询缩减。
def _dense_step(seq, query, cache, device):
    """Dense TTT attention: every position is a query, KV grows by seq each depth."""
    from torchspec.models.ops.flex_attention import eagle3_block_mask

    for depth, (key, value) in enumerate(cache):
        block = eagle3_block_mask(
            Q_LEN=seq, KV_LEN=key.shape[2], B=1, H=1, device=device, lck=depth
        )
        compile_friendly_flex_attention(
            query=query, key=key, value=value, block_mask=block, enable_gqa=True
        )


# 创建给定长度和头维度的随机 Q/K/V，预热后同步计时多次前向；返回平均毫秒及 allocated 峰值十进制 GB。
# main子进程为一种策略调用；先分配随机Q/K/V，再warmup，计时区只包含run重复执行与其mask构造。
# 峰值统计重置并不释放预分配cache，因此返回峰值包含仍存活输入；除1e9为十进制GB，与其他脚本GiB不同。
def measure(kind, seq, num_anchors, device, reps, warmup, layers=1):
    # 全位置路径 Q=[1,heads,S,D]，每深度 KV 增长 S；锚点路径 Q 长度为 A，KV 每步只增长 A。
    if kind == "dense-ttt":
        query = torch.randn(1, HEADS, seq, QK_DIM, device=device, dtype=torch.bfloat16)
        cache = [
            (
                torch.randn(1, KV_HEADS, seq * (d + 1), QK_DIM, device=device, dtype=B16),
                torch.randn(1, KV_HEADS, seq * (d + 1), V_DIM, device=device, dtype=B16),
            )
            for d in range(DEPTHS)
        ]
        run = lambda: [_dense_step(seq, query, cache, device) for _ in range(layers)]  # noqa: E731
    else:
        anchors = torch.sort(torch.randperm(seq - DEPTHS, device=device)[:num_anchors]).values
        anchors = anchors.unsqueeze(0)
        keep = torch.ones(1, num_anchors, dtype=torch.bool, device=device)
        query = torch.randn(1, HEADS, num_anchors, QK_DIM, device=device, dtype=torch.bfloat16)
        cache = [
            (
                torch.randn(1, KV_HEADS, seq + d * num_anchors, QK_DIM, device=device, dtype=B16),
                torch.randn(1, KV_HEADS, seq + d * num_anchors, V_DIM, device=device, dtype=B16),
            )
            for d in range(DEPTHS)
        ]
        args = (anchors, keep, seq, num_anchors, query, cache, device)
        # With more than one layer the depth-0 context K/V are no longer pointwise: layer L
        # needs layer L-1 outputs at every position, so depth 0 becomes a dense pass per layer.
        dense_q = torch.randn(1, HEADS, seq, QK_DIM, device=device, dtype=torch.bfloat16)
        dense_kv = cache[0]

        # 重复指定层数的锚点展开；多层时先加入稠密上下文计算，以反映后层需要前层全位置输出的额外工作。
        # 闭包复用已分配的随机张量；layers>1时每层先加一次dense上下文计算，再做所有锚点展开，仅模拟计算组合。
        # 它不把上一层输出传入下一层，不是一个可训练的真实多层模型forward。
        def run():
            for _ in range(layers):
                if layers > 1:
                    _dense_step(seq, dense_q, [dense_kv], device)
                _step(kind, *args)

    # 先触发编译及首次分配，稳定后再计时；峰值包含已有 Q/K/V，不能解读为单次调用新增内存。
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    # 使用整段重复调用的墙钟平均值，前后同步 GPU；没有 backward，因此不能直接推断训练总加速比。
    start = time.perf_counter()
    for _ in range(reps):
        run()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / reps * 1000
    return elapsed, torch.cuda.max_memory_allocated() / 1e9


KINDS = ["dense-ttt", "sdpa", "flex+blockmask"]


# 解析序列、锚点、深度与 MLA 维度；单策略直接跑，默认逐策略开子进程再收集 RESULT 行比较。
# 父进程为各策略启动独立Python子进程，降低编译缓存互相预热的影响；子进程输出RESULT行再汇总。
# 当前subprocess没有check=True，也不把stderr错误上抛；失败或非法anchors组合可能只表现为n/a，需查看子进程状态。
def main():
    global DEPTHS, KV_HEADS, QK_DIM, V_DIM
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, nargs="+", default=[384, 4096, 16384])
    parser.add_argument("--anchors", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--depths", type=int, default=7, help="ttt_length")
    parser.add_argument("--layers", type=int, default=1, help="draft decoder layers")
    parser.add_argument(
        "--mla",
        action="store_true",
        help="MLA head shape: keys carry qk_nope+qk_rope (192) and values v_head_dim "
        "(128), across all heads rather than a smaller KV group",
    )
    parser.add_argument(
        "--kinds", nargs="+", default=KINDS, choices=KINDS, help="strategies to measure"
    )
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument(
        "--kind",
        choices=KINDS,
        help="Measure one strategy and print 'seq anchors kind ms'. Without it, each strategy "
        "is measured in its own subprocess: compiling one warms inductor state the others "
        "would otherwise inherit, which silently equalises them.",
    )
    args = parser.parse_args()
    if args.mla:
        KV_HEADS, QK_DIM, V_DIM = HEADS, 192, 128
    DEPTHS = args.depths

    if args.kind:
        for seq in args.seq:
            for num_anchors in args.anchors:
                if num_anchors > seq - DEPTHS:
                    continue
                ms, peak = measure(
                    args.kind, seq, num_anchors, "cuda", args.reps, args.warmup, args.layers
                )
                print(f"RESULT {seq} {num_anchors} {args.kind} {ms:.3f} {peak:.3f}")
        return

    # 每策略单独 Python 进程，避免前一策略预热编译器内部状态而让后一策略获得不对称优势。
    results = {}
    for kind in args.kinds:
        out = subprocess.run(
            [
                sys.executable,
                __file__,
                "--kind",
                kind,
                "--depths",
                str(args.depths),
                "--layers",
                str(args.layers),
                "--reps",
                str(args.reps),
                "--warmup",
                str(args.warmup),
                "--seq",
                *map(str, args.seq),
                "--anchors",
                *map(str, args.anchors),
                *(["--mla"] if args.mla else []),
            ],
            capture_output=True,
            text=True,
        )
        # 只解析 RESULT 行；子进程没有输出结果时表中会是 n/a，需要另查失败原因，不表示该策略速度为零。
        for line in out.stdout.splitlines():
            if line.startswith("RESULT"):
                _, seq, anch, k, ms, peak = line.split()
                results[(int(seq), int(anch), k)] = (float(ms), float(peak))

    header = f"{'seq':>7} {'anch':>5}  " + "".join(f"{k:>26}" for k in args.kinds)
    print(header)
    print(f"{'':>7} {'':>5}  " + "".join(f"{'ms / peak GB':>26}" for _ in args.kinds))
    for seq in args.seq:
        for num_anchors in args.anchors:
            row = {k: results.get((seq, num_anchors, k)) for k in args.kinds}
            if not any(row.values()):
                continue
            cells = "".join(
                f"{v[0]:>14.2f} /{v[1]:>8.2f}" if v else f"{'n/a':>26}" for v in row.values()
            )
            print(f"{seq:>7} {num_anchors:>5}  {cells}")


if __name__ == "__main__":
    main()
