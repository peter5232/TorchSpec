#!/usr/bin/env python3
# 用合成输入测 EAGLE3 完整训练步的显存和时间，包含前向、反向、BF16 优化器更新。
# 它不运行 teacher 或远程传输，因此结果不能直接等同生产流水线吞吐；需要 CUDA 和所选 attention 后端。

"""Benchmark Eagle3 end-to-end training (forward + backward + optimizer step).

Measures:
  1. Memory efficiency: max sequence length via binary search
  2. Speed: full training step time at various sequence lengths

Gradient checkpointing is enabled by default. Use --no-grad-ckpt to disable.

Usage:
    python tools/benchmark_eagle3.py [--hidden-size 4096] [--vocab-size 151936]
"""

import argparse
import gc
import time
from typing import Tuple

import torch
from transformers.models.llama.configuration_llama import LlamaConfig

from torchspec.models.draft.llama3_eagle import LlamaForCausalLMEagle3
from torchspec.models.eagle3 import (
    Eagle3Model,
    compute_lazy_target_padded,
    compute_target_p_padded,
)
from torchspec.training.optimizer import BF16Optimizer


# ---------------------------------------------------------------------------
# Helpers (aligned with max_seq_search.py)
# ---------------------------------------------------------------------------
# 先同步 GPU，再收集 Python 垃圾和释放空闲缓存；仍被模型或优化器引用的显存不会被清除。
# 探测长度前后及模型销毁后调用；同步CUDA再GC/清缓存，使跨试验的可回收缓存尽量退出峰值背景。
def clear_memory():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


# 根据 H/V 构造随机 Llama draft 的维度配置，draft_vocab_size 等于完整词表，不加载预训练权重。
# main用尺寸参数合成LlamaConfig，make_eagle3_model随后读该配置；词表保持全量以减少裁剪变量。
# 这不是从真实teacher权重推导的结构，H/头数等需形成后端支持的几何才能测量。
def make_config(H, V, num_heads=32, num_kv_heads=8):
    config = LlamaConfig(
        hidden_size=H,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        intermediate_size=H * 4,
        max_position_embeddings=131072,
        vocab_size=V,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        rope_scaling=None,
        pretraining_tp=1,
        pad_token_id=0,
    )
    config.draft_vocab_size = V
    return config


# 实例化 BF16 draft、冻结 embedding，包装多步 EAGLE3 并启用训练模式；checkpointing 与 attention 后端由参数控制。
# memory/speed两条入口共同构造生产draft和Eagle3Model包装器，冻结embedding、设BF16训练模式。
# 随机初始化不检验已发布checkpoint兼容性；gradient_checkpointing影响激活保存与重算成本。
def make_eagle3_model(
    config,
    length=7,
    gradient_checkpointing=True,
    attention_backend="flex_attention",
    device="cuda",
):
    draft_model = LlamaForCausalLMEagle3(config, attention_backend=attention_backend)
    draft_model = draft_model.to(device=device, dtype=torch.bfloat16)
    draft_model.freeze_embedding()
    model = Eagle3Model(
        draft_model,
        length=length,
        attention_backend=attention_backend,
        gradient_checkpointing=gradient_checkpointing,
    )
    model.train()
    return model


# 为 draft 建 BF16Optimizer，测量包括 FP32 主权重及 AdamW 状态带来的成本。
# 为当前draft建立BF16Optimizer，训练forward权重与独立FP32 master由优化器维护；不包含教师模型更新。
def make_optimizer(model):
    return BF16Optimizer(model.draft_model, lr=1e-4)


# 清空底层 Adam 动量/方差，减少上一候选长度残留影响；不重新随机化模型或重建优化器对象。
# try_seq_len/time_eagle3在新试验前清底层Adam状态以重新暴露首次状态分配成本。
# 不重置模型和FP32 master的数值，不能视为从同一随机初始化重新开始。
def reset_optimizer_state(optimizer: BF16Optimizer):
    """Reset optimizer state to free memory from momentum/variance buffers."""
    optimizer.optimizer.state.clear()


# 生成 [B,T] token/mask、[B,T,3H] 辅助表示及 [B,T,H] 目标表示；它们是随机数，不能用 loss 判断真实收敛。
# run_train_step每次重新构造；hidden_states末维3H模拟三路teacher特征拼接，target_hidden_states为H宽末层。
# 这些独立随机量没有真实语言/teacher对应关系，随机loss_mask约半数有效，只能用于执行/内存负载。
def create_synthetic_batch(B, T, H, V, device="cuda"):
    """Create synthetic training batch matching Eagle3 expected format."""
    input_ids = torch.randint(0, V, (B, T), device=device)
    attention_mask = torch.ones(B, T, dtype=torch.long, device=device)
    loss_mask = (torch.rand(B, T, device=device) > 0.5).float()
    hidden_states = torch.randn(B, T, H * 3, device=device, dtype=torch.bfloat16)
    target_hidden_states = torch.randn(B, T, H, device=device, dtype=torch.bfloat16)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "loss_mask": loss_mask,
        "hidden_states": hidden_states,
        "target_hidden_states": target_hidden_states,
    }


# 逐键删除 batch 对张量的引用；若计算图仍引用这些张量，实际分配不会立即释放。
# run_train_step删除字典中的张量引用；外层仍持有的loss/计算图等不会因字典清空自动消失。
def cleanup_batch(batch: dict):
    """Delete batch tensors and free memory."""
    for k in list(batch.keys()):
        del batch[k]


# 按是否裁剪词表选择 eager 目标概率或 lazy 目标表示，再运行多步 draft 并返回每步 loss。
# 由run_train_step调用；按是否裁词表选择预计算或lazy教师分布，再交给生产Eagle3Model展开。
# 这里复用draft的head权重合成teacher目标，没有加载独立教师，且绕过真实Trainer的原始样本位移流程。
def run_eagle3_forward(model, batch):
    eagle3 = model.module if hasattr(model, "module") else model
    draft_model = eagle3.draft_model
    _, lm_head_weight, _ = draft_model.get_lm_head_params()
    t2d = draft_model.t2d if eagle3.vocab_pruning else None

    # 裁剪词表需要把 teacher 输出投到有效词表集合；完整词表路径用 lazy 目标避免一次物化全部概率。
    if t2d is not None:
        target = compute_target_p_padded(
            target_hidden_states=batch["target_hidden_states"],
            target_lm_head_weight=lm_head_weight,
            t2d=t2d,
            loss_mask=batch["loss_mask"],
            length=eagle3.length,
        )
    else:
        target = compute_lazy_target_padded(
            batch["target_hidden_states"],
            lm_head_weight,
            eagle3.length,
        )

    plosses, _, acces, _, _ = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        target=target,
        loss_mask=batch["loss_mask"],
        hidden_states=batch["hidden_states"],
    )
    return plosses


# 以 0.8 的幂衰减组合各步 loss，反向并更新优化器；不同展开步不是独立 batch。
# run_train_step收到逐深度loss后以0.8**depth加权求和反传，再调用优化器step。
# 权重和没有归一化；本入口也没有显式zero_grad，解读测试负载需沿BF16Optimizer的实际清梯度路径继续看。
def run_eagle3_backward_and_update(plosses, optimizer):
    """Run backward pass and optimizer step (matches eagle3_trainer.py)."""
    ploss_weight = [0.8**i for i in range(len(plosses))]
    ploss = sum(ploss_weight[i] * plosses[i] for i in range(len(plosses)))
    ploss.backward()
    optimizer.step()
    return ploss


# 每步重新构造合成数据、执行前向反向和更新，再释放 batch 引用；计时会包含随机输入生成成本。
# try_seq_len和time_eagle3共用这个测量单元：随机数据创建→目标与草稿前向→反向更新→释放batch引用。
# 因此墙钟计时含随机张量生成，不是只测attention kernel。
def run_train_step(model, optimizer, B, T, H, V):
    """Full training step: forward + backward + optimizer step."""
    batch = create_synthetic_batch(B, T, H, V)
    plosses = run_eagle3_forward(model, batch)
    loss = run_eagle3_backward_and_update(plosses, optimizer)
    cleanup_batch(batch)
    return loss


# ---------------------------------------------------------------------------
# 1. Memory benchmark: binary search for max sequence length
# ---------------------------------------------------------------------------
# 重置优化器状态后执行预热与测试步，同步后读取峰值显存；仅把明确 OOM 当不可行，其他 RuntimeError 继续抛出。
# binary_search_max_seq用返回bool决定区间方向；只把CUDA OOM及含out of memory的RuntimeError当容量不足，其他错误上抛。
# 峰值计数在warmup前清零，中间clear_memory没有再次reset_peak，故返回峰值可包含warmup分配。
def try_seq_len(model, optimizer, T, B, H, V, warmup_iters=2, test_iters=3) -> Tuple[bool, float]:
    reset_optimizer_state(optimizer)
    clear_memory()
    torch.cuda.reset_peak_memory_stats()

    try:
        # 每候选执行多步以触发 Adam 状态分配等首次开销；只成功前向不足以证明训练能放下。
        for i in range(warmup_iters + test_iters):
            run_train_step(model, optimizer, B, T, H, V)
            if i == warmup_iters - 1:
                clear_memory()

        torch.cuda.synchronize()
        peak_mem = torch.cuda.max_memory_allocated() / 1024**3
        clear_memory()
        return True, peak_mem
    except torch.cuda.OutOfMemoryError:
        reset_optimizer_state(optimizer)
        clear_memory()
        return False, 0.0
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            reset_optimizer_state(optimizer)
            clear_memory()
            return False, 0.0
        raise


# 按 step 网格二分可容纳的 T，成功增大下界、失败缩小上界；依赖可行性近似单调这一假设。
# benchmark_memory在step网格上搜索可执行长度；例如step=256时返回值只代表该离散网格上的观测边界。
# best初值为lo而非成功哨兵，若所有试验都失败也可能返回lo和0显存，不能仅凭正长度宣布测量成功。
def binary_search_max_seq(
    model, optimizer, B, H, V, lo=256, hi=131072, step=256, verbose=True
) -> Tuple[int, float]:
    lo = lo // step * step
    hi = hi // step * step
    best = lo
    best_mem = 0.0

    if verbose:
        print(f"  {'T':>8s}  {'status':>6s}  {'peak_mem':>10s}")

    # 例如 step=256，候选始终落在该网格上；报告的是测试网格中的最大成功点，而不是逐 token 精确极限。
    while lo <= hi:
        mid = (lo + hi) // 2
        mid = mid // step * step
        if mid == 0:
            mid = step

        ok, peak_mem = try_seq_len(model, optimizer, mid, B, H, V)
        if verbose:
            status = "OK" if ok else "OOM"
            mem_str = f"{peak_mem:.2f} GB" if peak_mem > 0 else "N/A"
            print(f"  {mid:>8d}  {status:>6s}  {mem_str:>10s}")
        if ok:
            best = mid
            best_mem = peak_mem
            lo = mid + step
        else:
            hi = mid - step

    # best 初始为下界，若所有测试都失败仍可能返回该值且 best_mem=0；应结合成功日志解释结果。
    return best, best_mem


# 创建一组模型/优化器做容量搜索，结束后删除并清理缓存，返回最大候选及对应峰值。
# main先调用本入口得到速度测试上限；它为整次二分复用一个model/optimizer，最后删除并清CUDA缓存。
# 多轮更新会改变权重，结论是当前结构/随机负载/设备条件下的容量，不是固定数值模型的严格单调证明。
def benchmark_memory(
    B,
    H,
    V,
    config,
    length=7,
    step=256,
    gradient_checkpointing=True,
    attention_backend="flex_attention",
):
    ckpt_str = "ON" if gradient_checkpointing else "OFF"
    print("=" * 70)
    print("MEMORY BENCHMARK: max sequence length (binary search)")
    print(f"  B={B}, H={H}, V={V}, length={length}, step={step}")
    print(f"  gradient_checkpointing={ckpt_str}")
    print("=" * 70)

    print()
    clear_memory()
    model = make_eagle3_model(
        config,
        length=length,
        gradient_checkpointing=gradient_checkpointing,
        attention_backend=attention_backend,
    )
    optimizer = make_optimizer(model)
    max_seq, peak_mem = binary_search_max_seq(model, optimizer, B, H, V, step=step)
    del model, optimizer
    clear_memory()

    print()
    print(f"  Result: max_seq = {max_seq},  peak = {peak_mem:.2f} GB")
    print()
    return max_seq, peak_mem


# ---------------------------------------------------------------------------
# 2. Speed benchmark: full training step time
# ---------------------------------------------------------------------------
# 预热后重置峰值，用前后 CUDA 同步包住每个完整训练步的墙钟计时，返回平均毫秒和峰值 GiB。
# benchmark_speed经_try_time调用；warmup之后重置峰值，每次墙钟计时前后同步设备，避免只计CPU发射时间。
# 返回平均毫秒与GiB；重复之间沿用同一模型状态，没有重建权重或模拟远端teacher供料等待。
def time_eagle3(model, optimizer, B, T, H, V, warmup=3, repeats=10) -> Tuple[float, float]:
    reset_optimizer_state(optimizer)
    clear_memory()

    for _ in range(warmup):
        run_train_step(model, optimizer, B, T, H, V)
        torch.cuda.synchronize()

    torch.cuda.synchronize()
    # 预热包含编译和优化器状态首次分配，正式计时把它们排除；峰值统计仍含当前常驻权重与状态。
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        # CUDA 异步提交很快，若不在前后 synchronize，CPU 墙钟只会量到发射开销。
        # 这里计时还包含随机 batch 构造与 Python 调度，不能与纯 kernel event 时间直接比较。
        t0 = time.perf_counter()
        run_train_step(model, optimizer, B, T, H, V)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    peak_mem = torch.cuda.max_memory_allocated() / 1024**3
    return sum(times) / len(times), peak_mem


# 把 OOM 及所有 RuntimeError 都转换成无穷耗时；因此表中 OOM 标记也可能代表其他运行错误。
# 速度汇总把失败转成inf/0供_fmt展示；当前捕获所有RuntimeError，非OOM的后端错误也会被显示成OOM。
def _try_time(model, optimizer, B, T, H, V, **kwargs):
    try:
        return time_eagle3(model, optimizer, B, T, H, V, **kwargs)
    except (torch.cuda.OutOfMemoryError, RuntimeError):
        reset_optimizer_state(optimizer)
        clear_memory()
        return float("inf"), 0.0


# 每个 T 独立创建模型和优化器，减少跨长度状态干扰；收集步耗时和显存并格式化输出。
# 每个T都新建模型/优化器使尺寸之间释放显存，单个T内部由time_eagle3反复执行；返回字典列表给main汇总。
def benchmark_speed(
    B,
    H,
    V,
    config,
    seq_lens,
    length=7,
    gradient_checkpointing=True,
    attention_backend="flex_attention",
):
    ckpt_str = "ON" if gradient_checkpointing else "OFF"
    print("=" * 70)
    print("SPEED BENCHMARK: full training step (fwd + bwd + optimizer) (ms)")
    print(f"  B={B}, H={H}, V={V}, length={length}")
    print(f"  gradient_checkpointing={ckpt_str}")
    print("=" * 70)

    results = []

    for T in seq_lens:
        clear_memory()
        model = make_eagle3_model(
            config,
            length=length,
            gradient_checkpointing=gradient_checkpointing,
            attention_backend=attention_backend,
        )
        optimizer = make_optimizer(model)
        ms, mem = _try_time(model, optimizer, B, T, H, V)
        del model, optimizer
        clear_memory()

        results.append({"T": T, "ms": ms, "mem": mem})

        # 把无穷时间显示为 OOM，零显存显示 N/A；只是报告约定，并没有进一步判别异常原因。
        # 只把inf显示为OOM、非正显存显示N/A，不进行错误分类；前一层吞掉的RuntimeError类型在表格里已丢失。
        def _fmt(ms, mem):
            ms_s = f"{ms:.1f}" if ms != float("inf") else "OOM"
            mem_s = f"{mem:.1f}" if mem > 0 else "N/A"
            return f"{ms_s:>8s} ms {mem_s:>5s} GB"

        print(f"  T={T:>6d}: {_fmt(ms, mem)}")

    print()
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
# 读取模型/后端维度，先搜索容量，再测能放下的候选长度并打印硬件与配置，便于解释结果边界。
# 先读取设备与几何，再做容量二分，最后挑不超过观测上限的固定长度做速度表。
# 若候选列表为空会回退256/512，仍可能OOM；输出是合成负载报告，不是训练质量或线上接受率评测。
def main():
    parser = argparse.ArgumentParser(description="Benchmark Eagle3 end-to-end training")
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--vocab-size", type=int, default=151936)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--length", type=int, default=7, help="Number of draft steps")
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument(
        "--mem-step", type=int, default=1024, help="Step size for memory binary search"
    )
    parser.add_argument(
        "--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing"
    )
    parser.add_argument(
        "--attention-backend",
        type=str,
        default="flex_attention",
        choices=["sdpa", "fa", "flex_attention"],
    )
    args = parser.parse_args()

    B = args.batch_size
    H = args.hidden_size
    V = args.vocab_size
    grad_ckpt = not args.no_grad_ckpt
    attention_backend = args.attention_backend

    config = make_config(H, V, num_heads=args.num_heads, num_kv_heads=args.num_kv_heads)

    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Memory: {total / 1024**3:.1f} GB total, {free / 1024**3:.1f} GB free")
    print(f"Config: B={B}, H={H}, V={V}, length={args.length}")
    print(f"        num_heads={args.num_heads}, num_kv_heads={args.num_kv_heads}")
    print(f"        gradient_checkpointing={'ON' if grad_ckpt else 'OFF'}")
    print(f"        attention_backend={attention_backend}")
    print()

    # 1. Memory benchmark
    # 先建立容量上界，再限制速度测试候选，减少明显无法容纳的运行。
    max_seq, peak_mem = benchmark_memory(
        B,
        H,
        V,
        config,
        length=args.length,
        step=args.mem_step,
        gradient_checkpointing=grad_ckpt,
        attention_backend=attention_backend,
    )

    # 2. Speed benchmark
    # 速度比较应保留相同 H/V、batch、展开长度、checkpointing 和后端；只比较一列毫秒会混入不同工作量。
    speed_lens = [s for s in [512, 1024, 2048, 4096, 8192, 16384, 32768] if s <= max_seq]
    if not speed_lens:
        speed_lens = [256, 512]
    speed_results = benchmark_speed(
        B,
        H,
        V,
        config,
        speed_lens,
        length=args.length,
        gradient_checkpointing=grad_ckpt,
        attention_backend=attention_backend,
    )

    # Print summary
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  GPU: {torch.cuda.get_device_name()}")
    print(f"  Config: B={B}, H={H}, V={V}, length={args.length}")
    print(f"  Gradient checkpointing: {'ON' if grad_ckpt else 'OFF'}")
    print(f"  Max sequence length: {max_seq}")
    print(f"  Peak memory at max seq: {peak_mem:.2f} GB")
    print()
    print(f"  {'T':>8s}  {'step_ms':>10s}  {'peak_mem':>10s}")
    print(f"  {'-' * 8}  {'-' * 10}  {'-' * 10}")
    for r in speed_results:
        ms_s = f"{r['ms']:.1f}" if r["ms"] != float("inf") else "OOM"
        mem_s = f"{r['mem']:.1f} GB" if r["mem"] > 0 else "N/A"
        print(f"  {r['T']:>8d}  {ms_s:>8s} ms  {mem_s:>10s}")
    print()


if __name__ == "__main__":
    main()
