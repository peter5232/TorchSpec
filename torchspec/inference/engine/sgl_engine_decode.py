# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# 在 SGLang 上生成真实 completion 再提取训练样本，同时提供已训练 draft 权重的热更新入口。
# 这里的在线 speculative decoding 接受率，与训练模型内部的多步展开 loss 是不同概念。

"""
Decode-mode mixin for SglEngine.

Provides speculative-decoding generation and draft model weight sync.
Mixed into SglEngine when train_with_decode is enabled.
"""

from __future__ import annotations

from typing import Any

import ray
import torch

from torchspec.data.utils import serialize_packed_loss_mask
from torchspec.utils.logging import logger


# 依赖宿主引擎提供模型实例、形状转换和多模态处理，本类只补充 decode 请求及权重同步。
class SglDecodeEngineMixin:
    """Mixin that adds decode-mode generation and weight sync to SglEngine.

    Expects the host class to provide: ``self.args``, ``self.rank``,
    ``self._engine``, ``self._get_tensor_shapes()``, ``self._get_tensor_dtypes()``,
    ``self._extract_image_data()``.
    """

    # -- Engine kwargs --------------------------------------------------------

    # Mapping from args attr -> engine kwarg for optional decode params.
    _DECODE_OPTIONAL_KWARGS = [
        ("decode_cuda_graph_max_bs", "cuda_graph_max_bs"),
        ("decode_max_running_requests", "max_running_requests"),
    ]
    _DECODE_SPEC_KWARGS = [
        ("decode_speculative_num_steps", "speculative_num_steps"),
        ("decode_speculative_eagle_topk", "speculative_eagle_topk"),
        ("decode_speculative_num_draft_tokens", "speculative_num_draft_tokens"),
        ("sglang_speculative_draft_attention_backend", "speculative_draft_attention_backend"),
    ]

    # 把可选并发限制写入引擎参数；启用 speculative algorithm 时还必须有 draft 路径并明确禁用其量化。
    def _build_decode_engine_kwargs(self, engine_kwargs: dict) -> None:
        """Populate *engine_kwargs* with decode-mode speculative decoding params."""
        # SglEngine.init 在创建子进程前调用并原地修改同一个字典；
        # 没有 speculative_algorithm 时仍可应用并发/图捕获上限，表示普通 decode 也能使用这些设置。
        for attr, kwarg in self._DECODE_OPTIONAL_KWARGS:
            if (val := getattr(self.args, attr, None)) is not None:
                engine_kwargs[kwarg] = val

        # 推理样本：按 configs/train_with_decode/sglang_qwen3_8b.yaml 建引擎。
        # SglEngine.init 已设置 Qwen/Qwen3-8B、TP=1、辅助层 [2,4,6] 和 context_length=2048。
        # decode.speculative_algorithm 展平为 args.decode_speculative_algorithm，再以
        # speculative_algorithm="EAGLE3" 传给 SGLang。YAML 中草稿路径为 null，正常启动时
        # train_entry._maybe_create_scratch_draft 已导出初始权重并回填路径。
        spec_algorithm = getattr(self.args, "decode_speculative_algorithm", None)
        if not spec_algorithm:
            return

        spec_draft_path = getattr(self.args, "decode_speculative_draft_model_path", None)
        if spec_draft_path is None:
            raise ValueError(
                "decode.speculative_draft_model_path is null. It is normally auto-created "
                "by _maybe_create_scratch_draft when train_with_decode=true. Set it "
                "explicitly or check that speculative_algorithm is configured correctly."
            )
        engine_kwargs["speculative_algorithm"] = spec_algorithm
        engine_kwargs["speculative_draft_model_path"] = spec_draft_path
        engine_kwargs["speculative_draft_model_quantization"] = "unquant"

        # 推理样本：speculative_num_steps=5、speculative_eagle_topk=1、
        # speculative_num_draft_tokens=6。按单链理解，每步保留一个分支，验证时可放根和
        # 五个候选。training.ttt_length 恰好也是 5，只决定训练展开轮数，不经此表传给引擎。
        for attr, kwarg in self._DECODE_SPEC_KWARGS:
            if (val := getattr(self.args, attr, None)) is not None:
                engine_kwargs[kwarg] = val

        logger.info(
            f"SglEngine rank {self.rank}: decode mode enabled with "
            f"algorithm={spec_algorithm}, draft={spec_draft_path}"
        )

    # -- Generation -----------------------------------------------------------

    # token 输入直接数元素；文本尽力调用后端 tokenizer，失败则返回 None 交给后端真正分词。
    def _decode_prompt_token_lengths(
        self,
        *,
        use_prompts: bool,
        formatted_prompts: list[str] | None,
        input_ids_list: list[torch.Tensor] | None,
    ) -> list[int | None]:
        # generate_with_decode 只用此长度做 min_new_tokens 的预筛；
        # 多模态展开后的真实长度必须以后端返回为准，纯 tokenizer.encode 不知道图像占据多少模型位置。
        if not use_prompts:
            lengths: list[int | None] = []
            assert input_ids_list is not None
            for ids in input_ids_list:
                if ids.dim() == 2 and ids.shape[0] == 1:
                    ids = ids.squeeze(0)
                lengths.append(int(ids.numel()))
            return lengths

        tokenizer_manager = getattr(self._engine, "tokenizer_manager", None)
        tokenizer = getattr(tokenizer_manager, "tokenizer", None)
        if tokenizer is None or not hasattr(tokenizer, "encode"):
            return [None for _ in formatted_prompts or []]

        lengths = []
        for prompt in formatted_prompts or []:
            try:
                try:
                    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
                except TypeError:
                    token_ids = tokenizer.encode(prompt)
                lengths.append(len(token_ids))
            except Exception as exc:
                logger.warning(
                    f"SglEngine rank {self.rank}: failed to estimate prompt token "
                    f"length before decode ({exc!r}); letting SGLang tokenize it."
                )
                lengths.append(None)
        return lengths

    # 按采样配置生成新 token，先过滤无法容纳最短 completion 的输入，再以原批次位置回填结果。
    # 无存储键、过短 completion 或首 token 即停止符时保留 None；这样编排层仍能将输出与输入一一对应。
    def generate_with_decode(
        self,
        data_id: str | list[str],
        input_ids_ref: ray.ObjectRef | list[torch.Tensor] | None = None,
        packed_loss_mask_list: list[str] | None = None,
        formatted_prompts: list[str] | None = None,
        return_last_hidden_states: bool = False,
        return_logits: bool = True,
        multimodal_inputs: list[dict] | None = None,
    ) -> list[dict[str, Any] | None]:
        """Generate training data with decoding (spec training with actual token generation).

        Unlike generate() which does prefill-only, this method generates new tokens
        and captures hidden states for the full prompt+completion sequence.

        Accepts either pre-tokenized input_ids or formatted prompt strings.
        Exactly one of input_ids_ref or formatted_prompts must be set.

        Args:
            data_id: Data ID(s) for the batch.
            input_ids_ref: Ray ObjectRef or list of input_ids tensors.
            packed_loss_mask_list: List of packed loss_mask strings.
            formatted_prompts: List of already chat-template-formatted prompt strings.
            return_last_hidden_states: Ignored, always stored in mooncake.
            return_logits: Ignored, always stored in mooncake.
            multimodal_inputs: List of multimodal input dicts.

        Returns:
            List of dicts with mooncake_key and tensor metadata.
            Returns None entries for samples where mooncake storage failed.
        """
        # InferenceManager 依据 train_with_decode 选择此方法，不经 SglEngine.generate 再转发；
        # 结果保留原批次槽位是因为 manager 对输入输出使用 strict zip，None 表示该样本不进入训练。
        if self._engine is None:
            raise RuntimeError("SglEngine not initialized. Call init() first.")

        if (input_ids_ref is None) == (formatted_prompts is None):
            raise ValueError("Exactly one of input_ids_ref or formatted_prompts must be set")

        use_prompts = formatted_prompts is not None

        if use_prompts:
            batch_size = len(formatted_prompts)
        else:
            if isinstance(input_ids_ref, ray.ObjectRef):
                input_ids_list = ray.get(input_ids_ref)
            else:
                input_ids_list = input_ids_ref
            batch_size = len(input_ids_list)

        if isinstance(data_id, str):
            data_ids = [f"{data_id}_{i}" for i in range(batch_size)]
        elif len(data_id) == batch_size:
            data_ids = data_id
        else:
            raise ValueError(
                f"data_id length {len(data_id)} does not match batch size {batch_size}"
            )

        # Build sampling params for decode mode
        max_new_tokens = getattr(self.args, "decode_max_new_tokens", 512)
        min_new_tokens = getattr(self.args, "decode_min_new_tokens", 2)
        if min_new_tokens < 0:
            raise ValueError(f"decode.min_new_tokens must be >= 0, got {min_new_tokens}")
        # 配置 min=0 或1虽允许发请求，但结果仍按下方 completion_tokens<=1 过滤；
        # 采样约束和训练可用性筛选不是同一层规则，不应据 min=0 推断零长度轨迹会进训练。
        if min_new_tokens > max_new_tokens:
            raise ValueError(
                f"decode.min_new_tokens ({min_new_tokens}) cannot exceed "
                f"decode.max_new_tokens ({max_new_tokens})"
            )
        # 采样上限控制生成开销，下限减少零有效监督样本；后续 temperature/top-p/top-k 仅在需要时显式传入。
        sampling_params = {
            "max_new_tokens": max_new_tokens,
            "min_new_tokens": min_new_tokens,
        }
        stop_token_ids = getattr(self.args, "decode_stop_token_ids", None)
        if stop_token_ids:
            sampling_params["stop_token_ids"] = list(stop_token_ids)
        stop_token_id_set = set(stop_token_ids or [])
        temperature = getattr(self.args, "decode_temperature", 1.0)
        if temperature != 1.0:
            sampling_params["temperature"] = temperature
        top_p = getattr(self.args, "decode_top_p", 1.0)
        if top_p < 1.0:
            sampling_params["top_p"] = top_p
        top_k = getattr(self.args, "decode_top_k", -1)
        if top_k > 0:
            sampling_params["top_k"] = top_k
        # 推理样本：按原配置请求传 {"max_new_tokens": 512, "min_new_tokens": 2}。
        # 下限来自 DecodeConfig。temperature=1.0 不触发上面的赋值，草稿分支宽度 1 也不会
        # 把采样参数 top_k 设成 1。若估长为 2046 则刚好通过下方预筛，2047 则跳过。
        # 通过仅说明还能容纳最短续写，这里没有给每条请求预留 512 个位置。
        logger.debug(f"SglEngine rank {self.rank}: decode sampling_params={sampling_params}")

        # 过滤不能改变批次对齐：例如输入 [甲, 乙, 丙] 只执行甲和丙，
        # 最终仍须返回 [甲结果, None, 丙结果]，否则后面的标签会配到错误样本。
        outputs: list[dict[str, Any] | None] = [None for _ in range(batch_size)]
        active_indices = list(range(batch_size))
        # 例长度上限10、min_new_tokens=2：prompt 长9会被预筛，长8仍可发起请求。
        # 文本估长失败返回 None 时保留请求；这一步不是后端分词/多模态展开后的最终长度验证。
        max_seq_length = getattr(self.args, "max_seq_length", None)
        if max_seq_length:
            prompt_lengths = self._decode_prompt_token_lengths(
                use_prompts=use_prompts,
                formatted_prompts=formatted_prompts,
                input_ids_list=None if use_prompts else input_ids_list,
            )
            active_indices = []
            for i, prompt_len in enumerate(prompt_lengths):
                if prompt_len is not None and prompt_len + min_new_tokens > max_seq_length:
                    logger.warning(
                        f"SglEngine rank {self.rank}: skipping data_id={data_ids[i]} "
                        f"because prompt_tokens={prompt_len} leaves less than "
                        f"min_new_tokens={min_new_tokens} within max_seq_length={max_seq_length}"
                    )
                    continue
                active_indices.append(i)

        if not active_indices:
            return outputs

        active_data_ids = [data_ids[i] for i in active_indices]
        # 所有附属输入都按同一 active_indices 过滤，确保图像、ID 和 token 不会因剔除样本错位。
        active_multimodal_inputs = (
            [multimodal_inputs[i] for i in active_indices]
            if multimodal_inputs is not None
            else None
        )

        if use_prompts:
            active_formatted_prompts = [formatted_prompts[i] for i in active_indices]
            logger.debug(
                f"SglEngine rank {self.rank}: decode prompt mode processing data_ids={active_data_ids}, "
                f"num_prompts={len(active_formatted_prompts)}"
            )
            engine_kwargs = {
                "prompt": active_formatted_prompts,
                "spec_training_data_id": active_data_ids,
                "sampling_params": sampling_params,
                "return_hidden_states": True,
            }
        else:
            input_ids_list_of_lists = []
            for i in active_indices:
                ids = input_ids_list[i]
                if ids.dim() == 2 and ids.shape[0] == 1:
                    ids = ids.squeeze(0)
                elif ids.dim() > 2:
                    raise ValueError(f"Unexpected input_ids shape: {ids.shape}")
                input_ids_list_of_lists.append(ids.tolist())

            # 推理样本：默认提前分词，local_000000 所在项从 [1,P] 变成 P 个整数。
            # 这里把传入的整串 ID 当提示，不会按原回答的 mask 删去 assistant 消息。
            # 按 real-sample-walkthrough.md 的 Qwen3 模板，原问答 124 个 token，再加
            # 3 个助手角色头 token 得到 P=127。原文位置 32 的 Great 属于提示。
            # 随请求发送的旧 mask 到回包时会重新计算。
            active_packed_loss_mask_list = (
                [packed_loss_mask_list[i] for i in active_indices]
                if packed_loss_mask_list is not None
                else None
            )
            logger.debug(
                f"SglEngine rank {self.rank}: decode mode processing data_ids={active_data_ids}, "
                f"shapes: {[len(ids) for ids in input_ids_list_of_lists]}"
            )
            engine_kwargs = {
                # 特征回流｜在补丁的 ScheduleBatch.init_new 中，训练 ID 会把 rid 登记到
                # spec_training_info。ForwardBatch.init_new 据此置 has_spec_training=True。
                # 这个标志对整批生效。return_hidden_states=True 还会让上游尝试收集普通返回列表，
                # 两者职责不同。仅删 ID 会同时失去按请求写 Mooncake 和回传键的依据。
                "input_ids": input_ids_list_of_lists,
                "spec_training_data_id": active_data_ids,
                "packed_loss_mask": active_packed_loss_mask_list,
                "sampling_params": sampling_params,
                "return_hidden_states": True,
            }

        image_data = self._extract_image_data(active_multimodal_inputs)
        if image_data is not None:
            engine_kwargs["image_data"] = image_data

        # 只有这一调用真正产生 completion；前面的工作只是请求规范化和容量预检查。
        # 用普通自回归说明生成顺序：prefill 读完 [a,b,c,d] 后由 d 行预测 e，同时缓存前四个位置
        # 在各注意力层的 key/value。下一步只输入 e，用它的 query 看包括自己在内的五个位置，
        # 再由 e 行预测 f。这里调用一次 generate，把持续推进请求和保留缓存的工作交给引擎。
        # 开启投机解码时可在一次验证中接受多个 token，不能用 generate 次数或前向次数推算输出长度。
        # 推理样本：以下是借 local_000000 的词做的一轮手算，候选和接受结果均为假设。
        # 为便于核算，假设仅将 decode.max_new_tokens 从 512 改为 9。假定新生成的前四个
        # token 是空思考段 [151667,271,151668,271]，第五个 Great(21396) 在位置 131。
        # 教师也已选定下一词 question(3405)，用它作根。
        # 草稿沿单链依次提议 about(911) → algorithms(25185) → what(1128) → you(498) → need(1184)。
        # 教师读到 question 时检验 about，读到 about 时检验 algorithms，读到 algorithms 时
        # 拒绝 what，改给 2219（!\n\n）。you 和 need 依赖已被拒的前缀，不能跳过 what 单独收下。
        # 根已经确定，只计一次。本轮在根后新增 911、25185、2219，其中两枚来自草稿。
        # 若还要生成，后续应接在 2219 后。候选的构造与验证都在 SGLang 内部完成，
        # 此调用覆盖整批请求的完整生成过程，下面的回包处理没有逐轮候选或拒绝位置。
        # 推理样本｜跨过这次调用到固定基线 49e384ce9d 的 speculative/eagle_worker_v2.py。
        # 下面是正常生成路径的逻辑形状，忽略图填充。详见 docs/reading-guide/zh/inference-sample-walkthrough.md。
        # ① forward_batch_generation 先跑教师 prefill，127 行只从尾行采第一个新词。草稿的
        # _draft_extend_for_prefill 将 ID 左移并在末尾填该词，和未移位的教师特征逐行配对。
        # ② 以下追第二次验证。假定前一次已把教师 KV 推到 132 行，刚选出 question，尚未算它的教师 KV。
        # EagleDraftWorker.draft_forward 复用上次 extend 给出的 about，再跑 4 次单步前向。
        # 把根放回第 0 列得 [1,6]，六个输入的逻辑位置是 132..137，教师给出 [6,151936] 分数。
        # ③ verify → eagle_sample 在 CUDA 默认非贪心单链、两个阈值均为 1 时按教师概率检验。
        # 假设前三个候选的教师概率依次为 .8、.6、.1，随机数为 .2、.4、.7，故前两项通过。
        # 第三项被拒后，从该行去掉 what 的剩余概率中另抽一个词。若 2219 原有 .72，条件概率是 .72/.9=.8。
        # ④ accept_lens=[3]。教师保留输入 [3405,911,25185]，本轮输出却是 [911,25185,2219]。
        # 前者成为 KV 的 132..134 行，后者交给调用者。2219 的教师 KV 要等它作为下一轮根才有。
        # 单链的通过部分已经连续，越过 134 的试写不进入有效前缀，预留槽可再用，无须清零整块显存。
        # ⑤ _draft_extend_for_decode 用教师特征与右边三个输出重新配对，固定六槽计算后选行 3−1=2。
        # 这一行用 algorithms 的教师特征配新词 2219，给出下一轮首猜。它替换了从 what 继续的错误路径。
        # 特征回流｜上面的两轮是算法推演。固定基线加 v0.5.14 补丁时，先查更早的分支。
        # 普通 eager EXTEND 中，LogitsProcessor.forward 判断 has_spec_training 且 is_extend()，
        # 返回 skip_sampling_next_token_ids 和空 logits。EAGLEWorkerV2 设 FULL 只改变捕获范围，
        # 未见它按补丁注释所说清除训练标志。ModelRunner.sample 先预处理分数再判断占位 ID，
        # min_new_tokens=2 的惩罚若对 None 执行 add_ 会提前报错。即使没有惩罚，草稿复用
        # 该批次做 prefill 时仍需要非空 logits 才能 softmax。TARGET_VERIFY 也满足 is_extend()。
        # 所以不能假定本调用一定返回一个 EOS，或必然已经发布 127 行。详见 decode-hidden-states.md。
        results = self._engine.generate(**engine_kwargs)
        if len(results) != len(active_indices):
            raise RuntimeError(
                f"SglEngine rank {self.rank}: decode expected {len(active_indices)} "
                f"results from SGLang, got {len(results)}"
            )

        # IMPORTANT: Must produce exactly one output per input result to match
        # the zip(entries, outputs, strict=True) in the inference manager.
        for result_index, result in enumerate(results):
            # 假设原批次下标 [0,1,2] 中 1 超长，压缩后的 active_indices=[0,2]。
            # 引擎返回的第 1 项对应原第 2 项，日志查 active_data_ids[1]，回填则写 outputs[2]。
            # 只检查返回数量只能发现少项，仍依赖 generate 按请求顺序返回结果。
            i = active_indices[result_index]
            store_keys = result["meta_info"].get("spec_training_mooncake_store_keys", [])
            if not store_keys:
                logger.warning(
                    f"SglEngine rank {self.rank}: No mooncake keys returned for "
                    f"data_id={active_data_ids[result_index]}, skipping this sample."
                )
                continue

            meta_info = result["meta_info"]
            if "e2e_latency" in meta_info:
                metrics_msg = (
                    f"SglEngine rank {self.rank}: DECODE "
                    f"e2e_latency={meta_info['e2e_latency']:.4f}s"
                )
                if "spec_accept_rate" in meta_info:
                    metrics_msg += f", spec_accept_rate={meta_info['spec_accept_rate']:.2%}"
                if "spec_accept_length" in meta_info:
                    metrics_msg += f", spec_accept_length={meta_info['spec_accept_length']:.2f}"
                logger.debug(metrics_msg)

            # decode 每条输入只返回一个槽，当前取第一把键，不展开多个键；与普通 prefill 分支不同。
            # 特征回流｜分开跟两条路径。补丁在 process_batch_result_prefill 里按原提示切片，
            # 用 data_id 加 UUID 前 8 位创建 K，写 K_hs、K_ids 和可选 K_lhs。输出前 flush 只等已提交的写。
            # 若能正常验证，process_batch_result_decode 按 start=i×6、n=len(next_token_id) 切行。
            # 第二轮 n=3，批内 i=1 时拿 [6:9]，对应根和两个通过的候选。上游把它们追加到
            # req.hidden_states 的 CPU 列表，未见再调用上述写端。Mooncake 活跃时普通列表还会被省略。
            # 这里仅读第一把键。即便某后端分别返回 127、5、3 行的三把键，也不会在此拼成 135 行。
            key = store_keys[0]
            prompt_tokens = meta_info.get("prompt_tokens", 0)
            completion_tokens = meta_info.get("completion_tokens", 0)
            output_ids = result.get("output_ids", [])
            # 虽然已拿到存储键，但这种 completion 无法形成有效 completion loss，不能直接进入训练队列。
            if completion_tokens <= 1:
                text = result.get("text", "")
                logger.warning(
                    f"SglEngine rank {self.rank}: completion_tokens={completion_tokens} for "
                    f"data_id={active_data_ids[result_index]}, finish_reason={meta_info.get('finish_reason')}, "
                    f"output_ids={output_ids}, text={text!r}, dropping sample to avoid "
                    f"a zero-loss mask"
                )
                continue
            if output_ids and output_ids[0] in stop_token_id_set:
                logger.warning(
                    f"SglEngine rank {self.rank}: completion starts with stop token "
                    f"{output_ids[0]} for data_id={active_data_ids[result_index]}, "
                    f"finish_reason={meta_info.get('finish_reason')}, dropping sample."
                )
                continue

            # 例如 prompt 有 4 个 token、completion 有 3 个，则可存训练长度为 6。
            # 最后生成 token 尚无后续目标；对应 mask 的段长为 [4, 2]，只让 completion 的有效位置参与 loss。
            # 这里处理数据长度；draft 多步训练中的进一步位置平移仍由训练模型负责。
            # 手算 prompt=[a,b,c,d]、completion=[e,f,g]：声明6行，packed mask 展开为000011。
            # 此处只依据计数声明协议，没有取回张量检查实际 token 内容；不是把7行在 actor 中切成6行。
            # 接上例，f 行已经能预测 g，生成到 g 就停止时无需再把 g 当输入跑一次。
            # 所以读者应核对后端写入的是否为 [a,b,c,d,e,f] 对应的特征。仅有 prefill 补丁中
            # 按 origin_input_ids 切出的四行并不够，这里的长度计算也无法替后端补出 e、f 两行。
            # 推理样本：假设生成到 2219 刚好用完预算。若 meta_info 报 prompt_tokens=127、
            # completion_tokens=9，则声明 127+9−1=135 行，压缩串为 "127,8"。跳过提示后，
            # 行 127–130 对应空思考段，131–134 依次是 Great、question、about、algorithms。
            # 行 134 可预测 2219，无需再为它声明行 135。若继续生成，2219 也会成为输入，
            # 只在整段末尾减一，每轮验证结束都减一次会少算。
            # 三个辅助层各宽 4096，_get_tensor_shapes 声明 hidden_states [135,12288]、
            # input_ids [135]，启用最后层存储时还有 last_hidden_states [135,4096]。
            # 三者均不带批次维，读取时要用 store_keys[0]。
            seq_len = prompt_tokens + completion_tokens - 1
            logger.debug(
                f"SglEngine rank {self.rank}: decode mode - "
                f"prompt={prompt_tokens}, completion={completion_tokens}, "
                f"seq_len={seq_len}"
            )

            tensor_shapes = self._get_tensor_shapes(seq_len)
            logger.debug(
                f"SglEngine rank {self.rank}: mooncake_key={key}, seq_len={seq_len}, "
                f"tensor_shapes={tensor_shapes}"
            )

            # Build loss mask: skip prompt tokens, compute loss on completion tokens.
            # The -1 accounts for next-token prediction (last token has no target).
            if completion_tokens > 0:
                loss_mask = serialize_packed_loss_mask([prompt_tokens, completion_tokens - 1])
            else:
                loss_mask = serialize_packed_loss_mask([prompt_tokens])

            # 这里只构造控制面元数据；hidden_states 实体已由后端保存，训练进程稍后按键读取。
            output_dict = {
                "mooncake_key": key,
                "tensor_shapes": tensor_shapes,
                "tensor_dtypes": self._get_tensor_dtypes(),
                "packed_loss_mask": loss_mask,
            }
            if getattr(self.args, "attention_backend", None) == "usp":
                output_dict["metadata"] = {"usp_sharded": True}

            # Add performance metrics if available (for wandb logging)
            _METRIC_KEYS = (
                "e2e_latency",
                "spec_accept_rate",
                "spec_accept_length",
                "prompt_tokens",
                "completion_tokens",
            )
            # 附带接受率等指标用于观察在线推理性能，它们不是 loss mask 或 teacher 概率分布。
            output_dict.update({k: meta_info[k] for k in _METRIC_KEYS if k in meta_info})

            # result_index 是压缩后回包位置，i 才是原始输入位置；active=[0,2] 时第二条写outputs[2]。
            # 替换成 append 会丢掉预筛/失败占位，破坏上层严格zip的样本对应。
            outputs[i] = output_dict

        # 这里数的是可交给训练的请求数。例如三条请求中两条拿到了可用键，就记 2。
        # 它与 spec_accept_rate 的单位不同。即使某个请求的草稿词全部被教师拒绝，
        # 教师自己生成的序列也可能足够长，仍可产生一条有效训练样本。
        # 推理样本：上例若拿到键且通过过滤，accepted_count 只加 1。五个候选中接受两个
        # 只描述假设的这一轮，不能据此填写整条请求的 spec_accept_rate 或 spec_accept_length。
        # 上面仅透传后端实际提供的字段，日志中的百分比还要求回包带 e2e_latency。
        accepted_count = sum(output is not None for output in outputs)
        logger.debug(
            f"SglEngine rank {self.rank}: decode generated {accepted_count} mooncake keys "
            f"for {len(data_ids)} data_ids={data_ids}"
        )
        return outputs

    # -- Weight sync ----------------------------------------------------------

    # 构造只更新 draft 的磁盘权重请求并清缓存，通过内部事件循环执行；不会重启整个 teacher 引擎。
    def update_weights_from_disk(self, model_path: str) -> dict:
        """Update draft model weights from disk without restarting the engine.

        Args:
            model_path: Path to the saved draft model weights.

        Returns:
            Dict with 'success' and 'message' keys.
        """
        # controller.loop 在导出草稿 checkpoint 后对每个引擎调用此 RPC；
        # run_until_complete 在当前线程等待更新协程结束，因此返回 success 不是仅已将更新请求入队。
        from sglang.srt.managers.io_struct import UpdateWeightFromDiskReqInput

        if self._engine is None:
            return {"success": False, "message": "Engine not initialized"}

        # 这是磁盘路径上的 draft 权重热更新请求，不是 optimizer.step，也不在这里传教师权重。
        # 返回 success/message 仅反馈后端请求结果；调用方仍负责与训练 checkpoint 及并发请求协调。
        # 即便 token 前缀完全相同，草稿更新前算的 K=xW_K、V=xW_V 也可能与新权重下不同。
        # 这里同时请求 flush_cache，避免继续用旧状态计算新分数。具体清理哪些缓存由后端实现，
        # 不能据此推断已发布到 Mooncake 的历史样本也被删除。
        obj = UpdateWeightFromDiskReqInput(
            model_path=model_path,
            update_draft_model=True,
            flush_cache=True,
        )

        # sgl.Engine.update_weights_from_disk() does not expose update_draft_model=True.
        # Access the internal event loop and tokenizer_manager directly to pass this flag.
        result = self._engine.loop.run_until_complete(
            self._engine.tokenizer_manager.update_weights_from_disk(obj, None)
        )

        success = getattr(result, "success", False)
        message = getattr(result, "message", str(result))
        logger.info(
            f"SglEngine rank {self.rank}: update_weights_from_disk "
            f"-> success={success}, message={message}"
        )
        return {"success": success, "message": message}
