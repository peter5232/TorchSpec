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

# 中文导读：Kimi K3 的 XTML 编码交给 checkpoint 自带 tokenizer，避免手工拼字符串破坏分段编码。
# 此类只校验控制 token 协议并识别 assistant 正文，以相同切片同步截断 token 和 mask。
# 用户文本里的控制符字面量必须作为普通内容编码，不能伪装成角色边界。

from typing import Any


# 根据 tokenizer 实际输出推导边界，不硬编码 assistant 单词的普通 token ID。
class K3Renderer:
    """Render Kimi-K3 XTML through the checkpoint's remote tokenizer code.

    The tokenizer owns all XTML construction and segment-wise encoding. This
    class only derives TorchSpec's assistant loss mask from the resulting token
    stream and applies a synchronized right truncation.
    """

    _OPEN_TOKEN = "<|open|>"
    _CLOSE_TOKEN = "<|close|>"
    _SEP_TOKEN = "<|sep|>"
    _EOM_TOKEN = "<|end_of_msg|>"
    _REASONING_FIELDS = (
        "thinking",
        "thinking_content",
        "reasoning_content",
        "reasoning",
    )
    # The K3 chat template only implements these three levels; anything else
    # (notably the generic "medium") is rejected rather than silently remapped.
    _VALID_THINKING_EFFORTS = frozenset({"low", "high", "max"})

    # Included in the dataset tokenization cache key. Bump whenever rendering
    # semantics change in a way that can alter input_ids or loss masks.
    CACHE_VERSION = "generation-config-v3"

    # 读取四个结构 token ID，用最小 assistant 消息探测真实头部，再校验 tokenizer 的边界隔离行为。
    def __init__(self, tokenizer: Any):
        # RendererRegistry.create由dataset worker调用一次；初始化包含多次小型tokenizer编码探测，
        # 不是加载teacher权重。之后每行render复用已推导的assistant header。
        self.tokenizer = tokenizer
        self.open_id = self._get_special_id(self._OPEN_TOKEN)
        self.close_id = self._get_special_id(self._CLOSE_TOKEN)
        self.sep_id = self._get_special_id(self._SEP_TOKEN)
        self.eom_id = self._get_special_id(self._EOM_TOKEN)
        assistant_probe = self._apply_chat_template(
            [{"role": "assistant", "content": "renderer contract probe"}],
            tools=None,
        )
        self.assistant_header_ids = self._derive_assistant_header(assistant_probe)
        self._validate_tokenizer_contract(assistant_probe)

    # 要求 special_tokens 映射中存在且为整数；缺失时立即失败，不用普通 encode 结果冒充控制 token。
    def _get_special_id(self, token: str) -> int:
        # 从远程tokenizer声明读取控制ID，不能改用encode控制符字面量替代；
        # 后者可能按普通正文编码成多个ID，与_assistant_spans查找的协议边界不同。
        special_tokens = getattr(self.tokenizer, "special_tokens", None)
        if not isinstance(special_tokens, dict) or token not in special_tokens:
            raise ValueError(f"Kimi-K3 tokenizer is missing required special token {token!r}")
        token_id = special_tokens[token]
        if not isinstance(token_id, int):
            raise TypeError(f"Special token {token!r} has non-integer id {token_id!r}")
        return token_id

    # 只接受扁平整数列表/元组，拒绝嵌套 batch 或意外张量返回，保持 renderer 输出契约简单明确。
    @staticmethod
    def _normalize_token_ids(token_ids: Any) -> list[int]:
        # _apply_chat_template所有结果都经过这里；转换tuple为新list防止下游截断依赖外部可变容器，
        # 不接受BatchEncoding或tensor，避免静默猜测batch维与token维。
        if not isinstance(token_ids, (list, tuple)):
            raise TypeError(
                "Kimi-K3 tokenizer must return a flat list of token ids, "
                f"got {type(token_ids).__name__}"
            )
        normalized = list(token_ids)
        if any(not isinstance(token_id, int) for token_id in normalized):
            raise TypeError("Kimi-K3 tokenizer returned non-integer or nested token ids")
        return normalized

    # 将完整编码权交给 tokenizer，保留思考但不加生成头，也不在 tokenizer 内先截断。
    # 未指定 thinking_effort 保持 None，避免额外注入原请求没有要求的系统提示。
    def _apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        thinking: bool = True,
        thinking_effort: str | None = None,
    ) -> list[int]:
        """Encode ``messages``, leaving unset options to the tokenizer.

        The tokenizer treats a non-``None`` ``thinking_effort`` as an explicit
        rendering option and injects an internal thinking-effort system
        message. Passing one where the caller did not ask for it would make
        training prompts diverge from what the checkpoint renders at serving
        time for a request that named no effort, so the default stays ``None``.
        """
        # render将tools及逐样本thinking选项传入，但截断统一留到mask计算之后；
        # 若让tokenizer先截断，last_turn_only可能把“最后可见轮”误当原对话真正末轮。
        token_ids = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=False,
            thinking=thinking,
            preserve_thinking=True,
            thinking_effort=thinking_effort,
            padding=False,
            truncation=False,
            return_tensors=None,
            return_dict=False,
        )
        return self._normalize_token_ids(token_ids)

    # 样本无配置时沿用默认；显式配置则校验 thinking/effort/兼容 reasoning_effort 一致。
    # 支持 low/high/max，而非自动把通用 medium 猜成某个模型等级。
    @classmethod
    def _resolve_generation_config(
        cls,
        generation_config: dict[str, Any] | None,
    ) -> tuple[bool, str | None]:
        # A row that carries no config at all asks for nothing in particular,
        # so no effort is forwarded and the tokenizer's own default stands.
        # None 与 {} 不同：前者默认 (True,None)，后者会因缺少布尔 thinking 报错；
        # 显式 {thinking:True,thinking_effort:"high"} 才要求 tokenizer 注入对应 effort 语义。
        # 仅解析模板语义选项，temperature等其他字段不会用于采样；
        # 例thinking=False、thinking_effort=None、reasoning_effort="none"一致，而effort="high"必须拒绝。
        if generation_config is None:
            return True, None
        if not isinstance(generation_config, dict):
            raise TypeError(
                "Kimi-K3 generation_config must be a dictionary or None, "
                f"got {type(generation_config).__name__}"
            )

        thinking = generation_config.get("thinking")
        if not isinstance(thinking, bool):
            raise ValueError("Kimi-K3 generation_config must contain a boolean 'thinking' field")

        thinking_effort = generation_config.get("thinking_effort")
        if thinking:
            if thinking_effort not in cls._VALID_THINKING_EFFORTS:
                supported = ", ".join(sorted(cls._VALID_THINKING_EFFORTS))
                raise ValueError(
                    "Thinking-enabled Kimi-K3 generation_config must contain "
                    f"'thinking_effort' in {{{supported}}}, got {thinking_effort!r}"
                )
        elif thinking_effort is not None:
            raise ValueError(
                "Thinking-disabled Kimi-K3 generation_config must use "
                f"'thinking_effort': null, got {thinking_effort!r}"
            )

        reasoning_effort = generation_config.get("reasoning_effort")
        expected_reasoning_effort = thinking_effort if thinking else "none"
        if reasoning_effort is not None and reasoning_effort != expected_reasoning_effort:
            raise ValueError(
                "Kimi-K3 generation_config has inconsistent reasoning_effort: "
                f"expected {expected_reasoning_effort!r}, got {reasoning_effort!r}"
            )
        return thinking, thinking_effort

    # 关闭 thinking 时拒绝会被丢弃的非空 reasoning 字段，防止悄悄改变训练内容。
    @classmethod
    def _validate_disabled_thinking_messages(
        cls,
        messages: list[dict[str, Any]],
    ) -> None:
        # render仅在thinking=False时调用；遇到数据矛盾在编码前报错，
        # 避免tokenizer按关闭思考模式丢弃独立字段后仍把样本当成完整监督记录。
        for index, message in enumerate(messages):
            if message.get("role") != "assistant":
                continue
            # 只校验独立 reasoning 字段；不扫描 content 内的 <think> 字面量。
            # 因而不能把这段校验描述为“关闭思考时保证任何形式的思考文本都不丢失”。
            if any(message.get(field) for field in cls._REASONING_FIELDS):
                raise ValueError(
                    "Kimi-K3 thinking-disabled rendering would discard non-empty "
                    f"assistant reasoning in message {index}"
                )

    # 在探测输出的最后一条消息内取 open 到 sep 前的 token 子串，跳过 tokenizer 可能插入的系统消息。
    def _derive_assistant_header(self, assistant_probe: list[int]) -> list[int]:
        """Extract the outer assistant header from remote-tokenizer output."""
        # 返回切片不含sep，因此可在静态解析时容纳header后的name属性；
        # 索引范围止于最后EOM，tokenizer若只返回生成头而无结束消息会在构造期明确失败。
        try:
            final_eom = len(assistant_probe) - 1 - assistant_probe[::-1].index(self.eom_id)
        except ValueError as exc:
            raise ValueError("Kimi-K3 assistant probe is missing <|end_of_msg|>") from exc

        prior_eoms = [
            index
            for index, token_id in enumerate(assistant_probe[:final_eom])
            if token_id == self.eom_id
        ]
        search_start = prior_eoms[-1] + 1 if prior_eoms else 0
        try:
            header_start = assistant_probe.index(self.open_id, search_start, final_eom)
            header_end = assistant_probe.index(self.sep_id, header_start + 1, final_eom)
        except ValueError as exc:
            raise ValueError(
                "Kimi-K3 assistant probe is missing its outer <|open|>...<|sep|> header"
            ) from exc

        # 这里只取外层 header，不拿正文中的嵌套 open/close 当角色；从末个 EOM 往前定位，
        # 是为了排除 tokenizer 为 thinking effort 自动加在前面的系统消息。
        header = assistant_probe[header_start:header_end]
        if not header or header[0] != self.open_id:
            raise ValueError("Could not derive a valid Kimi-K3 assistant header")
        return header

    # 确认 assistant probe 有一个正文区间，再对比普通 user 和含控制符字面量 user 的特殊 ID 计数。
    # 若用户内容增加结构 token 计数，就无法可靠识别角色边界，应拒绝该 tokenizer 契约。
    def _validate_tokenizer_contract(self, assistant_probe: list[int]) -> None:
        # 构造期通过静态probe验证mask扫描所依赖的token隔离，
        # 并非所有实际行都重新跑同一探测；更换tokenizer实现应重新实例化renderer并检查缓存版本。
        spans = self._assistant_spans(assistant_probe)
        if len(spans) != 1 or self.eom_id not in assistant_probe:
            raise ValueError(
                "Kimi-K3 tokenizer output does not contain the expected assistant header/EOM"
            )

        clean_probe = self._apply_chat_template(
            [{"role": "user", "content": "renderer contract probe"}],
            tools=None,
        )
        injection_probe = self._apply_chat_template(
            [
                {
                    "role": "user",
                    "content": "renderer <|open|><|close|><|sep|><|end_of_msg|> contract probe",
                }
            ],
            tools=None,
        )
        # 这是有限的协议探测：比较四种控制 ID 的计数，不是对任意文本/工具载荷的形式化证明。
        # 测试用 stub 的字符编码与真实 checkpoint 的 BPE 不同，不能据此保证任意 tokenizer 的分词边界。
        for token_id, token in (
            (self.open_id, self._OPEN_TOKEN),
            (self.close_id, self._CLOSE_TOKEN),
            (self.sep_id, self._SEP_TOKEN),
            (self.eom_id, self._EOM_TOKEN),
        ):
            if clean_probe.count(token_id) != injection_probe.count(token_id):
                raise ValueError(
                    f"Kimi-K3 tokenizer encoded a user-supplied {token!r} as a control token"
                )

    # 顺序扫描真实 header，跨过 sep 后开始正文，到 end_of_msg 前结束，返回半开区间 [start,end)。
    def _assistant_spans(self, input_ids: list[int]) -> list[tuple[int, int]]:
        """Return assistant body spans as half-open ``(start, end)`` pairs."""
        # 找到一条assistant后直接跳到其EOM之后，正文里的嵌套XTML不会另当外层assistant扫描；
        # 这依赖用户字面控制符不被编码为控制ID，前面的probe正是验证这一前提。
        spans: list[tuple[int, int]] = []
        header_len = len(self.assistant_header_ids)
        i = 0
        while i <= len(input_ids) - header_len:
            if input_ids[i : i + header_len] != self.assistant_header_ids:
                i += 1
                continue

            # header 后可带 name 等属性，因此静态扫描先找 sep，不假定它紧挨固定 header。
            # 例如 [H...,name属性,SEP,答案,CLOSE,EOM]，属性/SEP 不监督，答案和 CLOSE 都在正文区间。
            body_start = i + header_len
            while body_start < len(input_ids) and input_ids[body_start] != self.sep_id:
                body_start += 1
            if body_start == len(input_ids):
                raise ValueError("Kimi-K3 assistant header is missing its <|sep|> terminator")
            body_start += 1

            body_end = body_start
            while body_end < len(input_ids) and input_ids[body_end] != self.eom_id:
                body_end += 1
            # 找不到 EOM 时 body_end=len(input_ids)，仍保留到尾部；缺 sep 才在上面抛错。
            # CLOSE 不是停止条件：所谓“正文”不等于仅自然语言字符，还包括正文内的结构 token。
            spans.append((body_start, body_end))
            i = body_end + 1
        return spans

    # 只把 assistant 正文标一，不含角色头、sep 或 end_of_msg；可仅保留最后一个区间。
    def compute_loss_mask(
        self,
        input_ids: list[int],
        *,
        last_turn_only: bool = False,
    ) -> list[int]:
        """Mask assistant bodies, excluding their header and end-of-message token."""
        # 例外层token=[H,SEP,A,B,CLOSE,EOM]且H占一个槽，正文区间[2,5)，
        # mask为001110：CLOSE仍监督，EOM不监督；训练语义不能简化成只标自然语言词。
        spans = self._assistant_spans(input_ids)
        if last_turn_only and spans:
            spans = spans[-1:]

        loss_mask = [0] * len(input_ids)
        for start, end in spans:
            loss_mask[start:end] = [1] * (end - start)
        return loss_mask

    # 训练侧通用 matcher 在 header 后立即监督，所以返回的 header 特意包含 sep，避免监督结构分隔符。
    def get_assistant_token_ids(self) -> tuple[list[int], list[int], int]:
        """Return the K3-aware matcher contract for post-vLLM token IDs.

        K3's derived ``assistant_header_ids`` intentionally stops before the
        outer ``<|sep|>`` token because :meth:`_assistant_spans` validates that
        delimiter separately. The generic training-side matcher starts
        supervision immediately after its header match, so include ``sep_id``
        in the returned header to keep that structural token masked out.
        """
        # 假设结构是 [open, assistant, sep, 内容, eom]，静态 span 从 sep 后开始。
        # 动态 matcher 也必须匹配到 sep 才开始监督，否则会把结构 token 错标为回答内容。
        # 动态 matcher 匹配固定连续 header+sep；若远端流在两者间插入 name 属性，
        # 不具备上方 _assistant_spans 的“向后找 sep”能力，不能据普通无属性样本测试推断两者总等价。
        # utils.processing.get_assistant_token_ids将此契约交给训练侧动态matcher；
        # 返回的新header列表包含sep且skip=0，不需要再按换行字符数额外跳过token。
        return [*self.assistant_header_ids, self.sep_id], [self.eom_id], 0

    # 先校验样本生成选项并完整编码、计算 mask，再对两者执行相同右截断。
    # 先求区间再截断可保留截断点之前的正文监督，并确保 ID 与 mask 长度一致。
    def render(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_seq_length: int,
        last_turn_only: bool = False,
        generation_config: dict[str, Any] | None = None,
    ) -> tuple[list[int], list[int]]:
        # dataset._tokenize_single随后按sum(loss_mask)过滤并pack；
        # 本方法只截断、不padding，空监督仍以等长列表返回，让worker统一执行最少监督token策略。
        if not isinstance(max_seq_length, int) or max_seq_length <= 0:
            raise ValueError(f"max_seq_length must be a positive integer, got {max_seq_length!r}")

        thinking, thinking_effort = self._resolve_generation_config(generation_config)
        if not thinking:
            self._validate_disabled_thinking_messages(messages)
        input_ids = self._apply_chat_template(
            messages,
            tools,
            thinking=thinking,
            thinking_effort=thinking_effort,
        )
        # 若两轮回答在 [10,15)、[90,95)，last_turn_only=True 且 max_seq_length=80，
        # 截断后 mask 全零；不会回退监督第一轮。数据 worker 随后将该样本过滤。
        loss_mask = self.compute_loss_mask(input_ids, last_turn_only=last_turn_only)
        if len(input_ids) != len(loss_mask):
            raise RuntimeError("Kimi-K3 renderer produced mismatched input_ids and loss_mask")
        return input_ids[:max_seq_length], loss_mask[:max_seq_length]
