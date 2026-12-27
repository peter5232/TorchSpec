# 中文导读：离线回放格式由 dataset.json（语义）、manifest.jsonl（索引）和 samples/*.pt（张量）组成。
# 先昂贵地采集一次 teacher 特征，之后训练反复回放；代价是磁盘容量和读写吞吐。
# 最后层是否已过 norm 随数据保存，不能根据当前选中的 offline 后端重新猜测。

"""Small on-disk dataset used by offline replay."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch

OFFLINE_SCHEMA_VERSION = 1
_TENSOR_NAMES = ("input_ids", "hidden_states", "target", "last_hidden_states")


# 维护 train/eval 两个清单及按 data_id 查询的索引；载入清单时不把全部张量读进内存。
class OfflineDataset:
    """Read and append replay records.

    The format intentionally has only three parts: ``dataset.json``, one
    ``manifest.jsonl``, and self-describing ``samples/*.pt`` files.
    """

    # 可创建或打开目录，校验格式版本、norm 约定、split、ID 唯一性和文件路径。
    # overwrite=True 会删除已有目录；普通读取不覆盖。索引路径须位于数据根目录内。
    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        create: bool = False,
        last_hidden_states_prenorm: bool | None = None,
        overwrite: bool = False,
    ) -> None:
        # materialize用create写元信息，saving actor及replay engine分别重新打开并建立索引；
        # 各实例读取的是构造时manifest快照，一个实例append不会自动更新其他实例的内存_rows。
        self.root = Path(root).expanduser().resolve()
        if overwrite and self.root.exists():
            shutil.rmtree(self.root)

        metadata_path = self.root / "dataset.json"
        if create and not metadata_path.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            metadata_path.write_text(
                json.dumps(
                    {
                        "version": OFFLINE_SCHEMA_VERSION,
                        "last_hidden_states_prenorm": last_hidden_states_prenorm,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Offline dataset not found: {metadata_path}")

        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if self.metadata.get("version") != OFFLINE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported offline dataset version {self.metadata.get('version')!r}"
            )
        if (
            create
            and last_hidden_states_prenorm is not None
            and self.metadata.get("last_hidden_states_prenorm") != last_hidden_states_prenorm
        ):
            raise ValueError("Offline dataset uses a different hidden-state representation")

        # 元数据只记录 schema 与 norm 约定，没有 teacher 权重/层号/tokenizer 的指纹。
        # 能打开目录不等于能证明它与当前训练配置完全兼容；这些语义仍由生成与训练配置保持一致。
        self._rows: dict[str, list[dict[str, str]]] = {"train": [], "eval": []}
        self._by_id: dict[str, dict[str, str]] = {}
        manifest = self.root / "manifest.jsonl"
        if manifest.exists():
            with manifest.open(encoding="utf-8") as stream:
                for lineno, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    # manifest 是恢复时的记录来源，不扫描 samples/ 猜测完成进度。
                    # 末尾损坏的 JSON 行会直接报错；这里没有忽略残行、修复清单或找回孤立文件的逻辑。
                    row = json.loads(line)
                    split = row.get("split")
                    data_id = str(row.get("data_id"))
                    if split not in self._rows:
                        raise ValueError(f"Invalid split in {manifest}:{lineno}")
                    if data_id in self._by_id:
                        raise ValueError(f"Duplicate data_id {data_id!r} in {manifest}")
                    path = (self.root / row["file"]).resolve()
                    if self.root not in path.parents or not path.is_file():
                        raise FileNotFoundError(f"Offline sample not found: {path}")
                    item = {
                        "split": split,
                        "data_id": data_id,
                        "file": row["file"],
                        "seq_len": row["seq_len"],
                    }
                    # 一条清单同时进入 split 顺序表和全局 ID 表；ID 不能只在 split 内唯一。
                    # 如 train 的 "42" 已存在，eval 不能也叫 "42"，否则回放按 ID 查询无法区分。
                    self._rows[split].append(item)
                    self._by_id[data_id] = item

    # 返回指定 split 的列表副本，调用者重排列表不改变内部顺序；行字典仍是浅共享。
    def rows(self, split: str) -> list[dict[str, str]]:
        # controller构造离线输入和replay engine建立ID映射都用它；
        # 返回行仍共享字典，修改row.file/data_id可影响原索引，调用者应把它视作只读描述符。
        return list(self._rows[split])

    # 生成 split 内 ID 集合，供去重或恢复处理进度。
    def ids(self, split: str) -> set[str]:
        # 返回集合适合去重，丢弃manifest顺序；当前materialize没有用它跳过已完成的teacher计算，
        # 实际续写去重发生在append，不能把提供此接口等同于已实现计算断点续跑。
        return {row["data_id"] for row in self._rows[split]}

    # 返回清单条数，不扫描张量文件，也不重新校验磁盘内容。
    def count(self, split: str) -> int:
        # saving_actor.counts用它汇报持久化索引条数；
        # 其他进程刚追加的记录不会自动计入，只有本对象append或重新打开才更新快照。
        return len(self._rows[split])

    # 按 ID/清单项使用 CPU mmap 读取张量字典，验证 ID 及必要的输入/辅助特征。
    # mmap 减少立即读取全部文件的压力，实际访问页面时仍可能发生磁盘 I/O。
    def load(self, row_or_id: dict[str, str] | str) -> dict[str, Any]:
        # replay按ID查得内部行后调用；若外部直接传任意row字典，此处不重复构造时的路径范围校验，
        # 因此应使用本数据集返回的可信行，而非把任意file字段当作经过验证的manifest项。
        row = self._by_id[str(row_or_id)] if isinstance(row_or_id, str) else row_or_id
        path = self.root / row["file"]
        # 清单只提供路径/长度，dtype 与真实 shape 来自 .pt 张量本身。
        # 如 input_ids=[1,4]、hidden_states=[1,4,6]，这里只恢复这些原尺寸，不做 padding/左移。
        record = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(record, dict):
            raise ValueError(f"Offline sample must contain a dict: {path}")
        if str(record.get("data_id")) != row["data_id"]:
            raise ValueError(f"Offline sample data_id does not match manifest: {path}")
        if not all(
            isinstance(record.get(name), torch.Tensor) for name in ("input_ids", "hidden_states")
        ):
            raise ValueError(f"Offline sample has missing tensors: {path}")
        # 这里只检查 ID 和两项必需张量的类型，不校验 seq_len、各张量时间维一致或 hidden 宽度。
        # 可选 target/last_hidden_states 缺失是合法格式，但是否足够训练某种 loss 由下游决定。
        return record

    # 已存在同 split 的 ID 返回 False；新样本 detach 后存 CPU 连续张量，再提交清单记录。
    # 先写临时文件并原子替换，随后 fsync 清单，避免清单指向尚未写好的半文件。
    # 文件名用 ID 哈希；它是命名策略，不是张量内容校验。这里按单写者使用，没有多写者锁。
    def append(
        self,
        split: str,
        *,
        data_id: str,
        tensors: dict[str, torch.Tensor | None],
        packed_loss_mask: str | None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        # OfflineSavingActor单写者同步调用；磁盘文件命名只由data_id决定，
        # 同split重复ID会保留旧样本，即使本次teacher、mask或metadata已不同也不会替换内容。
        if split not in self._rows:
            raise ValueError(f"Unknown offline split: {split!r}")
        data_id = str(data_id)
        if data_id in self._by_id:
            if self._by_id[data_id]["split"] != split:
                raise ValueError(f"data_id {data_id!r} already exists in another split")
            # 同 split 重复 ID 在读取新 tensors 之前就返回：不会比较内容，也不会更新旧 mask/metadata。
            # 所谓续写去重是保留第一次记录，不是用相同 ID 刷新教师特征。
            return False

        # 只保留四个传输字段；to_tensor_dict 可能附带 input_ids_cpu/loss_mask，
        # 它们不写入文件，监督范围单独保存 packed_loss_mask。detach 不会改变数值或 dtype；
        # 已是 CPU 连续张量时也未必复制，所以调用者须等本次同步 torch.save 完成后才复用缓冲。
        saved = {
            name: value.detach().cpu().contiguous()
            for name, value in tensors.items()
            if name in _TENSOR_NAMES and isinstance(value, torch.Tensor)
        }
        if not {"input_ids", "hidden_states"}.issubset(saved):
            raise ValueError(f"Offline sample {data_id!r} has missing tensors")

        relative = Path("samples") / f"{hashlib.sha1(data_id.encode()).hexdigest()}.pt"
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            **saved,
            "data_id": data_id,
            "packed_loss_mask": packed_loss_mask,
            "metadata": dict(metadata or {}),
        }
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
        os.close(fd)
        try:
            torch.save(record, temporary)
            # 发布最终文件名之前内容已完成写入；消费者通过清单发现文件时应看到完整记录。
            # 但样本文件和清单不是一个跨文件事务，异常可能留下未被清单引用的孤立文件。
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

        # 例：单样本 input_ids.shape=(1,4) 时 seq_len=4；用的是 numel 而非 shape[-1]。
        # 因而本格式按一条记录一个样本使用，不应把 B>1 的整个 batch 当成一条记录追加。
        row = {
            "split": split,
            "data_id": data_id,
            "file": relative.as_posix(),
            "seq_len": int(saved["input_ids"].numel()),
        }
        with (self.root / "manifest.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        # 只有清单 flush/fsync 成功后才更新本进程索引。若文件替换成功而清单提交失败，
        # 重启会看不到该 ID，后续同 ID 追加可覆盖孤立 .pt；此处不会自动重试或扫描恢复。
        # 样本文件和目录没有显式 fsync；os.replace 的原子命名不等于断电后的跨文件持久事务。
        self._rows[split].append(row)
        self._by_id[data_id] = row
        return True


# 用数据记录的 pre/post norm 语义覆盖运行参数；缺少该字段立即失败，避免 teacher 概率算错。
def configure_offline_args(dataset: OfflineDataset, args) -> None:
    """Use the representation detail recorded with the tensors."""
    # train_entry及OfflineReplayEngine.init依据磁盘语义调用；
    # 只要求字段非None再bool转换，字符串"false"也为True，格式生产者应写真正JSON布尔值。
    value = dataset.metadata.get("last_hidden_states_prenorm")
    if value is None:
        raise ValueError("Offline dataset does not declare last_hidden_states_prenorm")
    args.last_hidden_states_prenorm = bool(value)
