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

# 管理可复用的 CPU pinned/GPU 字节缓冲，以及后台 Mooncake 写入的 Future。
# 缓冲池只负责轮转，不自行判断是否可覆写；调用方必须在复用同一指针前等待对应传输结束。

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import torch

from torchspec.utils.logging import logger


# 用 uint8 pinned CPU 张量拥有一段稳定字节内存；RDMA 注册由上层 store 完成，而不是构造器自动完成。
class HostBuffer:
    """
    RDMA-registered host buffer using pinned CPU memory.

    Provides a reusable buffer for zero-copy transfers to Mooncake Store.
    """

    # 按字节分配 page-locked 主机张量并记录地址，使 CUDA 可以直接异步复制到目的内存。
    def __init__(self, size: int):
        # MooncakeHiddenStateStore.setup 经 HostBufferPool 分配本对象；size 的单位是字节，
        # 不是 token 数。pin_memory 是 CUDA 拷贝条件，网络注册要等 store._register_buffer。
        self.size = size
        # Allocate pinned CPU memory for RDMA compatibility
        self._tensor = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        self._ptr = self._tensor.data_ptr()

    # 返回底层分配首地址供原生传输接口使用；它不是可跨机器直接解引用的 Python 数据。
    @property
    def ptr(self) -> int:
        # AsyncPutManager 用这个基址认领整块在途缓冲；即使只发送尾部切片，也不能拿切片地址代替。
        return self._ptr

    # 把连续张量按字节复制到指定偏移，检查容量并返回实际字节数；non_blocking 只入队，不代表数据已可交给网卡读取。
    def copy_from_tensor(self, tensor: torch.Tensor, offset: int = 0) -> int:
        """
        Copy tensor data into this host buffer at the given offset.

        Returns the number of bytes copied.
        """
        # 按层切出的 [S,H] 常跨过同 token 的其他层，stride 可能是 [L*H,1]。
        # 先 contiguous 才能按逻辑顺序发送；view(uint8) 重解释位模式，不把浮点数转换成整数值。
        # EagleMooncakeStore._stage_tensors_into_buffer 依次传入累计 offset；返回值供下一字段递增，
        # 不会为 dtype 自动插入对齐空隙，提交时每个键都要配上自己那一段的地址和长度。
        tensor = tensor.contiguous()
        nbytes = tensor.numel() * tensor.element_size()

        if offset + nbytes > self.size:
            raise ValueError(f"Buffer overflow: need {offset + nbytes}, have {self.size}")

        # Get a view into our buffer at the right offset
        host_view = self._tensor[offset : offset + nbytes]

        # PyTorch .copy_() handles CUDA→pinned-CPU directly in one DMA.
        # No need for .cpu() which would create an intermediate unpinned copy.
        # The destination is pinned, so CUDA sources can enqueue the DtoH copy
        # on the caller's copy stream.  AsyncPutManager waits on the recorded
        # copy_done event before handing the buffer to Mooncake.
        host_view.copy_(tensor.view(torch.uint8).view(-1), non_blocking=True)

        return nbytes

    # 释放持有的张量并将地址归零；调用者须已确保没有 CUDA 拷贝或后台 put 还在使用它。
    def free(self) -> None:
        # 本方法不调用 Mooncake.unregister_buffer；释放 Python 分配与注销网卡注册是两层操作，
        # 正常由 store.close 在排空任务后统一收尾，不能在 put 期间单独调用。
        if self._tensor is not None:
            del self._tensor
            self._tensor = None
            self._ptr = 0

    # 对象析构时调用同一释放逻辑，作为显式生命周期清理之外的兜底。
    def __del__(self):
        # 正常显式 free 后这里再次进入会因 _tensor=None 成为空操作；析构不是异步任务完成通知。
        self.free()


# 固定数量缓冲形成环形复用，容量限制给生产速度提供背压，而不是无限积累复制任务。
class HostBufferPool:
    """
    Pool of RDMA-registered host buffers for tensor storage.
    """

    # 仅记录单块大小、块数和当前下标，实际 pinned 内存在 initialize 中申请。
    def __init__(self, buffer_size: int = 4 * 1024**3, pool_size: int = 2):
        # 池属于单个 store，_current_idx 是本进程轮转游标，与请求 ID、GPU rank 均无关。
        self.buffer_size = buffer_size
        self.pool_size = pool_size
        self._buffers: List[HostBuffer] = []
        self._current_idx = 0

    # 一次预分配所有主机缓冲，后续样本复用这些分配以避免反复注册内存。
    def initialize(self) -> None:
        """Pre-allocate all buffers."""
        # setup 会显式调用一次；这里没有幂等保护，重复调用会追加 pool_size 块而不是替换原池。
        for _ in range(self.pool_size):
            self._buffers.append(HostBuffer(self.buffer_size))
        logger.info(
            "Initialized host buffer pool: %s x %.1fGB",
            self.pool_size,
            self.buffer_size / (1024**3),
        )

    # 按轮转取下一块，池为空则初始化；它不会等待旧写入，等待责任在 AsyncPutManager。
    def get_buffer(self) -> HostBuffer:
        """Get the next buffer (round-robin)."""
        # 这里只借出 HostBuffer 引用，不从列表摘除；发送方必须保持“取块→等旧任务→覆写”的顺序。
        if not self._buffers:
            self.initialize()
        # 两块缓冲 A/B 可先后装入两批数据；第三批再次拿到 A 时，
        # 上层 wait_for_buffer(A.ptr) 会等第一批传输结束，避免用新数据覆盖网卡还在读的旧数据。
        buf = self._buffers[self._current_idx]
        self._current_idx = (self._current_idx + 1) % len(self._buffers)
        return buf

    # 逐块释放主机内存并清空列表；上层先 drain 后台任务才能安全调用。
    def shutdown(self) -> None:
        # 清空后 _current_idx 未归零；本对象设计用于关闭后丢弃，不能把 shutdown 当作任意游标的重置操作。
        for buf in self._buffers:
            buf.free()
        self._buffers.clear()


# 按拥有缓冲的基址记录 Future，将 CUDA 拷贝完成等待和 RDMA 写入移到后台线程。
class AsyncPutManager:
    """Runs batch_put_from on a background thread so the caller can return immediately.

    Tracks one in-flight ``Future`` per host-buffer pointer.  Before a buffer is
    reused the caller must call :meth:`wait_for_buffer` to block until the
    previous transfer on that buffer completes.

    Multiple worker threads are used so DtoH-copy and event-synchronization can
    overlap, but ``batch_put_from`` calls are serialized with ``_put_lock``
    because ``MooncakeDistributedStore`` is not thread-safe for concurrent puts.
    """

    # 建立线程池、在途表和首个错误槽；put 锁串行化原生 store 调用，多个线程仍可重叠等待 CUDA 事件。
    def __init__(self, store: Any, max_workers: int = 1, replicate_config: Any = None):
        # Eagle store 以 host pool 大小设置线程数；_in_flight 由提交调用线程维护，
        # _put_lock 只保护原生 store 的并发 put，不让整个管理器自动成为多生产者安全队列。
        self._store = store
        self._replicate_config = replicate_config
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="async_put")
        self._in_flight: Dict[int, Future] = {}
        self._last_error: Optional[BaseException] = None
        self._put_lock = threading.Lock()

    # 取出并清空缓存的异常后重新抛出，使异步失败在调用线程可见且不会永久重复报告。
    def check_last_error(self) -> None:
        """Re-raise the first async failure that hasn't been surfaced yet."""
        # flush、缓冲复用路径会调用此入口；清槽只代表已向调用方报告，不撤销失败批次已经写出的对象。
        if self._last_error is not None:
            err = self._last_error
            self._last_error = None
            raise err

    # 只检查已完成的 Future，回收成功项并上报失败，不等待正在传输的缓冲。
    def check_errors(self) -> None:
        """Surface completed async failures without waiting for active puts.

        Successful completed futures are retired here as well, which makes
        their host buffers immediately reusable.  Futures that are still
        running remain in ``_in_flight`` and this method returns immediately.
        """
        # connector.wait_for_save/get_finished 经 store.check_async_errors 调用这里；
        # 因此函数名中的检查只观察已完成任务，不应改成逐 Future 阻塞等待。
        self.check_last_error()
        for buffer_ptr, future in list(self._in_flight.items()):
            if not future.done():
                continue
            self._in_flight.pop(buffer_ptr, None)
            try:
                future.result()
            except Exception as exc:
                self._last_error = exc
                self.check_last_error()

    # 阻塞等待指定基址的旧任务，完成后才允许写入新样本；这是缓冲轮转时真正的背压点。
    def wait_for_buffer(self, buffer_ptr: int) -> None:
        """Block until the in-flight transfer using *buffer_ptr* finishes.

        Raises the original exception if the transfer failed.
        """
        # pop 在等待之前执行：即使 Future.result 抛错，也不会留下此 Future 等下次再次等待；
        # 异常另存 _last_error，调用方若捕获后继续生产仍须处理该错误槽。
        future = self._in_flight.pop(buffer_ptr, None)
        if future is None:
            return
        try:
            future.result()
        except Exception as exc:
            self._last_error = exc
            raise

    # 提交指针、长度及可选 CUDA 事件到线程池，以拥有整块内存的基址登记任务，而非每个子张量的偏移地址。
    def submit(
        self,
        keys: List[str],
        buffer_ptrs: List[int],
        sizes: List[int],
        owner_buffer_ptr: int,
        wait_event: Optional[Any] = None,
        device_index: Optional[int] = None,
    ) -> None:
        """Submit a ``batch_put_from`` to the background thread.

        *owner_buffer_ptr* is the base pointer of the host buffer that owns the
        staged data — used as the key for :meth:`wait_for_buffer`.

        *wait_event* is an optional CUDA event to synchronize on before the
        RDMA transfer (used when DtoH staging runs on a separate stream).

        *device_index* is the CUDA device ordinal that owns *wait_event*.
        Worker threads do not inherit the caller's device context, so the
        worker must call ``torch.cuda.set_device`` before synchronizing.

        GPU tensor lifetime is managed by the caller via
        ``record_stream`` — the CUDA caching allocator keeps the underlying
        memory alive until the copy stream passes the recorded point.
        """
        # 返回 None 而非 Future，是因为释放条件由 owner_buffer_ptr 统一管理；
        # 调用者不能靠 submit 正常返回就宣布 keys 在远端已经可读。
        future = self._executor.submit(
            self._do_put, keys, buffer_ptrs, sizes, wait_event, device_index
        )
        # 比如 hs/ids 地址分别为 P、P+192，两者都占用基址 P 的同一缓冲。
        # 只能登记一次 P；若按子地址登记，池轮回到 P 时可能漏等仍在读取 ids 的传输。
        # 调用者必须先 wait_for_buffer(P)，否则覆盖这里的旧 Future 会丢失旧任务的等待入口。
        self._in_flight[owner_buffer_ptr] = future

    # 后台线程先选择事件所属 GPU 并等待 DtoH 完成，再在锁内调用 batch_put_from；任一写入失败就尽力清理整批键并报错。
    def _do_put(
        self,
        keys: List[str],
        buffer_ptrs: List[int],
        sizes: List[int],
        wait_event: Optional[Any] = None,
        device_index: Optional[int] = None,
    ) -> None:
        # 这里只持有地址整数、长度和事件，不拥有 HostBuffer；池和上层 shutdown 顺序才确保地址有效。
        # 原生调用直接抛出的异常会落入 Future，下面的逐返回码清理只覆盖正常返回错误码的情况。
        if wait_event is not None:
            if device_index is not None:
                torch.cuda.set_device(device_index)
            wait_event.synchronize()
        # 等事件发生在加锁之前：B 的 CPU 拷贝未完成时，不必挡住已就绪 A 的网络写入。
        # 此处的锁只保护原生 put 调用；它既不锁 GPU 页，也不替代前面的 CUDA 事件。
        with self._put_lock:
            if self._replicate_config is not None:
                results = self._store.batch_put_from(
                    keys, buffer_ptrs, sizes, config=self._replicate_config
                )
            else:
                results = self._store.batch_put_from(keys, buffer_ptrs, sizes)
        # 一批含 hs 和 ids 时，可能 hs 成功、ids 失败；不能把成功的那个字段当作完整样本。
        # 清理是尽力补偿，失败仍由 Future.result() 回到生产线程，并非远端原子事务。
        failures = [(k, r) for k, r in zip(keys, results) if r != 0]
        if failures:
            try:
                self._store.batch_remove(keys, force=True)
            except Exception:
                logger.warning(
                    "Failed to cleanup keys after async batch_put_from failure: %s",
                    keys,
                    exc_info=True,
                )
            detail = ", ".join(f"{k} (code={r})" for k, r in failures)
            raise RuntimeError(f"async batch_put_from failed: {detail}")

    # 等待全部在途任务，把首个异常缓存给后续 check_last_error，同时清空在途表；本方法自身只记录异常。
    def drain(self) -> None:
        """Wait for every in-flight transfer to finish."""
        # 即使 A 失败也继续等 B：若在第一处异常提前退出，上层 shutdown 释放 B 会与网卡读并发。
        # 这里只保存首个错误；EagleMooncakeStore.flush 在 drain 之后显式检查并抛出它。
        # 此遍历使用快照，要求上层已停止新增提交；它不是与其他生产线程同时运行的全局停机屏障。
        for ptr, future in list(self._in_flight.items()):
            try:
                future.result()
            except Exception as exc:
                if self._last_error is None:
                    self._last_error = exc
                logger.warning("async put error during drain: %s", exc)
        self._in_flight.clear()

    # 先排空已提交工作再关闭线程池，保证缓冲释放前不再有后台读访问。
    def shutdown(self) -> None:
        """Drain pending work and shut down the thread pool."""
        # store.close 调用本方法后才释放发送区；drain 记录的错误在此不重抛，
        # 需要确认发布成功的业务边界应使用 EagleMooncakeStore.flush。
        self.drain()
        self._executor.shutdown(wait=True)


# GPU 发送和接收缓冲的共同拥有者；以 uint8 表示原始字节，具体 dtype 在解释张量时恢复。
class _GPUBuffer:
    """Base class for RDMA-registered GPU buffers (send and receive).

    Provides allocation, pointer access, free, and lazy initialization.
    Subclasses add direction-specific methods (copy_from_tensor, get_slice).
    """

    _label: str = "GPU"  # overridden by subclasses for log messages

    # 保存字节容量和设备但不立即分配显存；首地址为零表示尚未初始化。
    def __init__(self, size: int, device: torch.device = None):
        # 默认 cuda 设备在后续 initialize 分配时解析；store 应在正确设备上下文完成 setup，
        # 不能把这个对象的 device 当成远端推理 GPU 的标识。
        self.size = size
        self.device = torch.device(device) if device is not None else torch.device("cuda")
        self._tensor: Optional[torch.Tensor] = None
        self._ptr: int = 0
        self._initialized = False

    # 在指定设备申请连续字节张量，初始化标志避免重复申请；注册 RDMA 仍由 store 负责。
    def initialize(self) -> None:
        # 接收和发送子类共享这一分配过程，_label 只影响日志；每个对象各自拥有一块显存，不能混用首地址。
        if self._initialized:
            return
        self._tensor = torch.empty(self.size, dtype=torch.uint8, device=self.device)
        self._ptr = self._tensor.data_ptr()
        self._initialized = True
        logger.info(
            "Initialized %s buffer: %.1fMB on %s",
            self._label,
            self.size / (1024**2),
            self.device,
        )

    # 返回 GPU 内存基址，供已经注册该分配的传输引擎使用。
    @property
    def ptr(self) -> int:
        # 返回零表示尚未分配或已经 free；读取属性不会触发 initialize，也不会保证网卡注册成功。
        return self._ptr

    # 清空显存张量、地址和初始化标志；释放前必须由上层完成传输同步。
    def free(self) -> None:
        # 仅释放本对象持有的引用；若消费者还持有 get_slice 返回的 view，PyTorch 存储可能继续存活，
        # 但这不延长原生客户端注册状态的有效期。
        if self._tensor is not None:
            del self._tensor
            self._tensor = None
            self._ptr = 0
            self._initialized = False

    # 析构时回收显存引用，不能替代上层对在途 RDMA 的等待。
    def __del__(self):
        # store 的显式关闭流程已负责等待；这里无法推断外部 RDMA 是否仍在读写，只能回收本地引用。
        self.free()


# 承接远端张量的可复用接收区；切片是共享内存视图，下一次接收可覆盖旧内容。
class GPUReceiveBuffer(_GPUBuffer):
    """RDMA-registered GPU buffer for receiving tensors via GPU Direct RDMA.

    Allocates contiguous GPU memory that can be registered with Mooncake
    for direct RDMA transfers without CPU involvement.
    """

    _label = "GPU receive"

    # 返回 [offset, offset+size) 的字节视图，不复制；上层随后 view(dtype) 和 reshape 解释形状。
    def get_slice(self, offset: int, size: int) -> torch.Tensor:
        """Get a slice of the buffer as a tensor view."""
        # Eagle store 随后执行 view(dtype).reshape(shape)，offset/size 都是字节坐标。
        # 切片本身不做容量等值校验；上层先用全部 tensor_specs 的总字节数验证接收区大小。
        if not self._initialized:
            raise RuntimeError("GPU buffer not initialized")
        return self._tensor[offset : offset + size]


# 先用设备内复制把样本放到已注册显存，再供网卡读取，省去隐藏张量的 GPU→CPU 中转。
class GPUSendBuffer(_GPUBuffer):
    """RDMA-registered GPU buffer for sending tensors via GPU Direct RDMA.

    Pre-allocates contiguous GPU memory registered with Mooncake so that
    put operations can stage tensors with a fast GPU-to-GPU copy (~5ms for 1.2GB)
    instead of GPU-to-CPU (~150ms). The NIC reads directly from GPU memory via
    nvidia_peermem (GPU Direct RDMA).
    """

    _label = "GPU send"

    # 检查初始化和容量，按字节把同设备连续源张量拷到发送区；调用返回仅表示 CUDA 操作已提交。
    def copy_from_tensor(self, tensor: torch.Tensor, offset: int = 0) -> int:
        """Copy tensor data into this GPU buffer at the given offset.

        The source tensor must be on the same CUDA device. This is a fast
        GPU-to-GPU copy within device memory.

        Returns the number of bytes copied.
        """
        # Eagle store 在所有字段 staging 后同步 current_stream，再调用同步 batch_put_from；
        # 这一步 copy_ 自身不建立 CUDA stream 与网卡读之间的依赖。
        if not self._initialized:
            raise RuntimeError("GPU send buffer not initialized")

        tensor = tensor.contiguous()
        nbytes = tensor.numel() * tensor.element_size()

        if offset + nbytes > self.size:
            raise ValueError(f"Buffer overflow: need {offset + nbytes}, have {self.size}")

        gpu_view = self._tensor[offset : offset + nbytes]
        gpu_view.copy_(tensor.view(torch.uint8).view(-1))

        return nbytes
