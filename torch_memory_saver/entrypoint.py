import atexit
import ctypes

import numpy as np
import logging
import os
import threading
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from typing import Literal, Optional
import torch
from torch.torch_version import TorchVersion

from .binary_wrapper import BinaryWrapper
from .hooks.base import HookUtilBase, HookMode
from .utils import is_mlu, is_musa, is_xpu

logger = logging.getLogger(__name__)

_TAG_DEFAULT = "default"
CpuBackupBackend = Literal["mmap", "pinned"]
BackupPolicy = Literal["every_pause", "first_pause"]
_pool_state = threading.local()


@contextmanager
def _pool_scope(first_pause_only: bool):
    # Nested allocations can use the outer pool, bypassing first_pause's fresh pool.
    # None means no scope on this thread. Ordinary scopes may already be nested.
    previous = getattr(_pool_state, "first_pause_only", None)
    if previous is not None and (previous or first_pause_only):
        raise RuntimeError("A first_pause region cannot nest with another region() or disable()")
    _pool_state.first_pause_only = first_pause_only
    try:
        yield
    finally:
        _pool_state.first_pause_only = previous


class TorchMemorySaver:
    def __init__(self):
        self._impl_ctor_kwargs = {}
        self._impl: Optional[_TorchMemorySaverImpl] = None

    @contextmanager
    def region(
        self,
        tag: str = _TAG_DEFAULT,
        enable_cpu_backup: bool = False,
        enable_disk_backup: bool = False,
        cpu_backup_backend: Optional[CpuBackupBackend] = None,
        backup_policy: BackupPolicy = "every_pause",
    ):
        """Context manager for memory saving with optional tag.

        enable_disk_backup spills paused memory to files instead of a CPU
        buffer; mutually exclusive with enable_cpu_backup. The target directory is
        process-global (TMS_DISK_BACKUP_DIR or set_disk_backup_dir()), not
        region-scoped. It defaults to /tmp. Use a real disk to bound host memory.

        cpu_backup_backend selects the host shadow when enable_cpu_backup is True:
        "pinned" (default; cudaMallocHost/hipHostMalloc/musaMallocHost) or "mmap"
        (reclaimable RSS on CUDA/MUSA/MLU). ROCm is pinned-only. XPU uses pageable
        malloc and does not take cpu_backup_backend.

        backup_policy="first_pause" (for frozen weights) writes the CPU or disk
        backup on the first pause only and keeps it across resumes until free.
        """
        self._validate_cpu_backup_backend(enable_cpu_backup, cpu_backup_backend)
        self._ensure_initialized()
        assert not (enable_cpu_backup and enable_disk_backup), \
            "enable_cpu_backup and enable_disk_backup are mutually exclusive"
        assert backup_policy in ("every_pause", "first_pause"), f"{backup_policy=}"
        first_pause_only = backup_policy == "first_pause"
        assert not first_pause_only or enable_cpu_backup or enable_disk_backup, \
            "backup_policy='first_pause' requires enable_cpu_backup or enable_disk_backup"
        with _pool_scope(first_pause_only), self._impl.region(
            tag=tag,
            enable_cpu_backup=enable_cpu_backup,
            enable_disk_backup=enable_disk_backup,
            cpu_backup_backend=cpu_backup_backend,
            first_pause_only=first_pause_only,
        ):
            yield

    @contextmanager
    def cuda_graph(
            self,
            cuda_graph, pool=None, stream=None, capture_error_mode='global',
            tag: str = _TAG_DEFAULT, enable_cpu_backup: bool = False,
            cpu_backup_backend: Optional[CpuBackupBackend] = None,
    ):
        """Similar to `torch.cuda.graph`, but ensures memory in it to be pauseable."""
        self._validate_cpu_backup_backend(enable_cpu_backup, cpu_backup_backend)
        self._ensure_initialized()
        with self._impl.cuda_graph(
                cuda_graph=cuda_graph,
                pool=pool, stream=stream, capture_error_mode=capture_error_mode,
                tag=tag, enable_cpu_backup=enable_cpu_backup,
                cpu_backup_backend=cpu_backup_backend,
        ):
            yield

    @contextmanager
    def disable(self):
        self._ensure_initialized()
        with _pool_scope(first_pause_only=False), self._impl.disable():
            yield

    def pause(self, tag: Optional[str] = None):
        """Pause memory for specific tag or all memory if tag is None"""
        self._ensure_initialized()
        self._impl.pause(tag=tag)

    def resume(self, tag: Optional[str] = None):
        """Resume memory for specific tag or all memory if tag is None"""
        self._ensure_initialized()
        self._impl.resume(tag=tag)

    # for compatibility
    @property
    def enabled(self):
        return True

    @property
    def hook_mode(self):
        raise AttributeError

    @hook_mode.setter
    def hook_mode(self, hook_mode: HookMode):
        assert self._impl_ctor_kwargs is not None, "Cannot configure after initialization"
        self._impl_ctor_kwargs["hook_mode"] = hook_mode

    @property
    def memory_margin_bytes(self):
        raise NotImplementedError("Only setter is supported")

    @memory_margin_bytes.setter
    def memory_margin_bytes(self, value: int):
        self._ensure_initialized()
        if self._impl._is_xpu:
            raise NotImplementedError(
                "TorchMemorySaver.memory_margin_bytes is not supported on Intel "
                "XPU: the OOM-margin guard needs a device-wide free-bytes "
                "reading, which the Intel GPU driver does not provide reliably "
                "(free-bytes telemetry is frozen). Manage device memory headroom "
                "outside torch_memory_saver instead."
            )
        self._impl._binary_wrapper.cdll.set_memory_margin_bytes(value)

    @property
    def retain_cpu_backup(self) -> bool:
        self._ensure_initialized()
        return self._impl._binary_wrapper.cdll.tms_get_retain_cpu_backup()

    @retain_cpu_backup.setter
    def retain_cpu_backup(self, value: bool):
        self._ensure_initialized()
        self._impl._binary_wrapper.cdll.tms_set_retain_cpu_backup(value)

    def get_cpu_backup(self, x: torch.Tensor, zero_copy: bool = False):
        self._ensure_initialized()
        return self._impl.get_cpu_backup(x, zero_copy=zero_copy)

    def set_disk_backup_dir(self, path: str):
        """Set the directory for disk backup files (created if needed)."""
        self._ensure_initialized()
        os.makedirs(path, exist_ok=True)
        self._impl._binary_wrapper.cdll.tms_set_disk_backup_dir(path.encode("utf-8"))

    def _validate_cpu_backup_backend(
        self,
        enable_cpu_backup: bool,
        cpu_backup_backend: Optional[CpuBackupBackend],
    ) -> None:
        if cpu_backup_backend is None:
            return
        if cpu_backup_backend not in ("pinned", "mmap"):
            raise ValueError(
                f"cpu_backup_backend must be 'pinned', 'mmap', or None, got {cpu_backup_backend!r}"
            )
        if not enable_cpu_backup:
            raise ValueError("cpu_backup_backend requires enable_cpu_backup=True")
        if is_xpu():
            raise ValueError(
                "cpu_backup_backend is not supported on XPU; host shadows use malloc"
            )
        if cpu_backup_backend == "mmap" and torch.version.hip:
            raise ValueError("cpu_backup_backend='mmap' is not supported on ROCm")

    def _ensure_initialized(self):
        if self._impl is not None:
            return
        self._impl = _TorchMemorySaverImpl(**self._impl_ctor_kwargs)
        del self._impl_ctor_kwargs


class _TorchMemorySaverImpl:
    def __init__(self, hook_mode: HookMode = "preload"):
        self._is_xpu = is_xpu()
        self._is_musa = is_musa()
        if self._is_xpu:
            assert hook_mode == "torch", (
                "XPU only supports hook_mode='torch' (in-process pluggable "
                "allocator); preload/LD_PRELOAD is CUDA-only."
            )
        self._hook_mode = hook_mode
        self._hook_util = HookUtilBase.create(hook_mode=hook_mode)
        self._binary_wrapper = BinaryWrapper(path_binary=self._hook_util.get_path_binary())

        self._device_module = torch.get_device_module()

        if self._is_xpu:
            # Prewarm per-device SYCL contexts before registering the allocator.
            if hasattr(self._binary_wrapper.cdll, "tms_xpu_prewarm_devices"):
                self._binary_wrapper.cdll.tms_xpu_prewarm_devices(
                    self._device_module.device_count()
                )

        self._mem_pools = defaultdict(
            lambda: self._device_module.MemPool(allocator=self._hook_util.get_allocator())
        )
        if self._is_musa:
            # MusaMemPool.use() temporarily replaces the process-global
            # empty_cache, so overlapping disable() scopes are unsupported.
            self._musa_disable_lock = threading.Lock()
            self._musa_region_depth_local = threading.local()

        _sanity_checks(init_enabled=_get_bool_env_var("TMS_INIT_ENABLE"))
        if torch.version.hip or self._is_xpu:
            # HIP/SYCL runtime static dtors may run before MemPool's at exit
            # (destruction-order fiasco); free pools via atexit while runtime alive.
            atexit.register(self._mem_pools.clear)

    @property
    def _musa_region_depth(self) -> int:
        """region() nesting depth on the calling thread (MUSA only)."""
        return getattr(self._musa_region_depth_local, "value", 0)

    @_musa_region_depth.setter
    def _musa_region_depth(self, depth: int) -> None:
        self._musa_region_depth_local.value = depth

    def _validate_region_capabilities(
        self, enable_disk_backup: bool, first_pause_only: bool
    ) -> None:
        if enable_disk_backup:
            if self._is_xpu:
                raise NotImplementedError(
                    "TorchMemorySaver disk backup (enable_disk_backup=True) is not "
                    "supported on Intel XPU; use enable_cpu_backup=True instead."
                )
            if torch.version.hip and int(torch.version.hip.split(".")[0]) < 7:
                raise NotImplementedError("TorchMemorySaver disk backup is not supported on ROCm < 7.0.")
        if first_pause_only:
            if not self._binary_wrapper.cdll.tms_supports_first_pause_only():
                raise NotImplementedError("backup_policy='first_pause' is not supported on this backend.")
            # PyTorch < 2.8 uses device-wide use_mem_pool routing (so another thread's active pool
            # can capture allocations and bypass first_pause's fresh pool) and resolves a MemPool
            # block's deleter from the active pool context on free (pytorch/pytorch#146431).
            if TorchVersion(torch.__version__) < (2, 8, 0):
                raise NotImplementedError("backup_policy='first_pause' requires PyTorch >= 2.8.0.")

    @contextmanager
    def region(
        self,
        tag: str,
        enable_cpu_backup: bool,
        enable_disk_backup: bool,
        cpu_backup_backend: Optional[CpuBackupBackend],
        first_pause_only: bool = False,
    ):
        if is_mlu():
            _sanity_checks()
        self._validate_region_capabilities(enable_disk_backup, first_pause_only)
        device = self._current_device()
        if first_pause_only:
            # A cached pool could reuse blocks whose first backup belongs to an older tensor.
            pool = self._device_module.MemPool(allocator=self._hook_util.get_allocator())
            tracking = _first_pause_regions.track(self._hook_mode, tag)
        else:
            # A MemPool belongs to its creation device and keeps the original CPU backup backend.
            backend = ""
            if enable_cpu_backup:
                backend = cpu_backup_backend or self._binary_wrapper.cdll.tms_get_cpu_backup_backend().decode("utf-8")
            key = (tag, enable_cpu_backup, enable_disk_backup, backend, device)
            pool = self._mem_pools[key]
            tracking = nullcontext()
        with _suspend_cuda_expandable_segments():
            with _use_mem_pool(self._device_module, device, pool, temporary=first_pause_only), tracking:
                del pool
                with self._with_region_config(
                    tag=tag,
                    enable_cpu_backup=enable_cpu_backup,
                    enable_disk_backup=enable_disk_backup,
                    cpu_backup_backend=cpu_backup_backend,
                    first_pause_only=first_pause_only,
                ):
                    yield

    def _current_device(self) -> int:
        return self._device_module.current_device()

    @contextmanager
    def cuda_graph(
        self,
        cuda_graph,
        pool,
        stream,
        capture_error_mode,
        tag: str,
        enable_cpu_backup: bool,
        cpu_backup_backend: Optional[CpuBackupBackend],
    ):
        assert self._hook_mode == "preload", "Only hook_mode=preload supports pauseable CUDA Graph currently"
        if is_mlu():
            _sanity_checks()
        with _suspend_cuda_expandable_segments():
            with self._device_module.graph(cuda_graph, pool=pool, stream=stream, capture_error_mode=capture_error_mode):
                with self._with_region_config(
                    tag=tag,
                    enable_cpu_backup=enable_cpu_backup,
                    cpu_backup_backend=cpu_backup_backend,
                ):
                    yield

    @contextmanager
    def _with_region_config(
        self,
        tag: str,
        enable_cpu_backup: bool,
        cpu_backup_backend: Optional[CpuBackupBackend],
        enable_disk_backup: bool = False,
        first_pause_only: bool = False,
    ):
        cdll = self._binary_wrapper.cdll
        orig_tag = cdll.tms_get_current_tag().decode("utf-8")
        orig_interesting_region = cdll.tms_get_interesting_region()
        orig_enable_cpu_backup = cdll.tms_get_enable_cpu_backup()
        orig_cpu_backup_backend = cdll.tms_get_cpu_backup_backend().decode("utf-8")
        orig_enable_disk_backup = cdll.tms_get_enable_disk_backup()
        orig_first_pause_only = cdll.tms_get_first_pause_only()
        expected_cpu_backup_backend = cpu_backup_backend or orig_cpu_backup_backend

        self._binary_wrapper.set_config(
            tag=tag,
            interesting_region=True,
            enable_cpu_backup=enable_cpu_backup,
            cpu_backup_backend=cpu_backup_backend,
            enable_disk_backup=enable_disk_backup,
            first_pause_only=first_pause_only,
        )

        if self._is_musa:
            # Track nesting on MUSA so disable() rejects a region-enclosed scope instead of nesting two MemPool scopes.
            musa_region_depth = self._musa_region_depth
        try:
            if self._is_musa:
                self._musa_region_depth = musa_region_depth + 1
            yield
        finally:
            if self._is_musa:
                self._musa_region_depth = musa_region_depth
            assert cdll.tms_get_interesting_region()
            assert cdll.tms_get_enable_cpu_backup() == enable_cpu_backup
            assert (
                cdll.tms_get_cpu_backup_backend().decode("utf-8")
                == expected_cpu_backup_backend
            )
            assert cdll.tms_get_enable_disk_backup() == enable_disk_backup
            assert cdll.tms_get_current_tag().decode("utf-8") == tag
            assert cdll.tms_get_first_pause_only() == first_pause_only
            self._binary_wrapper.set_config(
                tag=orig_tag,
                interesting_region=orig_interesting_region,
                enable_cpu_backup=orig_enable_cpu_backup,
                cpu_backup_backend=orig_cpu_backup_backend,
                enable_disk_backup=orig_enable_disk_backup,
                first_pause_only=orig_first_pause_only,
            )

    @contextmanager
    def disable(self, dispose_mem_pool_after_use: bool = True):
        if self._is_xpu:
            raise NotImplementedError(
                "TorchMemorySaver.disable() is not supported on Intel XPU. "
                "Allocate outside a region() instead of using disable()."
            )
        if self._is_musa:
            with self._musa_disable(dispose_mem_pool_after_use):
                yield
            return

        assert dispose_mem_pool_after_use, "Only dispose_mem_pool_after_use=true is supported now"
        assert self._binary_wrapper.cdll.tms_get_interesting_region(), "disable() should be called only when tms is active"

        self._binary_wrapper.cdll.tms_set_interesting_region(False)
        try:
            # We can either reuse the pool or delete it immediately, and we implement the latter currently since Slime uses it.
            # About why we need a pool: https://github.com/fzyzcjy/torch_memory_saver/pull/20#issuecomment-3047099047
            pool = self._device_module.MemPool()
            with _use_mem_pool(self._device_module, self._current_device(), pool, temporary=True):
                del pool
                yield
        finally:
            self._binary_wrapper.cdll.tms_set_interesting_region(True)

    @contextmanager
    def _musa_disable(self, dispose_mem_pool_after_use: bool = True):
        """disable() on MUSA, where the pool needs an explicit release and
        MusaMemPool.use() temporarily replaces the process-global empty_cache."""
        from .musa_pool import MusaMemPool

        if self._musa_region_depth > 0:
            raise RuntimeError(
                "TorchMemorySaver.disable() cannot be used inside a region() on MUSA: "
                "the two MemPool scopes cannot be nested"
            )
        # The empty_cache shim is process-global, so overlapping scopes would
        # restore it in the wrong order.
        if not self._musa_disable_lock.acquire(blocking=False):
            raise RuntimeError(
                "TorchMemorySaver.disable() cannot be nested or called concurrently on MUSA"
            )
        try:
            assert dispose_mem_pool_after_use, "Only dispose_mem_pool_after_use=true is supported now"
            assert self._binary_wrapper.cdll.tms_get_interesting_region(), "disable() should be called only when tms is active"

            self._binary_wrapper.cdll.tms_set_interesting_region(False)
            try:
                musa_pool = MusaMemPool()
                try:
                    with musa_pool.use():
                        yield
                finally:
                    musa_pool.release()
            finally:
                self._binary_wrapper.cdll.tms_set_interesting_region(True)
        finally:
            self._musa_disable_lock.release()

    def pause(self, tag: Optional[str]):
        # Hold the lock through tms_pause so no first_pause region can start mid-pause.
        with _first_pause_regions.lock:
            if _first_pause_regions.is_active(self._hook_mode, tag):
                raise RuntimeError("Cannot pause() while a backup_policy='first_pause' region is active.")
            self._sync_affected_devices(tag)
            tag_bytes = tag.encode("utf-8") if tag else None
            ret = self._binary_wrapper.cdll.tms_pause(tag_bytes)
        if self._is_xpu and ret != 0:
            raise RuntimeError(
                f"torch_memory_saver.pause(tag={tag!r}) partially failed "
                f"(code {ret}); some allocations could not be released and are "
                "retained. Retry after resolving the failure."
            )

    def resume(self, tag: Optional[str]):
        tag_bytes = tag.encode("utf-8") if tag else None
        ret = self._binary_wrapper.cdll.tms_resume(tag_bytes)
        if self._is_xpu:
            if ret != 0:
                raise RuntimeError(
                    f"torch_memory_saver.resume(tag={tag!r}) partially failed "
                    f"(code {ret}); some allocations remain paused. Retry after "
                    "resolving the failure (e.g. free device memory)."
                )
            self._sync_affected_devices(tag)

    def _sync_affected_devices(self, tag: Optional[str]):
        for device in self._affected_devices(tag):
            self._device_module.synchronize(device)

    def _affected_devices(self, tag: Optional[str]) -> list[int]:
        """Read tag-filtered device ids from the backend's locked allocation map."""
        device_ids = (ctypes.c_int * 64)()
        count = self._binary_wrapper.cdll.tms_affected_devices(
            tag.encode("utf-8") if tag else None,
            device_ids,
            len(device_ids),
        )
        assert count <= len(device_ids), "Too many affected devices"
        return device_ids[:count]

    def get_cpu_backup(self, x: torch.Tensor, zero_copy: bool = False):
        assert x.is_cuda or x.is_xpu or (self._is_musa and x.device.type == "musa") or (is_mlu() and x.device.type == "mlu"), f"{x.device=}"
        assert x.is_contiguous(), f"{x.shape=} {x.stride()=} {x.dtype=}"

        nbytes = x.nbytes
        gpu_ptr = ctypes.cast(x.data_ptr(), ctypes.POINTER(ctypes.c_uint8))
        cpu_ptr = self._binary_wrapper.cdll.tms_get_cpu_backup_pointer(gpu_ptr, nbytes)
        if not cpu_ptr:
            return None

        np_untyped = np.ctypeslib.as_array(cpu_ptr, shape=(nbytes,))
        assert np_untyped.dtype == np.uint8, f"{np_untyped.dtype=} {np_untyped.shape=}"

        ans_untyped = torch.from_numpy(np_untyped)
        ans = ans_untyped.view(x.dtype).view(x.shape)

        # For simplicity and safety
        if not zero_copy:
            ans = ans.clone()

        assert ans.device == torch.device("cpu"), f"{ans.device=}"
        assert ans.dtype == x.dtype, f"{ans.dtype=} {x.dtype=}"
        assert ans.shape == x.shape, f"{ans.shape=} {x.shape=}"
        assert ans.stride() == x.stride(), f"{ans.stride()=} {x.stride()=}"
        return ans

def _get_bool_env_var(name: str) -> bool:
    return os.environ.get(name, "").lower() in ("1", "true", "yes")


def _cuda_allocator_settings_setter():
    # Only PyTorch's native CUDA allocator can toggle expandable_segments at runtime.
    if not torch.version.cuda or torch.version.hip or torch.cuda.memory.get_allocator_backend() != "native":
        return None
    return getattr(torch._C, "_accelerator_setAllocatorSettings", None) or getattr(
        torch.cuda.memory, "_set_allocator_settings", None
    )


class _ExpandableSegmentsSuppressor:
    """Process-wide refcounted guard that turns CUDA expandable_segments off while any TMS scope is active."""

    def __init__(self):
        self._lock = threading.Lock()
        # Allocator settings are process-wide and not synchronized with concurrent
        # CUDA allocations in PyTorch; callers must avoid concurrent allocations or
        # allocator-setting changes across scope entry/exit.
        self._active_scopes = 0
        self._restore_conf = None

    @contextmanager
    def __call__(self):
        setter = _cuda_allocator_settings_setter()
        if setter is None:
            yield
            return
        with self._lock:
            if self._active_scopes == 0:
                self._suppress(setter)
            self._active_scopes += 1
        try:
            yield
        finally:
            with self._lock:
                self._active_scopes -= 1
                if self._active_scopes == 0:
                    self._restore(setter)

    def _suppress(self, setter):
        settings = torch.cuda.memory._snapshot()["allocator_settings"]
        if not settings["expandable_segments"]:
            return
        # The setter resets omitted keys (except expandable_segments), so resend the rest of the config.
        conf = settings.get("PYTORCH_CUDA_ALLOC_CONF", "")
        rest = [p for p in conf.split(",") if p and "expandable_segments" not in p]
        setter(",".join(rest + ["expandable_segments:False"]))
        self._restore_conf = ",".join(rest + ["expandable_segments:True"])

    def _restore(self, setter):
        if self._restore_conf is None:
            return
        setter(self._restore_conf)
        self._restore_conf = None


_suspend_cuda_expandable_segments = _ExpandableSegmentsSuppressor()


class _MemPoolCoordinator:
    """Defer temporary MemPool destruction while another scope is active on the same device."""

    def __init__(self):
        self._lock = threading.Lock()
        self._active_scopes = defaultdict(int)
        self._pending_release = defaultdict(list)

    @contextmanager
    def __call__(self, device_module, device: int, pool, temporary: bool):
        # Destroying a temporary pool can trigger a PyTorch assertion while another
        # thread is using a pool on the same device. Count scopes before activation.
        with self._lock:
            self._active_scopes[device] += 1
        try:
            with device_module.use_mem_pool(pool):
                yield
        finally:
            with self._lock:
                self._active_scopes[device] -= 1
                if not self._active_scopes[device]:
                    self._pending_release[device].clear()
                elif temporary:
                    self._pending_release[device].append(pool)
                # Drop our reference before another thread can enter.
                del pool


_use_mem_pool = _MemPoolCoordinator()


class _FirstPauseRegions:
    """Process-wide registry of open first_pause regions; pause() must not overlap them."""

    def __init__(self):
        self.lock = threading.Lock()
        self._counts = defaultdict(int)

    @contextmanager
    def track(self, hook_mode: HookMode, tag: str):
        with self.lock:
            self._counts[(hook_mode, tag)] += 1
        try:
            yield
        finally:
            with self.lock:
                self._counts[(hook_mode, tag)] -= 1
                if not self._counts[(hook_mode, tag)]:
                    del self._counts[(hook_mode, tag)]

    def is_active(self, hook_mode: HookMode, tag: Optional[str]) -> bool:
        """Caller must hold self.lock; an empty tag matches every region of hook_mode."""
        return any(m == hook_mode and (not tag or t == tag) for m, t in self._counts)


_first_pause_regions = _FirstPauseRegions()


def _sanity_checks(init_enabled: bool = False):
    if is_mlu():
        expandable_segments = torch.mlu.memory._snapshot()["allocator_settings"]["expandable_segments"]
    elif _cuda_allocator_settings_setter() is not None:
        # region()/cuda_graph() suspend it; only TMS_INIT_ENABLE allocations made outside them are exposed.
        expandable_segments = init_enabled and torch.cuda.memory._snapshot()["allocator_settings"]["expandable_segments"]
    else:
        alloc_confs = ["PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"]
        if is_musa():
            alloc_confs.append("PYTORCH_MUSA_ALLOC_CONF")
        expandable_segments = any("expandable_segments:True" in os.environ.get(name, "") for name in alloc_confs)
    if expandable_segments:
        raise RuntimeError(
            "TorchMemorySaver is disabled for the current process because expandable_segments is not supported yet."
        )
