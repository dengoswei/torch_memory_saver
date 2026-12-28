import ctypes
import logging
import os
import threading
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

_SUPPORTED_CUDA_MAJORS = (13, 12)


def _is_rocm_torch() -> bool:
    try:
        import torch
    except ImportError:
        return False

    return bool(getattr(torch.version, "hip", None))


def is_musa() -> bool:
    """True when torch is a MUSA build (torch_musa registers torch.musa)."""
    try:
        import torch
    except ImportError:
        return False

    return hasattr(torch, "musa")


@lru_cache(maxsize=1)
def is_xpu() -> bool:
    try:
        import torch
    except ImportError:
        return False

    return hasattr(torch, "xpu") and torch.xpu.is_available()


def _is_mlu_torch() -> bool:
    """Detect the registered backend without querying visible MLU devices."""
    try:
        import torch
    except ImportError:
        return False
    return hasattr(torch, "mlu")


def is_mlu() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return hasattr(torch, "mlu") and torch.mlu.is_available()


def _detect_cuda_major() -> int:
    """Pick which libcudart major the hosting process will use.

    Priority: torch's declared CUDA (set at torch-wheel build time), then probe
    libcudart.so.<major> for each major in _SUPPORTED_CUDA_MAJORS (highest first).
    Raises RuntimeError if neither resolves.
    """
    try:
        import torch
    except ImportError:
        logger.debug("torch not importable; falling back to libcudart probe for CUDA detection")
    else:
        cuda_str = getattr(torch.version, "cuda", None)
        if cuda_str:
            try:
                return int(cuda_str.split(".", 1)[0])
            except ValueError:
                logger.warning(
                    "torch.version.cuda=%r is not a parseable CUDA version; "
                    "falling back to libcudart probe", cuda_str,
                )
        else:
            logger.info("torch.version.cuda is unset (CPU-only torch build); probing libcudart")

    for major in _SUPPORTED_CUDA_MAJORS:
        try:
            ctypes.CDLL(f"libcudart.so.{major}")
            return major
        except OSError as e:
            logger.warning("probe for libcudart.so.%s failed: %s", major, e)

    raise RuntimeError(
        f"torch_memory_saver: could not detect CUDA runtime. Tried torch.version.cuda "
        f"and libcudart.so.{{{','.join(map(str, _SUPPORTED_CUDA_MAJORS))}}}."
    )


def get_binary_path_from_package(stem: str):
    """Return the path to the .so for `stem`, picking the variant built against
    the detected GPU runtime.

    CUDA wheels ship multiple suffixed builds (e.g. `<stem>_cu12.abi3.so`,
    `<stem>_cu13.abi3.so`). ROCm, MUSA, MLU and Intel XPU builds ship an unsuffixed
    binary (e.g. `<stem>.abi3.so`).

    Raises:
        RuntimeError: if no GPU runtime can be detected, or if zero or
            multiple .so files match the expected pattern.
    """
    dir_package = Path(__file__).parent

    if _is_mlu_torch():
        pattern = f"{stem}.*.so"
        runtime_desc = "Cambricon MLU"
    elif _is_rocm_torch():
        pattern = f"{stem}.*.so"
        runtime_desc = "ROCm/HIP torch"
    elif is_musa():
        pattern = f"{stem}.*.so"
        runtime_desc = "MUSA torch"
    elif is_xpu():
        pattern = f"{stem}.*.so"
        runtime_desc = "Intel XPU torch"
    else:
        major = _detect_cuda_major()
        pattern = f"{stem}_cu{major}.*.so"
        runtime_desc = f"CUDA major={major}"

    candidates = list(dir_package.glob(pattern))
    if not candidates:
        candidates = list(dir_package.parent.glob(pattern))

    if len(candidates) != 1:
        raise RuntimeError(
            f"torch_memory_saver: expected exactly one .so matching {pattern!r} "
            f"(detected {runtime_desc}), found {len(candidates)}: {candidates}. "
            f"This usually means the installed wheel does not match your GPU runtime."
        )
    return candidates[0]


# private utils, not to be used by end users
@contextmanager
def change_env(key: str, value: str):
    old_value = os.environ.get(key)
    os.environ[key] = value
    logger.debug(f"change_env set key={key} value={value}")
    try:
        yield
    finally:
        assert os.environ[key] == value
        if old_value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old_value
        logger.debug(f"change_env restore key={key} value={old_value}")


def get_bool_env_var(name: str) -> bool:
    return os.environ.get(name, "").lower() in ("1", "true", "yes")


def cuda_allocator_settings_setter(torch_module=None):
    # Only PyTorch's native CUDA allocator can toggle expandable_segments at runtime.
    if torch_module is None:
        import torch as torch_module
    version = getattr(torch_module, "version", None)
    if not getattr(version, "cuda", None) or getattr(version, "hip", None):
        return None
    if torch_module.cuda.memory.get_allocator_backend() != "native":
        return None
    return getattr(torch_module._C, "_accelerator_setAllocatorSettings", None) or getattr(
        torch_module.cuda.memory, "_set_allocator_settings", None
    )


class _ExpandableSegmentsSuppressor:
    """Process-wide refcounted guard that turns CUDA expandable_segments off while any TMS scope is active."""

    def __init__(self):
        self._lock = threading.Lock()
        # Allocator settings updates call PyTorch parseArgs(), which mutates the non-atomic
        # roundup_power2_divisions_ vector read by concurrent allocations; callers opting in
        # via TMS_ALLOW_EXPANDABLE_SEGMENTS=1 must avoid concurrent CUDA allocations across scope entry/exit.
        self._active_scopes = 0
        self._restore_conf = None

    @contextmanager
    def __call__(self):
        if not get_bool_env_var("TMS_ALLOW_EXPANDABLE_SEGMENTS"):
            yield
            return
        setter = cuda_allocator_settings_setter()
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
        import torch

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


suspend_cuda_expandable_segments = _ExpandableSegmentsSuppressor()
