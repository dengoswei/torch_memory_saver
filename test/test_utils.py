import builtins
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from torch_memory_saver import utils
from torch_memory_saver.entrypoint import TorchMemorySaver
from torch_memory_saver import entrypoint as entrypoint_mod
from torch_memory_saver.utils import change_env


def _fake_torch(cuda=None, hip=None, musa=None):
    fake = SimpleNamespace(version=SimpleNamespace(cuda=cuda, hip=hip))
    if musa is not None:
        fake.musa = musa
    return fake


def test_mlu_detection_does_not_import_backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "torch_mlu" or name.startswith("torch_mlu."):
            raise AssertionError("backend detection must not register torch_mlu")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert utils._is_mlu_torch() is False
    assert utils.is_mlu() is False


def test_mlu_detection_observes_late_registration(monkeypatch):
    fake_torch = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch_mlu", SimpleNamespace())
    assert utils._is_mlu_torch() is False
    assert utils.is_mlu() is False
    fake_torch.mlu = SimpleNamespace(is_available=lambda: True)
    assert utils._is_mlu_torch() is True
    assert utils.is_mlu() is True
    fake_torch.mlu.is_available = lambda: False
    assert utils._is_mlu_torch() is True
    assert utils.is_mlu() is False


def test_mlu_detection_respects_disabled_autoload():
    subprocess.run(
        [sys.executable, "-c", """
import sys
import torch
assert 'torch_mlu' not in sys.modules
from torch_memory_saver.utils import _is_mlu_torch, is_mlu
assert not _is_mlu_torch()
is_mlu()
assert 'torch_mlu' not in sys.modules
"""],
        env=dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0"),
        check=True,
        timeout=60,
    )


@pytest.mark.parametrize("mode", ["torch", "preload"])
def test_mlu_binary_selection_does_not_probe_devices(monkeypatch, tmp_path, mode):
    stem = f"torch_memory_saver_hook_mode_{mode}"
    package_dir = tmp_path / "torch_memory_saver"
    package_dir.mkdir()
    binary = tmp_path / f"{stem}.abi3.so"
    binary.touch()
    monkeypatch.setattr(utils, "__file__", str(package_dir / "utils.py"))
    def unexpected_device_probe():
        raise AssertionError("binary selection must not query device availability")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        mlu=SimpleNamespace(is_available=unexpected_device_probe)
    ))
    def unexpected_cuda_probe():
        raise AssertionError("MLU must not probe the CUDA runtime")
    monkeypatch.setattr(utils, "_detect_cuda_major", unexpected_cuda_probe)
    assert utils.get_binary_path_from_package(stem) == binary


@pytest.mark.parametrize("enabled", [False, True])
def test_mlu_expandable_segments_uses_runtime_settings(monkeypatch, enabled):
    monkeypatch.setattr(entrypoint_mod, "is_mlu", lambda: True)
    monkeypatch.delenv("PYTORCH_MLU_ALLOC_CONF", raising=False)
    monkeypatch.setattr(entrypoint_mod, "torch", SimpleNamespace(mlu=SimpleNamespace(
        memory=SimpleNamespace(_snapshot=lambda: {
            "allocator_settings": {"expandable_segments": enabled}
        })
    )))
    if enabled:
        with pytest.raises(RuntimeError, match="expandable_segments"):
            entrypoint_mod._sanity_checks()
    else:
        entrypoint_mod._sanity_checks()


@pytest.mark.parametrize(
    "musa,config_name,rejected",
    [
        (False, "PYTORCH_CUDA_ALLOC_CONF", True),
        (False, "PYTORCH_MUSA_ALLOC_CONF", False),
        (True, "PYTORCH_CUDA_ALLOC_CONF", True),
        (True, "PYTORCH_MUSA_ALLOC_CONF", True),
        (False, "PYTORCH_MLU_ALLOC_CONF", False),
        (True, "PYTORCH_MLU_ALLOC_CONF", False),
        (False, "PYTORCH_ALLOC_CONF", True),
    ],
)
def test_non_mlu_allocator_checks_preserve_existing_behavior(
    monkeypatch, musa, config_name, rejected
):
    monkeypatch.setattr(entrypoint_mod, "is_mlu", lambda: False)
    monkeypatch.setattr(entrypoint_mod, "is_musa", lambda: musa)
    # No device API is needed for the existing environment-variable checks.
    monkeypatch.setattr(entrypoint_mod, "torch", SimpleNamespace(version=SimpleNamespace(cuda=None, hip=None)))
    for name in (
        "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_MUSA_ALLOC_CONF", "PYTORCH_MLU_ALLOC_CONF", "PYTORCH_ALLOC_CONF"
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(config_name, "expandable_segments:True")
    if rejected:
        with pytest.raises(RuntimeError, match="expandable_segments"):
            entrypoint_mod._sanity_checks()
    else:
        entrypoint_mod._sanity_checks()


def test_get_binary_path_from_package_uses_unsuffixed_rocm_binary(monkeypatch, tmp_path):
    stem = "torch_memory_saver_hook_mode_preload"
    package_dir = tmp_path / "torch_memory_saver"
    package_dir.mkdir()
    binary = tmp_path / f"{stem}.abi3.so"
    binary.touch()

    monkeypatch.setattr(utils, "__file__", str(package_dir / "utils.py"))
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(hip="7.2.0"))

    assert utils.get_binary_path_from_package(stem) == binary


def test_get_binary_path_from_package_keeps_cuda_suffix_selection(monkeypatch, tmp_path):
    stem = "torch_memory_saver_hook_mode_preload"
    package_dir = tmp_path / "torch_memory_saver"
    package_dir.mkdir()
    binary = tmp_path / f"{stem}_cu12.abi3.so"
    binary.touch()

    monkeypatch.setattr(utils, "__file__", str(package_dir / "utils.py"))
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda="12.9"))

    assert utils.get_binary_path_from_package(stem) == binary


def test_get_binary_path_from_package_uses_unsuffixed_musa_binary(monkeypatch, tmp_path):
    stem = "torch_memory_saver_hook_mode_preload"
    package_dir = tmp_path / "torch_memory_saver"
    package_dir.mkdir()
    binary = tmp_path / f"{stem}.abi3.so"
    binary.touch()

    monkeypatch.setattr(utils, "__file__", str(package_dir / "utils.py"))
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(musa=SimpleNamespace()))

    assert utils.get_binary_path_from_package(stem) == binary


def test_change_env_leaves_absent_key_absent(monkeypatch):
    key = "TMS_TEST_CHANGE_ENV_ABSENT"
    monkeypatch.delenv(key, raising=False)

    with change_env(key, "1"):
        assert os.environ[key] == "1"

    assert key not in os.environ


def test_change_env_restores_previous_value(monkeypatch):
    key = "TMS_TEST_CHANGE_ENV_PRESENT"
    monkeypatch.setenv(key, "old")

    with change_env(key, "1"):
        assert os.environ[key] == "1"

    assert os.environ[key] == "old"


def test_cpu_backup_backend_requires_enable():
    tms = TorchMemorySaver()
    with pytest.raises(ValueError, match="requires enable_cpu_backup"):
        with tms.region(enable_cpu_backup=False, cpu_backup_backend="mmap"):
            pass


def test_cpu_backup_backend_rejected_on_xpu(monkeypatch):
    tms = TorchMemorySaver()
    monkeypatch.setattr(entrypoint_mod, "is_xpu", lambda: True)
    with pytest.raises(ValueError, match="not supported on XPU"):
        with tms.region(enable_cpu_backup=True, cpu_backup_backend="pinned"):
            pass
    with pytest.raises(ValueError, match="not supported on XPU"):
        with tms.region(enable_cpu_backup=True, cpu_backup_backend="mmap"):
            pass


def test_cpu_backup_backend_rejects_mmap_on_rocm(monkeypatch):
    tms = TorchMemorySaver()
    monkeypatch.setattr(entrypoint_mod, "is_xpu", lambda: False)
    monkeypatch.setattr(torch.version, "hip", "6.2.0")
    with pytest.raises(ValueError, match="not supported on ROCm"):
        with tms.region(enable_cpu_backup=True, cpu_backup_backend="mmap"):
            pass


if utils.is_musa():
    # Defined only on MUSA so other backends do not collect MUSA-only skips.

    def test_disable_rejects_region_nesting():
        tms = TorchMemorySaver()
        tms.hook_mode = "torch"
        with tms.region():
            with pytest.raises(RuntimeError, match="inside a region"):
                with tms.disable():
                    pass

    def test_disable_rejects_nested_disable(monkeypatch):
        monkeypatch.setenv("TMS_INIT_ENABLE", "1")
        tms = TorchMemorySaver()
        tms.hook_mode = "torch"
        tms._ensure_initialized()
        tms._impl._binary_wrapper.cdll.tms_set_interesting_region(True)
        with tms.disable():
            with pytest.raises(RuntimeError, match="cannot be nested"):
                with tms.disable():
                    pass

    def test_preload_binary_is_unsuffixed():
        try:
            path = utils.get_binary_path_from_package("torch_memory_saver_hook_mode_preload")
        except RuntimeError:
            pytest.skip("preload hook binary is not built in this tree")
        assert path.name == "torch_memory_saver_hook_mode_preload.abi3.so"


def _make_fake_cuda_torch(monkeypatch, *, initial_enabled: bool, initial_conf: str = ""):
    state = {"enabled": initial_enabled, "conf": initial_conf}
    calls = []

    def _setter(setting: str):
        calls.append(setting)
        state["conf"] = setting
        for part in setting.split(","):
            key, _, value = part.partition(":")
            if key.strip() == "expandable_segments":
                state["enabled"] = value.strip() == "True"

    snapshot = lambda: {
        "allocator_settings": {"expandable_segments": state["enabled"], "PYTORCH_CUDA_ALLOC_CONF": state["conf"]}
    }
    fake_torch = SimpleNamespace(
        version=SimpleNamespace(cuda="13.2", hip=None),
        cuda=SimpleNamespace(memory=SimpleNamespace(_snapshot=snapshot, get_allocator_backend=lambda: "native")),
        _C=SimpleNamespace(_accelerator_setAllocatorSettings=_setter),
    )
    monkeypatch.setattr(entrypoint_mod, "is_mlu", lambda: False)
    monkeypatch.setattr(entrypoint_mod, "torch", fake_torch)
    monkeypatch.setattr(entrypoint_mod, "_suspend_cuda_expandable_segments", entrypoint_mod._ExpandableSegmentsSuppressor())
    return state, calls


def test_cuda_expandable_segments_guard_nested_and_exception(monkeypatch):
    conf = "roundup_power2_divisions:[2:4,4:8],max_split_size_mb:64,expandable_segments:True"
    disabled = "roundup_power2_divisions:[2:4,4:8],max_split_size_mb:64,expandable_segments:False"
    state, calls = _make_fake_cuda_torch(monkeypatch, initial_enabled=True, initial_conf=conf)
    guard = entrypoint_mod._suspend_cuda_expandable_segments

    with guard():
        with guard():
            assert state["conf"] == disabled
    assert (state["enabled"], state["conf"]) == (True, conf)
    with pytest.raises(RuntimeError, match="boom"):
        with guard():
            raise RuntimeError("boom")
    assert (state["enabled"], state["conf"]) == (True, conf)
    assert calls == [disabled, conf, disabled, conf]


def test_cuda_expandable_segments_guard_noop_when_initially_false(monkeypatch):
    state, calls = _make_fake_cuda_torch(monkeypatch, initial_enabled=False)
    with entrypoint_mod._suspend_cuda_expandable_segments():
        pass
    assert state["enabled"] is False
    assert calls == []


def test_cuda_expandable_segments_guard_concurrent_threads(monkeypatch):
    state, calls = _make_fake_cuda_torch(monkeypatch, initial_enabled=True)
    guard = entrypoint_mod._suspend_cuda_expandable_segments
    both_entered = threading.Barrier(2)
    t1_exited = threading.Event()
    errors = []

    def worker(is_first):
        try:
            with guard():
                both_entered.wait(timeout=5)
                if not is_first:
                    assert t1_exited.wait(timeout=5)
                    assert state["enabled"] is False
        except BaseException as exc:
            errors.append(exc)
        finally:
            if is_first:
                t1_exited.set()

    threads = [threading.Thread(target=worker, args=(i == 0,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()
    assert not errors
    assert state["enabled"] is True
    assert calls == ["expandable_segments:False", "expandable_segments:True"]


def test_cuda_sanity_checks_expandable_segments(monkeypatch):
    _make_fake_cuda_torch(monkeypatch, initial_enabled=True)
    entrypoint_mod._sanity_checks()
    with pytest.raises(RuntimeError, match="expandable_segments"):
        entrypoint_mod._sanity_checks(init_enabled=True)


def test_cuda_expandable_segments_real_allocator_api():
    if entrypoint_mod._cuda_allocator_settings_setter() is None:
        pytest.skip("CUDA runtime allocator settings API unavailable")

    base_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONNOUSERSITE": "1"}
    native_script = """
import torch
from torch_memory_saver.entrypoint import TorchMemorySaver, _suspend_cuda_expandable_segments

settings = lambda: torch.cuda.memory._snapshot()["allocator_settings"]
torch.cuda.memory._set_allocator_settings("garbage_collection_threshold:0.5")
assert settings()["expandable_segments"] is True
with _suspend_cuda_expandable_segments():
    assert settings()["expandable_segments"] is False
    assert settings()["garbage_collection_threshold"] == 0.5
assert settings()["expandable_segments"] is True
assert settings()["garbage_collection_threshold"] == 0.5

tms = TorchMemorySaver()
tms.hook_mode = "torch"
try:
    tms._ensure_initialized()
except RuntimeError as exc:
    assert "expandable_segments" in str(exc)
else:
    raise AssertionError("Expected TMS_INIT_ENABLE=1 to reject expandable_segments:True")
"""
    subprocess.run(
        [sys.executable, "-c", native_script],
        env={**base_env, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TMS_INIT_ENABLE": "1"},
        check=True,
        timeout=60,
    )

    async_script = """
import torch
from torch_memory_saver.entrypoint import _suspend_cuda_expandable_segments

assert torch.cuda.memory.get_allocator_backend() == "cudaMallocAsync"
with _suspend_cuda_expandable_segments():
    pass
"""
    subprocess.run(
        [sys.executable, "-c", async_script],
        env={**base_env, "PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"},
        check=True,
        timeout=60,
    )
