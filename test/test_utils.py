import builtins
import os
import re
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
    ],
)
def test_non_mlu_allocator_checks_preserve_existing_behavior(
    monkeypatch, musa, config_name, rejected
):
    monkeypatch.setattr(entrypoint_mod, "is_mlu", lambda: False)
    monkeypatch.setattr(entrypoint_mod, "is_musa", lambda: musa)
    # No device API is needed for the existing environment-variable checks.
    monkeypatch.setattr(entrypoint_mod, "torch", SimpleNamespace())
    for name in (
        "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_MUSA_ALLOC_CONF", "PYTORCH_MLU_ALLOC_CONF"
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

    def _snapshot():
        settings = {"expandable_segments": state["enabled"]}
        if state["conf"]:
            settings["PYTORCH_CUDA_ALLOC_CONF"] = state["conf"]
        return {"allocator_settings": settings}

    def _setter(setting: str):
        calls.append(setting)
        if setting.strip():
            match = re.search(
                r"(?<![A-Za-z0-9_])expandable_segments\s*:\s*(True|False)",
                setting,
                flags=re.IGNORECASE,
            )
            if match is not None:
                state["enabled"] = match.group(1).lower() == "true"
            state["conf"] = setting

    fake_torch = SimpleNamespace(
        version=SimpleNamespace(cuda="13.2", hip=None),
        cuda=SimpleNamespace(memory=SimpleNamespace(_snapshot=_snapshot)),
        _C=SimpleNamespace(_accelerator_setAllocatorSettings=_setter),
    )
    monkeypatch.setattr(entrypoint_mod, "is_mlu", lambda: False)
    monkeypatch.setattr(entrypoint_mod, "is_musa", lambda: False)
    monkeypatch.setattr(entrypoint_mod, "is_xpu", lambda: False)
    monkeypatch.setattr(entrypoint_mod, "torch", fake_torch)
    monkeypatch.setattr(entrypoint_mod, "_expandable_guard_depth", 0)
    monkeypatch.setattr(entrypoint_mod, "_expandable_was_enabled", False)
    return state, calls


def test_cuda_expandable_segments_guard_nested_and_exception(monkeypatch):
    state, calls = _make_fake_cuda_torch(monkeypatch, initial_enabled=True)

    with entrypoint_mod._suspend_cuda_expandable_segments():
        assert state["enabled"] is False
        assert calls == ["expandable_segments:False"]
        with entrypoint_mod._suspend_cuda_expandable_segments():
            assert state["enabled"] is False
            assert calls == ["expandable_segments:False"]
        assert state["enabled"] is False
    assert state["enabled"] is True
    assert calls == ["expandable_segments:False", "expandable_segments:True"]
    assert entrypoint_mod._expandable_guard_depth == 0

    with pytest.raises(RuntimeError, match="boom"):
        with entrypoint_mod._suspend_cuda_expandable_segments():
            assert state["enabled"] is False
            raise RuntimeError("boom")
    assert state["enabled"] is True
    assert entrypoint_mod._expandable_guard_depth == 0
    assert entrypoint_mod._expandable_was_enabled is False


def test_cuda_expandable_segments_guard_preserves_other_allocator_settings(monkeypatch):
    initial_conf = "roundup_power2_divisions:[2:4,4:8],max_split_size_mb:64,garbage_collection_threshold:0.7,expandable_segments:True"
    expected_disabled = "roundup_power2_divisions:[2:4,4:8],max_split_size_mb:64,garbage_collection_threshold:0.7,expandable_segments:False"
    state, calls = _make_fake_cuda_torch(
        monkeypatch, initial_enabled=True, initial_conf=initial_conf
    )

    with entrypoint_mod._suspend_cuda_expandable_segments():
        assert state["enabled"] is False
        assert state["conf"] == expected_disabled
        assert calls == [expected_disabled]
        with entrypoint_mod._suspend_cuda_expandable_segments():
            assert state["enabled"] is False
            assert calls == [expected_disabled]
    assert state["enabled"] is True
    assert state["conf"] == initial_conf
    assert calls == [expected_disabled, initial_conf]

    with pytest.raises(RuntimeError, match="boom"):
        with entrypoint_mod._suspend_cuda_expandable_segments():
            assert state["conf"] == expected_disabled
            raise RuntimeError("boom")
    assert state["enabled"] is True
    assert state["conf"] == initial_conf
    assert calls == [expected_disabled, initial_conf, expected_disabled, initial_conf]


def test_cuda_expandable_segments_guard_noop_when_initially_false(monkeypatch):
    state, calls = _make_fake_cuda_torch(monkeypatch, initial_enabled=False)

    with entrypoint_mod._suspend_cuda_expandable_segments():
        assert state["enabled"] is False
    assert state["enabled"] is False
    assert calls == []


def test_cuda_expandable_segments_guard_concurrent_threads(monkeypatch):
    state, calls = _make_fake_cuda_torch(monkeypatch, initial_enabled=True)
    both_entered = threading.Barrier(2)
    t1_exited = threading.Event()
    errors = []

    def worker1():
        try:
            with entrypoint_mod._suspend_cuda_expandable_segments():
                both_entered.wait(timeout=5)
                assert state["enabled"] is False
        except BaseException as exc:
            errors.append(exc)
        finally:
            t1_exited.set()

    def worker2():
        try:
            with entrypoint_mod._suspend_cuda_expandable_segments():
                both_entered.wait(timeout=5)
                assert t1_exited.wait(timeout=5)
                # Must stay False while worker2 is still inside the guarded scope.
                assert state["enabled"] is False
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker1), threading.Thread(target=worker2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()

    assert not errors
    assert state["enabled"] is True
    assert calls == ["expandable_segments:False", "expandable_segments:True"]
    assert entrypoint_mod._expandable_guard_depth == 0


def test_cuda_sanity_checks_allows_env_when_runtime_setter_available(monkeypatch):
    _make_fake_cuda_torch(monkeypatch, initial_enabled=True)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    entrypoint_mod._sanity_checks()
    with pytest.raises(RuntimeError, match="expandable_segments"):
        entrypoint_mod._sanity_checks(init_enabled=True)


def test_cuda_expandable_segments_guard_partial_runtime_update_restores_flag(monkeypatch):
    state, calls = _make_fake_cuda_torch(
        monkeypatch, initial_enabled=True, initial_conf="garbage_collection_threshold:0.5"
    )
    with entrypoint_mod._suspend_cuda_expandable_segments():
        assert state["enabled"] is False
    assert state["enabled"] is True
    assert state["conf"] == "garbage_collection_threshold:0.5,expandable_segments:True"
    assert calls == [
        "garbage_collection_threshold:0.5,expandable_segments:False",
        "garbage_collection_threshold:0.5,expandable_segments:True",
    ]


def test_cuda_expandable_segments_real_allocator_api_partial_and_async_backend():
    if entrypoint_mod._get_cuda_expandable_setter() is None:
        pytest.skip("CUDA runtime allocator settings API unavailable")

    base_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONNOUSERSITE": "1"}
    partial_script = """
import torch
from torch_memory_saver.entrypoint import TorchMemorySaver, _suspend_cuda_expandable_segments

torch.cuda.memory._set_allocator_settings("garbage_collection_threshold:0.5,")
assert torch.cuda.memory._snapshot()["allocator_settings"]["expandable_segments"] is True
with _suspend_cuda_expandable_segments():
    settings = torch.cuda.memory._snapshot()["allocator_settings"]
    assert settings["expandable_segments"] is False
    assert settings["garbage_collection_threshold"] == 0.5
    torch.cuda.memory._set_allocator_settings("max_split_size_mb:128,garbage_collection_threshold:0.5")
settings = torch.cuda.memory._snapshot()["allocator_settings"]
assert settings["expandable_segments"] is True
assert settings["max_split_size"] == 128 * 1024 * 1024
assert settings["garbage_collection_threshold"] == 0.5

# Startup expandable_segments:True with TMS_INIT_ENABLE=1 must reject even if toggled off at runtime.
torch.cuda.memory._set_allocator_settings("expandable_segments:False")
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
        [sys.executable, "-c", partial_script],
        env={
            **base_env,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments: True",
            "TMS_INIT_ENABLE": "1",
        },
        check=True,
        timeout=60,
    )

    nested_init_script = """
import torch
from torch_memory_saver.entrypoint import TorchMemorySaver, _suspend_cuda_expandable_segments

tms1 = TorchMemorySaver()
tms1.hook_mode = "torch"
tms1._ensure_initialized()
tms1._impl._binary_wrapper.cdll.tms_set_interesting_region(True)
with _suspend_cuda_expandable_segments():
    tms2 = TorchMemorySaver()
    tms2.hook_mode = "torch"
    assert tms2.retain_cpu_backup is False
"""
    subprocess.run(
        [sys.executable, "-c", nested_init_script],
        env={**base_env, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        check=True,
        timeout=60,
    )

    async_script = """
import torch
from torch_memory_saver.entrypoint import _sanity_checks, _suspend_cuda_expandable_segments

assert torch.cuda.memory.get_allocator_backend() == "cudaMallocAsync"
_sanity_checks(init_enabled=True)
with _suspend_cuda_expandable_segments():
    pass
"""
    subprocess.run(
        [sys.executable, "-c", async_script],
        env={
            **base_env,
            "PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync",
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        },
        check=True,
        timeout=60,
    )


def test_cuda_allocator_backend_skips_cpu_only_torch(monkeypatch):
    monkeypatch.setattr(entrypoint_mod, "is_mlu", lambda: False)
    monkeypatch.setattr(entrypoint_mod, "is_musa", lambda: False)
    monkeypatch.setattr(entrypoint_mod, "is_xpu", lambda: False)
    monkeypatch.setattr(
        entrypoint_mod,
        "torch",
        SimpleNamespace(
            version=SimpleNamespace(cuda=None, hip=None),
            cuda=SimpleNamespace(memory=SimpleNamespace(get_allocator_backend=lambda: (_ for _ in ()).throw(AssertionError("must not call")))),
        ),
    )
    assert entrypoint_mod._get_cuda_expandable_setter() is None


def test_sanity_checks_rejects_pytorch_alloc_conf_without_setter(monkeypatch):
    monkeypatch.setattr(entrypoint_mod, "is_mlu", lambda: False)
    monkeypatch.setattr(entrypoint_mod, "is_musa", lambda: False)
    monkeypatch.setattr(entrypoint_mod, "_cuda_allocator_backend", lambda: None)
    monkeypatch.setattr(entrypoint_mod, "_get_cuda_expandable_setter", lambda: None)
    for name in (
        "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "PYTORCH_MUSA_ALLOC_CONF", "PYTORCH_MLU_ALLOC_CONF"
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    with pytest.raises(RuntimeError, match="expandable_segments"):
        entrypoint_mod._sanity_checks()


def test_hook_mode_and_cpu_backup_backend_validation(monkeypatch):
    tms = TorchMemorySaver()
    with pytest.raises(ValueError, match="hook_mode"):
        tms.hook_mode = "invalid"

    with monkeypatch.context() as m:
        m.setattr(entrypoint_mod, "is_xpu", lambda: False)
        tms.hook_mode = "torch"
        tms.hook_mode = "torch"
        with pytest.raises(RuntimeError, match="already set"):
            tms.hook_mode = "preload"

    with monkeypatch.context() as m:
        m.setattr(entrypoint_mod, "is_xpu", lambda: True)
        with pytest.raises(NotImplementedError, match="XPU"):
            TorchMemorySaver().hook_mode = "preload"

    with pytest.raises(ValueError, match="cpu_backup_backend"):
        with tms.region(enable_cpu_backup=True, cpu_backup_backend="invalid"):
            pass

    tms._ensure_initialized()
    with pytest.raises(RuntimeError, match="after initialization"):
        tms.hook_mode = "torch"


def _make_fake_impl(events, cur_dev):
    def _use_pool(pool):
        d = cur_dev[0]
        return SimpleNamespace(
            __enter__=lambda: events.append(("enter", pool, d)),
            __exit__=lambda exc_type, exc, tb: events.append(("exit", pool, exc_type is not None)),
        )

    class _DevCtx:
        def __init__(self, d):
            self.d = d

        def __enter__(self):
            self.prev = cur_dev[0]
            cur_dev[0] = self.d

        def __exit__(self, *args):
            cur_dev[0] = self.prev

    impl = SimpleNamespace(
        _is_xpu=False,
        _is_musa=False,
        _current_device=lambda: cur_dev[0],
        _binary_wrapper=SimpleNamespace(
            cdll=SimpleNamespace(
                tms_get_interesting_region=lambda: True,
                tms_set_interesting_region=lambda flag: events.append(("interesting", flag)),
            )
        ),
        _device_module=SimpleNamespace(use_mem_pool=_use_pool, device=_DevCtx, MemPool=lambda: f"disable@{cur_dev[0]}"),
    )
    impl._use_thread_mem_pool = lambda d, p: entrypoint_mod._TorchMemorySaverImpl._use_thread_mem_pool(impl, d, p)
    return impl


def test_use_thread_mem_pool_suspends_and_restores_outer_pool():
    events, cur_dev = [], [0]
    impl = _make_fake_impl(events, cur_dev)

    with impl._use_thread_mem_pool(0, "outer"):
        with impl._use_thread_mem_pool(0, "inner"):
            pass
        with pytest.raises(RuntimeError, match="boom"):
            with impl._use_thread_mem_pool(1, "dev1"):
                raise RuntimeError("boom")

    assert events == [
        ("enter", "outer", 0),
        ("exit", "outer", False),
        ("enter", "inner", 0),
        ("exit", "inner", False),
        ("enter", "outer", 0),
        ("exit", "outer", False),
        ("enter", "dev1", 1),
        ("exit", "dev1", True),
        ("enter", "outer", 0),
        ("exit", "outer", False),
    ]
    assert cur_dev[0] == 0
    assert "active_pool_stack" not in entrypoint_mod._THREAD_STATE.__dict__


def test_disable_suspends_pools_across_devices():
    events, cur_dev = [], [0]
    impl = _make_fake_impl(events, cur_dev)

    with impl._use_thread_mem_pool(0, "outer0"):
        cur_dev[0] = 1
        with entrypoint_mod._TorchMemorySaverImpl.disable(impl):
            pass
        assert cur_dev[0] == 1

    assert events == [
        ("enter", "outer0", 0),
        ("interesting", False),
        ("exit", "outer0", False),
        ("enter", "disable@1", 1),
        ("exit", "disable@1", False),
        ("enter", "outer0", 0),
        ("interesting", True),
        ("exit", "outer0", False),
    ]
    assert "active_pool_stack" not in entrypoint_mod._THREAD_STATE.__dict__


def test_disk_backup_validation_and_capabilities(tmp_path, monkeypatch):
    tms = TorchMemorySaver()
    for bad_kwargs in (
        dict(enable_cpu_backup=True, enable_disk_backup=True),
        dict(enable_cpu_backup="true"),
        dict(enable_disk_backup=1),
        dict(backup_policy="invalid"),
        dict(backup_policy=True),
        dict(backup_policy="first_pause"),
        dict(enable_disk_backup=True, cpu_backup_backend="mmap"),
    ):
        with pytest.raises(ValueError):
            with tms.region(**bad_kwargs):
                pass

    dir_checks = tmp_path / "dir_checks"
    dir_checks.mkdir()
    keep_file = dir_checks / "keep.txt"
    keep_file.write_bytes(b"keep")

    tms_torch = TorchMemorySaver()
    tms_torch.hook_mode = "torch"
    with pytest.raises(ValueError, match="NUL"):
        tms_torch.set_disk_backup_dir("bad\x00path")
    tms_torch._ensure_initialized()
    dangling = dir_checks / "dangling"
    dangling.symlink_to(dir_checks / "missing_target")
    loop_a = dir_checks / "loop_a"
    loop_b = dir_checks / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    for bad_dir in (
        keep_file,
        keep_file / "child",
        f"{keep_file}{os.sep}..{os.sep}",
        dangling,
        dangling / "child",
        loop_a,
        loop_a / "child",
    ):
        with pytest.raises(RuntimeError, match="directory"):
            tms_torch.set_disk_backup_dir(str(bad_dir))
    lazy_missing = dir_checks / "lazy_missing" / "nested"
    tms_torch.set_disk_backup_dir(str(lazy_missing))
    assert not (dir_checks / "lazy_missing").exists()

    monkeypatch.setattr(entrypoint_mod.torch.version, "hip", None)
    entrypoint_mod._TorchMemorySaverImpl._check_disk_capabilities(SimpleNamespace(_is_xpu=False))
    with pytest.raises(NotImplementedError, match="Intel XPU"):
        entrypoint_mod._TorchMemorySaverImpl._check_disk_capabilities(SimpleNamespace(_is_xpu=True))
    for bad_hip in ("6.4.0", "invalid"):
        monkeypatch.setattr(entrypoint_mod.torch.version, "hip", bad_hip)
        with pytest.raises(NotImplementedError, match="ROCm < 7.0"):
            entrypoint_mod._TorchMemorySaverImpl._check_disk_capabilities(SimpleNamespace(_is_xpu=False))
    for ok_hip in ("7.0.0", "7.1.25421-32f9fa6ca5"):
        monkeypatch.setattr(entrypoint_mod.torch.version, "hip", ok_hip)
        entrypoint_mod._TorchMemorySaverImpl._check_disk_capabilities(SimpleNamespace(_is_xpu=False))

    stub_impl = SimpleNamespace(
        _is_xpu=False,
        _binary_wrapper=SimpleNamespace(cdll=SimpleNamespace()),
    )
    stub_impl._check_disk_capabilities = lambda: entrypoint_mod._TorchMemorySaverImpl._check_disk_capabilities(stub_impl)
    stub_impl.region = lambda **kw: entrypoint_mod._TorchMemorySaverImpl.region(stub_impl, **kw)
    tms_old = TorchMemorySaver()
    tms_old._impl = stub_impl
    with pytest.raises(NotImplementedError, match="preload"):
        tms_old.set_disk_backup_dir(str(dir_checks))
    with pytest.raises(NotImplementedError, match="preload"):
        with tms_old.region(enable_disk_backup=True):
            pass

    stub_impl._check_first_pause_capabilities = (
        lambda: entrypoint_mod._TorchMemorySaverImpl._check_first_pause_capabilities(stub_impl)
    )
    with pytest.raises(NotImplementedError, match="preload"):
        with tms_old.region(enable_cpu_backup=True, backup_policy="first_pause"):
            pass

    for ver in (
        "2.6.0+cu124", "2.7.1", "2.8.0a0+5228986c39", "2.8.0b1",
        "2.8.0rc1", "2.8.0-rc1", "2.8.0preview1", "2.8.0.dev20250201",
        "2.8.0+!", "2.8.0+cu128!", "2.8.0.post1garbage", "invalid-ver",
    ):
        monkeypatch.setattr(entrypoint_mod.torch, "__version__", ver)
        assert not entrypoint_mod._torch_supports_detached_mempool_free(), ver
    for ver in (
        "2.8", "2.8.0", "2.8.0+cu128", "2.8.0.post1", "2.8.0post1",
        "2.8.0.post1+cu128", "2.8.1a0+git1234", "1!2.0.0",
    ):
        monkeypatch.setattr(entrypoint_mod.torch, "__version__", ver)
        assert entrypoint_mod._torch_supports_detached_mempool_free(), ver

    fp_impl = SimpleNamespace(
        _hook_mode="torch",
        _binary_wrapper=SimpleNamespace(cdll=SimpleNamespace(tms_supports_first_pause_only=lambda: False)),
    )
    with pytest.raises(NotImplementedError, match="not supported"):
        entrypoint_mod._TorchMemorySaverImpl._check_first_pause_capabilities(fp_impl)
    fp_impl._binary_wrapper.cdll.tms_supports_first_pause_only = lambda: True
    monkeypatch.setattr(entrypoint_mod.torch, "__version__", "2.7.1")
    with pytest.raises(NotImplementedError, match="2.8.0"):
        entrypoint_mod._TorchMemorySaverImpl._check_first_pause_capabilities(fp_impl)
    monkeypatch.setattr(entrypoint_mod.torch, "__version__", "2.8.0")
    entrypoint_mod._TorchMemorySaverImpl._check_first_pause_capabilities(fp_impl)


def test_nested_first_pause_releases_inner_pool_before_outer_reenters(monkeypatch):
    events = []
    pools = []

    class _TrackedPool:
        def __init__(self, allocator=None):
            self.name = f"pool{len(pools)}"
            pools.append(self.name)

        def __del__(self):
            events.append(("del", self.name))

    cfg = {
        "tag": b"default",
        "interesting": False,
        "cpu": False,
        "backend": b"pinned",
        "disk": False,
        "first": False,
    }
    fake_cdll = SimpleNamespace(
        tms_get_current_tag=lambda: cfg["tag"],
        tms_get_interesting_region=lambda: cfg["interesting"],
        tms_get_enable_cpu_backup=lambda: cfg["cpu"],
        tms_get_cpu_backup_backend=lambda: cfg["backend"],
        tms_get_enable_disk_backup=lambda: cfg["disk"],
        tms_get_first_pause_only=lambda: cfg["first"],
        tms_supports_first_pause_only=lambda: True,
        tms_set_current_tag=lambda t: cfg.__setitem__("tag", t),
        tms_set_interesting_region=lambda v: cfg.__setitem__("interesting", v),
        tms_set_enable_cpu_backup=lambda v: cfg.__setitem__("cpu", v),
        tms_set_cpu_backup_backend=lambda v: cfg.__setitem__("backend", v),
        tms_set_enable_disk_backup=lambda v: cfg.__setitem__("disk", v),
        tms_set_first_pause_only=lambda v: cfg.__setitem__("first", v),
    )

    def _use_pool(p):
        name = p.name
        return SimpleNamespace(
            __enter__=lambda: events.append(("enter", name)),
            __exit__=lambda *a: events.append(("exit", name)),
        )

    monkeypatch.setattr(entrypoint_mod.torch, "__version__", "2.8.0")
    impl = entrypoint_mod._TorchMemorySaverImpl.__new__(entrypoint_mod._TorchMemorySaverImpl)
    impl._is_xpu = False
    impl._is_musa = False
    impl._hook_mode = "torch"
    impl._hook_util = SimpleNamespace(get_allocator=lambda: None)
    impl._device_module = SimpleNamespace(MemPool=_TrackedPool, use_mem_pool=_use_pool, current_device=lambda: 0)
    impl._binary_wrapper = entrypoint_mod.BinaryWrapper.__new__(entrypoint_mod.BinaryWrapper)
    impl._binary_wrapper.cdll = fake_cdll
    impl._mem_pools = entrypoint_mod.defaultdict(lambda: _TrackedPool())

    with impl.region("outer", enable_cpu_backup=True, enable_disk_backup=False, cpu_backup_backend=None):
        with impl.region(
            "inner", enable_cpu_backup=True, enable_disk_backup=False, cpu_backup_backend=None, first_pause_only=True
        ):
            pass

    assert events.index(("del", "pool1")) < events.index(("enter", "pool0"), 1)


def test_first_pause_blocks_cross_thread_pause_on_sibling_instance():
    import threading

    fake_cdll = SimpleNamespace(
        tms_get_current_tag=lambda: b"default",
        tms_get_interesting_region=lambda: False,
        tms_get_enable_cpu_backup=lambda: False,
        tms_get_cpu_backup_backend=lambda: b"pinned",
        tms_get_enable_disk_backup=lambda: False,
        tms_get_first_pause_only=lambda: False,
        tms_pause=lambda tag: 0,
    )
    impl_a = entrypoint_mod._TorchMemorySaverImpl.__new__(entrypoint_mod._TorchMemorySaverImpl)
    impl_a._is_xpu = False
    impl_a._hook_mode = "torch"
    impl_a._device_module = SimpleNamespace(synchronize=lambda d: None)
    impl_a._binary_wrapper = SimpleNamespace(cdll=fake_cdll)
    impl_b = entrypoint_mod._TorchMemorySaverImpl.__new__(entrypoint_mod._TorchMemorySaverImpl)
    impl_b._is_xpu = False
    impl_b._hook_mode = "torch"
    impl_b._device_module = SimpleNamespace(synchronize=lambda d: None)
    impl_b._binary_wrapper = SimpleNamespace(cdll=fake_cdll)
    impl_b._affected_devices = lambda tag: []

    entered = threading.Event()
    release = threading.Event()
    errors = []

    def _holder():
        with impl_a._track_first_pause("ro"):
            entered.set()
            release.wait(timeout=5)

    t = threading.Thread(target=_holder)
    t.start()
    try:
        assert entered.wait(timeout=5)
        with pytest.raises(RuntimeError, match="first_pause"):
            impl_b.pause(None)
        with pytest.raises(RuntimeError, match="first_pause"):
            impl_b.pause("")
        with pytest.raises(RuntimeError, match="first_pause"):
            impl_b.pause("ro")
        impl_b.pause("other")
    except Exception as exc:
        errors.append(exc)
    finally:
        release.set()
        t.join(timeout=5)
    assert not errors
    with pytest.raises(ValueError, match="NUL"):
        impl_b.pause("ro\x00suffix")
    with pytest.raises(ValueError, match="NUL"):
        with entrypoint_mod.TorchMemorySaver().region(tag="ro\x00suffix"):
            pass
    impl_b.pause("ro")
    assert dict(entrypoint_mod._ACTIVE_FIRST_PAUSE_COUNTS) == {}

    pause_entered = threading.Event()
    pause_release = threading.Event()
    region_entered = threading.Event()
    orig_tms_pause = impl_b._binary_wrapper.cdll.tms_pause
    impl_b._binary_wrapper.cdll.tms_pause = lambda tag_bytes: (
        pause_entered.set(),
        pause_release.wait(timeout=5),
        orig_tms_pause(tag_bytes),
    )[-1]
    t_pause = threading.Thread(target=impl_b.pause, args=("ro",))
    t_pause.start()
    assert pause_entered.wait(timeout=5)
    region_starting = threading.Event()

    def _enter_region():
        region_starting.set()
        with impl_a._track_first_pause("ro"):
            region_entered.set()

    t_region = threading.Thread(target=_enter_region)
    t_region.start()
    try:
        assert region_starting.wait(timeout=5)
        assert not region_entered.wait(timeout=0.1)
    finally:
        pause_release.set()
        t_pause.join(timeout=5)
        t_region.join(timeout=5)
        impl_b._binary_wrapper.cdll.tms_pause = orig_tms_pause
    assert region_entered.is_set()
    assert dict(entrypoint_mod._ACTIVE_FIRST_PAUSE_COUNTS) == {}


def test_first_pause_cross_thread_pool_destruction_deferred(monkeypatch):
    import threading

    events = []
    pools = []

    class _TrackedPool:
        def __init__(self, allocator=None):
            self.name = f"pool{len(pools)}"
            pools.append(self.name)

        def __del__(self):
            events.append(("del", self.name))

    cfg = {
        "tag": b"default",
        "interesting": False,
        "cpu": False,
        "backend": b"pinned",
        "disk": False,
        "first": False,
    }
    fake_cdll = SimpleNamespace(
        tms_get_current_tag=lambda: cfg["tag"],
        tms_get_interesting_region=lambda: cfg["interesting"],
        tms_get_enable_cpu_backup=lambda: cfg["cpu"],
        tms_get_cpu_backup_backend=lambda: cfg["backend"],
        tms_get_enable_disk_backup=lambda: cfg["disk"],
        tms_get_first_pause_only=lambda: cfg["first"],
        tms_supports_first_pause_only=lambda: True,
        tms_set_current_tag=lambda t: cfg.__setitem__("tag", t),
        tms_set_interesting_region=lambda v: cfg.__setitem__("interesting", v),
        tms_set_enable_cpu_backup=lambda v: cfg.__setitem__("cpu", v),
        tms_set_cpu_backup_backend=lambda v: cfg.__setitem__("backend", v),
        tms_set_enable_disk_backup=lambda v: cfg.__setitem__("disk", v),
        tms_set_first_pause_only=lambda v: cfg.__setitem__("first", v),
    )

    def _use_pool(p):
        name = p.name
        return SimpleNamespace(
            __enter__=lambda: events.append(("enter", name)),
            __exit__=lambda *a: events.append(("exit", name)),
        )

    monkeypatch.setattr(entrypoint_mod.torch, "__version__", "2.8.0")
    impl = entrypoint_mod._TorchMemorySaverImpl.__new__(entrypoint_mod._TorchMemorySaverImpl)
    impl._is_xpu = False
    impl._is_musa = False
    impl._hook_mode = "torch"
    impl._hook_util = SimpleNamespace(get_allocator=lambda: None)
    impl._device_module = SimpleNamespace(MemPool=_TrackedPool, use_mem_pool=_use_pool, current_device=lambda: 0)
    impl._binary_wrapper = entrypoint_mod.BinaryWrapper.__new__(entrypoint_mod.BinaryWrapper)
    impl._binary_wrapper.cdll = fake_cdll
    impl._mem_pools = entrypoint_mod.defaultdict(lambda: _TrackedPool())

    a_entered = threading.Event()
    a_release = threading.Event()
    errors = []

    def _hold_ordinary_region():
        try:
            with impl.region("rw", enable_cpu_backup=True, enable_disk_backup=False, cpu_backup_backend=None):
                a_entered.set()
                assert a_release.wait(timeout=5)
        except Exception as exc:
            errors.append(exc)

    t_a = threading.Thread(target=_hold_ordinary_region)
    t_a.start()
    try:
        assert a_entered.wait(timeout=5)
        with impl.region(
            "ro", enable_cpu_backup=True, enable_disk_backup=False, cpu_backup_backend=None, first_pause_only=True
        ):
            pass
        assert ("exit", "pool1") in events
        assert ("del", "pool1") not in events
    finally:
        a_release.set()
        t_a.join(timeout=5)
    assert not errors
    assert ("del", "pool1") in events
    assert dict(entrypoint_mod._ACTIVE_POOL_SCOPES) == {}
    assert dict(entrypoint_mod._DEFERRED_POOLS) == {}
