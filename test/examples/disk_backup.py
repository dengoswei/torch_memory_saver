import fcntl
import logging
import os
import shutil
import subprocess
import sys
import tempfile

import torch

from torch_memory_saver import TorchMemorySaver, torch_memory_saver
from torch_memory_saver.testing_utils import empty_cache, get_device, is_mlu, is_musa

_IS_LINUX_CUDA = (
    sys.platform == "linux"
    and torch.version.hip is None
    and not is_mlu()
    and not is_musa()
)


def run(hook_mode: str):
    os.environ["TMS_DISK_BACKUP_CHUNK_MB"] = "1"
    torch_memory_saver.hook_mode = hook_mode
    logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)
    device = get_device()

    disk_dir = tempfile.mkdtemp(prefix="tms_disk_backup_", dir=os.environ.get("TMS_TEST_DISK_DIR"))
    torch_memory_saver.set_disk_backup_dir(disk_dir)
    try:
        _run(device, disk_dir)
    finally:
        shutil.rmtree(disk_dir, ignore_errors=True)


def _open_tms_slot_fds(disk_dir: str) -> dict[int, tuple[int, int, int]]:
    prefix = os.path.realpath(disk_dir) + "/.tms_slot_"
    fds = {}
    for entry in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{entry}")
        except OSError:
            continue
        if target.startswith(prefix) and target.endswith(" (deleted)"):
            fd = int(entry)
            fds[fd] = (
                os.fstat(fd).st_size,
                fcntl.fcntl(fd, fcntl.F_GETFL),
                fcntl.fcntl(fd, fcntl.F_GETFD),
            )
    return fds


def _proc_io_bytes() -> tuple[int, int]:
    stats = {}
    with open("/proc/self/io", encoding="utf-8") as fh:
        for line in fh:
            key, _, value = line.partition(":")
            if key in ("read_bytes", "write_bytes"):
                stats[key] = int(value.strip())
    return stats["read_bytes"], stats["write_bytes"]


def _run(device: str, disk_dir: str):
    numel = (13 * 1024 * 1024) // 4 + 12345  # multi-chunk with non-aligned tail
    with torch_memory_saver.region(enable_disk_backup=True):
        big = torch.randn((numel,), dtype=torch.float32, device=device)
        small = torch.full((7,), 10, dtype=torch.uint8, device=device)
    big_oracle = big.detach().to("cpu").clone()
    small_oracle = small.detach().to("cpu").clone()

    with torch_memory_saver.region(enable_disk_backup=False):
        no_backup = torch.full((20_000_000,), 20, dtype=torch.uint8, device=device)

    slot_padded_sizes = set()
    assert _open_tms_slot_fds(disk_dir) == {}
    for _ in range(3):
        _, write_before = _proc_io_bytes()
        torch_memory_saver.pause()

        slots = _open_tms_slot_fds(disk_dir)
        assert os.listdir(disk_dir) == []
        assert len(slots) >= 2
        assert all(fd_fl & fcntl.FD_CLOEXEC for _, _, fd_fl in slots.values())
        if _IS_LINUX_CUDA:
            assert all(fl & os.O_DIRECT for _, fl, _ in slots.values())
        total_padded = sum(st_size for st_size, _, _ in slots.values())
        assert total_padded >= big.numel() * 4 + small.numel()
        slot_padded_sizes.add(total_padded)
        _, write_after = _proc_io_bytes()
        if _IS_LINUX_CUDA:
            assert write_after - write_before >= big.numel() * 4

        occupy = torch.full((20_000_000,), 30, dtype=torch.uint8, device=device)
        del occupy
        empty_cache()

        read_before, _ = _proc_io_bytes()
        torch_memory_saver.resume()
        read_after, _ = _proc_io_bytes()
        if _IS_LINUX_CUDA:
            assert read_after - read_before >= big.numel() * 4
        assert torch.equal(big.cpu(), big_oracle)
        assert torch.equal(small.cpu(), small_oracle)
        assert _open_tms_slot_fds(disk_dir) == {}
        assert os.listdir(disk_dir) == []
        if is_mlu():
            no_backup.fill_(37)
            assert torch.all(no_backup == 37).item()
        else:
            assert no_backup[:3].tolist() != [20, 20, 20]

    assert len(slot_padded_sizes) == 1

    # Nested mutable region and disable() must not reuse an outer unbacked pool block.
    with torch_memory_saver.region(tag="nest_outer_none", enable_disk_backup=False):
        discarded = torch.full((4096,), 5.0, dtype=torch.float32, device=device)
        del discarded
        with torch_memory_saver.region(tag="nest_inner_disk", enable_disk_backup=True):
            inner_disk_t = torch.full((4096,), 31.0, dtype=torch.float32, device=device)
        disabled_t = None
        if not is_musa():
            with torch_memory_saver.disable():
                disabled_t = torch.full((4096,), 77.0, dtype=torch.float32, device=device)
        outer_live_t = torch.full((4096,), 19.0, dtype=torch.float32, device=device)

    _, before_nested = _proc_io_bytes()
    torch_memory_saver.pause("nest_inner_disk")
    assert len(_open_tms_slot_fds(disk_dir)) >= 1
    _, after_nested = _proc_io_bytes()
    if _IS_LINUX_CUDA:
        assert after_nested - before_nested >= 4096 * 4
    assert outer_live_t.cpu().eq(19.0).all().item()
    if disabled_t is not None:
        assert disabled_t.cpu().eq(77.0).all().item()
    torch_memory_saver.resume("nest_inner_disk")
    assert _open_tms_slot_fds(disk_dir) == {}
    assert inner_disk_t.cpu().eq(31.0).all().item()
    del inner_disk_t, disabled_t, outer_live_t
    empty_cache()

    # Placement immutability on Linux CUDA vs dynamic relocation on buffered backends.
    tms2 = TorchMemorySaver()
    tms2.hook_mode = torch_memory_saver._impl._hook_mode
    tms2.set_disk_backup_dir(disk_dir + "/")
    with tempfile.TemporaryDirectory(prefix="tms_disk_other_", dir=os.environ.get("TMS_TEST_DISK_DIR")) as other_dir:
        nonexistent = os.path.join(disk_dir, "never_created")
        if _IS_LINUX_CUDA:
            for bad_dir in (other_dir, nonexistent):
                try:
                    tms2.set_disk_backup_dir(bad_dir)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError(f"conflicting process-global placement accepted: {bad_dir}")
            assert not os.path.exists(nonexistent)
        else:
            tms2.set_disk_backup_dir(other_dir)
            oracle = torch.full((4096,), 55.0, dtype=torch.float32, device=device)
            with tms2.region(tag="relocated", enable_disk_backup=True):
                relocated = oracle.clone()
            torch_memory_saver.pause("relocated")
            assert len(_open_tms_slot_fds(other_dir)) >= 1
            assert _open_tms_slot_fds(disk_dir) == {}
            torch_memory_saver.resume("relocated")
            assert torch.equal(relocated, oracle)
            del relocated, oracle
            empty_cache()
            tms2.set_disk_backup_dir(disk_dir)


def run_env_and_set_dir_auto_configure(hook_mode: str):
    env_base = os.environ.copy()
    env_base["TMS_DISK_BACKUP_CHUNK_MB"] = "1"
    env_base.pop("TMS_DISK_BACKUP_DIR", None)

    def _run_child(script: str, extra_env=None, check: bool = True):
        env = env_base.copy()
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
        if check:
            assert proc.returncode == 0, proc.stdout + proc.stderr
        return proc

    with tempfile.TemporaryDirectory(prefix="tms_env_dir_", dir=os.environ.get("TMS_TEST_DISK_DIR")) as d_env:
        _run_child(
            f"""
import fcntl, gc, os, sys, torch
sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
from disk_backup import _open_tms_slot_fds
from torch_memory_saver import torch_memory_saver
torch_memory_saver.hook_mode = {hook_mode!r}
oracle = torch.arange(1024, dtype=torch.float32)
with torch_memory_saver.region(tag="env", enable_disk_backup=True):
    t = oracle.to("cuda")
torch_memory_saver.pause()
fds = _open_tms_slot_fds({d_env!r})
assert len(fds) >= 1 and all((fl & os.O_DIRECT) and (fd_fl & fcntl.FD_CLOEXEC) for _, fl, fd_fl in fds.values())
torch_memory_saver.resume()
assert _open_tms_slot_fds({d_env!r}) == {{}}
assert torch.equal(t.cpu(), oracle)
del t; gc.collect(); torch.cuda.empty_cache()
assert _open_tms_slot_fds({d_env!r}) == {{}}
""",
            extra_env={"TMS_DISK_BACKUP_DIR": d_env},
        )
        assert os.listdir(d_env) == []

    with tempfile.TemporaryDirectory(prefix="tms_set_dir_", dir=os.environ.get("TMS_TEST_DISK_DIR")) as d_set:
        _run_child(
            f"""
import fcntl, os, sys, torch
sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
from disk_backup import _open_tms_slot_fds
from torch_memory_saver import torch_memory_saver
torch_memory_saver.hook_mode = {hook_mode!r}
torch_memory_saver.set_disk_backup_dir({d_set!r})
with torch_memory_saver.region(tag="exit", enable_disk_backup=True):
    _t = torch.full((4096,), 9, dtype=torch.uint8, device="cuda")
torch_memory_saver.pause()
fds = _open_tms_slot_fds({d_set!r})
assert len(fds) >= 1 and all((fl & os.O_DIRECT) and (fd_fl & fcntl.FD_CLOEXEC) for _, fl, fd_fl in fds.values())
assert os.listdir({d_set!r}) == []
os._exit(0)
"""
        )
        assert os.listdir(d_set) == []

    _run_child(
        f"""
import torch
from torch_memory_saver import torch_memory_saver
torch_memory_saver.hook_mode = {hook_mode!r}
try:
    with torch_memory_saver.region(enable_disk_backup=True):
        _ = torch.empty((1024,), device="cuda")
except RuntimeError as exc:
    assert "configure disk backup first" in str(exc), str(exc)
else:
    raise AssertionError("unconfigured disk region succeeded")
assert torch.zeros((4,), device="cuda").sum().item() == 0
"""
    )


if __name__ == "__main__":
    run(hook_mode=sys.argv[1])
