import fcntl
import logging
import os
import shutil
import sys
import tempfile

import torch

from torch_memory_saver import torch_memory_saver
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

    # The directory can change at runtime; new spills go to the new one.
    with tempfile.TemporaryDirectory(prefix="tms_disk_other_", dir=os.environ.get("TMS_TEST_DISK_DIR")) as other_dir:
        torch_memory_saver.set_disk_backup_dir(other_dir)
        oracle = torch.full((4096,), 55.0, dtype=torch.float32, device=device)
        with torch_memory_saver.region(tag="relocated", enable_disk_backup=True):
            relocated = oracle.clone()
        torch_memory_saver.pause("relocated")
        assert len(_open_tms_slot_fds(other_dir)) >= 1
        assert _open_tms_slot_fds(disk_dir) == {}
        torch_memory_saver.resume("relocated")
        assert torch.equal(relocated, oracle)
        del relocated, oracle
        empty_cache()
        torch_memory_saver.set_disk_backup_dir(disk_dir)
