import ctypes
import fcntl
import gc
import logging
import os
import sys
import tempfile

import torch

from torch_memory_saver import TorchMemorySaver, torch_memory_saver
from torch_memory_saver.testing_utils import empty_cache, get_device, get_device_module, is_mlu, is_musa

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

    with tempfile.TemporaryDirectory(prefix="tms_disk_backup_", dir=os.environ.get("TMS_TEST_DISK_DIR")) as disk_dir:
        torch_memory_saver.set_disk_backup_dir(disk_dir)
        _run(device, disk_dir, hook_mode)


def _open_tms_slot_fds(disk_dir: str) -> dict[int, tuple[int, int, int]]:
    prefix = os.path.realpath(disk_dir) + "/tms_"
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


def _run(device: str, disk_dir: str, hook_mode: str):
    numel = (13 * 1024 * 1024) // 4 + 12345  # spans multiple 1 MiB chunks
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
        torch_memory_saver.pause()

        slots = _open_tms_slot_fds(disk_dir)
        assert os.listdir(disk_dir) == []
        assert len(slots) >= 2
        assert all(fd_fl & fcntl.FD_CLOEXEC for _, _, fd_fl in slots.values())
        if _IS_LINUX_CUDA:
            expect_direct = os.environ.get("TMS_DISK_BACKUP_IO", "buffered") == "direct"
            assert all(bool(fl & os.O_DIRECT) == expect_direct for _, fl, _ in slots.values())
        total_padded = sum(st_size for st_size, _, _ in slots.values())
        assert total_padded >= big.numel() * 4 + small.numel()
        slot_padded_sizes.add(total_padded)

        occupy = torch.full((20_000_000,), 30, dtype=torch.uint8, device=device)
        del occupy
        empty_cache()

        torch_memory_saver.resume()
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

    if hook_mode == "preload" and _IS_LINUX_CUDA:
        # PyTorch's caching allocator rounds segments to >=2 MiB; call cudaMalloc directly
        # with >1 MiB + sub-page tail to cover both multi-chunk offset and O_DIRECT tail padding.
        api = ctypes.CDLL(None)
        cuda_malloc = api.cudaMalloc
        cuda_malloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        cuda_malloc.restype = ctypes.c_int
        cuda_memcpy = api.cudaMemcpy
        cuda_memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        cuda_memcpy.restype = ctypes.c_int
        cuda_free = api.cudaFree
        cuda_free.argtypes = [ctypes.c_void_p]
        cuda_free.restype = ctypes.c_int

        raw_size = 1024 * 1024 + 6912
        alignment = max(os.sysconf("SC_PAGE_SIZE"), 4096)
        expect_direct = os.environ.get("TMS_DISK_BACKUP_IO", "buffered") == "direct"
        expected_size = ((raw_size + alignment - 1) // alignment) * alignment if expect_direct else raw_size
        ptr = ctypes.c_void_p()
        src = (ctypes.c_ubyte * raw_size).from_buffer_copy(os.urandom(raw_size))
        dst = (ctypes.c_ubyte * raw_size)()
        with torch_memory_saver.region(tag="unaligned", enable_disk_backup=True):
            assert cuda_malloc(ctypes.byref(ptr), raw_size) == 0
        try:
            assert cuda_memcpy(ptr, ctypes.cast(src, ctypes.c_void_p), raw_size, 1) == 0
            torch_memory_saver.pause("unaligned")
            slots = _open_tms_slot_fds(disk_dir)
            assert [st_size for st_size, _, _ in slots.values()] == [expected_size]
            torch_memory_saver.resume("unaligned")
            assert cuda_memcpy(ctypes.cast(dst, ctypes.c_void_p), ptr, raw_size, 2) == 0
            assert bytes(dst) == bytes(src)
            assert _open_tms_slot_fds(disk_dir) == {}
        finally:
            assert cuda_free(ptr) == 0


def run_multi_instance_and_first_pause(hook_mode: str):
    os.environ["TMS_DISK_BACKUP_CHUNK_MB"] = "1"
    torch_memory_saver.hook_mode = hook_mode
    logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)
    device = get_device()
    mod = get_device_module()

    with tempfile.TemporaryDirectory(prefix="tms_disk_a_", dir=os.environ.get("TMS_TEST_DISK_DIR")) as disk_dir:
        torch_memory_saver.set_disk_backup_dir(disk_dir)
        tms2 = TorchMemorySaver()
        tms2.hook_mode = hook_mode

        ro_new_oracle = torch.randn((512, 1024), dtype=torch.float32)
        ro_second_oracle = torch.randn((256, 1024), dtype=torch.float32)
        rw_initial = torch.full((256, 1024), 3.0, dtype=torch.float32)
        rw_updated = torch.full((256, 1024), 7.0, dtype=torch.float32)

        with torch_memory_saver.region(
            tag="ro_new", enable_disk_backup=True, backup_policy="first_pause"
        ):
            ro_new = ro_new_oracle.to(device)
        with tms2.region(
            tag="ro_second", enable_disk_backup=True, backup_policy="first_pause"
        ):
            ro_second = ro_second_oracle.to(device)
        with tms2.region(tag="rw", enable_disk_backup=True):
            rw = rw_initial.to(device)

        torch_memory_saver.pause()
        slots_p1 = _open_tms_slot_fds(disk_dir)
        assert os.listdir(disk_dir) == []
        assert len(slots_p1) >= 3
        assert all(fd_fl & fcntl.FD_CLOEXEC for _, _, fd_fl in slots_p1.values())
        if _IS_LINUX_CUDA:
            assert all(fl & os.O_DIRECT for _, fl, _ in slots_p1.values())
        torch_memory_saver.resume()
        slots_after_r1 = _open_tms_slot_fds(disk_dir)
        assert len(slots_after_r1) >= 2
        assert torch.equal(ro_new.cpu(), ro_new_oracle)
        assert torch.equal(ro_second.cpu(), ro_second_oracle)
        assert torch.equal(rw.cpu(), rw_initial)

        ro_new.fill_(999.0)
        ro_second.fill_(888.0)
        rw.copy_(rw_updated.to(device))
        torch_memory_saver.pause()
        slots_p2 = _open_tms_slot_fds(disk_dir)
        for fd, meta in slots_after_r1.items():
            assert slots_p2.get(fd) == meta
        assert slots_p2.keys() - slots_after_r1.keys(), "mutable backup needs a new file"
        torch_memory_saver.resume()
        assert torch.equal(ro_new.cpu(), ro_new_oracle)
        assert torch.equal(ro_second.cpu(), ro_second_oracle)
        assert torch.equal(rw.cpu(), rw_updated)
        del ro_new, ro_second, rw
        gc.collect()
        empty_cache()
        assert _open_tms_slot_fds(disk_dir) == {}

        for cycle in range(2):
            oracle = torch.full((256, 1024), float(11 + cycle), dtype=torch.float32)
            with tms2.region(tag="ro_reuse", enable_disk_backup=True, backup_policy="first_pause"):
                t = oracle.to(device)
            torch_memory_saver.pause("ro_reuse")
            torch_memory_saver.resume("ro_reuse")
            assert len(_open_tms_slot_fds(disk_dir)) >= 1
            assert torch.equal(t.cpu(), oracle)
            del t
            gc.collect()
            empty_cache()
            assert _open_tms_slot_fds(disk_dir) == {}

        if mod.device_count() >= 2:
            cross_oracle = torch.full((64, 64), 97.0, dtype=torch.float32)
            with mod.device(1):
                with torch_memory_saver.region(
                    tag="ro_cross_dev", enable_disk_backup=True, backup_policy="first_pause"
                ):
                    cross_ro = cross_oracle.to(f"{device}:1")
            torch_memory_saver.pause("ro_cross_dev")
            torch_memory_saver.resume("ro_cross_dev")
            assert mod.current_device() == 0
            assert torch.equal(cross_ro.cpu(), cross_oracle)


if __name__ == "__main__":
    run(hook_mode=sys.argv[1])
