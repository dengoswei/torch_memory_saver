import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import pytest


def _run_cmd(cmd, *, env=None, cwd=None, check=True):
    return subprocess.run(
        cmd,
        env=env,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120.0,
        check=check,
    )


def test_native_direct_io(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "direct.cpp"
    source.write_text(r'''
#include "csrc/disk_backend.cpp"
#include <cassert>
#include <cstdio>
#include <sys/wait.h>

static int write_fault = 0, read_fault = 0;
static size_t short_alignment = 0;

struct TestFile {
    int fd;
    explicit TestFile(int value) : fd(value) {}
    ~TestFile() { if (fd >= 0) close(fd); }
    void finish() { int value = fd; fd = -1; assert(close(value) == 0); }
};

extern "C" ssize_t __real_pwrite(int, const void*, size_t, off_t);
extern "C" ssize_t __real_pread(int, void*, size_t, off_t);
extern "C" ssize_t __wrap_pwrite(int fd, const void* p, size_t n, off_t o) {
    if (write_fault == 1) { write_fault = 2; errno = EINTR; return -1; }
    if (write_fault == 2) { write_fault = 0; n = short_alignment; }
    return __real_pwrite(fd, p, n, o);
}
extern "C" ssize_t __wrap_pread(int fd, void* p, size_t n, off_t o) {
    if (read_fault == 1) { read_fault = 2; errno = EINTR; return -1; }
    if (read_fault == 2) { read_fault = 0; n = short_alignment; }
    return __real_pread(fd, p, n, o);
}

int main(int, char** argv) {
    assert(compute_disk_backup_dir_from_env().empty());
    char name[4096];
    snprintf(name, sizeof(name), "%s/native_XXXXXX", argv[1]);
    TestFile file(mkostemp(name, O_DIRECT | O_CLOEXEC));
    assert(file.fd >= 0);
    assert(unlink(name) == 0);
    assert(!std::filesystem::exists(name));
    assert(fcntl(file.fd, F_GETFL) & O_DIRECT);
    assert(fcntl(file.fd, F_GETFD) & FD_CLOEXEC);
    long page = sysconf(_SC_PAGESIZE);
    assert(page > 0);
    size_t align = std::max<size_t>(static_cast<size_t>(page), 4096);
    void* buffer = nullptr;
    assert(posix_memalign(&buffer, std::max(align, sizeof(void*)), 4 * align) == 0);
    for (size_t logical : {size_t(1), align - 1, align, align + 1, 3 * align - 1}) {
        size_t padded = round_up(logical, align);
        for (int cycle = 0; cycle < 3; ++cycle) {
            memset(buffer, 0, padded);
            memset(buffer, cycle + 51, logical);
            assert(ftruncate(file.fd, padded) == 0);
            direct_io(file.fd, buffer, padded, 0, align, true);
            memset(buffer, 0xff, padded);
            direct_io(file.fd, buffer, padded, 0, align, false);
            for (size_t i = 0; i < padded; ++i)
                assert(static_cast<unsigned char*>(buffer)[i] == (i < logical ? cycle + 51 : 0));
        }
    }
    short_alignment = align;
    memset(buffer, 0x73, 4 * align);
    write_fault = 1;
    direct_io(file.fd, buffer, 4 * align, 0, align, true);
    memset(buffer, 0, 4 * align);
    read_fault = 1;
    direct_io(file.fd, buffer, 4 * align, 0, align, false);
    assert(write_fault == 0 && read_fault == 0);
    for (size_t i = 0; i < 4 * align; ++i) assert(static_cast<unsigned char*>(buffer)[i] == 0x73);

    auto expect_failure = [&](auto fn) {
        std::fflush(nullptr);
        pid_t pid = ::fork();
        assert(pid >= 0);
        if (pid == 0) {
            fn();
            ::_exit(0);
        }
        int status = 0;
        assert(::waitpid(pid, &status, 0) == pid);
        assert(WIFEXITED(status) && WEXITSTATUS(status) != 0);
    };
    assert(ftruncate(file.fd, 0) == 0);
    expect_failure([&]() { direct_io(file.fd, buffer, align, 0, align, false); });
    expect_failure([&]() { direct_io(file.fd, static_cast<char*>(buffer) + 1, align, 0, align, true); });

    free(buffer);
    file.finish();
    return 0;
}
''', encoding="utf-8")
    binary = tmp_path / "direct"
    _run_cmd(
        ["g++", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
         "-DUSE_XPU", "-DTMS_TEST_DIRECT_IO_HELPERS",
         "-I", str(root), str(source), "-Wl,--wrap=pwrite", "-Wl,--wrap=pread", "-o", str(binary)]
    )
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMS_TEST_DISK_DIR")) as disk_dir:
        env = {k: v for k, v in os.environ.items() if k != "TMS_DISK_BACKUP_DIR"}
        _run_cmd([str(binary), disk_dir], env=env)


def test_native_buffered_disk_fallback(tmp_path):
    root = Path(__file__).resolve().parents[1]
    stub_inc = tmp_path / "stub_inc"
    stub_inc.mkdir()
    (stub_inc / "cn_api.h").write_text(r'''
#pragma once
#include <cstdint>
typedef int CNresult;
typedef uint64_t CNaddr;
typedef int CNdev;
typedef uint64_t CNmemGenericAllocationHandle;
#define CN_SUCCESS 0
#define CN_MEMORY_ERROR_OUT_OF_MEMORY 2
#define CN_MEM_ALLOCATION_TYPE_DEFAULT 0
#define CN_MEM_LOCATION_TYPE_DEVICE 0
#define CN_MEM_HANDLE_TYPE_NONE 0
#define CN_MEM_ALLOC_GRANULARITY_MINIMUM 0
#define CN_MEM_ACCESS_FLAGS_PROT_READWRITE 0
struct CNmemLocation { int type; int id; };
struct CNmemAllocationProp { int type; CNmemLocation location; int requestedHandleTypes; };
struct CNmemAccessDesc { CNmemLocation location; int accessFlags; };
inline CNresult cnGetErrorString(CNresult, const char** s) { *s = "ok"; return CN_SUCCESS; }
inline CNresult cnMemCreate(CNmemGenericAllocationHandle*, size_t, const CNmemAllocationProp*, unsigned int) { return CN_SUCCESS; }
inline CNresult cnMemGetAllocationGranularity(size_t* g, const CNmemAllocationProp*, int) { *g = 4096; return CN_SUCCESS; }
inline CNresult cnMemSetAccess(CNaddr, size_t, const CNmemAccessDesc*, size_t) { return CN_SUCCESS; }
inline CNresult cnCtxGetDevice(CNdev* d) { *d = 0; return CN_SUCCESS; }
inline CNresult cnDeviceGet(CNdev* d, int ord) { *d = ord; return CN_SUCCESS; }
inline CNresult cnMemAddressReserve(CNaddr*, size_t, size_t, CNaddr, unsigned long long) { return CN_SUCCESS; }
inline CNresult cnMemAddressFree(CNaddr, size_t) { return CN_SUCCESS; }
inline CNresult cnMemMap(CNaddr, size_t, size_t, CNmemGenericAllocationHandle, unsigned long long) { return CN_SUCCESS; }
inline CNresult cnMemUnmap(CNaddr, size_t) { return CN_SUCCESS; }
inline CNresult cnMemRelease(CNmemGenericAllocationHandle) { return CN_SUCCESS; }
''', encoding="utf-8")
    (stub_inc / "cnrt.h").write_text(r'''
#pragma once
#include <cstdlib>
#include <cstring>
typedef int cnrtRet_t;
typedef void* cnrtQueue_t;
typedef int cnrtMemTransDir_t;
#define cnrtSuccess 0
#define cnrtErrorNoMem 2
#define cnrtMemcpyDevToHost 0
#define cnrtMemcpyHostToDev 1
inline const char* cnrtGetErrorStr(cnrtRet_t) { return "stub"; }
inline cnrtRet_t cnrtMalloc(void**, size_t) { return cnrtSuccess; }
inline cnrtRet_t cnrtFree(void*) { return cnrtSuccess; }
inline cnrtRet_t cnrtHostMalloc(void** p, size_t sz) {
    *p = std::malloc(sz);
    return *p ? cnrtSuccess : cnrtErrorNoMem;
}
inline cnrtRet_t cnrtFreeHost(void* p) { std::free(p); return cnrtSuccess; }
inline cnrtRet_t cnrtMemGetInfo(size_t*, size_t*) { return cnrtSuccess; }
inline cnrtRet_t cnrtSyncDevice() { return cnrtSuccess; }
inline cnrtRet_t cnrtGetDevice(int* d) { *d = 0; return cnrtSuccess; }
inline cnrtRet_t cnrtSetDevice(int) { return cnrtSuccess; }
inline cnrtRet_t cnrtMemcpy(void* dst, void* src, size_t sz, cnrtMemTransDir_t) {
    if (sz > 0) std::memcpy(dst, src, sz);
    return cnrtSuccess;
}
''', encoding="utf-8")
    source = tmp_path / "buffered.cpp"
    source.write_text(r'''
#include "csrc/disk_backend.cpp"
#include <cassert>
#include <cstring>
#include <vector>

int main(int, char** argv) {
    std::string dir(argv[1]);
    DiskBackend backend(compute_disk_backup_dir_from_env(), 1024);

    assert(backend.is_configured());
    assert(backend.set_dir(dir) == nullptr);
    backend.require_configured();
    assert(backend.is_configured());

    const size_t total = 2500;  // spans 3 chunks (1024 + 1024 + 452 tail)
    std::vector<uint8_t> gpu_buf(total);
    for (size_t i = 0; i < total; ++i) gpu_buf[i] = static_cast<uint8_t>((i * 31 + 7) & 0xff);

    DiskBackupSlot slot;
    backend.offload(gpu_buf.data(), total, slot);
    assert(slot.populated && slot.fd >= 0 && slot.logical_bytes == total);
    assert((fcntl(slot.fd, F_GETFD) & FD_CLOEXEC) != 0);
    assert(std::filesystem::is_empty(dir));

    for (int cycle = 0; cycle < 2; ++cycle) {
        std::fill(gpu_buf.begin(), gpu_buf.end(), static_cast<uint8_t>(0xfe - cycle));
        backend.onload(gpu_buf.data(), total, slot);
        for (size_t i = 0; i < total; ++i) {
            assert(gpu_buf[i] == static_cast<uint8_t>((i * 31 + 7) & 0xff));
        }
    }

    int saved_fd = slot.fd;
    backend.release(slot);
    assert(!slot.populated && slot.fd == -1 && slot.logical_bytes == 0);
    errno = 0;
    assert(fcntl(saved_fd, F_GETFD) == -1 && errno == EBADF);
    return 0;
}
''', encoding="utf-8")
    binary = tmp_path / "buffered"
    _run_cmd(
        ["g++", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror", "-DUSE_MLU",
         "-I", str(stub_inc), "-I", str(root), str(source), "-o", str(binary)]
    )
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMS_TEST_DISK_DIR")) as disk_dir:
        env = {k: v for k, v in os.environ.items() if k != "TMS_DISK_BACKUP_DIR"}
        _run_cmd([str(binary), disk_dir], env=env)


def test_extension_symbol_visibility():
    import torch_memory_saver

    nm_bin = shutil.which("nm")
    if nm_bin is None:
        pytest.skip("nm is not installed")
    root = Path(__file__).resolve().parents[1]
    pkg_dir = Path(torch_memory_saver.__file__).resolve().parent
    binaries = sorted(
        {p.resolve() for search in (root, pkg_dir, pkg_dir.parent) if search.is_dir()
         for p in search.glob("torch_memory_saver_hook_mode_*.so") if p.is_file()}
    )
    if not binaries:
        pytest.skip("no built torch_memory_saver_hook_mode_*.so binaries found")

    for binary in binaries:
        undef = _run_cmd([nm_bin, "-D", "-u", str(binary)]).stdout.splitlines()
        defined = _run_cmd([nm_bin, "-D", "--defined-only", str(binary)]).stdout.splitlines()
        assert not any("statx" in ln for ln in undef), binary.name
        assert not any("DiskBackend" in ln or "TorchMemorySaver" in ln for ln in defined), binary.name
