#include "disk_backend.h"
#include "macro.h"
#include "utils.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/vfs.h>
#if TMS_SUPPORTS_DIRECT_DISK_IO
#include <sys/mman.h>
#endif

#ifndef TMPFS_MAGIC
#define TMPFS_MAGIC 0x01021994
#endif
#ifndef RAMFS_MAGIC
#define RAMFS_MAGIC 0x858458f6
#endif

namespace {

void pwrite_all(int fd, const void* buf, size_t n, off_t offset) {
    size_t done = 0;
    while (done < n) {
        ssize_t w = pwrite(fd, (const uint8_t*) buf + done, n - done, offset + (off_t) done);
        if (w < 0) {
            if (errno == EINTR) continue;
            SIMPLE_CHECK(false, (std::string("pwrite to disk backup file failed: ") + strerror(errno)).c_str());
        }
        SIMPLE_CHECK(w > 0, "pwrite to disk backup file returned 0");
        done += (size_t) w;
    }
}

void pread_all(int fd, void* buf, size_t n, off_t offset) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, (uint8_t*) buf + done, n - done, offset + (off_t) done);
        if (r < 0) {
            if (errno == EINTR) continue;
            SIMPLE_CHECK(false, (std::string("pread from disk backup file failed: ") + strerror(errno)).c_str());
        }
        SIMPLE_CHECK(r > 0, "pread from disk backup file returned 0 (unexpected EOF)");
        done += (size_t) r;
    }
}

void stream_chunked(int fd, void* gpu_ptr, size_t size, void* staging, size_t chunk, size_t alignment, bool to_disk) {
    size_t offset = 0;
    while (offset < size) {
        size_t n = std::min(chunk, size - offset);
        // alignment is max(pagesize, 4096) for O_DIRECT (whole aligned blocks; tail padding
        // past n is never copied back) and 1 for buffered I/O (io_bytes == n, no padding).
        size_t io_bytes = (n + alignment - 1) / alignment * alignment;
        if (to_disk) {
            CUDA_ERROR_CHECK(cudaMemcpy(staging, (uint8_t*) gpu_ptr + offset, n, cudaMemcpyDeviceToHost));
            pwrite_all(fd, staging, io_bytes, (off_t) offset);
        } else {
            pread_all(fd, staging, io_bytes, (off_t) offset);
            CUDA_ERROR_CHECK(cudaMemcpy((uint8_t*) gpu_ptr + offset, staging, n, cudaMemcpyHostToDevice));
        }
        offset += n;
    }
}

// Drop this file's pages from the page cache (no effect on tmpfs).
void drop_page_cache(int fd, size_t size) {
    fsync(fd);
    posix_fadvise(fd, 0, (off_t) size, POSIX_FADV_DONTNEED);
}

}  // namespace

std::string compute_disk_backup_dir_from_env() {
    const char* dir = std::getenv("TMS_DISK_BACKUP_DIR");
    return (dir != nullptr && dir[0] != '\0') ? std::string(dir) : std::string("/tmp");
}

size_t compute_disk_chunk_bytes_from_env() {
    const char* chunk_mb = std::getenv("TMS_DISK_BACKUP_CHUNK_MB");
    size_t mb = (chunk_mb != nullptr) ? std::strtoull(chunk_mb, nullptr, 10) : 256;
    if (mb == 0) mb = 256;
    return mb * 1024ull * 1024ull;
}

DiskIoMode compute_disk_io_mode_from_env() {
    const char* mode = std::getenv("TMS_DISK_BACKUP_IO");
    if (mode == nullptr || mode[0] == '\0' || std::strcmp(mode, "buffered") == 0) {
        return DiskIoMode::Buffered;
    }
    if (std::strcmp(mode, "direct") == 0) {
#if TMS_SUPPORTS_DIRECT_DISK_IO
        return DiskIoMode::Direct;
#else
        SIMPLE_CHECK(false, "TMS_DISK_BACKUP_IO=direct is only supported on Linux CUDA");
#endif
    }
    SIMPLE_CHECK(false, "invalid TMS_DISK_BACKUP_IO='" << mode << "' (expected 'buffered' or 'direct')");
    return kDefaultDiskIoMode;
}

DiskBackend::DiskBackend(std::string dir, size_t chunk_bytes, DiskIoMode io_mode)
    : dir_(std::move(dir)), chunk_bytes_(chunk_bytes), io_mode_(io_mode) {}

void DiskBackend::ensure_staging_buf_() {
    if (staging_buf_ != nullptr) return;
    if (io_mode_ == DiskIoMode::Direct) {
#if TMS_SUPPORTS_DIRECT_DISK_IO
        // O_DIRECT needs a page-aligned buffer. MADV_DONTFORK stops a concurrent fork() from moving
        // these pages copy-on-write while a direct read DMAs into them.
        io_alignment_ = std::max<size_t>(sysconf(_SC_PAGESIZE), 4096);
        void* buf = mmap(nullptr, chunk_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        SIMPLE_CHECK(buf != MAP_FAILED, "failed to mmap disk staging buffer: " << strerror(errno));
        SIMPLE_CHECK(madvise(buf, chunk_bytes_, MADV_DONTFORK) == 0, "madvise(MADV_DONTFORK) failed: " << strerror(errno));
        CUDA_ERROR_CHECK(cudaHostRegister(buf, chunk_bytes_, cudaHostRegisterPortable));
        staging_buf_ = buf;
#else
        SIMPLE_CHECK(false, "O_DIRECT disk backup is only supported on Linux CUDA");
#endif
    } else {
        // Buffered I/O keeps io_alignment_ == 1 (exact byte transfers, no tail padding).
        CUDA_ERROR_CHECK(cudaMallocHost(&staging_buf_, chunk_bytes_));
        SIMPLE_CHECK(staging_buf_ != nullptr, "failed to allocate pinned disk staging buffer");
    }
}

void DiskBackend::warn_once_if_not_real_disk_() {
    if (checked_fs_) return;
    checked_fs_ = true;
    struct statfs sfs;
    if (statfs(dir_.c_str(), &sfs) == 0 &&
        (sfs.f_type == TMPFS_MAGIC || sfs.f_type == RAMFS_MAGIC)) {
        std::cerr << "[torch_memory_saver.cpp] WARNING: disk backup dir '" << dir_
                  << "' is tmpfs/ramfs; backups live in RAM and do not bound host memory. "
                  << "Point TMS_DISK_BACKUP_DIR at a real disk mount." << std::endl;
    }
}

int DiskBackend::create_slot_file_(size_t size) {
    warn_once_if_not_real_disk_();
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);

    // mkostemp: atomic unique O_RDWR|O_CREAT|O_EXCL create (mode 0600); writes generated path into buf.
    std::string tmpl = dir_ + "/tms_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    int open_flags = O_CLOEXEC;
#if TMS_SUPPORTS_DIRECT_DISK_IO
    if (io_mode_ == DiskIoMode::Direct) {
        open_flags |= O_DIRECT;
    }
#endif
    int fd = mkostemp(buf.data(), open_flags);
    if (fd < 0) {
        int err = errno;
        if (io_mode_ == DiskIoMode::Direct && (err == EINVAL || err == EOPNOTSUPP)) {
            SIMPLE_CHECK(
                false,
                "failed to open O_DIRECT disk backup file under " << dir_ << ": " << strerror(err)
                    << ". Point TMS_DISK_BACKUP_DIR or set_disk_backup_dir() to an O_DIRECT-capable filesystem, "
                    << "use buffered mode (TMS_DISK_BACKUP_IO=buffered), or use enable_cpu_backup=True."
            );
        }
        SIMPLE_CHECK(false, "failed to create disk backup file under " << dir_ << ": " << strerror(err));
    }
    // POSIX unlinked-open-file idiom: unlink removes only the directory entry; fd stays valid
    // for I/O until close() or process exit (avoid fork() without exec() while paused), and
    // failing before writing prevents writing backup data to a named file on disk.
    SIMPLE_CHECK(unlink(buf.data()) == 0, "failed to unlink disk backup file: " << strerror(errno));

    int fret = posix_fallocate(fd, 0, (off_t) size);
    if (fret != 0) {
        if (fret == EOPNOTSUPP || fret == ENOTSUP || fret == EINVAL) {
            SIMPLE_CHECK(ftruncate(fd, (off_t) size) == 0, "ftruncate fallback failed: " << strerror(errno));
        } else {
            SIMPLE_CHECK(false, "posix_fallocate failed: " << strerror(fret));
        }
    }
    return fd;
}

void DiskBackend::offload(void* gpu_ptr, size_t size, DiskBackupSlot& slot) {
    ensure_staging_buf_();
    slot.fd = create_slot_file_(size);
    stream_chunked(slot.fd, gpu_ptr, size, staging_buf_, chunk_bytes_, io_alignment_, /*to_disk=*/true);
    if (io_mode_ == DiskIoMode::Buffered) {
        drop_page_cache(slot.fd, size);
    }
}

void DiskBackend::onload(void* gpu_ptr, size_t size, DiskBackupSlot& slot) {
    ensure_staging_buf_();
    SIMPLE_CHECK(slot.fd >= 0, "disk backup missing on resume (was it ever paused?)");
    stream_chunked(slot.fd, gpu_ptr, size, staging_buf_, chunk_bytes_, io_alignment_, /*to_disk=*/false);
    if (io_mode_ == DiskIoMode::Buffered) {
        drop_page_cache(slot.fd, size);
    }
}

void DiskBackend::release(DiskBackupSlot& slot) {
    if (slot.fd >= 0) {
        close(slot.fd);
        slot.fd = -1;
    }
}
