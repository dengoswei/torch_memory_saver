#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

// Linux CUDA supports O_DIRECT when opted in via TMS_DISK_BACKUP_IO=direct;
// buffered I/O remains the default across CUDA, ROCm, MUSA, and MLU.
#if defined(USE_CUDA) && defined(__linux__)
#define TMS_SUPPORTS_DIRECT_DISK_IO 1
#else
#define TMS_SUPPORTS_DIRECT_DISK_IO 0
#endif

#ifndef TMS_HIDDEN
#if defined(__GNUC__) || defined(__clang__)
#define TMS_HIDDEN __attribute__((visibility("hidden")))
#else
#define TMS_HIDDEN
#endif
#endif

enum class DiskIoMode : uint8_t {
    Buffered = 0,
    Direct = 1,
};

constexpr DiskIoMode kDefaultDiskIoMode = DiskIoMode::Buffered;

// Both Buffered and Direct modes share this anonymous (unlinked) open-fd lifecycle;
// released when the fd is closed or the process exits (avoid fork() without exec()
// while paused, or child processes retain the open fd).
struct DiskBackupSlot {
    int fd = -1;
};

// Spills paused GPU allocations to per-allocation files, streaming through one
// shared pinned staging buffer. Use a real disk mount to bound host memory.
class TMS_HIDDEN DiskBackend {
public:
    DiskBackend(std::string dir, size_t chunk_bytes, DiskIoMode io_mode = kDefaultDiskIoMode);

    void set_dir(const std::string& dir) { dir_ = dir; checked_fs_ = false; }

    void offload(void* gpu_ptr, size_t size, DiskBackupSlot& slot);
    void onload(void* gpu_ptr, size_t size, DiskBackupSlot& slot);
    void release(DiskBackupSlot& slot);

private:
    void ensure_staging_buf_();
    void warn_once_if_not_real_disk_();
    int create_slot_file_(size_t size);

    std::string dir_;
    size_t chunk_bytes_;
    DiskIoMode io_mode_;
    void* staging_buf_ = nullptr;
    bool checked_fs_ = false;
    // 1 for buffered I/O (no padding); set to max(pagesize, 4096) for O_DIRECT in ensure_staging_buf_().
    size_t io_alignment_ = 1;
};

TMS_HIDDEN std::string compute_disk_backup_dir_from_env();
TMS_HIDDEN size_t compute_disk_chunk_bytes_from_env();
TMS_HIDDEN DiskIoMode compute_disk_io_mode_from_env();
