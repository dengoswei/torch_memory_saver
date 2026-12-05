# Torch Memory Saver

A PyTorch library that allows tensor memory to be temporarily released and resumed later.

Please refer to https://github.com/sgl-project/sglang/issues/2542#issuecomment-2563641647 for details.

## Examples and Features

### Basic Example

```python
# 1. For tensors that wants to be paused, create them within `region`
with torch_memory_saver.region():
    pauseable_tensor = torch.full((1_000_000_000,), 100, dtype=torch.uint8, device='cuda')

# 2. After `pause`, CUDA memory is released for those tensors.
# For example, check `nvidia-smi`'s memory usage to verify.
torch_memory_saver.pause()

# 3. After `resume`, CUDA memory is re-occupied for those tensors.
torch_memory_saver.resume()
```

During the pause, physical memory is released and virtual address is preserved. When resume, virtual address is kept unchanged, while physical memory is re-allocated

### Multiple Tags

Please refer to https://github.com/sgl-project/sglang/issues/7009 for details.

```python
# 1. Create tensors with different tags
with torch_memory_saver.region(tag="type1"):
    tensor1 = torch.full((5_000_000_000,), 100, dtype=torch.uint8, device='cuda')

with torch_memory_saver.region(tag="type2"):
    tensor2 = torch.full((5_000_000_000,), 100, dtype=torch.uint8, device='cuda')

# 2. Pause and resume with different tags selectively
torch_memory_saver.pause("type1")
torch_memory_saver.pause("type2")

torch_memory_saver.resume("type2")
torch_memory_saver.resume("type1")

torch_memory_saver.pause("type1")
torch_memory_saver.resume("type1")
```

### Release Memory in CUDA Graph

Not only does torch_memory_saver make tensors compatible with CUDA graph, but we can also release the memory held by CUDA graph (i.e. the intermediate tensors).

API: Change `torch.cuda.graph(...)` to `torch_memory_saver.cuda_graph(...)`

If a retained CUDA graph contains NCCL operations on TMS-managed buffers, NCCL
graph registrations can become stale when TMS replaces the buffers' physical
backing during `pause()` / `resume()`, and graph replay may hang
([#88](https://github.com/fzyzcjy/torch_memory_saver/issues/88)). Either keep
buffers passed to NCCL operations outside TMS-managed regions, or disable NCCL
graph user-buffer registration before starting the workload:

```bash
export NCCL_GRAPH_REGISTER=0
```

This leaves NCCL and CUDA graphs enabled, but may give up the associated
zero-copy optimization from NCCL CUDA-graph user-buffer registration.

### CPU Backup

By default, in order to save time, the content is thrown away. This is useful for, for example, KV cache that are to be staled, or model weights that are to be updated.

If you want the tensor content to be kept unchanged, use `enable_cpu_backup`.

```python
with torch_memory_saver.region(enable_cpu_backup=True):
    tensor1 = torch.full((5_000_000_000,), 42, dtype=torch.uint8, device='cuda')

torch_memory_saver.pause()
torch_memory_saver.resume()

assert tensor1[0] == 42, "content is kept unchanged"
```

The default host shadow is pinned (`cpu_backup_backend="pinned"`). If process RSS remains resident after a non-retaining resume with the pinned backend, CUDA/MUSA users can select `cpu_backup_backend="mmap"` (or `TMS_INIT_CPU_BACKUP_BACKEND=mmap`) so releasing the host shadow uses `munmap` instead of `cudaFreeHost`. With the default `every_pause` policy, both backends release the host shadow on resume unless retention is enabled.

```python
with torch_memory_saver.region(enable_cpu_backup=True, cpu_backup_backend="mmap"):
    ...
```

ROCm stays pinned (`hipHostMalloc`); `cpu_backup_backend="mmap"` is rejected. On the legacy ROCm path, host shadows are retained across resume. XPU host shadows are pageable `malloc`/`free`; `cpu_backup_backend` is not supported there.

`TMS_INIT_CPU_BACKUP_BACKEND=mmap|pinned` sets the process default for preload / env-driven integrations; an explicit `cpu_backup_backend=` argument overrides it.

Pinned or mmap CPU backups on CUDA, MUSA and MLU, and pinned backups on ROCm 7+, can be retained
across resume cycles to avoid reallocating them before every pause:

```python
torch_memory_saver.retain_cpu_backup = True
```

Set `TMS_RETAIN_CPU_BACKUP=1` before process startup to enable the same policy,
including for preload mode. Retention needs CUDA, MUSA, MLU or ROCm 7+ and can consume host RAM
equal to the backed-up allocations. While enabled, `get_cpu_backup` continues
to expose the retained backup after resume. With `every_pause` and retention disabled on CUDA, MUSA, MLU or ROCm 7+,
`get_cpu_backup` is only valid while allocations are paused.

For `every_pause`, the retention policy is consulted on resume. Setting it to `False` does not eagerly free
backups for active allocations; they are released by a later non-retaining
resume, when the allocation is freed, or when the process exits.

### Disk Backup

Pass `enable_disk_backup=True` (mutually exclusive with `enable_cpu_backup=True`) to spill paused memory to disk:

```python
torch_memory_saver.set_disk_backup_dir("/mnt/nvme/tms_spill")  # or TMS_DISK_BACKUP_DIR; defaults to /tmp

with torch_memory_saver.region(tag="spill", enable_disk_backup=True):
    tensor1 = torch.empty((1024, 1024), device="cuda")
```

`enable_disk_backup=True` defaults to buffered I/O (`TMS_DISK_BACKUP_IO=buffered`, with `fsync` and `POSIX_FADV_DONTNEED`) across CUDA, ROCm 7.0+, MUSA and MLU, keeping compatibility with `tmpfs` and mounts without `O_DIRECT`. On Linux CUDA, set `TMS_DISK_BACKUP_IO=direct` to opt in to `O_DIRECT` and bypass the kernel page cache; `direct` mode fails fast on unsupported filesystems (`EINVAL`/`EOPNOTSUPP`) rather than falling back to buffered I/O. XPU and ROCm < 7.0 do not support disk backup.

Choose a real disk to limit RAM usage (files on `tmpfs` still consume RAM). Both `buffered` and `direct` modes hold one unlinked `FD_CLOEXEC` file descriptor per paused allocation by default until resume or free (avoid `fork()` without `exec()` while paused, or child processes will keep unlinked backup files alive).

### Backup Policy

CPU and disk backups default to `backup_policy="every_pause"`. For frozen weights, use `first_pause` to save one snapshot and restore it on every resume. Later changes to the weights are discarded.

```python
with torch_memory_saver.region(tag="frozen", enable_cpu_backup=True, backup_policy="first_pause"):
    weights = torch.ones((1024, 1024), device="cuda")
```

The first snapshot stays live until the allocation is freed. CPU backups remain accessible through `get_cpu_backup()` after resume even when `retain_cpu_backup=False`. Disk backups keep their file descriptor open.

Each `first_pause` region needs its own fresh pool. On the same thread, it cannot contain or be entered inside another `region()`, `disable()`, or `cuda_graph()`, even across saver instances.

Group frozen weights into a few regions and close each region before calling `pause()` or pausing its tag. Other tags can still be paused. This policy requires PyTorch 2.8 or newer on CUDA or ROCm 7+.

### CUDA Expandable Segments

`expandable_segments:True` is rejected by default. With PyTorch's native CUDA allocator, set `TMS_ALLOW_EXPANDABLE_SEGMENTS=1` to opt in to turning `expandable_segments` off process-wide while any `region()` or `cuda_graph()` is active and restoring it afterwards together with the other allocator settings in effect on entry. Avoid concurrent CUDA allocations or allocator-setting changes on other threads while entering or leaving a scope, because PyTorch's runtime settings update (`parseArgs()`) mutates non-atomic allocator state (`roundup_power2_divisions_`) read by concurrent allocations. `TMS_INIT_ENABLE=1` still rejects `expandable_segments:True` even when `TMS_ALLOW_EXPANDABLE_SEGMENTS=1` is set.

### Hook Modes

There are two hook modes:

* **preload**: Use `LD_PRELOAD` to hook CUDA's malloc and free API to change allocation behavior.
* **torch**: Use torch's custom allocator API to change allocation behavior.

The mode can be chosen by:

```python
torch_memory_saver.hook_mode = "torch"
```

Instances with the same `hook_mode` share native state. Use distinct tags to pause independent components separately.

### Example of RL with CUDA Graph

Please refer to `rl_example.py` for details.

## Platform Support

| Platform | Backend | Hook modes | Install |
|----------|---------|------------|---------|
| NVIDIA (CUDA) | CUDA VMM (`cuMemMap`/`cuMemCreate`) | preload, torch | `pip install torch_memory_saver` (prebuilt wheel) |
| AMD (ROCm) | HIP VMM (`hipMemMap`/`hipMemCreate`) | preload, torch | `pip install torch_memory_saver` (prebuilt wheel) |
| Intel (XPU) | Level Zero VMM (`zeVirtualMemMap`/`zePhysicalMemCreate`) | torch only | `pip install` from source (builds against local oneAPI) |
| Moore Threads (MUSA) | MUSA VMM (`muMemMap`/`muMemCreate`) | preload, torch | `pip install` from source (builds against local MUSA toolkit) |
| Cambricon (MLU) | CNDriver VMM (`cnMemMap`/`cnMemCreate`) | preload, torch | `pip install` from source (builds against local Neuware) |

### Intel XPU

Same pause/resume behavior on Intel GPUs via Level Zero VMM, wired into PyTorch
through `XPUPluggableAllocator` + `torch.xpu.MemPool`. Only `hook_mode="torch"`
is supported (preload is not available on XPU); pauseable CUDA-graph capture is not.

Install from source (no prebuilt wheel). `TMS_PLATFORM=xpu` forces the backend;
`--no-build-isolation` lets the build see `torch+xpu` and ABI-match `libsycl` to
it (otherwise a mismatched oneAPI silently produces a broken `.so`):

```bash
# Prerequisites: torch+xpu, Intel oneAPI (icpx) + Level Zero headers.
source /opt/intel/oneapi/setvars.sh          # put icpx on PATH (or set ICPX=...)
TMS_PLATFORM=xpu pip install --no-build-isolation .   # or `make build-xpu`
```

If the sourced oneAPI's `libsycl` major differs from your torch runtime's, pin a
matching compiler with `ICPX=/opt/intel/oneapi/compiler/<ver>/bin/icpx`. Then use
`region`/`pause`/`resume` as on CUDA with `hook_mode="torch"`, `device="xpu"`.

Note: `torch.xpu.memory_allocated()` / `mem_get_info()` do not reflect pages
released by `zeVirtualMemUnmap`; use sysman (`ZES_ENABLE_SYSMAN=1`) to verify.

### Moore Threads (MUSA)

Same pause/resume behavior on MUSA GPUs via MUSA VMM, through
`torch.musa.memory.MUSAPluggableAllocator` + `torch.musa.MemPool` in torch mode
and the `musaMalloc`/`musaFree` preload hook. Install from source against the
local MUSA toolkit (`MUSA_HOME` or `MUSA_PATH`, or `mcc` on `PATH`):

```bash
TMS_PLATFORM=musa pip install --no-build-isolation .   # or `make build-musa`
```

The MUSA build uses the same plain host C++ compilation as the other
source-installed backends; `mcc` is only used to locate the toolkit, and
`pytorch_musa` is needed at runtime rather than at build time.

MUSA differs from CUDA in two observable ways: `resume()` zeroes a region
without CPU backup instead of leaving it undefined, and `empty_cache()` is a
no-op inside `disable()` because `torch_musa` aborts while a pool is active.
`disable()` must be called outside a `region()`; nested and overlapping scopes
are rejected, matching CUDA (which aborts in `~MemPool` there).

torch_musa before 2.9.1.post2-rc2 has no `MemPool` destructor, so `disable()`
releases its pool through `torch_memory_saver/musa_pool.py`; the wrapper can be
removed once the minimum supported torch_musa version reaches that release.
Allocations made by MCCL and muDNN themselves bypass the preload hook, since
those libraries cannot operate on VMM-backed buffers.

TMS does not alias `torch.cuda.*` to MUSA. Call `torch.musa.empty_cache()` on
MUSA; the native `torch.cuda.empty_cache()` entry point does not release MUSA
blocks.

### Cambricon MLU

Build with the Neuware headers and libraries available locally. Install a
compatible `torch_mlu` first and expose Neuware's runtime libraries to the loader:

```bash
export NEUWARE_HOME=${NEUWARE_HOME:-/usr/local/neuware}
export LD_LIBRARY_PATH="$NEUWARE_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
pip install --no-build-isolation .
```

The build detects MLU from the Neuware headers and libraries after checking for
HIP, CUDA, MUSA, and XPU. Use `make build-mlu` or set `TMS_PLATFORM=mlu` to
force MLU on a host with multiple toolchains.

With a compatible installation, importing `torch` automatically registers MLU.
If `TORCH_DEVICE_BACKEND_AUTOLOAD=0`, import `torch_mlu` before first using
TorchMemorySaver. Backend detection does not load `torch_mlu` itself.

Torch mode uses `MLUPluggableAllocator` and `torch.mlu.MemPool`. Preload mode
intercepts `cnrtMalloc`/`cnrtFree`; start the child under `configure_subprocess()`
so the hook is loaded before the runtime. Pause releases physical memory while
preserving virtual addresses. CPU backups support pinned and mmap storage,
including retained backups. Without a backup, rewrite contents after resume.

MLU regions and `disable()` use the current device. Select the device before
entering each region; a tensor's `device=` argument alone is insufficient:

```python
with torch.mlu.device(1), torch_memory_saver.region("weights", enable_cpu_backup=True):
    weights = torch.ones(1024, device="mlu:1")
```

Use a separate device scope and region for each device. Pool routing is
device-wide: avoid concurrent allocations from other threads on the same
device while a region or `disable()` scope is active.

Pauseable `torch.mlu.MLUGraph` capture requires preload mode. Torch mode does
not support graph memory release. Do not change a shared saver's hook mode
from preload to torch when graph memory release is needed. Expandable segments
(`PYTORCH_MLU_ALLOC_CONF=expandable_segments:True`) are unsupported.

Run the common regression suite and MLU lifecycle checks on idle devices:

```bash
CN_VISIBLE_DEVICES=0,1 python -m pytest test -v -ra --tb=short
```

## Development

```bash
make reinstall
```

You can use this command for local testing:

```bash
pytest /path/to/torch_memory_saver/test
```

Or this one to test a single case (e.g. the `simple` one here):

```bash
pytest /path/to/torch_memory_saver/test/test_examples.py::test_simple -s
```
