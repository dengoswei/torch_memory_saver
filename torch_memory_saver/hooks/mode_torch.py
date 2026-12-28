import logging

import torch

from torch_memory_saver.hooks.base import HookUtilBase
from torch_memory_saver.utils import is_mlu, is_xpu, get_binary_path_from_package

logger = logging.getLogger(__name__)
_PLUGGABLE_ALLOCATORS: dict[str, object] = {}


class HookUtilModeTorch(HookUtilBase):
    def __init__(self):
        if is_mlu():
            PluggableAllocator = torch.mlu.memory.MLUPluggableAllocator
        elif is_xpu():
            from torch.xpu.memory import XPUPluggableAllocator

            PluggableAllocator = XPUPluggableAllocator
        elif hasattr(torch, "musa"):
            # MUSA torch builds keep the pluggable allocator under torch.musa.
            PluggableAllocator = torch.musa.memory.MUSAPluggableAllocator
        else:
            from torch.cuda.memory import CUDAPluggableAllocator

            PluggableAllocator = CUDAPluggableAllocator
        path_binary = self.get_path_binary()
        allocator = _PLUGGABLE_ALLOCATORS.get(path_binary)
        if allocator is None:
            # PyTorch 2.8-2.10 PrivatePool stores a raw CUDAAllocator*, so keep the wrapper alive process-wide.
            allocator = _PLUGGABLE_ALLOCATORS.setdefault(
                path_binary,
                PluggableAllocator(path_binary, "tms_torch_malloc", "tms_torch_free"),
            )
        self.allocator = allocator
        logger.debug(f"HookUtilModeTorch {self.allocator=} {path_binary=}")

    def get_path_binary(self):
        return str(get_binary_path_from_package("torch_memory_saver_hook_mode_torch"))

    def get_allocator(self):
        return self.allocator.allocator()
