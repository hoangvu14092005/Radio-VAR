import importlib.metadata as meta
from pathlib import Path
import platform
import sys

import torch


class Blocked(RuntimeError):
    """An operation lacks a required runtime or experiment input."""


def environment() -> dict:
    packages = {}
    for name in ("torch", "numpy", "scipy", "PyYAML", "Pillow", "matplotlib", "pytest",
                 "transformers", "tokenizers", "torchvision", "flash-attn"):
        try:
            packages[name] = meta.version(name)
        except meta.PackageNotFoundError:
            packages[name] = None
    cuda = torch.cuda.is_available()
    return {
        "os": platform.platform(), "python": platform.python_version(), "executable": Path(sys.executable).name,
        "packages": packages, "cuda_build": torch.version.cuda, "cuda_available": cuda,
        "devices": [
            {"name": torch.cuda.get_device_name(i),
             "free_bytes": torch.cuda.mem_get_info(i)[0],
             "total_bytes": torch.cuda.get_device_properties(i).total_memory}
            for i in range(torch.cuda.device_count())
        ] if cuda else [],
    }
