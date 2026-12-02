from contextlib import contextmanager
import time

import torch


@contextmanager
def measure(device):
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    report = {}
    try:
        yield report
    finally:
        if cuda:
            torch.cuda.synchronize(device)
        report["seconds"] = time.perf_counter() - start
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device) if cuda else None
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device) if cuda else None
