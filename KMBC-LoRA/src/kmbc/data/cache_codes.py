from pathlib import Path

import torch


def write_trace(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def read_trace(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("version") != 1 or payload.get("origin") != "infinity-full-ar":
        raise ValueError(f"Incompatible generated trace: {path}")
    return payload
