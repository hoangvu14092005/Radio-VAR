"""Reader manifests contain detector directions and should be stored privately."""
import json
from pathlib import Path

import torch

from .hard_reader import Reader, ScaleReadout


def save_reader(path: Path, reader: Reader) -> None:
    data = {"version": 1, "codec_id": reader.codec_id, "branch": reader.branch,
            "score_convention": "higher_is_more_watermarked", "bias": reader.bias, "scales": []}
    for s in reader.scales:
        data["scales"].append({
            "index": s.index, "names": s.names, "invalid": s.invalid, "mask": s.mask.tolist(),
            "mean": s.mean.tolist(), "std": s.std.tolist(), "direction": s.direction.tolist(),
            "rows": None if s.rows is None else s.rows.tolist(), "weight": s.weight,
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    from kmbc.utils.logging import write_json
    write_json(path, data, private=True)


def load_reader(path: Path) -> Reader:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["version"] != 1 or data["score_convention"] != "higher_is_more_watermarked":
        raise ValueError("Unsupported Reader manifest")
    scales = []
    for s in data["scales"]:
        to_float = lambda key: torch.tensor(s[key], dtype=torch.float64)
        scales.append(ScaleReadout(
            s["index"], tuple(s["names"]), tuple(s["invalid"]), torch.tensor(s["mask"], dtype=torch.bool),
            to_float("mean"), to_float("std"), to_float("direction"),
            None if s["rows"] is None else to_float("rows"), s["weight"],
        ))
    return Reader(tuple(scales), data["codec_id"], data["branch"], data["bias"])
