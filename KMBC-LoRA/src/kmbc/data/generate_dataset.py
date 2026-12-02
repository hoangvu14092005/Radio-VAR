"""Run full AR and persist matched PNGs and trace metadata."""
from dataclasses import asdict
from pathlib import Path
import json
import os
from tempfile import NamedTemporaryFile

import torch

from kmbc.data.cache_codes import write_trace
from kmbc.data.prompts import Example
from kmbc.utils.logging import write_json


def write_examples(path, examples):
    rows = []
    for x in examples:
        rows.append({"id": x.sample_id, "prompt": x.prompt, "group": x.group, "seed": x.seed,
                     "rgb": None if x.rgb is None else os.path.relpath(x.rgb, path.parent),
                     "codes": None if x.codes is None else os.path.relpath(x.codes, path.parent)})
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary = Path(out.name)
    temporary.replace(path)


def generate(runtime, examples: list[Example], output: Path, *, weights=None):
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "samples.jsonl"
    if manifest.exists():
        raise ValueError(f"Choose a fresh output directory, dataset already exists: {manifest}")
    rows, measurements = [], []
    for example in examples:
        image, data, timing = runtime.generate(example.prompt, example.seed)
        image_path = output / "images" / (example.sample_id + ".png")
        code_path = output / "codes" / (example.sample_id + ".pt")
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(image_path)
        payload = {**asdict(data), "version": 1, "origin": "infinity-full-ar",
                   "sample_id": example.sample_id, "prompt": example.prompt, "seed": example.seed,
                   "codec_id": runtime.codec_id,
                   "sampling": {k: getattr(runtime.cfg, k) for k in ("cfg", "temperature", "top_k", "top_p")}}
        write_trace(code_path, payload)
        rows.append(Example(example.sample_id, example.prompt, example.group, example.seed, image_path, code_path))
        measurements.append({"id": example.sample_id, **timing})
    write_json(output / "generation.json", {"codec_id": runtime.codec_id, "weights": weights,
                 "sampling": {k: getattr(runtime.cfg, k) for k in ("cfg", "temperature", "top_k", "top_p")}})
    write_examples(manifest, rows)
    return {"n": len(rows), "manifest": str(manifest), "timings": measurements,
            "artifact_bytes": sum(x.stat().st_size for row in rows for x in (row.rgb, row.codes))}
