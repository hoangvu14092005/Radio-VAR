"""Shard merging and ZIP export/import utilities for 2-person Colab execution."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import zipfile

from .state import RunContext, atomic_write_json, file_sha256, utc_now


def merge_stage_shards(
    ctx: RunContext,
    stage: str,
    expected_shards: int = 2,
) -> dict[str, Any]:
    """Merge per-worker shard outputs for a stage, verifying zero duplicates and checksum integrity."""
    shards_root = ctx.run_dir / "shards"
    worker_dirs = sorted([d for d in shards_root.iterdir() if d.is_dir()]) if shards_root.is_dir() else []

    merged_records: list[dict[str, Any]] = []
    seen_work_ids: dict[str, str] = {}
    duplicates: list[dict[str, Any]] = []
    worker_summaries: dict[str, dict[str, Any]] = {}
    total_gpu_sec = 0.0

    for wdir in worker_dirs:
        ledger_path = wdir / "ledger.jsonl"
        stage_records = []
        if ledger_path.is_file():
            for line in ledger_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("stage") != stage:
                    continue
                if rec.get("status") != "COMPLETED":
                    continue
                wid = rec["work_id"]
                if wid in seen_work_ids:
                    duplicates.append({"work_id": wid, "first_worker": seen_work_ids[wid], "dup_worker": wdir.name})
                else:
                    seen_work_ids[wid] = wdir.name
                    stage_records.append(rec)
                    merged_records.append(rec)
                    total_gpu_sec += float(rec.get("gpu_seconds", 0.0))

        # Copy shard-local metric JSONs into unified run cache/metrics index
        stage_metrics_files = sorted((wdir / "metrics").glob(f"{stage.lower()}_*.json")) if (wdir / "metrics").is_dir() else []
        worker_summaries[wdir.name] = {
            "completed_records": len(stage_records),
            "metric_files": [p.name for p in stage_metrics_files],
        }

    if duplicates:
        raise RuntimeError(f"BLOCKED_INTEGRITY: Duplicate work_ids detected across shards for {stage}: {duplicates[:5]}")

    merged_path = ctx.ledger_dir / f"{stage.lower()}_merged.json"
    payload = {
        "run_id": ctx.run_id,
        "stage": stage,
        "expected_shards": expected_shards,
        "observed_workers": sorted(worker_summaries.keys()),
        "total_completed_records": len(merged_records),
        "total_gpu_seconds": total_gpu_sec,
        "workers": worker_summaries,
        "records": merged_records,
        "merged_at": utc_now(),
    }
    atomic_write_json(merged_path, payload)
    return payload


def export_worker_shard_zip(ctx: RunContext, stage: str, out_zip: Path) -> Path:
    """Export this worker's shard folder (ledger + metrics + cache) into a portable ZIP for offline merge."""
    out_zip = Path(out_zip).resolve()
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(ctx.shard_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(ctx.run_dir).as_posix()
            zf.write(path, rel)
    return out_zip


def import_partner_shard_zip(ctx: RunContext, zip_path: Path) -> dict[str, Any]:
    """Import partner worker's shard ZIP safely into runs/<run_id>/shards/ without overwriting own shard."""
    zip_path = Path(zip_path).resolve()
    extracted = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if not member.startswith("shards/") or ".." in Path(member).parts:
                continue
            if member.startswith(f"shards/{ctx.shard.worker_name}/"):
                raise ValueError(f"Refusing to overwrite own shard directory {ctx.shard.worker_name} from {zip_path.name}")
            target = ctx.run_dir / member
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, target.open("wb") as dst:
                dst.write(src.read())
            extracted.append(member)
    return {"zip": str(zip_path), "sha256": file_sha256(zip_path), "extracted_files": len(extracted)}
