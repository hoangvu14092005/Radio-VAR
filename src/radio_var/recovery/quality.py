"""G5 — Quality evaluation (CLIP Δ + blind pack), QA gates, and Candidate Lock."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image
import yaml

from .config import canonical_hash
from .state import RunContext, atomic_write_json, atomic_write_text, utc_now


def verify_images_decodable(image_paths: list[Path]) -> dict[str, Any]:
    corrupt = []
    for p in image_paths:
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception as exc:
            corrupt.append({"path": str(p), "error": str(exc)})
    return {"checked": len(image_paths), "corrupt_count": len(corrupt), "corrupt": corrupt, "passed": len(corrupt) == 0}


def export_blind_review_pack(
    ctx: RunContext,
    pairs: list[dict[str, Any]],
    *,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Export 100 balanced pairs with blinded A/B ordering and scoring rubric for human reviewers."""
    n_target = min(int(ctx.config.quality.get("blind_pairs", 100)), len(pairs))
    rng = random.Random(seed)
    chosen = rng.sample(pairs, n_target) if len(pairs) > n_target else list(pairs)

    blind_dir = ctx.run_dir / "blind_review"
    blind_dir.mkdir(parents=True, exist_ok=True)
    key_map = []
    sheet_rows = []
    for i, item in enumerate(chosen):
        flip = rng.choice([True, False])
        left_path = item["marked_path"] if flip else item["clean_path"]
        right_path = item["clean_path"] if flip else item["marked_path"]
        bid = f"BLIND_{i:04d}"
        key_map.append({
            "blind_id": bid,
            "group_id": item["group_id"],
            "left_is_watermarked": flip,
            "key_id": item.get("key_id", "unknown"),
        })
        sheet_rows.append({
            "blind_id": bid,
            "prompt": item["prompt"],
            "image_left": left_path,
            "image_right": right_path,
            "left_severe_error": "",   # 0 or 1
            "right_severe_error": "",  # 0 or 1
            "reviewer_notes": "",
        })

    # Mapping stays in private vault; reviewer sheet goes to blind_review/
    atomic_write_json(ctx.vault.vault_dir / "blind_review_key_map.json", key_map)
    sheet_csv = blind_dir / "blind_review_sheet.csv"
    with sheet_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(sheet_rows[0].keys()) if sheet_rows else ["blind_id"])
        writer.writeheader()
        writer.writerows(sheet_rows)
    return {"exported_pairs": len(sheet_rows), "sheet_csv": str(sheet_csv)}


def evaluate_signed_blind_review(ctx: RunContext, signed_review_path: Path) -> dict[str, Any]:
    """Score a completed blind review CSV/JSON against the private key map."""
    key_map_path = ctx.vault.vault_dir / "blind_review_key_map.json"
    if not key_map_path.is_file():
        raise FileNotFoundError(f"Missing blind review key map: {key_map_path}")
    key_map = {r["blind_id"]: r for r in json.loads(key_map_path.read_text(encoding="utf-8"))}

    rows = []
    if signed_review_path.suffix == ".json":
        rows = json.loads(signed_review_path.read_text(encoding="utf-8"))
    else:
        with signed_review_path.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))

    clean_err, wm_err = [], []
    for row in rows:
        info = key_map.get(row["blind_id"])
        if not info:
            continue
        le = int(row["left_severe_error"])
        re = int(row["right_severe_error"])
        if info["left_is_watermarked"]:
            wm_err.append(le)
            clean_err.append(re)
        else:
            clean_err.append(le)
            wm_err.append(re)

    n = len(clean_err)
    clean_rate = float(np.mean(clean_err)) if n else 0.0
    wm_rate = float(np.mean(wm_err)) if n else 0.0
    increase = wm_rate - clean_rate
    max_inc = float(ctx.config.quality.get("max_severe_error_increase", 0.05))
    res = {
        "pairs_reviewed": n,
        "clean_severe_error_rate": clean_rate,
        "watermarked_severe_error_rate": wm_rate,
        "severe_error_increase": increase,
        "max_allowed_increase": max_inc,
        "passed": bool(n > 0 and increase <= max_inc),
        "reviewed_at": utc_now(),
    }
    atomic_write_json(ctx.metrics_dir / "blind_review_result.json", res)
    return res


def lock_candidate(
    ctx: RunContext,
    repo_root: Path,
    *,
    dev_summary: dict[str, Any],
    estimated_g6_gpu_hours: float | None = None,
) -> dict[str, Any]:
    """Execute G5 Candidate Lock: verify budget cap, lock candidate.yaml & hash."""
    selected = dev_summary.get("selected_candidate")
    if not selected:
        return {
            "stage": "QA_LOCK",
            "status": "FAIL_NO_WINNER",
            "reason_code": "G5_NO_ELIGIBLE_DEV_CANDIDATE",
        }

    state = ctx.load_state()
    used_h = float(state.get("gpu_seconds_consumed", 0.0)) / 3600.0
    cap_h = float(ctx.config.budget["gpu_hours_cap"])
    remaining_h = cap_h - used_h
    if estimated_g6_gpu_hours is not None and estimated_g6_gpu_hours > remaining_h:
        return {
            "stage": "QA_LOCK",
            "status": "BLOCKED_BUDGET",
            "reason_code": "G5_INSUFFICIENT_GPU_BUDGET_FOR_G6",
            "estimated_g6_gpu_hours": estimated_g6_gpu_hours,
            "remaining_gpu_hours": round(remaining_h, 3),
        }

    candidate = {
        "schema_version": 1,
        "campaign": ctx.config.campaign,
        "run_id": ctx.run_id,
        "config_hash": ctx.config.config_hash,
        "variant_id": selected["variant_id"],
        "branch": selected["branch"],
        "selected_from_round": selected["round"],
        "threshold_protocol": ctx.config.threshold,
        "gates": ctx.config.gates,
        "quality_margins": ctx.config.quality,
        "locked_at": utc_now(),
    }
    cand_hash = canonical_hash(candidate)
    candidate["candidate_hash"] = cand_hash

    cand_path = ctx.manifest_dir / "candidate.yaml"
    atomic_write_text(cand_path, yaml.safe_dump(candidate, sort_keys=True))
    atomic_write_json(ctx.metrics_dir / "qa_lock_result.json", {"stage": "QA_LOCK", "status": "PASS", **candidate})
    return {"stage": "QA_LOCK", "status": "PASS", "candidate_path": str(cand_path), "candidate_hash": cand_hash, "candidate": candidate}
