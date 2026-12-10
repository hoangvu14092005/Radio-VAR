"""G2b — Sharded BitMark Positive Control (24 on/off pairs, original + P2 crop)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

from kmbc.evaluation.robustness import transformed

from .state import RunContext, atomic_write_json, atomic_write_text, make_work_id, utc_now
from .stats import build_prompt_cohort, roc_auc_fast


def run_bitmark_shard(
    ctx: RunContext,
    repo_root: Path,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run this worker's shard of G2b BitMark positive control (24 pairs split 50/50)."""
    bm_cfg = ctx.config.bitmark_control
    n_pairs = int(bm_cfg["pairs"])
    cohort = build_prompt_cohort(
        "PILOT",
        n_pairs,
        prompt_pool_path=Path(ctx.config.inputs["prompt_pool_path"]) if ctx.config.inputs.get("prompt_pool_path") else None,
        seed_offset=200000,
    )
    my_pairs = ctx.shard.filter_items(cohort)

    if dry_run:
        return {
            "stage": "TRACE_CONTROL",
            "substage": "G2b_BITMARK",
            "status": "DRY_RUN",
            "worker": ctx.shard.worker_name,
            "total_pairs": n_pairs,
            "shard_pairs": len(my_pairs),
            "shard_images": len(my_pairs) * 2,
            "shard_reencodes": len(my_pairs) * 2 * 2,
        }

    if not torch.cuda.is_available():
        return {"stage": "TRACE_CONTROL", "substage": "G2b_BITMARK", "status": "PAUSED_GPU", "reason_code": "G2B_NO_CUDA"}

    bm_python = ctx.config.runtime.get("bitmark_python") or sys.executable
    bitmark_checkout = repo_root / "third_party/BitMark"
    if not bitmark_checkout.is_dir():
        return {
            "stage": "TRACE_CONTROL",
            "substage": "G2b_BITMARK",
            "status": "BLOCKED",
            "reason_code": "G2B_MISSING_BITMARK_SUBMODULE",
            "message": "Run scripts/bootstrap.py to fetch pinned third_party/BitMark.",
        }

    completed_ids = ctx.load_completed_work_ids()
    pending_pairs = []
    for row in my_pairs:
        gid = row["group_id"]
        wid = make_work_id(ctx.config.campaign, "TRACE_CONTROL", f"bitmark_{gid}", ctx.config.config_hash, "bitmark")
        rec_file = ctx.shard_dir / "metrics" / f"trace_control_bitmark_{gid}.json"
        if not (wid in completed_ids and rec_file.is_file()):
            pending_pairs.append(row)

    if not pending_pairs:
        return {
            "stage": "TRACE_CONTROL",
            "substage": "G2b_BITMARK",
            "status": "SHARD_DONE",
            "worker": ctx.shard.worker_name,
            "pairs_completed": len(my_pairs),
            "skipped_already_completed": len(my_pairs),
            "gpu_seconds": 0.0,
        }

    # Write only pending prompts JSONL in a unique batch dir so 0/2 -> 0/1 resume never collides
    bm_out = ctx.shard_dir / "cache" / "bitmark_worker_out"
    batch_tag = f"batch_{len(my_pairs) - len(pending_pairs)}_{len(pending_pairs)}_{int(time.time())}"
    batch_dir = bm_out / batch_tag
    batch_dir.mkdir(parents=True, exist_ok=True)
    prompts_jsonl = batch_dir / "shard_prompts.jsonl"
    with prompts_jsonl.open("w", encoding="utf-8") as fh:
        for row in pending_pairs:
            fh.write(json.dumps({"id": row["group_id"], "group": row["group_id"], "prompt": row["prompt"], "seed": row["seed"]}) + "\n")

    from kmbc.adapters.infinity import arguments
    from kmbc.config import load_config as load_kmbc_config

    kmbc_cfg = load_kmbc_config(repo_root / ctx.config.runtime.get("infinity_config", "configs/alt_t4_fp16.yaml"))
    manifest = json.loads((repo_root / "manifests/upstream_revisions.json").read_text(encoding="utf-8"))

    # Run watermarked arm (delta = 2.0) and clean arm (delta = 0.0) in separate fresh dirs
    results_per_arm: dict[str, list[dict[str, Any]]] = {}
    t0 = time.perf_counter()
    for arm_name, delta_val in (("clean", 0.0), ("watermarked", float(bm_cfg["delta"]))):
        arm_dir = batch_dir / arm_name
        summary_file = arm_dir / "summary.json"
        if not summary_file.is_file():
            arm_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(bm_python),
                str(repo_root / "scripts/bitmark_worker.py"),
                "--checkout", str(bitmark_checkout),
                "--prompts", str(prompts_jsonl),
                "--output", str(arm_dir),
                "--upstream-commit", manifest["BitMark"]["commit"],
                "--budget", str(len(pending_pairs)),
                "--set", "01,10",
                "--architecture", "infinity",
                "--watermark_delta", str(delta_val),
                "--watermark_scales", str(int(bm_cfg.get("watermark_scales", 2))),
                "--batch_size", "1",
                "--kmbc-top-k", str(kmbc_cfg.top_k),
                "--kmbc-top-p", str(kmbc_cfg.top_p),
                *arguments(kmbc_cfg, repo_root),
            ]
            print(f"[G2b BitMark] Starting arm={arm_name} (delta={delta_val}, n={len(pending_pairs)})...", flush=True)
            with (arm_dir / "bitmark.log").open("wb") as log_fh:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=bitmark_checkout, text=True, bufsize=1,
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    log_fh.write(line.encode("utf-8", errors="replace"))
                    log_fh.flush()
                    if line.startswith("[BitMark"):
                        print(line, end="", flush=True)
                proc.wait()
            if proc.returncode != 0 or not summary_file.is_file():
                return {
                    "stage": "TRACE_CONTROL",
                    "substage": "G2b_BITMARK",
                    "status": "BLOCKED",
                    "reason_code": f"G2B_WORKER_FAILED_{arm_name.upper()}",
                    "log": str(arm_dir / "bitmark.log"),
                }
        results_per_arm[arm_name] = json.loads((arm_dir / "measurements.json").read_text(encoding="utf-8"))
    elapsed = time.perf_counter() - t0

    # Score original & record per-pair shard metrics
    clean_by_id = {r["id"]: r for r in results_per_arm["clean"]}
    wm_by_id = {r["id"]: r for r in results_per_arm["watermarked"]}

    for row in pending_pairs:
        gid = row["group_id"]
        wid = make_work_id(ctx.config.campaign, "TRACE_CONTROL", f"bitmark_{gid}", ctx.config.config_hash, "bitmark")
        rec_file = ctx.shard_dir / "metrics" / f"trace_control_bitmark_{gid}.json"
        c_rec = clean_by_id[gid]
        w_rec = wm_by_id[gid]
        # Save P2 crop images for downstream crop scoring parity
        crop_dir = bm_out / "cropped"
        crop_dir.mkdir(parents=True, exist_ok=True)
        for tag, src in (("clean", c_rec["rgb"]), ("wm", w_rec["rgb"])):
            with Image.open(src) as im:
                transformed(im.convert("RGB"), "crop", seed=row["seed"]).save(crop_dir / f"{gid}_{tag}_crop.png")
        pair_rec = {
            "group_id": gid,
            "seed": row["seed"],
            "clean_z": float(c_rec["z_score"]),
            "wm_z": float(w_rec["z_score"]),
            "clean_green": float(c_rec["green_fraction"]),
            "wm_green": float(w_rec["green_fraction"]),
            "protocol": "p2_matched_cfg3_topk900_topp097",
        }
        atomic_write_json(rec_file, pair_rec)
        if wid not in completed_ids:
            ctx.append_ledger({
                "work_id": wid,
                "stage": "TRACE_CONTROL",
                "substage": "G2b_BITMARK",
                "group_id": gid,
                "status": "COMPLETED",
                "gpu_seconds": elapsed / max(1, len(pending_pairs)),
            })

    return {
        "stage": "TRACE_CONTROL",
        "substage": "G2b_BITMARK",
        "status": "SHARD_DONE",
        "worker": ctx.shard.worker_name,
        "pairs_completed": len(my_pairs),
        "newly_computed_pairs": len(pending_pairs),
        "gpu_seconds": round(elapsed, 2),
    }


def aggregate_bitmark_shards(ctx: RunContext) -> dict[str, Any]:
    """Aggregate G2b BitMark pair records across all worker shards."""
    files = sorted((ctx.run_dir / "shards").glob("*/metrics/trace_control_bitmark_*.json"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    if not records:
        return {"stage": "TRACE_CONTROL", "substage": "G2b_BITMARK", "status": "MISSING_SHARDS", "n_pairs": 0}
    clean_z = np.array([r["clean_z"] for r in records], dtype=np.float64)
    wm_z = np.array([r["wm_z"] for r in records], dtype=np.float64)
    auc_orig = roc_auc_fast(clean_z, wm_z)
    summary = {
        "stage": "TRACE_CONTROL",
        "substage": "G2b_BITMARK",
        "status": "PASS",
        "n_pairs": len(records),
        "original_auroc_clean": auc_orig,
        "paired_z_delta_mean": float((wm_z - clean_z).mean()),
        "note": "24 pairs are positive-control diagnostic only; insufficient power for 1% FPR confirmation.",
        "timestamp": utc_now(),
    }
    atomic_write_json(ctx.metrics_dir / "bitmark_summary.json", summary)
    md = [
        "# G2b — BitMark Positive Control Summary",
        f"- **Merged Pairs:** {len(records)}",
        f"- **Original AUROC (clean vs watermarked):** {auc_orig:.4f}",
        f"- **Mean Paired Δ z-score:** {summary['paired_z_delta_mean']:.4f}",
        "- **Protocol Note:** P2 matched protocol (separated from paper CFG=4 / 70% random crop protocol).",
    ]
    atomic_write_text(ctx.reports_dir / "bitmark_control.md", "\n".join(md) + "\n")
    return summary
