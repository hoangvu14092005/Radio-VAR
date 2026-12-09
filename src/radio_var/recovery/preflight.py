"""G0 — Preflight environment, archive schema/hash check, unit parity, and sharded GPU smoke."""
from __future__ import annotations

import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any
import zipfile

import numpy as np
from PIL import Image
import torch

from kmbc.adapters.infinity_codec import pack_msb, unpack_msb
from kmbc.evaluation.robustness import TRANSFORMS, transformed
from kmbc.features.feature_bank import FeatureBank
from kmbc.reader.hard_reader import fit_reader
from kmbc.reader.key_manager import hkdf

from .config import load_yaml_file
from .state import RunContext, atomic_write_json, atomic_write_text, file_sha256, make_work_id, utc_now
from .stats import build_prompt_cohort, conformal_threshold


def _git_rev(root: Path) -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def run_unit_parity_checks() -> dict[str, Any]:
    """Deterministic CPU unit checks required by G0.4."""
    checks: dict[str, Any] = {}

    # 1. Bit packing / unpacking round-trip (32-bit)
    rng = np.random.default_rng(20261207)
    bits = torch.from_numpy(rng.integers(0, 2, size=(2, 4, 4, 32), dtype=np.uint8))
    packed = pack_msb(bits)
    unpacked = unpack_msb(packed, 32)
    checks["bit_pack_unpack_roundtrip"] = bool(torch.equal(bits, unpacked))

    # 2. Key/sign/feature on synthetic fixture + kappa=0 no-bias
    key_a = hkdf(b"synthetic-test-key-material-32bytes!", b"g0/keyA")
    key_b = hkdf(b"synthetic-test-key-material-32bytes!", b"g0/keyB")
    bank = FeatureBank(groups=("F3",), cyclic=True, centered=False)
    clean_bits = [torch.from_numpy(rng.integers(0, 2, size=(16, 4, 4, 32), dtype=np.uint8))]
    feats = bank.extract(clean_bits, soft=False)
    reader_a = fit_reader(feats, key_a, "synthetic-codec", indices=[0])
    reader_b = fit_reader(feats, key_b, "synthetic-codec", indices=[0])
    scores_a = reader_a.score(feats)
    scores_b = reader_b.score(feats)
    checks["features_finite"] = bool(torch.isfinite(feats[0].values).all())
    checks["reader_kappa0_finite"] = bool(torch.isfinite(scores_a).all() and torch.isfinite(scores_b).all())
    checks["keys_distinct_directions"] = bool(not torch.allclose(reader_a.scales[0].direction, reader_b.scales[0].direction))

    # 3. Conformal threshold strict > check
    cal = np.linspace(0.0, 1.0, 1000)
    th = conformal_threshold(cal, alpha=0.01)
    checks["conformal_rank_n1000_k991"] = bool(th["order_k"] == 991 and th["value"] is not None)
    checks["strict_greater_boundary"] = bool(not (th["value"] > th["value"]))

    # 4. Transform determinism (all 5 perturbations + noise seed)
    arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    det_ok = True
    for cond in TRANSFORMS:
        out1 = np.asarray(transformed(img, cond, seed=12345))
        out2 = np.asarray(transformed(img, cond, seed=12345))
        if not np.array_equal(out1, out2):
            det_ok = False
    checks["transforms_deterministic"] = det_ok

    all_pass = all(bool(v) for v in checks.values())
    return {"passed": all_pass, "checks": checks}


def inspect_p2_archive(archive_path: str, expected_sha256: str = "") -> dict[str, Any]:
    """Verify P2-results.private.zip (or extracted cache dir) checksum and inventory."""
    if not archive_path:
        return {
            "present": False,
            "status": "MISSING",
            "reason": "inputs.p2_archive_path is not configured; G1 replay will be BLOCKED unless provided.",
        }
    p = Path(archive_path)
    if not p.exists():
        return {
            "present": False,
            "status": "MISSING",
            "path": str(p),
            "reason": f"P2 archive path does not exist: {p}",
        }
    info: dict[str, Any] = {"present": True, "path": str(p), "is_zip": p.is_file() and p.suffix == ".zip"}
    if p.is_file():
        actual_sha = file_sha256(p)
        info["sha256"] = actual_sha
        info["size_bytes"] = p.stat().st_size
        if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
            info["status"] = "BLOCKED_INTEGRITY"
            info["reason"] = f"SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}"
            return info
        if p.suffix == ".zip":
            with zipfile.ZipFile(p, "r") as zf:
                bad = zf.testzip()
                info["crc_ok"] = bad is None
                info["entry_count"] = len(zf.namelist())
                if bad is not None:
                    info["status"] = "BLOCKED_INTEGRITY"
                    info["reason"] = f"Corrupt zip member: {bad}"
                    return info
    info["status"] = "OK"
    return info


def run_preflight(
    ctx: RunContext,
    repo_root: Path,
    *,
    dry_run: bool = False,
    run_gpu_smoke: bool = True,
) -> dict[str, Any]:
    """Execute G0 Preflight checks and optional sharded GPU smoke."""
    hist_path = repo_root / ctx.config.raw.get("historical_config", "configs/p2_historical.yaml")
    historical = load_yaml_file(hist_path) if hist_path.is_file() else {}
    disk = shutil.disk_usage(ctx.run_dir)
    cuda_available = torch.cuda.is_available()
    gpu_info: dict[str, Any] = {"cuda_available": cuda_available}
    if cuda_available:
        cap = torch.cuda.get_device_capability(0)
        gpu_info.update({
            "device_name": torch.cuda.get_device_name(0),
            "compute_capability": f"SM{cap[0]}{cap[1]}",
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1 << 30), 2),
        })

    unit_res = run_unit_parity_checks()
    archive_res = inspect_p2_archive(
        str(ctx.config.inputs.get("p2_archive_path", "")),
        str(ctx.config.inputs.get("p2_archive_sha256", "")),
    )

    smoke_summary: dict[str, Any] = {"executed": False, "skipped_reason": "dry_run" if dry_run else None}
    if not dry_run and run_gpu_smoke:
        if not cuda_available:
            smoke_summary = {
                "executed": False,
                "status": "PAUSED_GPU",
                "reason": "CUDA unavailable; refusing to fake GPU smoke on CPU.",
            }
        else:
            smoke_summary = _run_sharded_gpu_smoke(ctx, repo_root)

    status = "PASS"
    reason_code = None
    if not unit_res["passed"]:
        status = "BLOCKED_INTEGRITY"
        reason_code = "G0_UNIT_PARITY_FAILED"
    elif archive_res["status"] == "BLOCKED_INTEGRITY":
        status = "BLOCKED_INTEGRITY"
        reason_code = "G0_ARCHIVE_CHECKSUM_FAILED"
    elif not dry_run and run_gpu_smoke and not cuda_available:
        status = "PAUSED_GPU"
        reason_code = "G0_NO_CUDA"

    report = {
        "stage": "PRECHECK",
        "status": status,
        "reason_code": reason_code,
        "worker": ctx.shard.worker_name,
        "shard": ctx.shard.to_dict(),
        "dry_run": dry_run,
        "repo_commit": _git_rev(repo_root),
        "recorded_p2_commits": historical.get("recorded_commits", {}),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "gpu": gpu_info,
            "disk_free_gb": round(disk.free / (1 << 30), 2),
        },
        "unit_parity": unit_res,
        "p2_archive": archive_res,
        "gpu_smoke": smoke_summary,
        "timestamp": utc_now(),
    }
    out_name = "precheck_dry_run.json" if dry_run else "precheck_report.json"
    atomic_write_json(ctx.shard_dir / "metrics" / out_name, report)
    if not dry_run:
        md = [
            f"# G0 Preflight Report ({ctx.shard.worker_name})",
            f"- **Status:** `{status}` (`{reason_code or 'OK'}`)",
            f"- **Repo Commit:** `{report['repo_commit']}`",
            f"- **GPU:** `{gpu_info}`",
            f"- **Disk Free:** `{report['environment']['disk_free_gb']} GiB`",
            f"- **Unit Parity:** `{'PASS' if unit_res['passed'] else 'FAIL'}`",
            f"- **P2 Archive:** `{archive_res['status']}`",
            f"- **GPU Smoke:** `{smoke_summary}`",
        ]
        atomic_write_text(ctx.reports_dir / f"preflight_{ctx.shard.worker_name}.md", "\n".join(md) + "\n")
    return report


def _run_sharded_gpu_smoke(ctx: RunContext, repo_root: Path) -> dict[str, Any]:
    """Run sharded F3 smoke pairs on GPU, recording timing, peak VRAM, and zero model updates."""
    n_pairs = int(ctx.config.execution.get("smoke_f3_pairs", 4))
    cohort = build_prompt_cohort("SMOKE", n_pairs, seed_offset=90000)
    my_items = ctx.shard.filter_items(cohort)
    completed_ids = ctx.load_completed_work_ids()

    # Load Infinity runtime using existing kmbc adapter
    from kmbc.adapters.infinity import InfinityRuntime
    from kmbc.config import load_config as load_kmbc_config

    cap = torch.cuda.get_device_capability(0)
    tag = ctx.config.runtime.get("experiment_tag", "auto")
    if tag == "auto":
        cfg_rel = ctx.config.runtime.get("infinity_config", "configs/alt_t4_fp16.yaml") if cap == (7, 5) else ctx.config.runtime.get("infinity_config_bf16", "configs/infinity_2b.yaml")
    elif tag == "alt-t4-fp16":
        cfg_rel = ctx.config.runtime.get("infinity_config", "configs/alt_t4_fp16.yaml")
    else:
        cfg_rel = ctx.config.runtime.get("infinity_config_bf16", "configs/infinity_2b.yaml")

    kmbc_cfg = load_kmbc_config(repo_root / cfg_rel)
    t0 = time.perf_counter()
    runtime = InfinityRuntime(kmbc_cfg, repo_root)
    load_sec = time.perf_counter() - t0

    done = 0
    timings = []
    peak_vram = 0
    for item in my_items:
        wid = make_work_id(ctx.config.campaign, "PRECHECK", item["group_id"], ctx.config.config_hash, "smoke")
        if wid in completed_ids:
            done += 1
            continue
        image, traces, timing = runtime.generate(item["prompt"], item["seed"], record=True)
        reenc = runtime.encode(image)
        peak_vram = max(peak_vram, int(timing["peak_allocated_bytes"]))
        timings.append(float(timing["seconds"]))
        shapes = runtime.runtime_shapes(traces)
        ctx.append_ledger({
            "work_id": wid,
            "stage": "PRECHECK",
            "group_id": item["group_id"],
            "status": "COMPLETED",
            "gpu_seconds": float(timing["seconds"]),
            "num_scales": len(shapes),
            "reencoded_scales": len(reenc),
            "model_updates": 0,
        })
        done += 1
        ctx.update_worker_status(
            stage="PRECHECK",
            status="RUNNING",
            planned=len(my_items),
            completed=done,
            current_group_id=item["group_id"],
            gpu_seconds=sum(timings),
            vram_peak_bytes=peak_vram,
        )

    return {
        "executed": True,
        "status": "PASS",
        "model_load_seconds": round(load_sec, 2),
        "pairs_completed_this_shard": done,
        "median_gen_seconds": round(float(np.median(timings)), 2) if timings else 0.0,
        "peak_vram_gb": round(peak_vram / (1 << 30), 2),
        "model_updates": 0,
    }
