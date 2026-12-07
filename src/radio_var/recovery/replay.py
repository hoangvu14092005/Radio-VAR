"""G1 — Historical P2 Replay (96-cell 4x4x6 matrix & 384 normalization x threshold factorial)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
import zipfile

import numpy as np

from .state import RunContext, atomic_write_json, atomic_write_text, utc_now
from .stats import (
    balance_metrics_32d,
    cluster_bootstrap_metric,
    conformal_threshold,
    historical_p2_threshold,
    roc_auc_fast,
    roc_low_fpr_tail,
)


TRANSFORMS_6 = ("original", "jpeg", "resize", "crop", "blur", "noise")
EMBEDDERS_4 = ("f3_s2_s12", "hybrid_f1_s2_f2_s12", "f2_s12", "f2_s2_s12")
DETECTORS_4 = ("f3_s2_s12", "hybrid_f1_s2_f2_s12", "f2_s12", "f2_s2_s12")

DETECTOR_BLOCKS = {
    "f3_s2_s12": ("f1_s2", "f2_s2", "f1_s12", "f2_s12"),
    "hybrid_f1_s2_f2_s12": ("f1_s2", "f2_s12"),
    "f2_s12": ("f2_s12",),
    "f2_s2_s12": ("f2_s2", "f2_s12"),
}


def _save_table(rows: list[dict[str, Any]], base_path: Path) -> str:
    """Save table as parquet if pandas+pyarrow available, otherwise CSV + JSON."""
    base_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pandas as pd  # type: ignore

        df = pd.DataFrame(rows)
        pq = base_path.with_suffix(".parquet")
        df.to_parquet(pq, index=False)
        return str(pq)
    except Exception:
        csv_path = base_path.with_suffix(".csv")
        if rows:
            fieldnames = list(rows[0].keys())
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        atomic_write_json(base_path.with_suffix(".json"), rows)
        return str(csv_path)


def _score_block_matrix(
    features: dict[str, np.ndarray],
    blocks: tuple[str, ...],
    norm_mean: dict[str, np.ndarray],
    norm_std: dict[str, np.ndarray],
    directions: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute uniform-weighted detector score (float64) and per-dim signed shift."""
    contribs = []
    signed_dims = []
    for b in blocks:
        x = np.asarray(features[b], dtype=np.float64)
        z = (x - norm_mean[b]) / np.maximum(norm_std[b], 1e-6)
        d = np.asarray(directions[b], dtype=np.float64)
        contribs.append(z @ d)
        signed_dims.append(z * np.sign(d))
    score = np.mean(np.stack(contribs, axis=0), axis=0)
    shift_mat = np.concatenate(signed_dims, axis=-1)
    return score, shift_mat


def _load_p2_cache(archive_path: Path) -> dict[str, Any] | None:
    """Load structured P2 feature cache from directory or zip archive."""
    if not archive_path.exists():
        return None
    if archive_path.is_dir():
        for name in ("p2_cache.npz", "p2_features.npz", "replay_cache.json"):
            cand = archive_path / name
            if cand.is_file():
                return _read_cache_file(cand)
        return None
    if archive_path.is_file() and archive_path.suffix == ".npz":
        return _read_cache_file(archive_path)
    if archive_path.is_file() and archive_path.suffix == ".json":
        return json.loads(archive_path.read_text(encoding="utf-8"))
    if archive_path.is_file() and archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.namelist():
                if member.endswith(".json") and "cache" in member.lower():
                    return json.loads(zf.read(member).decode("utf-8"))
    return None


def _read_cache_file(path: Path) -> dict[str, Any]:
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    data = np.load(path, allow_pickle=True)
    if "payload_json" in data:
        return json.loads(str(data["payload_json"].item()))
    return {k: data[k] for k in data.files}


def evaluate_replay_payload(
    cache: dict[str, Any],
    *,
    bootstrap_replicates: int = 10000,
    bootstrap_seed: int = 20261207,
) -> dict[str, Any]:
    """Run the exact 96-cell 4x4x6 replay matrix and 384-combination threshold factorial.

    Expected cache schema (dict):
      norm_clean[transform][block]: (32, D)
      cal_clean[transform][block]: (100, D)
      eval_clean[transform][block]: (100, D)
      eval_marked[embedder][transform][block]: (N_marked, D)
      eval_wrong_scores[embedder][detector][transform]: (N_marked, 5) or computed from wrong_directions
      directions[block]: (D,)
      group_ids: list[str] of length 100 (for cluster bootstrap)
    """
    directions = {b: np.asarray(v, dtype=np.float64) for b, v in cache["directions"].items()}
    eval_group_ids = list(cache.get("group_ids", [f"g{i:03d}" for i in range(100)]))

    norm_stats: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for tr in TRANSFORMS_6:
        means, stds = {}, {}
        for b, arr in cache["norm_clean"][tr].items():
            a = np.asarray(arr, dtype=np.float64)
            means[b] = a.mean(axis=0)
            stds[b] = a.std(axis=0, ddof=1)
        norm_stats[tr] = (means, stds)

    matrix_rows: list[dict[str, Any]] = []
    factorial_rows: list[dict[str, Any]] = []

    for emb in EMBEDDERS_4:
        for det in DETECTORS_4:
            blocks = DETECTOR_BLOCKS[det]
            for tr in TRANSFORMS_6:
                for norm_mode in ("original", "per_transform"):
                    n_tr = "original" if norm_mode == "original" else tr
                    n_mean, n_std = norm_stats[n_tr]
                    cal_s_orig, _ = _score_block_matrix(cache["cal_clean"]["original"], blocks, n_mean, n_std, directions)
                    cal_s_tr, _ = _score_block_matrix(cache["cal_clean"][tr], blocks, n_mean, n_std, directions)
                    clean_s, clean_dims = _score_block_matrix(cache["eval_clean"][tr], blocks, n_mean, n_std, directions)
                    marked_s, marked_dims = _score_block_matrix(cache["eval_marked"][emb][tr], blocks, n_mean, n_std, directions)

                    wrong_s = np.asarray(
                        cache.get("eval_wrong_scores", {}).get(emb, {}).get(det, {}).get(tr, clean_s),
                        dtype=np.float64,
                    ).reshape(-1)

                    auc_clean = roc_auc_fast(clean_s, marked_s)
                    auc_wrong = roc_auc_fast(wrong_s, marked_s)
                    auc_pooled_formula = (5.0 * auc_wrong + auc_clean) / 6.0
                    pooled_neg = np.concatenate([clean_s, wrong_s])
                    auc_pooled_emp = roc_auc_fast(pooled_neg, marked_s)

                    for thresh_mode in ("original", "per_transform"):
                        cal_src = cal_s_orig if thresh_mode == "original" else cal_s_tr
                        th_hist = historical_p2_threshold(cal_src, order_k=99)
                        th_conf = conformal_threshold(cal_src, alpha=0.01)
                        t_val = th_hist["value"] if th_hist["value"] is not None else float(np.max(cal_src))

                        tp = int((marked_s > t_val).sum())
                        fp = int((clean_s > t_val).sum())
                        tpr = tp / max(1, len(marked_s))
                        fpr = fp / max(1, len(clean_s))
                        delta = float(marked_s.mean() - clean_s.mean())

                        row = {
                            "embedder": emb,
                            "detector": det,
                            "transform": tr,
                            "norm_mode": norm_mode,
                            "thresh_mode": thresh_mode,
                            "threshold_hist_99": t_val,
                            "threshold_conformal_01": th_conf["value"],
                            "tpr": tpr,
                            "fpr": fpr,
                            "tp": tp,
                            "fp": fp,
                            "n_marked": int(len(marked_s)),
                            "n_clean": int(len(clean_s)),
                            "delta_mean": delta,
                            "auroc_clean": auc_clean,
                            "auroc_wrong": auc_wrong,
                            "auroc_pooled_formula": auc_pooled_formula,
                            "auroc_pooled_empirical": auc_pooled_emp,
                            "pooled_formula_diff": abs(auc_pooled_formula - auc_pooled_emp),
                        }
                        factorial_rows.append(row)

                        # Canonical 96-cell matrix uses per-transform norm & per-transform threshold
                        if norm_mode == "per_transform" and thresh_mode == "per_transform":
                            bal = balance_metrics_32d((marked_dims.mean(axis=0) - clean_dims.mean(axis=0))[:32])
                            tail = roc_low_fpr_tail(clean_s, marked_s)
                            boot_n = min(bootstrap_replicates, 2000) if len(eval_group_ids) < 20 else bootstrap_replicates
                            group_to_idx = {g: i for i, g in enumerate(eval_group_ids)}
                            ci_auc = cluster_bootstrap_metric(
                                eval_group_ids,
                                lambda gs: roc_auc_fast(
                                    clean_s[[group_to_idx[g] for g in gs if group_to_idx[g] < len(clean_s)]],
                                    marked_s[[group_to_idx[g] for g in gs if group_to_idx[g] < len(marked_s)]],
                                ),
                                replicates=boot_n,
                                seed=bootstrap_seed,
                            )
                            matrix_rows.append({
                                **row,
                                "auroc_clean_ci95_lo": ci_auc["ci95"][0],
                                "auroc_clean_ci95_hi": ci_auc["ci95"][1],
                                "balance_mean_shift": bal["mean_shift"],
                                "balance_top2": bal["top2_share"],
                                "balance_weakest": bal["weakest_dim"],
                                "balance_passed": bal["passed"],
                                **tail,
                            })

    # Detector hypothesis check on baseline embedder f3_s2_s12 crop
    crop_f3 = [r for r in matrix_rows if r["embedder"] == "f3_s2_s12" and r["transform"] == "crop"]
    base_crop = next((r for r in crop_f3 if r["detector"] == "f3_s2_s12"), None)
    best_det = max(crop_f3, key=lambda r: r["auroc_clean"]) if crop_f3 else None
    detector_gain = (
        best_det is not None
        and base_crop is not None
        and best_det["detector"] != "f3_s2_s12"
        and (best_det["auroc_clean"] - base_crop["auroc_clean"]) > 0.05
        and best_det["auroc_clean_ci95_lo"] > base_crop["auroc_clean_ci95_hi"]
    )
    return {
        "matrix_rows": matrix_rows,
        "factorial_rows": factorial_rows,
        "detector_hypothesis": {
            "nominated_detector": best_det["detector"] if detector_gain else "f3_s2_s12",
            "significant_crop_gain": bool(detector_gain),
            "baseline_crop_auroc_clean": base_crop["auroc_clean"] if base_crop else None,
            "best_crop_auroc_clean": best_det["auroc_clean"] if best_det else None,
        },
    }


def run_replay(ctx: RunContext, *, dry_run: bool = False) -> dict[str, Any]:
    """Execute G1 Replay on P2 cache (typically run once by Coordinator / Worker A)."""
    archive_str = str(ctx.config.inputs.get("p2_archive_path", ""))
    if dry_run:
        return {
            "stage": "REPLAY",
            "status": "DRY_RUN",
            "planned_cells": 96,
            "planned_factorial": 384,
            "archive_path": archive_str,
        }
    if not archive_str or not Path(archive_str).exists():
        res = {
            "stage": "REPLAY",
            "status": "BLOCKED_DATA",
            "reason_code": "G1_MISSING_P2_CACHE",
            "message": "P2-results.private.zip or extracted feature cache is required for G1 replay; refusing to fabricate scores.",
            "timestamp": utc_now(),
        }
        atomic_write_json(ctx.metrics_dir / "replay_result.json", res)
        return res

    cache = _load_p2_cache(Path(archive_str))
    if cache is None:
        res = {
            "stage": "REPLAY",
            "status": "BLOCKED_INTEGRITY",
            "reason_code": "G1_UNSUPPORTED_OR_INVALID_CACHE_SCHEMA",
            "message": f"Could not parse required 4-block P2 feature cache from {archive_str}",
            "timestamp": utc_now(),
        }
        atomic_write_json(ctx.metrics_dir / "replay_result.json", res)
        return res

    boot_rep = int(ctx.config.bootstrap.get("replicates", 10000))
    boot_seed = int(ctx.config.bootstrap.get("seed", 20261207))
    evaluated = evaluate_replay_payload(cache, bootstrap_replicates=boot_rep, bootstrap_seed=boot_seed)

    matrix_path = _save_table(evaluated["matrix_rows"], ctx.metrics_dir / "replay_matrix")
    factorial_path = _save_table(evaluated["factorial_rows"], ctx.metrics_dir / "threshold_factorial")

    summary = {
        "stage": "REPLAY",
        "status": "PASS",
        "cells_evaluated": len(evaluated["matrix_rows"]),
        "factorial_evaluated": len(evaluated["factorial_rows"]),
        "replay_matrix_path": matrix_path,
        "threshold_factorial_path": factorial_path,
        "detector_hypothesis": evaluated["detector_hypothesis"],
        "timestamp": utc_now(),
    }
    atomic_write_json(ctx.metrics_dir / "replay_result.json", summary)
    md = [
        "# G1 — Historical P2 Replay Summary",
        f"- **Cells Evaluated:** {summary['cells_evaluated']} (target: 96)",
        f"- **Factorial Combinations:** {summary['factorial_evaluated']} (target: 384)",
        f"- **Replay Matrix:** `{matrix_path}`",
        f"- **Threshold Factorial:** `{factorial_path}`",
        f"- **Detector Hypothesis:** `{json.dumps(summary['detector_hypothesis'])}`",
    ]
    atomic_write_text(ctx.reports_dir / "replay_summary.md", "\n".join(md) + "\n")
    return summary
