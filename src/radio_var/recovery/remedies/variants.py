"""G4 — Registered remediation variants (Ridge covariance, diagonal SNR, multi-region, dose/sampler) & sharded runner."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

from kmbc.evaluation.robustness import transformed
from kmbc.features.feature_bank import FeatureBank
from kmbc.reader.hard_reader import fit_reader

from ..config import load_yaml_file
from ..state import RunContext, atomic_write_json, atomic_write_text, make_work_id, utc_now
from ..stats import (
    balance_metrics_32d,
    build_prompt_cohort,
    conformal_threshold,
    evaluate_p2_and_release_gates,
    roc_auc_fast,
)
from ..trace import _load_infinity_runtime, f3_guidance_hook


def resolve_scales(params: dict[str, Any], survival: dict[str, Any] | None) -> tuple[int, ...]:
    """Resolve static scale lists or trace-driven selectors; never silently fall back."""
    raw = params.get("scales", params.get("embed_scales", [2, 12]))
    if isinstance(raw, str):
        if not survival or survival.get("status") != "OK":
            raise ValueError("MISSING_SCALE_SURVIVAL")
        k = int(params.get("top_k", 2))
        ranking = list(survival["ranking_all"])
        if raw == "from_trace_mid_survival":
            lo, hi = params.get("scale_range", survival.get("mid_range", [4, 9]))
            picked = [s for s in ranking if lo <= s <= hi][:k]
        elif raw == "from_trace_top_survival":
            picked = ranking[:k]
        else:
            raise ValueError(f"Unknown scale selector: {raw}")
        if not picked:
            raise ValueError("EMPTY_SCALE_SELECTION")
        return tuple(sorted(int(x) for x in picked))
    scales = tuple(int(x) for x in raw)
    if not scales:
        raise ValueError("Empty scale list")
    return scales


def fit_ridge_covariance_detector(
    clean_features: np.ndarray,
    paired_shifts: np.ndarray,
    *,
    ridge_lambda: float = 0.1,
    min_std: float = 1e-6,
) -> dict[str, Any]:
    """Fit w = (Sigma + lambda*I)^-1 mu on development data with strict regularization & condition checks."""
    if ridge_lambda <= 0:
        raise ValueError("ridge_lambda must be strictly positive (unregularized inverse is forbidden)")
    x = np.asarray(clean_features, dtype=np.float64)
    delta = np.asarray(paired_shifts, dtype=np.float64)
    if x.ndim != 2 or delta.ndim != 2 or x.shape[1] != delta.shape[1]:
        raise ValueError("clean_features and paired_shifts must be 2D with matching feature dimension")
    if not (np.isfinite(x).all() and np.isfinite(delta).all()):
        raise ValueError("Non-finite values in detector fit inputs")

    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0, ddof=1), min_std)
    z_clean = (x - mean) / std
    mu = (delta / std).mean(axis=0)
    sigma = np.cov(z_clean, rowvar=False, ddof=1)
    if sigma.ndim == 0:
        sigma = np.array([[float(sigma)]], dtype=np.float64)
    reg = sigma + ridge_lambda * np.eye(sigma.shape[0], dtype=np.float64)
    cond = float(np.linalg.cond(reg))
    w = np.linalg.solve(reg, mu)
    norm = float(np.linalg.norm(w))
    if norm > 0:
        w = w / norm
    return {
        "detector_type": "ridge_covariance",
        "ridge_lambda": float(ridge_lambda),
        "condition_number": cond,
        "dim": int(x.shape[1]),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": w.tolist(),
    }


def fit_diagonal_snr_detector(
    clean_features: np.ndarray,
    paired_shifts: np.ndarray,
    *,
    min_std: float = 1e-6,
) -> dict[str, Any]:
    """Diagonal reliability weighting proportional to development SNR."""
    x = np.asarray(clean_features, dtype=np.float64)
    delta = np.asarray(paired_shifts, dtype=np.float64)
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0, ddof=1), min_std)
    mu = (delta / std).mean(axis=0)
    w = mu / (np.linalg.norm(mu) + 1e-12)
    return {
        "detector_type": "diagonal_snr",
        "dim": int(x.shape[1]),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": w.tolist(),
    }


def multiregion_aggregate(region_scores: np.ndarray, *, mode: str = "mean", top_k: int = 2) -> np.ndarray:
    """Aggregate fixed multi-region scores (clean must be calibrated through the exact same function)."""
    arr = np.asarray(region_scores, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("Expected shape [N_images, N_regions]")
    if mode == "mean":
        return arr.mean(axis=1)
    if mode == "single_center":
        return arr[:, 0]
    if mode == "top_k_mean":
        k = max(1, min(int(top_k), arr.shape[1]))
        return np.sort(arr, axis=1)[:, -k:].mean(axis=1)
    if mode == "max":
        return arr.max(axis=1)
    raise ValueError(f"Unsupported aggregation mode: {mode}")


def run_remediation_shard(
    ctx: RunContext,
    repo_root: Path,
    *,
    round_idx: int = 1,
    branch_override: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one worker's shard (50%) of a G4 development round (max 3 variants + F3 baseline, 24 groups)."""
    max_rounds = int(ctx.config.budget.get("max_dev_rounds", 2))
    if round_idx < 1 or round_idx > max_rounds:
        raise ValueError(f"round_idx must be in 1..{max_rounds}")

    route_file = ctx.metrics_dir / "route.json"
    route_data = json.loads(route_file.read_text(encoding="utf-8")) if route_file.is_file() else {}
    branch_name = branch_override or route_data.get("route", "INCONCLUSIVE")

    reg = load_yaml_file(repo_root / ctx.config.raw.get("branch_registry", "configs/branches/registry.yaml"))
    if branch_name not in reg.get("branches", {}):
        return {
            "stage": "REMEDIATE",
            "round": round_idx,
            "status": "INCONCLUSIVE",
            "reason_code": f"G4_UNREGISTERED_OR_INCONCLUSIVE_BRANCH_{branch_name}",
        }

    variants = reg["branches"][branch_name]["variants"][: int(ctx.config.budget.get("max_variants_per_round", 3))]
    dev_cfg = ctx.config.development
    n_groups = int(dev_cfg["groups_per_round"])
    n_keys = int(dev_cfg.get("keys_per_config", 2))
    transforms = list(dev_cfg["transforms"])

    cohort = build_prompt_cohort(
        f"DEV_R{round_idx}",
        n_groups,
        prompt_pool_path=Path(ctx.config.inputs["prompt_pool_path"]) if ctx.config.inputs.get("prompt_pool_path") else None,
        seed_offset=300000 + round_idx * 50000,
    )
    my_groups = ctx.shard.filter_items(cohort)
    extras = list(reg.get("always_include_variants", []))
    configs_to_run = [{"id": "baseline_f3_s2_s12", "params": {"scales": [2, 12], "kappa": 0.25}}] + variants + extras

    if dry_run:
        imgs_per_group = 1 + n_keys * len(configs_to_run)
        return {
            "stage": "REMEDIATE",
            "round": round_idx,
            "branch": branch_name,
            "status": "DRY_RUN",
            "worker": ctx.shard.worker_name,
            "variants": [c["id"] for c in configs_to_run],
            "total_groups": n_groups,
            "shard_groups": len(my_groups),
            "shard_images": len(my_groups) * imgs_per_group,
            "shard_reencodes": len(my_groups) * imgs_per_group * len(transforms),
        }

    if not torch.cuda.is_available():
        return {"stage": "REMEDIATE", "round": round_idx, "status": "PAUSED_GPU", "reason_code": "G4_NO_CUDA"}

    survival_path = ctx.metrics_dir / "trace_scale_survival.json"
    survival = json.loads(survival_path.read_text(encoding="utf-8")) if survival_path.is_file() else None
    resolved_scales: dict[str, tuple[int, ...]] = {}
    try:
        for c in configs_to_run:
            resolved_scales[c["id"]] = resolve_scales(c.get("params", {}), survival)
    except ValueError as exc:
        return {"stage": "REMEDIATE", "round": round_idx, "status": "BLOCKED_DATA",
                "reason_code": f"G4_SCALE_RESOLUTION_{exc}",
                "message": "Run G2 merge (trace_scale_survival.json) before G4."}

    print(f"[G4 R{round_idx}] branch={branch_name} | {len(configs_to_run)} configs: "
          f"{[c['id'] for c in configs_to_run]} | groups this shard={len(my_groups)}", flush=True)
    print(f"[G4 R{round_idx}] resolved scales: { {k: list(v) for k, v in resolved_scales.items()} }", flush=True)
    print(f"[G4 R{round_idx}] Loading Infinity runtime (can take several minutes on T4)...", flush=True)
    _t_load = time.perf_counter()
    runtime = _load_infinity_runtime(ctx, repo_root)
    print(f"[G4 R{round_idx}] Runtime loaded in {time.perf_counter() - _t_load:.0f}s", flush=True)
    dev_keys = [
        ctx.vault.ensure_key(
            f"dev_r{round_idx}_key_{k}",
            seed_material=f"{ctx.config.campaign}|dev_r{round_idx}_key_{k}|{ctx.config.config_hash}",
        )
        for k in range(n_keys)
    ]

    # Fit shared clean reference on 16 dev norm prompts
    norm_cohort = build_prompt_cohort(f"DEV_NORM_R{round_idx}", 16, seed_offset=290000 + round_idx * 1000)
    norm_codes: list[list[torch.Tensor]] = [[] for _ in range(len(runtime.schedule))]
    for _ni, nc in enumerate(norm_cohort, 1):
        print(f"[G4 R{round_idx}] normalization image {_ni}/{len(norm_cohort)}", flush=True)
        im_n, _, _ = runtime.generate(nc["prompt"], nc["seed"], record=False)
        enc_n = runtime.encode(im_n)
        for s_i, bt in enumerate(enc_n):
            norm_codes[s_i].append(bt.cpu())
    stacked_norm = [torch.cat(lst, dim=0) for lst in norm_codes]
    banks: dict[tuple[str, ...], Any] = {}
    norm_by_groups: dict[tuple[str, ...], Any] = {}

    def get_bank(groups):
        key = tuple(groups)
        if key not in banks:
            banks[key] = FeatureBank(groups=key, cyclic=True, centered=False)
            norm_by_groups[key] = banks[key].extract(stacked_norm, soft=False)
        return banks[key], norm_by_groups[key]

    completed_ids = ctx.load_completed_work_ids()
    total_gpu_sec = 0.0
    done = 0

    for g in my_groups:
        wid = make_work_id(ctx.config.campaign, f"REMEDIATE_R{round_idx}", g["group_id"], ctx.config.config_hash, branch_name)
        rec_file = ctx.shard_dir / "metrics" / f"remediate_r{round_idx}_{g['group_id']}.json"
        if wid in completed_ids and rec_file.is_file():
            done += 1
            continue

        print(f"[G4 R{round_idx}] group {g['group_id']} start (clean image + {len(configs_to_run)} configs x {n_keys} keys)", flush=True)
        img_c, _, tm_c = runtime.generate(g["prompt"], g["seed"], record=False)
        gpu_s = float(tm_c["seconds"])

        clean_codes_by_tr: dict[str, list] = {}
        for tr in transforms:
            im_t = img_c if tr == "original" else transformed(img_c, tr, seed=g["seed"])
            clean_codes_by_tr[tr] = [c.cpu() for c in runtime.encode(im_t)]

        variant_scores: dict[str, dict[str, Any]] = {}
        for cfg_item in configs_to_run:
            vid = cfg_item["id"]
            params = cfg_item.get("params", {})
            scales = resolved_scales[vid]
            kappa = float(params.get("kappa", 0.25))
            grad_clip = params.get("grad_clip")
            groups = tuple(params.get("feature_groups", ["F3"]))
            bank_v, norm_v = get_bank(groups)
            clean_feats_by_tr = {tr: bank_v.extract(codes, soft=False) for tr, codes in clean_codes_by_tr.items()}

            variant_scores[vid] = {tr: {"clean": [], "marked": [], "wrong": []} for tr in transforms}
            readers = [fit_reader(norm_v, k_raw, runtime.codec_id, indices=list(scales)) for k_raw, _ in dev_keys]

            print(f"[G4 R{round_idx}]   config {vid} (scales={list(scales)}, groups={list(groups)}, kappa={kappa})", flush=True)
            for k_idx, (reader_k, (_, k_fp)) in enumerate(zip(readers, dev_keys)):
                with f3_guidance_hook(runtime, reader_k, target_scales=scales, kappa=kappa, grad_clip=grad_clip, groups=groups):
                    img_wm, _, tm_wm = runtime.generate(g["prompt"], g["seed"], record=False)
                gpu_s += float(tm_wm["seconds"])

                for tr in transforms:
                    im_t = img_wm if tr == "original" else transformed(img_wm, tr, seed=g["seed"])
                    wm_fvs = bank_v.extract([c.cpu() for c in runtime.encode(im_t)], soft=False)
                    variant_scores[vid][tr]["clean"].append(float(reader_k.score(clean_feats_by_tr[tr]).item()))
                    variant_scores[vid][tr]["marked"].append(float(reader_k.score(wm_fvs).item()))
                    other_idx = (k_idx + 1) % len(readers)
                    variant_scores[vid][tr]["wrong"].append(float(readers[other_idx].score(wm_fvs).item()))

        total_gpu_sec += gpu_s
        rec = {
            "round": round_idx,
            "branch": branch_name,
            "group_id": g["group_id"],
            "seed": g["seed"],
            "variant_scores": variant_scores,
            "resolved_scales": {k: list(v) for k, v in resolved_scales.items()},
            "gpu_seconds": gpu_s,
        }
        atomic_write_json(rec_file, rec)
        ctx.append_ledger({
            "work_id": wid,
            "stage": "REMEDIATE",
            "round": round_idx,
            "branch": branch_name,
            "group_id": g["group_id"],
            "status": "COMPLETED",
            "gpu_seconds": gpu_s,
        })
        done += 1
        eta_s = (total_gpu_sec / done) * (len(my_groups) - done) if done > 0 else 0.0
        print(
            f"[G4 R{round_idx} {branch_name}] {done}/{len(my_groups)} ({100*done/max(1, len(my_groups)):.0f}%) | "
            f"group={g['group_id']} | {gpu_s:.1f}s | ETA={eta_s/60:.1f}m",
            flush=True,
        )
        ctx.update_worker_status(
            stage="REMEDIATE",
            status="RUNNING",
            planned=len(my_groups),
            completed=done,
            current_group_id=g["group_id"],
            gpu_seconds=total_gpu_sec,
        )

    return {
        "stage": "REMEDIATE",
        "round": round_idx,
        "branch": branch_name,
        "status": "SHARD_DONE",
        "worker": ctx.shard.worker_name,
        "groups_completed": done,
        "gpu_seconds": round(total_gpu_sec, 2),
    }


def aggregate_remediation_round(ctx: RunContext, round_idx: int = 1) -> dict[str, Any]:
    """Merge all worker shards for a G4 development round and select candidate by locked order."""
    files = sorted((ctx.run_dir / "shards").glob(f"*/metrics/remediate_r{round_idx}_*.json"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    if not records:
        return {"stage": "REMEDIATE", "round": round_idx, "status": "MISSING_SHARDS"}

    branch = records[0]["branch"]
    variants = sorted(records[0]["variant_scores"].keys())
    transforms = list(ctx.config.development["transforms"])
    gates_cfg = ctx.config.gates

    leaderboard = []
    for vid in variants:
        cond_metrics = {}
        for tr in transforms:
            clean_s = np.array([v for r in records for v in r["variant_scores"][vid][tr]["clean"]], dtype=np.float64)
            marked_s = np.array([v for r in records for v in r["variant_scores"][vid][tr]["marked"]], dtype=np.float64)
            wrong_s = np.array([v for r in records for v in r["variant_scores"][vid][tr]["wrong"]], dtype=np.float64)
            th = conformal_threshold(clean_s, alpha=0.05)  # dev screening proxy
            t_val = th["value"] if th["value"] is not None else float(np.quantile(clean_s, 0.95))
            auc_c = roc_auc_fast(clean_s, marked_s)
            auc_w = roc_auc_fast(wrong_s, marked_s)
            cond_metrics[tr] = {
                "tpr": float((marked_s > t_val).mean()),
                "fpr": float((clean_s > t_val).mean()),
                "auroc_clean": auc_c,
                "auroc_wrong": auc_w,
                "auroc_pooled": (5.0 * auc_w + auc_c) / 6.0,
                "delta": float(marked_s.mean() - clean_s.mean()),
            }
        gate = evaluate_p2_and_release_gates(cond_metrics, gates_cfg, quality_passed=True)
        min_auc_clean = min(m["auroc_clean"] for m in cond_metrics.values())
        min_tpr = min(m["tpr"] for m in cond_metrics.values())
        max_fpr = max(m["fpr"] for m in cond_metrics.values())
        leaderboard.append({
            "variant_id": vid,
            "branch": branch,
            "round": round_idx,
            "dev_p2_gate_pass": gate["p2_gate_pass"],
            "p2_failures": gate["p2_failures"],
            "min_auroc_clean": min_auc_clean,
            "min_tpr": min_tpr,
            "max_fpr": max_fpr,
            "conditions": cond_metrics,
        })

    # Locked selection order: dev_p2_gate_pass -> min_auroc_clean -> min_tpr -> -max_fpr
    leaderboard.sort(key=lambda x: (x["dev_p2_gate_pass"], x["min_auroc_clean"], x["min_tpr"], -x["max_fpr"]), reverse=True)
    best = leaderboard[0]
    eligible = [x for x in leaderboard if x["dev_p2_gate_pass"]]

    summary = {
        "stage": "REMEDIATE",
        "round": round_idx,
        "branch": branch,
        "n_groups": len(records),
        "status": "PASS" if eligible else "FAIL_NO_WINNER",
        "selected_candidate": eligible[0] if eligible else None,
        "best_overall": best,
        "leaderboard": leaderboard,
        "timestamp": utc_now(),
    }
    atomic_write_json(ctx.metrics_dir / f"dev_round_{round_idx}_summary.json", summary)
    md = [
        f"# G4 — Development Ablation Report (Round {round_idx}, Branch: `{branch}`)",
        f"- **Groups Merged:** {len(records)}",
        f"- **Status:** `{summary['status']}`",
        "",
        "| Variant | Dev P2 Gate | Min AUROC Clean | Min TPR | Max FPR |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in leaderboard:
        md.append(
            f"| `{row['variant_id']}` | {'PASS' if row['dev_p2_gate_pass'] else 'FAIL'} "
            f"| {row['min_auroc_clean']:.4f} | {row['min_tpr']:.4f} | {row['max_fpr']:.4f} |"
        )
    atomic_write_text(ctx.reports_dir / "dev_ablation.md", "\n".join(md) + "\n")
    return summary
