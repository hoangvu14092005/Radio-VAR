"""G6 — Locked Independent Validation (2,432-2,528 images, 6 transforms, sharded 50/50, no test leakage)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from kmbc.evaluation.robustness import transformed
from kmbc.features.feature_bank import FeatureBank
from kmbc.reader.hard_reader import fit_reader

from .state import RunContext, atomic_write_json, atomic_write_text, make_work_id, utc_now
from .stats import (
    build_prompt_cohort,
    clopper_pearson_one_sided_lower,
    clopper_pearson_one_sided_upper,
    cluster_bootstrap_metric,
    conformal_threshold,
    evaluate_p2_and_release_gates,
    roc_auc_fast,
    roc_low_fpr_tail,
)
from .trace import _load_infinity_runtime, f3_guidance_hook


def build_validation_manifest(ctx: RunContext) -> dict[str, list[dict[str, Any]]]:
    """Build deterministic non-overlapping G6 cohorts: norm_clean, cal_clean (1000), eval_pairs (400), extra_clean (600)."""
    val_cfg = ctx.config.validation
    n_norm = int(val_cfg["normalization_clean"])
    n_cal = int(val_cfg["calibration_clean"])
    n_pairs = int(val_cfg["pairs"])
    n_extra = int(val_cfg["extra_clean"])
    n_keys = int(val_cfg["keys"])
    total_groups = n_norm + n_cal + n_pairs + n_extra

    pool_path = Path(ctx.config.inputs["prompt_pool_path"]) if ctx.config.inputs.get("prompt_pool_path") else None
    all_rows = build_prompt_cohort("VALIDATE", total_groups, prompt_pool_path=pool_path, seed_offset=500000)

    c0 = n_norm
    c1 = c0 + n_cal
    c2 = c1 + n_pairs

    norm_rows = [{**r, "role": "norm_clean", "key_slot": i % n_keys} for i, r in enumerate(all_rows[:c0])]
    cal_rows = [{**r, "role": "cal_clean", "key_slot": i % n_keys} for i, r in enumerate(all_rows[c0:c1])]
    pair_rows = [{**r, "role": "eval_pair", "key_slot": i % n_keys} for i, r in enumerate(all_rows[c1:c2])]
    extra_rows = [{**r, "role": "extra_clean", "key_slot": i % n_keys} for i, r in enumerate(all_rows[c2:])]
    return {
        "norm_clean": norm_rows,
        "cal_clean": cal_rows,
        "eval_pair": pair_rows,
        "extra_clean": extra_rows,
    }


def run_validation_shard(
    ctx: RunContext,
    repo_root: Path,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute this worker's 50% shard of G6 validation. Never prints final metrics during execution."""
    cand_path = ctx.manifest_dir / "candidate.yaml"
    if not dry_run and not cand_path.is_file():
        return {"stage": "VALIDATE", "status": "BLOCKED", "reason_code": "G6_MISSING_LOCKED_CANDIDATE"}

    val_cfg = ctx.config.validation
    transforms = list(val_cfg["transforms"])
    n_total_imgs = int(val_cfg["normalization_clean"]) + int(val_cfg["calibration_clean"]) + 2 * int(val_cfg["pairs"]) + int(val_cfg["extra_clean"])

    if dry_run:
        shard_imgs = n_total_imgs // ctx.shard.total + (1 if ctx.shard.index < (n_total_imgs % ctx.shard.total) else 0)
        return {
            "stage": "VALIDATE",
            "status": "DRY_RUN",
            "worker": ctx.shard.worker_name,
            "total_images": n_total_imgs,
            "shard_images": shard_imgs,
            "shard_reencodes": shard_imgs * len(transforms),
        }

    if not torch.cuda.is_available():
        return {"stage": "VALIDATE", "status": "PAUSED_GPU", "reason_code": "G6_NO_CUDA"}

    candidate = yaml.safe_load(cand_path.read_text(encoding="utf-8"))
    cohorts = build_validation_manifest(ctx)
    all_work = cohorts["norm_clean"] + cohorts["cal_clean"] + cohorts["eval_pair"] + cohorts["extra_clean"]
    my_work = ctx.shard.filter_items(all_work)

    n_keys = int(val_cfg["keys"])
    n_wrong = int(val_cfg.get("wrong_keys_per_image", 5))
    val_keys = [
        ctx.vault.ensure_key(
            f"val_key_{k}",
            seed_material=f"{ctx.config.campaign}|val_key_{k}|{candidate['candidate_hash']}",
        )
        for k in range(n_keys)
    ]
    wrong_keys = [
        ctx.vault.ensure_key(
            f"val_wrong_key_{k}",
            seed_material=f"{ctx.config.campaign}|val_wrong_key_{k}|{candidate['candidate_hash']}",
        )
        for k in range(n_wrong)
    ]

    runtime = _load_infinity_runtime(ctx, repo_root)
    bank = FeatureBank(groups=("F3",), cyclic=True, centered=False)
    target_scales = (2, 12)
    kappa = 0.25

    # Fit shared normalization on norm_clean (deterministic across both workers)
    norm_codes: list[list[torch.Tensor]] = [[] for _ in range(len(runtime.schedule))]
    for item in cohorts["norm_clean"]:
        im, _, _ = runtime.generate(item["prompt"], item["seed"], record=False)
        for s_i, bt in enumerate(runtime.encode(im)):
            norm_codes[s_i].append(bt.cpu())
    stacked_norm = [torch.cat(lst, dim=0) for lst in norm_codes]
    norm_feats = bank.extract(stacked_norm, soft=False)

    readers = [fit_reader(norm_feats, k_raw, runtime.codec_id, indices=list(target_scales)) for k_raw, _ in val_keys]
    wrong_readers = [fit_reader(norm_feats, k_raw, runtime.codec_id, indices=list(target_scales)) for k_raw, _ in wrong_keys]

    completed_ids = ctx.load_completed_work_ids()
    done = 0
    total_gpu_sec = 0.0

    for item in my_work:
        gid = item["group_id"]
        role = item["role"]
        k_slot = int(item["key_slot"])
        wid = make_work_id(ctx.config.campaign, "VALIDATE", gid, candidate["candidate_hash"], val_keys[k_slot][1])
        rec_file = ctx.shard_dir / "metrics" / f"validate_{gid}.json"
        if wid in completed_ids and rec_file.is_file():
            done += 1
            continue

        img_c, _, tm_c = runtime.generate(item["prompt"], item["seed"], record=False)
        gpu_s = float(tm_c["seconds"])
        scores_clean: dict[str, float] = {}
        for tr in transforms:
            im_t = img_c if tr == "original" else transformed(img_c, tr, seed=item["seed"])
            fvs = bank.extract([c.cpu() for c in runtime.encode(im_t)], soft=False)
            scores_clean[tr] = float(readers[k_slot].score(fvs).item())

        scores_marked: dict[str, float] | None = None
        scores_wrong: dict[str, list[float]] | None = None
        if role == "eval_pair":
            with f3_guidance_hook(runtime, readers[k_slot], target_scales=target_scales, kappa=kappa):
                img_wm, _, tm_wm = runtime.generate(item["prompt"], item["seed"], record=False)
            gpu_s += float(tm_wm["seconds"])
            scores_marked = {}
            scores_wrong = {}
            for tr in transforms:
                im_t = img_wm if tr == "original" else transformed(img_wm, tr, seed=item["seed"])
                fvs = bank.extract([c.cpu() for c in runtime.encode(im_t)], soft=False)
                scores_marked[tr] = float(readers[k_slot].score(fvs).item())
                scores_wrong[tr] = [float(wr.score(fvs).item()) for wr in wrong_readers]

        total_gpu_sec += gpu_s
        rec = {
            "group_id": gid,
            "role": role,
            "key_slot": k_slot,
            "seed": item["seed"],
            "clean_scores": scores_clean,
            "marked_scores": scores_marked,
            "wrong_scores": scores_wrong,
            "gpu_seconds": gpu_s,
        }
        atomic_write_json(rec_file, rec)
        ctx.append_ledger({
            "work_id": wid,
            "stage": "VALIDATE",
            "role": role,
            "group_id": gid,
            "status": "COMPLETED",
            "gpu_seconds": gpu_s,
        })
        done += 1
        eta_s = (total_gpu_sec / done) * (len(my_work) - done) if done > 0 else 0.0
        if done == 1 or done % 10 == 0 or done == len(my_work):
            print(
                f"[G6 Validate] {done}/{len(my_work)} ({100*done/max(1, len(my_work)):.0f}%) | "
                f"group={gid} ({role}) | {gpu_s:.1f}s | ETA={eta_s/60:.1f}m",
                flush=True,
            )
        # Only log progress count / health — NEVER leak final scores during execution
        ctx.update_worker_status(
            stage="VALIDATE",
            status="RUNNING",
            planned=len(my_work),
            completed=done,
            current_group_id=gid,
            gpu_seconds=total_gpu_sec,
        )

    return {
        "stage": "VALIDATE",
        "status": "SHARD_DONE",
        "worker": ctx.shard.worker_name,
        "groups_completed": done,
        "gpu_seconds": round(total_gpu_sec, 2),
    }


def aggregate_validation_shards(ctx: RunContext) -> dict[str, Any]:
    """Merge all worker shards for G6 and compute final locked P2_GATE & RELEASE_READY."""
    files = sorted((ctx.run_dir / "shards").glob("*/metrics/validate_*.json"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    if not records:
        return {"stage": "VALIDATE", "status": "MISSING_SHARDS"}

    cal_recs = [r for r in records if r["role"] == "cal_clean"]
    pair_recs = [r for r in records if r["role"] == "eval_pair"]
    extra_recs = [r for r in records if r["role"] == "extra_clean"]
    all_fpr_clean = pair_recs + extra_recs

    transforms = list(ctx.config.validation["transforms"])
    alpha = float(ctx.config.threshold.get("nominal_fpr", 0.01))
    boot_rep = int(ctx.config.bootstrap.get("replicates", 10000))
    boot_seed = int(ctx.config.bootstrap.get("seed", 20261207))

    cond_metrics: dict[str, dict[str, Any]] = {}
    for tr in transforms:
        cal_s = np.array([r["clean_scores"][tr] for r in cal_recs], dtype=np.float64)
        th = conformal_threshold(cal_s, alpha=alpha)
        t_val = th["value"] if th["value"] is not None else float(np.max(cal_s))

        pair_clean_s = np.array([r["clean_scores"][tr] for r in pair_recs], dtype=np.float64)
        pair_marked_s = np.array([r["marked_scores"][tr] for r in pair_recs], dtype=np.float64)
        pair_wrong_s = np.array([w for r in pair_recs for w in r["wrong_scores"][tr]], dtype=np.float64)
        fpr_clean_s = np.array([r["clean_scores"][tr] for r in all_fpr_clean], dtype=np.float64)

        tp = int((pair_marked_s > t_val).sum())
        fp = int((fpr_clean_s > t_val).sum())
        n_pos = len(pair_marked_s)
        n_neg = len(fpr_clean_s)

        auc_clean_paired = roc_auc_fast(pair_clean_s, pair_marked_s)
        auc_clean_1000 = roc_auc_fast(fpr_clean_s, pair_marked_s)
        auc_wrong = roc_auc_fast(pair_wrong_s, pair_marked_s)
        # Historical 1:5 comparability: 400 paired clean + 2,000 wrong scores
        auc_pooled_1to5 = roc_auc_fast(np.concatenate([pair_clean_s, pair_wrong_s]), pair_marked_s)

        gids = [r["group_id"] for r in pair_recs]
        gid_idx = {g: i for i, g in enumerate(gids)}
        boot_auc = cluster_bootstrap_metric(
            gids,
            lambda gs: roc_auc_fast(pair_clean_s[[gid_idx[g] for g in gs]], pair_marked_s[[gid_idx[g] for g in gs]]),
            replicates=boot_rep,
            seed=boot_seed,
        )

        cond_metrics[tr] = {
            "threshold": t_val,
            "threshold_order_k": th["order_k"],
            "n_cal": len(cal_s),
            "tp": tp,
            "n_pos": n_pos,
            "tpr": tp / max(1, n_pos),
            "tpr_lower95": clopper_pearson_one_sided_lower(tp, max(1, n_pos)),
            "fp": fp,
            "n_neg": n_neg,
            "fpr": fp / max(1, n_neg),
            "fpr_upper95": clopper_pearson_one_sided_upper(fp, max(1, n_neg)),
            "auroc_clean": auc_clean_paired,
            "auroc_clean_1000": auc_clean_1000,
            "auroc_clean_lower95": boot_auc["lower95"],
            "auroc_clean_ci95": boot_auc["ci95"],
            "auroc_wrong": auc_wrong,
            "auroc_pooled": auc_pooled_1to5,
            **roc_low_fpr_tail(fpr_clean_s, pair_marked_s),
        }

    # Check if blind review was already finalized
    blind_file = ctx.metrics_dir / "blind_review_result.json"
    quality_passed: bool | None = None
    if blind_file.is_file():
        quality_passed = bool(json.loads(blind_file.read_text(encoding="utf-8")).get("passed", False))

    decision = evaluate_p2_and_release_gates(cond_metrics, ctx.config.gates, quality_passed=quality_passed)
    summary = {
        "stage": "VALIDATE",
        "status": decision["decision"],
        "counts": {
            "cal_clean": len(cal_recs),
            "eval_pairs": len(pair_recs),
            "extra_clean": len(extra_recs),
            "total_fpr_clean": len(all_fpr_clean),
        },
        "conditions": cond_metrics,
        "decision": decision,
        "timestamp": utc_now(),
    }
    atomic_write_json(ctx.metrics_dir / "validation_summary.json", summary)

    md = [
        "# G6 — Independent Validation Report",
        f"- **Decision:** `{decision['decision']}` (P2_GATE: `{'PASS' if decision['p2_gate_pass'] else 'FAIL'}`)",
        "",
        "| Condition | TPR (Lower95) | FPR (Upper95) | AUROC Clean (Lower95) | AUROC Wrong | AUROC Pooled (1:5) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tr, m in cond_metrics.items():
        md.append(
            f"| `{tr}` | {m['tpr']:.4f} ({m['tpr_lower95']:.4f}) | {m['fpr']:.4f} ({m['fpr_upper95']:.4f}) "
            f"| {m['auroc_clean']:.4f} ({m['auroc_clean_lower95']:.4f}) | {m['auroc_wrong']:.4f} | {m['auroc_pooled']:.4f} |"
        )
    atomic_write_text(ctx.reports_dir / "validation_report.md", "\n".join(md) + "\n")
    return summary
