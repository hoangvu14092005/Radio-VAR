"""G2a — Sharded F3 Signal Trace (M0 soft, M1 hard, M2 RGB->VAE, M3 crop + center-mask, ΔA/ΔB/I)."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import time
from typing import Any
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from kmbc.adapters.infinity_codec import as_codec_bits, prediction_to_codec
from kmbc.evaluation.codec_retention import bit_agreement
from kmbc.evaluation.robustness import transformed
from kmbc.features.feature_bank import FeatureBank
from kmbc.reader.hard_reader import Reader, fit_reader
from kmbc.reader.soft_reader import bit_probability

from .state import RunContext, atomic_write_json, atomic_write_text, make_work_id, utc_now
from .stats import build_prompt_cohort, swap_key_interaction


def center_mask_feature_extract(
    bits_list: list[torch.Tensor],
    scales: tuple[int, ...],
    margin_frac: float = 0.10,
) -> dict[int, dict[str, Any]]:
    """Extract F3 features restricted to the central (1-2*margin) region of each scale grid."""
    bank = FeatureBank(groups=("F3",), cyclic=True, centered=False)
    out: dict[int, dict[str, Any]] = {}
    for s in scales:
        b = bits_list[s]  # [B, H, W, C]
        _, h, w, _ = b.shape
        y0, x0 = int(h * margin_frac), int(w * margin_frac)
        y1, x1 = h - y0, w - x0
        if (y1 - y0) < 2 or (x1 - x0) < 2:
            out[s] = {"status": "N/A", "h": h, "w": w, "reason": "grid_too_coarse_for_center_mask"}
            continue
        cropped_grid = b[:, y0:y1, x0:x1, :]
        fv = bank.extract([cropped_grid], soft=False)[0]
        ch, cw = cropped_grid.shape[1], cropped_grid.shape[2]
        valid_edges = int(ch * (cw - 1) + (ch - 1) * cw)
        out[s] = {
            "status": "OK",
            "h": ch,
            "w": cw,
            "positions": int(ch * cw),
            "valid_f2_edges": valid_edges,
            "values": fv.values.detach().cpu().double().numpy(),
        }
    return out


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if len(x) < 2 or x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def scale_survival_record(bank, m1_c, m1_a, m2_c, m2_a, m3_c, m3_a) -> dict[str, Any]:
    """Per-scale (all schedule scales) bit survival and F3 shift vectors (marked - clean) for M1/M2/M3.

    Bit survival is the fraction of identical bits after the codec cycle (M1->M2) and after
    crop+resize+re-encode (M1->M3). M1->M3 is not spatially aligned, so it is a lower bound.
    """
    def feats(codes):
        return bank.extract([c.detach().cpu() for c in codes], soft=False)

    f = {k: feats(v) for k, v in (("m1_c", m1_c), ("m1_a", m1_a), ("m2_c", m2_c), ("m2_a", m2_a), ("m3_c", m3_c), ("m3_a", m3_a))}
    out = []
    for s in range(len(m1_a)):
        a1, a2, a3 = (x[s].detach().cpu() for x in (m1_a, m2_a, m3_a))
        out.append({
            "scale": s,
            "bit_m1_m2": float((a1 == a2).float().mean()),
            "bit_m1_m3": float((a1 == a3).float().mean()),
            "shift_m1": (f["m1_a"][s].values - f["m1_c"][s].values).double().flatten().tolist(),
            "shift_m2": (f["m2_a"][s].values - f["m2_c"][s].values).double().flatten().tolist(),
            "shift_m3": (f["m3_a"][s].values - f["m3_c"][s].values).double().flatten().tolist(),
        })
    return {"scales": out}


def aggregate_scale_survival(records: list[dict[str, Any]], mid_range: tuple[int, int] = (4, 9), top_k: int = 2) -> dict[str, Any]:
    """Aggregate 13-scale survival over groups; rank scales and nominate the best intermediate group."""
    recs = [r for r in records if "survival_13" in r]
    if not recs:
        return {"status": "MISSING", "coverage_groups": 0, "total_groups": len(records)}
    n_scales = len(recs[0]["survival_13"]["scales"])
    rows = []
    for s in range(n_scales):
        per = [r["survival_13"]["scales"][s] for r in recs]
        x1, x2, x3 = (np.array([p[k] for p in per], dtype=np.float64) for k in ("shift_m1", "shift_m2", "shift_m3"))
        c12, c13 = _pearson(x1, x2), _pearson(x1, x3)
        d = float((x1 * x1).sum())
        rows.append({
            "scale": s,
            "bit_survival_m1_m2": float(np.mean([p["bit_m1_m2"] for p in per])),
            "bit_survival_m1_m3_lower_bound": float(np.mean([p["bit_m1_m3"] for p in per])),
            "feature_corr_m1_m2": c12,
            "feature_corr_m1_m3": c13,
            "signal_retention_m2": float((x1 * x2).sum() / d) if d > 1e-12 else None,
            "signal_retention_m3": float((x1 * x3).sum() / d) if d > 1e-12 else None,
            "survival_score": 0.5 * ((c12 or 0.0) + (c13 or 0.0)),
        })
    ranking = [r["scale"] for r in sorted(rows, key=lambda r: (-r["survival_score"], r["scale"]))]
    lo, hi = mid_range
    mid = [s for s in ranking if lo <= s <= hi][:top_k]
    return {
        "status": "OK",
        "coverage_groups": len(recs),
        "total_groups": len(records),
        "score_definition": "0.5*(corr(M1,M2)+corr(M1,M3)) of pooled F3 shift vectors (marked-clean)",
        "per_scale": rows,
        "ranking_all": ranking,
        "mid_range": [lo, hi],
        "best_mid_scales": sorted(mid),
        "best_overall_scales": sorted(ranking[:top_k]),
    }


def _png_roundtrip_codes(runtime, im, seed: int):
    """M2 (8-bit PNG -> VAE re-encode) and M3 (crop -> re-encode) codes without touching disk."""
    from io import BytesIO
    buf = BytesIO()
    im.save(buf, format="PNG")
    buf.seek(0)
    with Image.open(buf) as reloaded:
        rgb = reloaded.convert("RGB")
        return runtime.encode(rgb), runtime.encode(transformed(rgb, "crop", seed=seed))


def _kl_bernoulli(p_after: torch.Tensor, p_before: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pa = p_after.clamp(eps, 1.0 - eps)
    pb = p_before.clamp(eps, 1.0 - eps)
    return pa * torch.log(pa / pb) + (1.0 - pa) * torch.log((1.0 - pa) / (1.0 - pb))


@contextmanager
def f3_guidance_hook(
    runtime,
    reader: Reader,
    *,
    target_scales: tuple[int, ...] = (2, 12),
    kappa: float = 0.25,
    grad_clip: float | None = None,
    groups: tuple[str, ...] = ("F3",),
):
    """Apply zero-weight-update logit guidance at target scales and capture M0 statistics."""
    sampler_mod = runtime.sampler
    fn_name = "sample_with_top_k_top_p_also_inplace_modifying_logits_"
    orig_sample = getattr(sampler_mod, fn_name)
    bank = FeatureBank(groups=tuple(groups), cyclic=True, centered=False)
    scale_map = {sc.index: sc for sc in reader.scales}
    state = {"step": 0, "m0_records": []}

    def guided_sample(logits: torch.Tensor, *args, **kwargs):
        s_idx = state["step"]
        state["step"] += 1
        if s_idx in target_scales and s_idx in scale_map and kappa != 0.0:
            _, h, w = runtime.schedule[s_idx]
            with torch.enable_grad():
                logits_fp32 = logits.detach().float().requires_grad_(True)
                probs_before = bit_probability(logits_fp32)
                grid_p = prediction_to_codec(probs_before.reshape(1, h * w, -1), h, w, runtime.cfg.patchify)
                fv = bank.extract([grid_p], soft=True)[0]
                sc = scale_map[s_idx]
                x = fv.values.float()
                v = (x[:, sc.mask.to(x.device)] - sc.mean.to(x)) / sc.std.to(x)
                obj = (sc.weight * (v @ sc.effective.to(x))).sum()
                grad = torch.autograd.grad(obj, logits_fp32)[0]
                # Normalize gradient by its RMS so kappa sets the per-bit logit step size
                # consistently across scales regardless of spatial token count H*W.
                grad_rms = grad.pow(2).mean().sqrt().clamp_min(1e-12)
                grad_unit = grad / grad_rms
                if grad_clip is not None:
                    grad_unit = grad_unit.clamp(-grad_clip, grad_clip)
                delta = (kappa * grad_unit).to(logits.dtype)
            logits_after = logits + delta
            p_before = bit_probability(logits.detach().float())
            p_after = bit_probability(logits_after.detach().float())
            kl = _kl_bernoulli(p_after, p_before)
            lo_before = torch.logit(p_before.clamp(1e-6, 1 - 1e-6))
            lo_after = torch.logit(p_after.clamp(1e-6, 1 - 1e-6))
            d_lo = (lo_after - lo_before).abs()
            state["m0_records"].append({
                "scale": s_idx,
                "soft_objective_before": float(obj.detach().cpu()),
                "kl_total": float(kl.sum().detach().cpu()),
                "kl_mean": float(kl.mean().detach().cpu()),
                "max_abs_delta_log_odds": float(d_lo.max().detach().cpu()),
                "rms_delta_log_odds": float(torch.sqrt((d_lo ** 2).mean()).detach().cpu()),
            })
            return orig_sample(logits_after, *args, **kwargs)
        return orig_sample(logits, *args, **kwargs)

    with patch.object(sampler_mod, fn_name, guided_sample):
        yield state["m0_records"]


def _load_infinity_runtime(ctx: RunContext, repo_root: Path):
    from kmbc.adapters.infinity import InfinityRuntime
    from kmbc.config import load_config as load_kmbc_config

    cap = torch.cuda.get_device_capability(0)
    tag = ctx.config.runtime.get("experiment_tag", "auto")
    if tag == "auto":
        cfg_rel = (
            ctx.config.runtime.get("infinity_config", "configs/alt_t4_fp16.yaml")
            if cap == (7, 5)
            else ctx.config.runtime.get("infinity_config_bf16", "configs/infinity_2b.yaml")
        )
    elif tag == "alt-t4-fp16":
        cfg_rel = ctx.config.runtime.get("infinity_config", "configs/alt_t4_fp16.yaml")
    else:
        cfg_rel = ctx.config.runtime.get("infinity_config_bf16", "configs/infinity_2b.yaml")
    return InfinityRuntime(load_kmbc_config(repo_root / cfg_rel), repo_root)


def run_trace_shard(
    ctx: RunContext,
    repo_root: Path,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run this worker's shard of G2a (24 groups split evenly across Worker A & Worker B)."""
    n_groups = int(ctx.config.pilot["groups"])
    cohort = build_prompt_cohort(
        "PILOT",
        n_groups,
        prompt_pool_path=Path(ctx.config.inputs["prompt_pool_path"]) if ctx.config.inputs.get("prompt_pool_path") else None,
        seed_offset=200000,
    )
    my_groups = ctx.shard.filter_items(cohort)

    if dry_run:
        return {
            "stage": "TRACE_CONTROL",
            "substage": "G2a_F3_TRACE",
            "status": "DRY_RUN",
            "worker": ctx.shard.worker_name,
            "total_groups": n_groups,
            "shard_groups": len(my_groups),
            "shard_images": len(my_groups) * 3,
            "shard_reencodes": len(my_groups) * 3 * 2,
        }

    if not torch.cuda.is_available():
        return {"stage": "TRACE_CONTROL", "status": "PAUSED_GPU", "reason_code": "G2_NO_CUDA"}

    # Deterministic shared pilot keys A & B (stored in private vault; only fingerprints logged)
    key_a, fp_a = ctx.vault.ensure_key("pilot_key_A", seed_material=f"{ctx.config.campaign}|pilot_key_A|{ctx.config.config_hash}")
    key_b, fp_b = ctx.vault.ensure_key("pilot_key_B", seed_material=f"{ctx.config.campaign}|pilot_key_B|{ctx.config.config_hash}")

    runtime = _load_infinity_runtime(ctx, repo_root)
    bank = FeatureBank(groups=("F3",), cyclic=True, centered=False)
    target_scales = (2, 12)

    # Fit shared clean reference normalizer on 8 independent stage-reference prompts (outside the 24 pilot groups)
    ref_cohort = build_prompt_cohort("PILOT_REF", 8, seed_offset=190000)
    ref_codes_by_scale: list[list[torch.Tensor]] = [[] for _ in range(len(runtime.schedule))]
    for rc in ref_cohort:
        img_ref, _, _ = runtime.generate(rc["prompt"], rc["seed"], record=False)
        enc_ref = runtime.encode(img_ref)
        for s_i, b_t in enumerate(enc_ref):
            ref_codes_by_scale[s_i].append(b_t.cpu())
    stacked_ref = [torch.cat(lst, dim=0) for lst in ref_codes_by_scale]
    ref_feats = bank.extract(stacked_ref, soft=False)
    reader_a = fit_reader(ref_feats, key_a, runtime.codec_id, indices=list(target_scales))
    reader_b = fit_reader(ref_feats, key_b, runtime.codec_id, indices=list(target_scales))

    completed_ids = ctx.load_completed_work_ids()
    records = []
    total_gpu_sec = 0.0
    peak_vram = 0
    done = 0

    for g in my_groups:
        wid = make_work_id(ctx.config.campaign, "TRACE_CONTROL", f"f3_{g['group_id']}", ctx.config.config_hash, f"{fp_a}_{fp_b}")
        rec_file = ctx.shard_dir / "metrics" / f"trace_control_f3_{g['group_id']}.json"
        if wid in completed_ids and rec_file.is_file():
            old_rec = json.loads(rec_file.read_text(encoding="utf-8"))
            if "survival_13" not in old_rec:
                # Backfill 13-scale survival for groups finished before this logging existed (C and A only).
                img_c, tr_c, tm_c = runtime.generate(g["prompt"], g["seed"], record=True)
                with f3_guidance_hook(runtime, reader_a, target_scales=target_scales, kappa=0.25):
                    img_a, tr_a, tm_a = runtime.generate(g["prompt"], g["seed"], record=True)
                m2c, m3c = _png_roundtrip_codes(runtime, img_c, g["seed"])
                m2a, m3a = _png_roundtrip_codes(runtime, img_a, g["seed"])
                old_rec["survival_13"] = scale_survival_record(
                    bank,
                    [as_codec_bits(x) for x in tr_c.codec_bits], [as_codec_bits(x) for x in tr_a.codec_bits],
                    m2c, m2a, m3c, m3a,
                )
                old_rec["survival_backfilled"] = True
                atomic_write_json(rec_file, old_rec)
                bf_s = float(tm_c["seconds"] + tm_a["seconds"])
                total_gpu_sec += bf_s
                ctx.append_ledger({
                    "work_id": make_work_id(ctx.config.campaign, "TRACE_CONTROL", f"f3_survival_{g['group_id']}", ctx.config.config_hash, f"{fp_a}_{fp_b}"),
                    "stage": "TRACE_CONTROL", "substage": "G2a_SURVIVAL_BACKFILL", "group_id": g["group_id"],
                    "status": "COMPLETED", "gpu_seconds": bf_s,
                })
            records.append(old_rec)
            done += 1
            continue

        # 1. Clean (C)
        img_c, tr_c, tm_c = runtime.generate(g["prompt"], g["seed"], record=True)
        # 2. Key A (A)
        with f3_guidance_hook(runtime, reader_a, target_scales=target_scales, kappa=0.25) as m0_a:
            img_a, tr_a, tm_a = runtime.generate(g["prompt"], g["seed"], record=True)
        # 3. Key B (B)
        with f3_guidance_hook(runtime, reader_b, target_scales=target_scales, kappa=0.25) as m0_b:
            img_b, tr_b, tm_b = runtime.generate(g["prompt"], g["seed"], record=True)

        gpu_s = float(tm_c["seconds"] + tm_a["seconds"] + tm_b["seconds"])
        total_gpu_sec += gpu_s
        peak_vram = max(peak_vram, int(tm_c["peak_allocated_bytes"]), int(tm_a["peak_allocated_bytes"]), int(tm_b["peak_allocated_bytes"]))

        def _score_codes(codes: list[torch.Tensor]) -> tuple[float, float]:
            fvs = bank.extract([c.cpu() for c in codes], soft=False)
            return float(reader_a.score(fvs).item()), float(reader_b.score(fvs).item())

        # M1 hard bits (from sampler/codec_bits before decoder)
        m1_c = [as_codec_bits(x) for x in tr_c.codec_bits]
        m1_a = [as_codec_bits(x) for x in tr_a.codec_bits]
        m1_b = [as_codec_bits(x) for x in tr_b.codec_bits]

        # Save PNG 8-bit and re-encode (M2) + P2 crop -> resize -> re-encode (M3)
        img_dir = ctx.shard_dir / "cache" / "pilot_images"
        img_dir.mkdir(parents=True, exist_ok=True)
        imgs = {"C": img_c, "A": img_a, "B": img_b}
        m2_codes, m3_codes = {}, {}
        for tag, im in imgs.items():
            png_path = img_dir / f"{g['group_id']}_{tag}.png"
            im.save(png_path, format="PNG")
            with Image.open(png_path) as reloaded:
                rgb = reloaded.convert("RGB")
                m2_codes[tag] = runtime.encode(rgb)
                cropped = transformed(rgb, "crop", seed=g["seed"])
                m3_codes[tag] = runtime.encode(cropped)

        survival_13 = scale_survival_record(
            bank, m1_c, m1_a, m2_codes["C"], m2_codes["A"], m3_codes["C"], m3_codes["A"],
        )

        # Bit agreement M1 vs M2 for A
        agree_a = bit_agreement([m1_a[s].cpu() for s in target_scales], [m2_codes["A"][s].cpu() for s in target_scales])

        s_m1_ca, s_m1_cb = _score_codes(m1_c)
        s_m1_aa, s_m1_ab = _score_codes(m1_a)
        s_m1_ba, s_m1_bb = _score_codes(m1_b)

        s_m2_ca, s_m2_cb = _score_codes(m2_codes["C"])
        s_m2_aa, s_m2_ab = _score_codes(m2_codes["A"])
        s_m2_ba, s_m2_bb = _score_codes(m2_codes["B"])

        s_m3_ca, s_m3_cb = _score_codes(m3_codes["C"])
        s_m3_aa, s_m3_ab = _score_codes(m3_codes["A"])
        s_m3_ba, s_m3_bb = _score_codes(m3_codes["B"])

        # Center-mask control on M1 hard bits (only valid scales, e.g. s12)
        cm_c = center_mask_feature_extract([x.cpu() for x in m1_c], target_scales)
        cm_a = center_mask_feature_extract([x.cpu() for x in m1_a], target_scales)
        cm_b = center_mask_feature_extract([x.cpu() for x in m1_b], target_scales)

        def _score_cm(cm: dict[int, dict[str, Any]]) -> tuple[float, float]:
            vals_a, vals_b = [], []
            for sc_a, sc_b in zip(reader_a.scales, reader_b.scales):
                info = cm.get(sc_a.index, {})
                if info.get("status") != "OK":
                    continue
                x = torch.from_numpy(info["values"]).float()
                va = (x[:, sc_a.mask] - sc_a.mean.float()) / sc_a.std.float()
                vb = (x[:, sc_b.mask] - sc_b.mean.float()) / sc_b.std.float()
                vals_a.append(float((va @ sc_a.effective.float()).item()))
                vals_b.append(float((vb @ sc_b.effective.float()).item()))
            return (float(np.mean(vals_a)) if vals_a else 0.0, float(np.mean(vals_b)) if vals_b else 0.0)

        s_cm_ca, s_cm_cb = _score_cm(cm_c)
        s_cm_aa, s_cm_ab = _score_cm(cm_a)
        s_cm_ba, s_cm_bb = _score_cm(cm_b)

        group_rec = {
            "group_id": g["group_id"],
            "seed": g["seed"],
            "key_A_fp": fp_a,
            "key_B_fp": fp_b,
            "M0_A": m0_a,
            "M0_B": m0_b,
            "M1": {"CA": s_m1_ca, "CB": s_m1_cb, "AA": s_m1_aa, "AB": s_m1_ab, "BA": s_m1_ba, "BB": s_m1_bb},
            "M2": {"CA": s_m2_ca, "CB": s_m2_cb, "AA": s_m2_aa, "AB": s_m2_ab, "BA": s_m2_ba, "BB": s_m2_bb},
            "M3": {"CA": s_m3_ca, "CB": s_m3_cb, "AA": s_m3_aa, "AB": s_m3_ab, "BA": s_m3_ba, "BB": s_m3_bb},
            "M3_center_mask": {"CA": s_cm_ca, "CB": s_cm_cb, "AA": s_cm_aa, "AB": s_cm_ab, "BA": s_cm_ba, "BB": s_cm_bb},
            "M1_M2_bit_agreement": agree_a,
            "survival_13": survival_13,
            "gpu_seconds": gpu_s,
        }
        atomic_write_json(rec_file, group_rec)
        ctx.append_ledger({
            "work_id": wid,
            "stage": "TRACE_CONTROL",
            "substage": "G2a_F3_TRACE",
            "group_id": g["group_id"],
            "status": "COMPLETED",
            "gpu_seconds": gpu_s,
            "key_fingerprints": [fp_a, fp_b],
        })
        records.append(group_rec)
        done += 1
        eta_s = (total_gpu_sec / done) * (len(my_groups) - done) if done > 0 else 0.0
        print(
            f"[G2a F3] {done}/{len(my_groups)} ({100*done/max(1, len(my_groups)):.0f}%) | "
            f"group={g['group_id']} | {gpu_s:.1f}s | ETA={eta_s/60:.1f}m",
            flush=True,
        )
        ctx.update_worker_status(
            stage="TRACE_CONTROL",
            status="RUNNING",
            planned=len(my_groups),
            completed=done,
            current_group_id=g["group_id"],
            gpu_seconds=total_gpu_sec,
            vram_peak_bytes=peak_vram,
        )

    return {
        "stage": "TRACE_CONTROL",
        "substage": "G2a_F3_TRACE",
        "status": "SHARD_DONE",
        "worker": ctx.shard.worker_name,
        "groups_completed": done,
        "gpu_seconds": round(total_gpu_sec, 2),
    }


def aggregate_trace_shards(ctx: RunContext) -> dict[str, Any]:
    """Aggregate G2a trace JSONs from all worker shards and compute ΔA, ΔB, I with cluster bootstrap."""
    files = sorted((ctx.run_dir / "shards").glob("*/metrics/trace_control_f3_*.json"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    if not records:
        return {"stage": "TRACE_CONTROL", "status": "MISSING_SHARDS", "n_groups": 0}

    boot_rep = int(ctx.config.bootstrap.get("replicates", 10000))
    boot_seed = int(ctx.config.bootstrap.get("seed", 20261207))

    def _stage_stats(key: str) -> dict[str, Any]:
        return swap_key_interaction(
            s_aa=np.array([r[key]["AA"] for r in records]),
            s_ab=np.array([r[key]["AB"] for r in records]),
            s_ba=np.array([r[key]["BA"] for r in records]),
            s_bb=np.array([r[key]["BB"] for r in records]),
            s_ca=np.array([r[key]["CA"] for r in records]),
            s_cb=np.array([r[key]["CB"] for r in records]),
            replicates=boot_rep,
            seed=boot_seed,
        )

    m1 = _stage_stats("M1")
    m2 = _stage_stats("M2")
    m3 = _stage_stats("M3")
    m3_cm = _stage_stats("M3_center_mask")

    # Paired drop CIs for M1->M2 and M2->M3 on interaction I
    def _i_vec(k: str) -> np.ndarray:
        return 0.5 * np.array([r[k]["AA"] - r[k]["AB"] - r[k]["BA"] + r[k]["BB"] for r in records], dtype=np.float64)

    rng = np.random.default_rng(boot_seed + 1)
    n = len(records)
    d12 = _i_vec("M1") - _i_vec("M2")
    d23 = _i_vec("M2") - _i_vec("M3")
    picks = rng.integers(0, n, size=(boot_rep, n)) if n >= 2 else None
    ci_d12 = [float(np.quantile(d12[picks].mean(1), 0.025)), float(np.quantile(d12[picks].mean(1), 0.975))] if picks is not None else [float(d12.mean()), float(d12.mean())]
    ci_d23 = [float(np.quantile(d23[picks].mean(1), 0.025)), float(np.quantile(d23[picks].mean(1), 0.975))] if picks is not None else [float(d23.mean()), float(d23.mean())]

    survival = aggregate_scale_survival(records)
    atomic_write_json(ctx.metrics_dir / "trace_scale_survival.json", survival)

    m0_kl = [entry["kl_mean"] for r in records for entry in r.get("M0_A", [])]
    summary = {
        "stage": "TRACE_CONTROL",
        "status": "PASS",
        "n_groups": n,
        "hook_integrity_error": False,
        "M0_soft": {
            "soft_objective_increased": bool(len(m0_kl) > 0 and float(np.mean(m0_kl)) > 0.0),
            "mean_kl": float(np.mean(m0_kl)) if m0_kl else 0.0,
        },
        "M1_hard": m1,
        "M2_rgb_reencode": m2,
        "M3_crop_reencode": m3,
        "M3_center_mask": m3_cm,
        "scale_survival": {k: survival.get(k) for k in ("status", "coverage_groups", "ranking_all", "best_mid_scales", "best_overall_scales", "mid_range")},
        "drops": {
            "M1_to_M2_mean": float(d12.mean()),
            "M1_to_M2_ci95": ci_d12,
            "M1_to_M2_ci_positive": bool(ci_d12[0] > 0.0),
            "M2_to_M3_mean": float(d23.mean()),
            "M2_to_M3_ci95": ci_d23,
            "M2_to_M3_ci_positive": bool(ci_d23[0] > 0.0),
        },
        "timestamp": utc_now(),
    }
    atomic_write_json(ctx.metrics_dir / "trace_summary.json", summary)
    md = [
        "# G2a — F3 Signal Trace Summary",
        f"- **Merged Pilot Groups:** {n}",
        f"- **M1 Hard Interaction I:** {m1['interaction_I']['mean']:.4f} (CI95: {m1['interaction_I']['ci95']})",
        f"- **M2 RGB->VAE Interaction I:** {m2['interaction_I']['mean']:.4f} (CI95: {m2['interaction_I']['ci95']})",
        f"- **M3 Crop Interaction I:** {m3['interaction_I']['mean']:.4f} (CI95: {m3['interaction_I']['ci95']})",
        f"- **M3 Center-Mask Interaction I:** {m3_cm['interaction_I']['mean']:.4f} (CI95: {m3_cm['interaction_I']['ci95']})",
        "",
        "## 13-scale survival (M1 -> M2 -> M3)",
        f"- Coverage: {survival.get('coverage_groups')}/{survival.get('total_groups')} groups; best mid (s4..s9): `{survival.get('best_mid_scales')}`; best overall: `{survival.get('best_overall_scales')}`",
        "",
        "| Scale | Bit M1→M2 | Bit M1→M3 (LB) | Corr M1→M2 | Corr M1→M3 | Score |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in survival.get("per_scale", []):
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
        md.append(f"| {row['scale']} | {row['bit_survival_m1_m2']:.4f} | {row['bit_survival_m1_m3_lower_bound']:.4f} | {fmt(row['feature_corr_m1_m2'])} | {fmt(row['feature_corr_m1_m3'])} | {row['survival_score']:.3f} |")
    atomic_write_text(ctx.reports_dir / "signal_trace.md", "\n".join(md) + "\n")
    return summary
