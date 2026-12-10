"""Check Round 2 candidates (f1_s2_s6_s8_s12_k050 & k065) with per-image atomic checkpoint/resume:
1. Norm features cached to Drive (never recomputed on resume).
2. Calibration on N independent clean images (saved atomically after EVERY image).
3. CLIP prompt-image alignment delta + visual side-by-side PNG grid (saved after EVERY pair).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn.functional import normalize

from kmbc.evaluation.robustness import transformed
from kmbc.features.feature_bank import FeatureBank
from kmbc.reader.hard_reader import fit_reader

from radio_var.recovery.config import ShardSpec, load_recovery_config
from radio_var.recovery.state import atomic_write_json, resolve_run_context
from radio_var.recovery.stats import build_prompt_cohort, conformal_threshold, roc_auc_fast
from radio_var.recovery.trace import _load_infinity_runtime, f3_guidance_hook


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/recovery_full.yaml"))
    p.add_argument("--run-id", type=str, default="p2_recovery_20261208")
    p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--n-cal", type=int, default=100)
    p.add_argument("--n-quality", type=int, default=12)
    args = p.parse_args()

    repo_root = Path.cwd().resolve()
    cfg = load_recovery_config(args.config, overrides={"inputs.runs_root": str(args.runs_root)})
    ctx = resolve_run_context(cfg, ShardSpec.parse("0/1", "worker_A"), run_id=args.run_id, runs_root=args.runs_root)

    # 1. Load existing Round 2 scores for f1_s2_s6_s8_s12_k050 & k065
    r2_files = sorted((ctx.shard_dir / "metrics").glob("remediate_r2_*.json"))
    if not r2_files:
        raise SystemExit("No remediate_r2_*.json files found!")
    r2_recs = [json.loads(f.read_text(encoding="utf-8")) for f in r2_files]
    print(f"[Check] Loaded {len(r2_recs)} Round 2 groups", flush=True)

    runtime = _load_infinity_runtime(ctx, repo_root)
    bank = FeatureBank(groups=("F1",), cyclic=True, centered=False)
    scales = (2, 6, 8, 12)

    # 2. Rebuild or load cached DEV_NORM_R2 codes (saved to Drive so resume skips 16 norm images)
    dev_keys = [
        ctx.vault.ensure_key(f"dev_r2_key_{k}", seed_material=f"{cfg.campaign}|dev_r2_key_{k}|{cfg.config_hash}")
        for k in range(2)
    ]
    norm_cache_path = ctx.shard_dir / "cache" / "check_r2_norm_codes.pt"
    if norm_cache_path.is_file():
        print(f"[Check Norm] Loaded cached norm codes from {norm_cache_path.name} (skipped 16 images)", flush=True)
        stacked_norm = torch.load(norm_cache_path, map_location="cpu", weights_only=True)
    else:
        norm_cohort = build_prompt_cohort("DEV_NORM_R2", 16, seed_offset=292000)
        norm_codes: list[list[torch.Tensor]] = [[] for _ in range(len(runtime.schedule))]
        for i, nc in enumerate(norm_cohort, 1):
            print(f"[Check Norm] {i}/16", flush=True)
            im, _, _ = runtime.generate(nc["prompt"], nc["seed"], record=False)
            for s_i, bt in enumerate(runtime.encode(im)):
                norm_codes[s_i].append(bt.cpu())
        stacked_norm = [torch.cat(lst, dim=0) for lst in norm_codes]
        norm_cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_pt = norm_cache_path.with_suffix(".tmp.pt")
        torch.save(stacked_norm, tmp_pt)
        os.replace(tmp_pt, norm_cache_path)
    norm_feats = bank.extract(stacked_norm, soft=False)
    readers = [fit_reader(norm_feats, k_raw, runtime.codec_id, indices=list(scales)) for k_raw, _ in dev_keys]

    # 3. Calibrate on N_CAL independent clean images (per-image atomic checkpoint on Drive)
    cal_ckpt_path = ctx.shard_dir / "metrics" / "check_r2_cal_ckpt.json"
    cal_done: dict[str, dict[str, list[float]]] = (
        json.loads(cal_ckpt_path.read_text(encoding="utf-8")) if cal_ckpt_path.is_file() else {}
    )
    cal_cohort = build_prompt_cohort("DEV_CAL_CHECK", args.n_cal, seed_offset=800000)
    already = sum(1 for item in cal_cohort if item["group_id"] in cal_done)
    print(f"[Check Cal] Resuming: {already}/{len(cal_cohort)} already saved on Drive", flush=True)

    t0 = time.perf_counter()
    newly_done = 0
    remaining = len(cal_cohort) - already
    for i, item in enumerate(cal_cohort, 1):
        gid = item["group_id"]
        if gid in cal_done:
            continue
        im_c, _, _ = runtime.generate(item["prompt"], item["seed"], record=False)
        entry = {"original": [], "crop": []}
        for tr in ("original", "crop"):
            im_t = im_c if tr == "original" else transformed(im_c, "crop", seed=item["seed"])
            fvs = bank.extract([c.cpu() for c in runtime.encode(im_t)], soft=False)
            for rd in readers:
                entry[tr].append(float(rd.score(fvs).item()))
        cal_done[gid] = entry
        atomic_write_json(cal_ckpt_path, cal_done)
        newly_done += 1

        if newly_done % 5 == 0 or newly_done == remaining:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        dt = time.perf_counter() - t0
        eta = (dt / newly_done) * (remaining - newly_done)
        print(
            f"[Check Cal] {already + newly_done}/{len(cal_cohort)} "
            f"({100*(already + newly_done)/len(cal_cohort):.0f}%) | saved {gid} | ETA={eta/60:.1f}m",
            flush=True,
        )

    cal_scores = {
        tr: [v for item in cal_cohort for v in cal_done[item["group_id"]][tr]]
        for tr in ("original", "crop")
    }

    cal_summary = {}
    for vid in ("f1_s2_s6_s8_s12_k050", "f1_s2_s6_s8_s12_k065"):
        cal_summary[vid] = {}
        for tr in ("original", "crop"):
            cal_arr = np.array(cal_scores[tr], dtype=np.float64)
            th_01 = conformal_threshold(cal_arr, alpha=0.01)
            th_05 = conformal_threshold(cal_arr, alpha=0.05)
            marked = np.array([v for r in r2_recs for v in r["variant_scores"][vid][tr]["marked"]], dtype=np.float64)
            clean_eval = np.array([v for r in r2_recs for v in r["variant_scores"][vid][tr]["clean"]], dtype=np.float64)
            t1 = th_01["value"] if th_01["value"] is not None else float(np.max(cal_arr))
            t5 = th_05["value"] if th_05["value"] is not None else float(np.quantile(cal_arr, 0.95))
            cal_summary[vid][tr] = {
                "n_cal_scores": int(len(cal_arr)),
                "auroc_vs_cal": roc_auc_fast(cal_arr, marked),
                "tpr_at_1pct_conformal": float((marked > t1).mean()),
                "fpr_eval_at_1pct": float((clean_eval > t1).mean()),
                "tpr_at_5pct_conformal": float((marked > t5).mean()),
                "fpr_eval_at_5pct": float((clean_eval > t5).mean()),
                "threshold_1pct": t1,
            }

    # 4. Visual grid + CLIP prompt-image alignment delta (per-pair atomic checkpoint on Drive)
    from transformers import AutoProcessor, CLIPModel
    clip_id = cfg.quality.get("clip_model_id", "openai/clip-vit-base-patch32")
    print(f"[Check Quality] Loading CLIP {clip_id}...", flush=True)
    proc = AutoProcessor.from_pretrained(clip_id)
    clip = CLIPModel.from_pretrained(clip_id).eval().to("cpu")

    @torch.inference_mode()
    def clip_sim(image: Image.Image, prompt: str) -> float:
        inp = proc(images=image, text=[prompt], return_tensors="pt", truncation=True)
        out = clip(**inp)
        return float((normalize(out.image_embeds.float()) * normalize(out.text_embeds.float())).sum())

    qual_ckpt_path = ctx.shard_dir / "metrics" / "check_r2_qual_ckpt.json"
    qual_done: dict[str, dict[str, float]] = (
        json.loads(qual_ckpt_path.read_text(encoding="utf-8")) if qual_ckpt_path.is_file() else {}
    )
    grid_cache_dir = ctx.shard_dir / "cache" / "check_r2_grid"
    grid_cache_dir.mkdir(parents=True, exist_ok=True)

    q_cohort = build_prompt_cohort("DEV_R2", args.n_quality, seed_offset=300000 + 2 * 50000)
    for idx, item in enumerate(q_cohort):
        gid = item["group_id"]
        if gid in qual_done and (idx >= 4 or (grid_cache_dir / f"{idx}_k65.png").is_file()):
            print(f"[Check Quality] {idx+1}/{len(q_cohort)} skipped (saved {gid})", flush=True)
            continue
        im_c, _, _ = runtime.generate(item["prompt"], item["seed"], record=False)
        with f3_guidance_hook(runtime, readers[0], target_scales=scales, kappa=0.50, groups=("F1",)):
            im_50, _, _ = runtime.generate(item["prompt"], item["seed"], record=False)
        with f3_guidance_hook(runtime, readers[0], target_scales=scales, kappa=0.65, groups=("F1",)):
            im_65, _, _ = runtime.generate(item["prompt"], item["seed"], record=False)
        sc_c = clip_sim(im_c, item["prompt"])
        d50 = clip_sim(im_50, item["prompt"]) - sc_c
        d65 = clip_sim(im_65, item["prompt"]) - sc_c
        qual_done[gid] = {"k050": d50, "k065": d65}
        atomic_write_json(qual_ckpt_path, qual_done)
        if idx < 4:
            im_c.resize((256, 256)).save(grid_cache_dir / f"{idx}_clean.png")
            im_50.resize((256, 256)).save(grid_cache_dir / f"{idx}_k50.png")
            im_65.resize((256, 256)).save(grid_cache_dir / f"{idx}_k65.png")
        print(f"[Check Quality] {idx+1}/{len(q_cohort)} | saved {gid} | ΔCLIP k050={d50:+.4f} | k065={d65:+.4f}", flush=True)

    # Assemble 4x3 visual comparison grid (Clean | k050 | k065)
    grid_rows = []
    for idx in range(min(4, len(q_cohort))):
        grid_rows.append((
            Image.open(grid_cache_dir / f"{idx}_clean.png").convert("RGB"),
            Image.open(grid_cache_dir / f"{idx}_k50.png").convert("RGB"),
            Image.open(grid_cache_dir / f"{idx}_k65.png").convert("RGB"),
        ))
    grid_path = ctx.reports_dir / "quality_grid_k050_k065.png"
    canvas = Image.new("RGB", (256 * 3, 256 * len(grid_rows) + 28), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((80, 6), "Clean", fill=(255, 255, 255))
    draw.text((256 + 70, 6), "F1 [2,6,8,12] k=0.50", fill=(255, 255, 255))
    draw.text((512 + 70, 6), "F1 [2,6,8,12] k=0.65", fill=(255, 255, 255))
    for r_i, (a, b, c) in enumerate(grid_rows):
        y = 28 + r_i * 256
        canvas.paste(a, (0, y))
        canvas.paste(b, (256, y))
        canvas.paste(c, (512, y))
    canvas.save(grid_path)

    qual_summary = {}
    rng = np.random.default_rng(20261207)
    for kname in ("k050", "k065"):
        arr = np.array([qual_done[item["group_id"]][kname] for item in q_cohort], dtype=np.float64)
        picks = rng.integers(0, len(arr), size=(2000, len(arr)))
        means = arr[picks].mean(1)
        lo = float(np.quantile(means, 0.05))
        qual_summary[kname] = {
            "n": len(arr),
            "clip_delta_mean": float(arr.mean()),
            "clip_delta_lower95": lo,
            "passes_clip_gate_ge_neg001": bool(lo >= -0.01),
        }

    out = {"calibration": cal_summary, "quality": qual_summary, "grid_png": str(grid_path)}
    out_path = ctx.metrics_dir / "round2_candidate_check.json"
    atomic_write_json(out_path, out)
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
