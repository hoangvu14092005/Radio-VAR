"""Unified Student M2 Dual Evaluator (`Malicious_quantization` >=24/32 + Continuous/BitMark + LPIPS/PSNR).

Scores generated Student RGB folders through the frozen `Infinity VAE (FP32)` and `RDR_A / RDR_B (cal600)`,
caching per-image 32-D coordinates & z-scores in `scores/<label>.npz` with strict SHA-256 input verification.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch

from radio_var.common import freeze, image_name, read_json, require, sha256, verify_image_folder, write_json
from radio_var.m1.gated_lora import install_sdpa_flash_attn_shim
from radio_var.protocol import (
    GROUPING_SEED_DEFAULT,
    INFINITY_1M_SCALE_SCHEDULE,
    UnifiedPhiReader,
    aggregate_detection,
    compute_paired_lpips_psnr,
    eval_continuous_and_multik,
    extract_phi_from_pil,
    theoretical_null_fpr_bits,
)


def load_frozen_infinity_vae(vae_path: Path, infinity_repo: Path, device: str = "cuda") -> Any:
    if str(infinity_repo) not in sys.path:
        sys.path.insert(0, str(infinity_repo))
    install_sdpa_flash_attn_shim()
    from tools.run_infinity import load_visual_tokenizer

    inf_args = argparse.Namespace(
        pn="1M",
        vae_type=32,
        vae_path=str(vae_path),
        apply_spatial_patchify=0,
        h_div_w_template=1.000,
        bf16=0,
        enable_model_cache=0,
    )
    vae = load_visual_tokenizer(inf_args)
    vae.to(device).eval().requires_grad_(False)
    return vae


def score_image_folder(
    run_root: Path,
    folder: Path,
    rows: Sequence[dict[str, Any]],
    label: str,
    vae: Any,
    rdr_a: UnifiedPhiReader,
    rdr_b: UnifiedPhiReader,
    rdr_a_path: Path,
    rdr_b_path: Path,
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Score `N` images in `folder`, caching verified coordinates & z-scores to `scores/<label>.npz`."""
    verify_image_folder(folder, rows)
    names = [image_name(i) for i in range(len(rows))]
    paths = [folder / n for n in names]
    proof = {
        "rdr_a_sha256": sha256(rdr_a_path),
        "rdr_b_sha256": sha256(rdr_b_path),
        "manifest_sha256": sha256(folder / "image_hashes.json"),
        "count": len(paths),
    }

    scores_dir = run_root / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    out_npz = scores_dir / f"{label}.npz"
    meta_json = scores_dir / f"{label}.json"

    if out_npz.is_file() and meta_json.is_file():
        old = read_json(meta_json)
        require(
            old == {"inputs": proof, "scores_sha256": sha256(out_npz)},
            f"Cached score provenance changed for {label}: {meta_json}",
        )
        loaded = np.load(out_npz)
        return {k: loaded[k] for k in ("z_a", "z_b", "vec_32", "coord_32")}

    z_a_list, z_b_list, vec_list, coord_list = [], [], [], []
    for idx, p in enumerate(paths, 1):
        with Image.open(p) as im:
            im_rgb = im.convert("RGB")
            phi_a = extract_phi_from_pil(vae, im_rgb, rdr_a.spec, device=device, scale_schedule=INFINITY_1M_SCALE_SCHEDULE)
            phi_b = extract_phi_from_pil(vae, im_rgb, rdr_b.spec, device=device, scale_schedule=INFINITY_1M_SCALE_SCHEDULE)
        sc_a = rdr_a.score(phi_a)
        sc_b = rdr_b.score(phi_b)
        z_a_list.append(sc_a["z"])
        z_b_list.append(sc_b["z"])
        vec_list.append(sc_a["vec_32"])
        coord_list.append(sc_a["coord_32"])
        if idx % 100 == 0 or idx == len(paths):
            print(f"  [Score {label}] {idx}/{len(paths)}", flush=True)

    payload = {
        "z_a": np.asarray(z_a_list, dtype=np.float64),
        "z_b": np.asarray(z_b_list, dtype=np.float64),
        "vec_32": np.asarray(vec_list, dtype=np.float64),
        "coord_32": np.asarray(coord_list, dtype=np.float64),
    }
    tmp_npz = out_npz.with_suffix(".partial.npz")
    np.savez_compressed(tmp_npz, **payload)
    tmp_npz.replace(out_npz)
    freeze(meta_json, {"inputs": proof, "scores_sha256": sha256(out_npz)})
    return payload


def evaluate_student_run(
    run_root: Path,
    prompts_test: Sequence[dict[str, Any]],
    model_folders: Sequence[tuple[str, Path]],
    null_label: str,
    rdr_a_path: Path,
    rdr_b_path: Path,
    vae_path: Path,
    infinity_repo: Path,
    aggregate_sizes: Sequence[int] = (1, 16, 32, 64, 128, 256, 512),
    compute_quality: bool = True,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run full dual evaluation (`>=24/32` coordinate aggregation + continuous AUROC/TPR@1% + paired LPIPS/PSNR)."""
    rdr_a = UnifiedPhiReader.load(rdr_a_path)
    rdr_b = UnifiedPhiReader.load(rdr_b_path)
    vae = load_frozen_infinity_vae(vae_path, infinity_repo, device=device)

    scored: dict[str, dict[str, np.ndarray]] = {}
    folder_map: dict[str, Path] = {}
    for label, folder in model_folders:
        folder_map[label] = folder
        scored[label] = score_image_folder(
            run_root=run_root,
            folder=folder,
            rows=prompts_test,
            label=label,
            vae=vae,
            rdr_a=rdr_a,
            rdr_b=rdr_b,
            rdr_a_path=rdr_a_path,
            rdr_b_path=rdr_b_path,
            device=device,
        )

    del vae
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    require(null_label in scored, f"null_label '{null_label}' not found in model_folders")
    null_sc = scored[null_label]
    signs = rdr_a.base_signs

    agg_results: dict[str, list[dict[str, Any]]] = {}
    cont_results: dict[str, dict[str, Any]] = {}
    quality_results: dict[str, dict[str, float]] = {}

    null_paths = [folder_map[null_label] / image_name(i) for i in range(len(prompts_test))]
    for label, sc in scored.items():
        agg_results[label] = aggregate_detection(
            sc["coord_32"],
            signs,
            sizes=aggregate_sizes,
            null=null_sc["coord_32"],
            repeats=100,
            seed=GROUPING_SEED_DEFAULT,
            threshold_bits=24,
        )
        cont_results[label] = eval_continuous_and_multik(
            z_wm=sc["z_a"],
            z_null=null_sc["z_a"],
            vecs_wm=sc["vec_32"],
            tau_fixed_1pct=rdr_a.tau_1pct,
            z_key_b=sc["z_b"],
            tau_key_b_1pct=rdr_b.tau_1pct,
            ks=tuple(s for s in aggregate_sizes if 1 < s <= len(prompts_test)),
        )
        if compute_quality and label != null_label:
            cand_paths = [folder_map[label] / image_name(i) for i in range(len(prompts_test))]
            quality_results[label] = compute_paired_lpips_psnr(cand_paths, null_paths, eval_size=512, device=device)

    results_dir = run_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "grouping_seed": GROUPING_SEED_DEFAULT,
        "partitions": 100,
        "threshold_bits": 24,
        "theoretical_null_fpr": theoretical_null_fpr_bits(32, 24),
        "aggregate_sizes": [int(s) for s in aggregate_sizes],
        "null_baseline": null_label,
        "test_count": len(prompts_test),
        "aggregate_24_of_32": agg_results,
        "continuous_and_bitmark_metrics": cont_results,
        "paired_quality_vs_null": quality_results,
    }
    write_json(results_dir / "summary.json", summary)

    with (results_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["model", "size", "tpr", "fpr", "bit_accuracy", "groups_per_partition", "partitions"],
        )
        writer.writeheader()
        for label, entries in agg_results.items():
            for entry in entries:
                writer.writerow({"model": label, **entry})

    with (results_dir / "summary_continuous.csv").open("w", newline="", encoding="utf-8") as f:
        all_keys = ["model"] + list(next(iter(cont_results.values())).keys())
        writer = csv.DictWriter(f, fieldnames=all_keys)
        writer.writeheader()
        for label, metrics in cont_results.items():
            writer.writerow({"model": label, **metrics})

    print(f"[EVAL DONE] {results_dir / 'summary.csv'} & {results_dir / 'summary_continuous.csv'}", flush=True)
    return summary
