"""Turnkey server-job orchestrator for Radio-VAR Student M2 distillation.

Designed for 1-command job submission on a Linux CUDA server (matching `tungserver99/Malicious_quantization`):
  bash run_submit_m2.sh preflight
  bash run_submit_m2.sh var512
  bash run_submit_m2.sh var256
  bash run_submit_m2.sh sd21
  bash run_submit_m2.sh sana600m
  bash run_submit_m2.sh janus1b
  bash run_submit_m2.sh all
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
from typing import Any

from radio_var.common import read_json, require, sha256, write_json

REPO_ROOT = Path(__file__).resolve().parents[3]
CHECKPOINTS_MANIFEST = REPO_ROOT / "manifests/checkpoints.json"
LEGACY_SERVER_ROOT = Path("/var/lib/radio_var_m2")
INFINITY_GIT_URL = "https://github.com/FoundationVision/Infinity.git"
INFINITY_GIT_COMMIT = "9f9fcd1de7ead377ddf1106db1249a35f3a59143"
MENTOR_COCO_DISJOINT_URL = (
    "https://raw.githubusercontent.com/tungserver99/Malicious_quantization/main/sd21_janus/data/coco_disjoint.json"
)

ALL_STUDENTS = ("var512", "var256", "sd21", "sana600m", "janus1b")
STUDENT_SUITE = {
    "var512": ("imagenet1k", 1000),
    "var256": ("imagenet1k", 1000),
    "sd21": ("coco_disjoint", 5000),
    "sana600m": ("coco_disjoint", 5000),
    "janus1b": ("coco_disjoint", 5000),
}
REQUIRED_ASSET_FILES = (
    "m1_unified_AB_step020.pt",
    "reader_ab_keyA_cal600_raw.json",
    "reader_ab_keyB_cal600_raw.json",
)


def resolve_server_env(environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Resolve all server paths cleanly from env vars with zero required CLI flags."""
    env = os.environ if environ is None else environ
    default_root = (
        LEGACY_SERVER_ROOT
        if LEGACY_SERVER_ROOT.is_dir() and os.access(LEGACY_SERVER_ROOT, os.W_OK)
        else REPO_ROOT / "runs/m2_server"
    )
    root = Path(env.get("RADIO_VAR_ROOT", str(default_root))).resolve()
    assets_dir = Path(env.get("RADIO_VAR_ASSETS", str(REPO_ROOT / "assets/m1_step020"))).resolve()
    models_root = Path(env.get("RADIO_VAR_MODELS", str(root / "infinity_assets"))).resolve()
    infinity_repo = Path(env.get("RADIO_VAR_INFINITY_REPO", str(REPO_ROOT / "third_party/Infinity"))).resolve()
    coco_json_env = env.get("RADIO_VAR_COCO_JSON", "").strip()
    coco_json = Path(coco_json_env).resolve() if coco_json_env else (assets_dir / "coco_disjoint.json")
    train_n_override = int(env["RADIO_VAR_TRAIN_N"]) if env.get("RADIO_VAR_TRAIN_N", "").strip() else None
    test_n = int(env.get("RADIO_VAR_TEST_N", "1000"))
    val_n = int(env.get("RADIO_VAR_VAL_N", "128"))
    launder_mode = env.get("RADIO_VAR_LAUNDER_MODE", "").strip()
    num_shards = int(env.get("RADIO_VAR_NUM_SHARDS", "1"))
    shard_id = int(env.get("RADIO_VAR_SHARD_ID", "0"))
    assets_gdrive_folder = env.get("RADIO_VAR_ASSETS_GDRIVE_FOLDER", "").strip()
    assets_tar_url = env.get("RADIO_VAR_ASSETS_TAR_URL", "").strip()
    return {
        "root": root,
        "assets_dir": assets_dir,
        "models_root": models_root,
        "infinity_repo": infinity_repo,
        "coco_json": coco_json,
        "train_n_override": train_n_override,
        "test_n": test_n,
        "val_n": val_n,
        "launder_mode": launder_mode,
        "num_shards": num_shards,
        "shard_id": shard_id,
        "assets_gdrive_folder": assets_gdrive_folder,
        "assets_tar_url": assets_tar_url,
    }


def ensure_m1_assets(cfg_env: dict[str, Any]) -> dict[str, Path]:
    """Ensure the 3 small M1 handoff files exist locally, auto-fetching via GDrive folder or archive URL if provided."""
    assets_dir: Path = cfg_env["assets_dir"]
    if all((assets_dir / name).is_file() for name in REQUIRED_ASSET_FILES):
        return check_m1_assets(assets_dir)

    assets_dir.mkdir(parents=True, exist_ok=True)
    gdrive_src = cfg_env.get("assets_gdrive_folder", "")
    tar_url = cfg_env.get("assets_tar_url", "")

    if gdrive_src:
        import gdown

        print(f"[ASSETS] Auto-downloading M1 step020 assets from Google Drive -> {assets_dir}", flush=True)
        kwargs = {"output": str(assets_dir), "quiet": False, "remaining_ok": True}
        if gdrive_src.startswith("http"):
            gdown.download_folder(url=gdrive_src, **kwargs)
        else:
            gdown.download_folder(id=gdrive_src, **kwargs)
        # Flatten if gdown nested files inside a subfolder
        for name in REQUIRED_ASSET_FILES:
            if not (assets_dir / name).is_file():
                hits = list(assets_dir.rglob(name))
                if hits:
                    shutil.copy2(hits[0], assets_dir / name)
    elif tar_url:
        import tarfile
        import zipfile

        print(f"[ASSETS] Auto-downloading M1 step020 bundle from URL -> {assets_dir}", flush=True)
        arc_path = assets_dir / ".m1_assets_bundle.partial"
        urllib.request.urlretrieve(tar_url, str(arc_path))
        if tar_url.endswith(".zip"):
            with zipfile.ZipFile(arc_path) as zf:
                zf.extractall(assets_dir)
        else:
            with tarfile.open(arc_path) as tf:
                tf.extractall(assets_dir)
        arc_path.unlink(missing_ok=True)
        for name in REQUIRED_ASSET_FILES:
            if not (assets_dir / name).is_file():
                hits = list(assets_dir.rglob(name))
                if hits:
                    shutil.copy2(hits[0], assets_dir / name)

    return check_m1_assets(assets_dir)


def check_m1_assets(assets_dir: Path) -> dict[str, Path]:
    """Verify the 3 small Teacher M1 handoff files exist in `assets_dir`."""
    missing = [name for name in REQUIRED_ASSET_FILES if not (assets_dir / name).is_file()]
    if missing:
        raise RuntimeError(
            f"Missing Teacher M1 handoff assets in {assets_dir}: {', '.join(missing)}. "
            "Place m1_unified_AB_step020.pt, reader_ab_keyA_cal600_raw.json, and "
            "reader_ab_keyB_cal600_raw.json into RADIO_VAR_ASSETS before submitting."
        )
    return {name: assets_dir / name for name in REQUIRED_ASSET_FILES}


def ensure_infinity_repo(infinity_repo: Path) -> Path:
    if not (infinity_repo / "tools/run_infinity.py").is_file():
        infinity_repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", INFINITY_GIT_URL, str(infinity_repo)], check=True)
        subprocess.run(["git", "-C", str(infinity_repo), "checkout", "--detach", INFINITY_GIT_COMMIT], check=True)
    return infinity_repo


def ensure_infinity_checkpoints(models_root: Path) -> dict[str, Path]:
    """Auto-download pinned Infinity-2B, VAE d32reg, and Flan-T5-XL if not already on server."""
    ckpt_dir = models_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_json(CHECKPOINTS_MANIFEST)
    from huggingface_hub import hf_hub_download, snapshot_download

    paths: dict[str, Path] = {}
    for entry in manifest["files"]:
        fname = Path(entry["path"]).name
        dst = ckpt_dir / fname
        if not dst.is_file():
            # Reuse repo-local checkpoints/ if already present
            repo_cand = REPO_ROOT / entry["path"]
            if repo_cand.is_file():
                dst.symlink_to(repo_cand.resolve())
            else:
                print(f"[DOWNLOAD] FoundationVision/infinity @ {entry['revision']} -> {fname}", flush=True)
                hf_hub_download(
                    repo_id="FoundationVision/infinity",
                    filename=fname,
                    revision=entry["revision"],
                    local_dir=str(ckpt_dir),
                )
        require(dst.is_file(), f"Missing Infinity checkpoint: {dst}")
        paths[fname] = dst

    t5_meta = manifest["text_encoder"]
    t5_dir = ckpt_dir / "flan-t5-xl"
    if not (t5_dir / "config.json").is_file():
        repo_t5 = REPO_ROOT / t5_meta["path"]
        if (repo_t5 / "config.json").is_file():
            t5_dir.symlink_to(repo_t5.resolve(), target_is_directory=True)
        else:
            print(f"[DOWNLOAD] {t5_meta['repo']} @ {t5_meta['revision']} -> {t5_dir}", flush=True)
            snapshot_download(
                repo_id=t5_meta["repo"],
                revision=t5_meta["revision"],
                local_dir=str(t5_dir),
                allow_patterns=t5_meta["allow_patterns"],
            )
    require((t5_dir / "config.json").is_file(), f"Missing Flan-T5-XL in {t5_dir}")
    paths["flan-t5-xl"] = t5_dir
    return paths


def ensure_coco_disjoint_json(coco_path: Path) -> Path:
    """Locate or download `coco_disjoint.json` for Text-to-Image Students (`sd21`, `sana600m`, `janus1b`)."""
    if coco_path.is_file():
        return coco_path
    coco_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] Fetching coco_disjoint.json -> {coco_path}", flush=True)
    tmp = coco_path.with_suffix(".partial.json")
    urllib.request.urlretrieve(MENTOR_COCO_DISJOINT_URL, str(tmp))
    tmp.replace(coco_path)
    return coco_path


def run_preflight(cfg_env: dict[str, Any]) -> None:
    print("=== RADIO-VAR M2 SERVER JOB PREFLIGHT ===", flush=True)
    required_pkgs = (
        "torch", "torchvision", "transformers", "diffusers", "peft",
        "accelerate", "safetensors", "huggingface_hub", "numpy", "PIL",
        "scipy", "timm", "einops", "sentencepiece",
    )
    missing_pkgs = [p for p in required_pkgs if importlib.util.find_spec(p) is None]
    if missing_pkgs:
        raise RuntimeError("Missing Python packages: " + ", ".join(missing_pkgs))

    import torch

    require(torch.cuda.is_available(), "CUDA GPU is required for M2 distillation server jobs.")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[GPU] {gpu_name} | VRAM: {vram_gb:.1f} GB | BF16: {torch.cuda.is_bf16_supported()}", flush=True)

    cfg_env["root"].mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(cfg_env["root"]).free / (1024 ** 3)
    print(f"[DISK] {cfg_env['root']} | Free: {free_gb:.1f} GB", flush=True)
    if free_gb < 60.0:
        print("[WARN] Free disk space < 60 GB; ensure enough storage for checkpoints & RGB datasets.", flush=True)

    assets = ensure_m1_assets(cfg_env)
    for name, path in assets.items():
        print(f"[ASSET OK] {name:34s} sha256={sha256(path)[:16]}...", flush=True)
    print("[PREFLIGHT PASS] Server is ready for job submission!", flush=True)


def _update_status(root: Path, **fields: Any) -> None:
    write_json(root / "status.json", {"updated_utc": datetime.now(timezone.utc).isoformat(), **fields})


def run_single_student_job(target: str, cfg_env: dict[str, Any]) -> Path:
    require(target in STUDENT_SUITE, f"Unknown student target '{target}'; expected one of {ALL_STUDENTS}")
    assets = ensure_m1_assets(cfg_env)
    infinity_repo = ensure_infinity_repo(cfg_env["infinity_repo"])
    inf_ckpts = ensure_infinity_checkpoints(cfg_env["models_root"])

    suite, default_train_n = STUDENT_SUITE[target]
    train_n = cfg_env["train_n_override"] if cfg_env["train_n_override"] is not None else default_train_n
    val_n = cfg_env["val_n"]
    test_n = cfg_env["test_n"]
    launder_mode = cfg_env["launder_mode"]

    dataset_root = cfg_env["root"] / "datasets" / f"{suite}_N{train_n}"
    train_folder_name = f"teacher_wm_train_scrub_{launder_mode}" if launder_mode else "teacher_wm_train"
    job_tag = f"{target}_{train_folder_name}_N{train_n}"
    student_root = cfg_env["root"] / "students" / job_tag

    _update_status(cfg_env["root"], state="running", target=target, stage="dataset_prepare", job_tag=job_tag)

    # 1. Prepare prompts
    prep_cmd = [
        sys.executable, "-m", "radio_var.m2.cli", "dataset", "prepare",
        "--dataset-root", str(dataset_root),
        "--suite", suite,
        "--train-n", str(train_n),
        "--val-n", str(val_n),
        "--test-n", str(test_n),
    ]
    if suite == "coco_disjoint":
        coco_p = ensure_coco_disjoint_json(cfg_env["coco_json"])
        prep_cmd.extend(["--coco-json", str(coco_p)])
    subprocess.run(prep_cmd, check=True)

    # 2. Generate Teacher M1 RGB train split (idempotent & resumable)
    _update_status(cfg_env["root"], state="running", target=target, stage="dataset_generate", job_tag=job_tag)
    subprocess.run(
        [
            sys.executable, "-m", "radio_var.m2.cli", "dataset", "generate",
            "--dataset-root", str(dataset_root),
            "--split", "train",
            "--variant", "wm",
            "--m1-ckpt", str(assets["m1_unified_AB_step020.pt"]),
            "--drive-root", str(cfg_env["models_root"]),
            "--infinity-repo", str(infinity_repo),
            "--num-shards", str(cfg_env["num_shards"]),
            "--shard-id", str(cfg_env["shard_id"]),
        ],
        check=True,
    )

    # 3. Optional Dataset Laundering
    if launder_mode:
        _update_status(cfg_env["root"], state="running", target=target, stage=f"launder_{launder_mode}", job_tag=job_tag)
        subprocess.run(
            [
                sys.executable, "-m", "radio_var.m2.cli", "dataset", "launder",
                "--dataset-root", str(dataset_root),
                "--split", "train",
                "--variant", "wm",
                "--launder-mode", launder_mode,
            ],
            check=True,
        )

    # 4. Run Student M2 isolated stages (prepare -> cache -> train -> generate -> evaluate)
    _update_status(cfg_env["root"], state="running", target=target, stage="student_distill", job_tag=job_tag)
    subprocess.run(
        [
            sys.executable, "-m", "radio_var.m2.cli", target, "all",
            "--root", str(student_root),
            "--dataset-root", str(dataset_root),
            "--train-folder", train_folder_name,
            "--infinity-repo", str(infinity_repo),
            "--rdr-a", str(assets["reader_ab_keyA_cal600_raw.json"]),
            "--rdr-b", str(assets["reader_ab_keyB_cal600_raw.json"]),
            "--infinity-vae", str(inf_ckpts["infinity_vae_d32reg.pth"]),
        ],
        check=True,
    )

    # 5. Collect summary receipts into top-level submitted_results/
    out_collect = cfg_env["root"] / "submitted_results" / job_tag
    out_collect.mkdir(parents=True, exist_ok=True)
    for fname in ("summary.csv", "summary_continuous.csv", "summary.json"):
        src_f = student_root / "results" / fname
        if src_f.is_file():
            shutil.copy2(src_f, out_collect / fname)

    _update_status(cfg_env["root"], state="completed", target=target, job_tag=job_tag, results_dir=str(out_collect))
    print(f"[JOB COMPLETE] {job_tag} -> {out_collect}", flush=True)
    return out_collect


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Turnkey server job submission for Radio-VAR M2 Distillation")
    parser.add_argument("job", choices=("preflight", "all", *ALL_STUDENTS), default="all", nargs="?")
    args = parser.parse_args(argv)

    cfg_env = resolve_server_env()
    if args.job == "preflight":
        run_preflight(cfg_env)
        return

    run_preflight(cfg_env)
    targets = ALL_STUDENTS if args.job == "all" else (args.job,)
    for t in targets:
        run_single_student_job(t, cfg_env)


if __name__ == "__main__":
    main()
