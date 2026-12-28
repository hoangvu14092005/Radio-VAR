"""Teacher M1 RGB Dataset Generator (sharded, atomic, resumable) & Dataset Laundering Suite.

Supports:
- Generating `teacher_wm_{train,validation,test}` from `M1_run4_phase2_refine_step020` (with 2-layer `s0..s4` gate)
  and paired `teacher_clean_{train,test}` from Base Infinity-2B.
- Multi-GPU / multi-Colab sharding (`--num-shards`, `--shard-id`) + `finalize` SHA-256 verification.
- Scrubbed-Dataset Radioactivity attacks (`launder` stage): `jpeg50_resize05`, `blur15_noise002`, `sd21_vae_512`, `sdedit_t015`.
"""
from __future__ import annotations

import argparse
import gc
import io
import os
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageFilter
import torch

from radio_var.common import freeze, image_name, read_json, require, sha256, sha256_json, verify_image_folder, write_json
from radio_var.m1.gated_lora import inject_lora, load_lora_ckpt, reset_infinity_kv_cache, set_lora_enabled, unwrap_lora
from radio_var.m1.pipeline import REPO_ROOT, DEFAULT_CFG_PATH, generate_pil_image_gated, load_infinity_stack
from radio_var.m2.prompts import build_imagenet1k_splits, build_or_load_coco_disjoint, shard_indices
from radio_var.protocol import INFINITY_1M_SCALE_SCHEDULE, build_scale_offsets

LAUNDER_MODES = ("jpeg50_resize05", "blur15_noise002", "sd21_vae_512", "sdedit_t015")


def apply_scrub_pil(im: Image.Image, mode: str, seed: int = 0) -> Image.Image:
    """CPU deterministic image laundering transforms (`jpeg50_resize05`, `blur15_noise002`)."""
    im_rgb = im.convert("RGB")
    w, h = im_rgb.size
    if mode == "jpeg50_resize05":
        half = im_rgb.resize((max(w // 2, 1), max(h // 2, 1)), Image.Resampling.BICUBIC)
        up = half.resize((w, h), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        up.save(buf, format="JPEG", quality=50)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if mode == "blur15_noise002":
        blurred = im_rgb.filter(ImageFilter.GaussianBlur(radius=1.5))
        rng = np.random.default_rng(200000 + int(seed))
        arr = np.asarray(blurred, dtype=np.float32) / 255.0
        noisy = np.clip(arr + rng.normal(0.0, 0.02, arr.shape).astype(np.float32), 0.0, 1.0)
        return Image.fromarray((noisy * 255.0).round().astype(np.uint8))
    raise ValueError(f"apply_scrub_pil only handles CPU modes, got {mode}")


def prepare_prompts(
    dataset_root: Path,
    suite: str = "imagenet1k",
    train_n: int = 1000,
    val_n: int = 128,
    test_n: int = 1000,
    coco_disjoint_json: Path | None = None,
    candidate_jsonls: Sequence[Path] = (),
    forbidden_prompts: Sequence[str] = (),
) -> dict[str, list[dict[str, Any]]]:
    dataset_root.mkdir(parents=True, exist_ok=True)
    prompts_p = dataset_root / "prompts.json"
    if prompts_p.is_file():
        return read_json(prompts_p)

    if suite == "imagenet1k":
        require(train_n % 1000 == 0 and test_n % 1000 == 0, "imagenet1k train_n and test_n must be multiples of 1000")
        splits = build_imagenet1k_splits(
            train_per_class=train_n // 1000,
            val_count=val_n,
            test_per_class=test_n // 1000,
        )
    elif suite == "coco_disjoint":
        splits = build_or_load_coco_disjoint(
            coco_disjoint_json=coco_disjoint_json,
            candidate_jsonl_paths=candidate_jsonls,
            forbidden_prompts=forbidden_prompts,
            train_n=train_n,
            val_n=val_n,
            test_n=test_n,
        )
    else:
        raise ValueError(f"Unknown prompt suite: {suite}")

    freeze(prompts_p, splits)
    return splits


def generate_split_shard(
    dataset_root: Path,
    split: str,
    variant: str,
    m1_ckpt_path: Path | None,
    drive_root: Path,
    infinity_repo: Path,
    m1_cfg_path: Path = DEFAULT_CFG_PATH,
    num_shards: int = 1,
    shard_id: int = 0,
) -> Path:
    """Generate `teacher_{wm|clean}_{split}` shard with atomic `.partial.png` writes."""
    require(variant in ("wm", "clean"), f"variant must be 'wm' or 'clean', got {variant}")
    if variant == "wm":
        require(m1_ckpt_path is not None and m1_ckpt_path.is_file(), f"Missing Teacher M1 checkpoint: {m1_ckpt_path}")

    prompts_p = dataset_root / "prompts.json"
    require(prompts_p.is_file(), f"Run prepare_prompts first: missing {prompts_p}")
    rows = read_json(prompts_p)[split]
    indices = shard_indices(len(rows), num_shards=num_shards, shard_id=shard_id)

    label = f"teacher_{variant}_{split}"
    folder = dataset_root / "images" / label
    folder.mkdir(parents=True, exist_ok=True)

    m1_cfg = read_json(m1_cfg_path)
    ckpt_sha = sha256(m1_ckpt_path) if (variant == "wm" and m1_ckpt_path is not None) else None
    gen_meta = {
        "variant": variant,
        "split": split,
        "total": len(rows),
        "prompts_sha256": sha256(prompts_p),
        "infinity_revision": m1_cfg["infinity_revision"],
        "teacher_adapter_sha256": ckpt_sha,
        "cfg_scale": float(m1_cfg["cfg_scale"]),
        "tau": float(m1_cfg["tau"]),
        "first_active_lora_scale": int(m1_cfg["first_active_lora_scale"]),
    }
    freeze(folder / "generation.json", gen_meta)

    todo = [i for i in indices if not (folder / image_name(i)).is_file()]
    if not todo:
        print(f"[SKIP] Shard {shard_id}/{num_shards} for {label} already complete ({len(indices)} images)", flush=True)
    else:
        inf_args, text_tokenizer, text_encoder, vae, infinity = load_infinity_stack(
            m1_cfg, drive_root, infinity_repo, load_t5=True
        )
        offsets, total_tokens = build_scale_offsets(INFINITY_1M_SCALE_SCHEDULE)
        first_active = int(m1_cfg["first_active_lora_scale"])
        gate_prefix = offsets[first_active][0]
        max_gated_hw = offsets[first_active - 1][2] * offsets[first_active - 1][3]

        unwrap_lora(infinity)
        reset_infinity_kv_cache(infinity)
        if variant == "wm" and m1_ckpt_path is not None:
            adapters = inject_lora(
                infinity,
                r=int(m1_cfg["m1_rank"]),
                alpha=float(m1_cfg["m1_alpha"]),
                target_keywords=m1_cfg["target_keywords"],
                gate_prefix_tokens=gate_prefix,
                total_tokens=total_tokens,
                max_gated_hw=max_gated_hw,
                expected_count=160,
            )
            load_lora_ckpt(adapters, m1_ckpt_path)
            set_lora_enabled(adapters, True)
        infinity.eval()

        t0 = time.time()
        for k, idx in enumerate(todo, 1):
            row = rows[idx]
            dst = folder / image_name(idx)
            tmp = folder / f".{image_name(idx)}.partial.png"
            pil_im = generate_pil_image_gated(
                infinity=infinity,
                vae=vae,
                text_tokenizer=text_tokenizer,
                text_encoder=text_encoder,
                inf_args=inf_args,
                prompt_text=row["text"],
                seed=int(row["seed"]),
                cfg_scale=float(m1_cfg["cfg_scale"]),
                tau=float(m1_cfg["tau"]),
                first_active_scale=first_active,
                gate_coarse_off=bool(m1_cfg.get("gate_coarse_scales_off", True)),
            )
            pil_im.save(tmp)
            tmp.replace(dst)
            if k % 25 == 0 or k == len(todo):
                elapsed_m = (time.time() - t0) / 60.0
                eta_m = (elapsed_m / k) * (len(todo) - k)
                print(f"  [{label} shard {shard_id}/{num_shards}] {k}/{len(todo)} ({elapsed_m:.1f}m, ETA {eta_m:.1f}m)", flush=True)

        unwrap_lora(infinity)
        reset_infinity_kv_cache(infinity)

    if num_shards == 1 or all((folder / image_name(i)).is_file() for i in range(len(rows))):
        finalize_split_hashes(dataset_root, split, variant)
    return folder


def finalize_split_hashes(dataset_root: Path, split: str, variant: str) -> Path:
    """Verify all `N` images exist across shards and freeze `image_hashes.json`."""
    rows = read_json(dataset_root / "prompts.json")[split]
    folder = dataset_root / "images" / f"teacher_{variant}_{split}"
    entries = []
    for i, row in enumerate(rows):
        fname = image_name(i)
        p = folder / fname
        require(p.is_file(), f"Cannot finalize {folder}: missing {fname}")
        entry: dict[str, Any] = {"file_name": fname, "text": row["text"], "seed": int(row["seed"]), "sha256": sha256(p)}
        if "class_id" in row:
            entry["class_id"] = int(row["class_id"])
            entry["class_name"] = str(row["class_name"])
        entries.append(entry)
    manifest_p = freeze(folder / "image_hashes.json", entries)
    print(f"[FINALIZED] {manifest_p} ({len(entries)} verified images)", flush=True)
    return manifest_p


def launder_split(
    dataset_root: Path,
    mode: str,
    split: str = "train",
    src_variant: str = "wm",
    device: str = "cuda",
) -> Path:
    """Create a laundered/scrubbed copy of `teacher_{src_variant}_{split}` with full SHA-256 provenance."""
    require(mode in LAUNDER_MODES, f"Unsupported launder mode '{mode}', expected one of {LAUNDER_MODES}")
    rows = read_json(dataset_root / "prompts.json")[split]
    src_folder = dataset_root / "images" / f"teacher_{src_variant}_{split}"
    src_manifest_sha = verify_image_folder(src_folder, rows)

    dst_label = f"teacher_{src_variant}_{split}_scrub_{mode}"
    dst_folder = dataset_root / "images" / dst_label
    dst_folder.mkdir(parents=True, exist_ok=True)
    freeze(
        dst_folder / "laundering.json",
        {"source_folder": src_folder.name, "source_manifest_sha256": src_manifest_sha, "mode": mode, "count": len(rows)},
    )

    todo = [i for i in range(len(rows)) if not (dst_folder / image_name(i)).is_file()]
    if todo:
        if mode in ("jpeg50_resize05", "blur15_noise002"):
            for k, i in enumerate(todo, 1):
                with Image.open(src_folder / image_name(i)) as im:
                    out_im = apply_scrub_pil(im, mode=mode, seed=i)
                tmp = dst_folder / f".{image_name(i)}.partial.png"
                out_im.save(tmp)
                tmp.replace(dst_folder / image_name(i))
                if k % 200 == 0 or k == len(todo):
                    print(f"  [Launder {mode}] {k}/{len(todo)}", flush=True)
        elif mode == "sd21_vae_512":
            from diffusers import AutoencoderKL

            kl_vae = AutoencoderKL.from_pretrained(
                "sd2-community/stable-diffusion-2-1", subfolder="vae", torch_dtype=torch.float16
            ).to(device).eval()
            with torch.inference_mode():
                for k, i in enumerate(todo, 1):
                    with Image.open(src_folder / image_name(i)) as im:
                        orig_sz = im.size
                        arr = np.asarray(im.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC), dtype=np.float32) / 127.5 - 1.0
                    xt = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float16)
                    rec = kl_vae.decode(kl_vae.encode(xt).latent_dist.mode()).sample
                    rec_np = np.clip((rec.float().cpu()[0].permute(1, 2, 0).numpy() + 1.0) * 0.5, 0.0, 1.0)
                    out_im = Image.fromarray((rec_np * 255.0).round().astype(np.uint8)).resize(orig_sz, Image.Resampling.BICUBIC)
                    tmp = dst_folder / f".{image_name(i)}.partial.png"
                    out_im.save(tmp)
                    tmp.replace(dst_folder / image_name(i))
                    if k % 100 == 0 or k == len(todo):
                        print(f"  [Launder sd21_vae_512] {k}/{len(todo)}", flush=True)
            del kl_vae
            gc.collect()
            torch.cuda.empty_cache()
        elif mode == "sdedit_t015":
            from diffusers import StableDiffusionImg2ImgPipeline

            sd_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16, safety_checker=None
            ).to(device)
            sd_pipe.set_progress_bar_config(disable=True)
            for k, i in enumerate(todo, 1):
                with Image.open(src_folder / image_name(i)) as im:
                    orig_sz = im.size
                    im512 = im.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
                gen = torch.Generator(device=device).manual_seed(700000 + i)
                out512 = sd_pipe(
                    prompt=rows[i]["text"], image=im512, strength=0.15, guidance_scale=7.5, num_inference_steps=30, generator=gen
                ).images[0]
                tmp = dst_folder / f".{image_name(i)}.partial.png"
                out512.resize(orig_sz, Image.Resampling.BICUBIC).save(tmp)
                tmp.replace(dst_folder / image_name(i))
                if k % 50 == 0 or k == len(todo):
                    print(f"  [Launder sdedit_t015] {k}/{len(todo)}", flush=True)
            del sd_pipe
            gc.collect()
            torch.cuda.empty_cache()

    entries = []
    for i, row in enumerate(rows):
        fname = image_name(i)
        p = dst_folder / fname
        entry: dict[str, Any] = {"file_name": fname, "text": row["text"], "seed": int(row["seed"]), "sha256": sha256(p)}
        if "class_id" in row:
            entry["class_id"] = int(row["class_id"])
            entry["class_name"] = str(row["class_name"])
        entries.append(entry)
    freeze(dst_folder / "image_hashes.json", entries)
    print(f"[LAUNDER COMPLETE] {dst_folder} ({len(entries)} scrubbed images)", flush=True)
    return dst_folder


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate or launder Teacher M1 RGB datasets for Student M2")
    parser.add_argument("action", choices=("prepare", "generate", "finalize", "launder"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--suite", choices=("imagenet1k", "coco_disjoint"), default="imagenet1k")
    parser.add_argument("--train-n", type=int, default=1000)
    parser.add_argument("--val-n", type=int, default=128)
    parser.add_argument("--test-n", type=int, default=1000)
    parser.add_argument("--coco-json", type=Path, default=None)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--variant", choices=("wm", "clean"), default="wm")
    parser.add_argument("--m1-ckpt", type=Path, default=None)
    parser.add_argument("--drive-root", type=Path, default=Path(os.environ.get("RADIO_VAR_DRIVE_ROOT", "/content/drive/MyDrive/Radio-VAR-F1")))
    parser.add_argument("--infinity-repo", type=Path, default=Path(os.environ.get("INFINITY_REPO", str(REPO_ROOT / "third_party/Infinity"))))
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--launder-mode", choices=LAUNDER_MODES, default="jpeg50_resize05")
    args = parser.parse_args(argv)

    if args.action == "prepare":
        prepare_prompts(
            args.dataset_root,
            suite=args.suite,
            train_n=args.train_n,
            val_n=args.val_n,
            test_n=args.test_n,
            coco_disjoint_json=args.coco_json,
        )
    elif args.action == "generate":
        generate_split_shard(
            args.dataset_root,
            split=args.split,
            variant=args.variant,
            m1_ckpt_path=args.m1_ckpt,
            drive_root=args.drive_root,
            infinity_repo=args.infinity_repo,
            num_shards=args.num_shards,
            shard_id=args.shard_id,
        )
    elif args.action == "finalize":
        finalize_split_hashes(args.dataset_root, split=args.split, variant=args.variant)
    elif args.action == "launder":
        launder_split(args.dataset_root, mode=args.launder_mode, split=args.split, src_variant=args.variant)


if __name__ == "__main__":
    main()
