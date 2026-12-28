"""Student M2 Distillation Pipeline for `Stable Diffusion 2.1 Base` (`512px`, Latent Diffusion UNet).

Stages (`prepare -> cache -> train -> generate -> evaluate`), following `Malicious_quantization`:
- `prepare`: Verify Teacher M1 dataset, download & pin `Manojb/stable-diffusion-2-1-base @ 0094d483...`.
- `cache`: Pre-encode `AutoencoderKL` latents + OpenCLIP text embeddings in verified chunks of 32 (`feature_cache/*.pt`).
- `train`: Attach PEFT `LoraConfig` onto UNet `Linear` & `1x1 Conv2d`, train diffusion objective (auto-respecting
  `prediction_type` `"epsilon"` vs `"v_prediction"`), atomic SHA-256 checkpoints + exact RNG resume.
- `generate`: Generate paired `sd21_base` and milestone adapters (`50` steps, `CFG=7.5`, `seed = 500000 + i`).
- `evaluate`: Dual evaluation (`>=24/32` coordinate aggregation + continuous `AUROC / TPR@1%` + paired `LPIPS / PSNR`).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from radio_var.common import code_identity, freeze, image_name, read_json, require, run_stages_isolated, sha256, verify_image_folder, write_json
from radio_var.m2.evaluate import evaluate_student_run

REPO_ROOT = Path(__file__).resolve().parents[3]
STAGES = ("prepare", "cache", "train", "generate", "evaluate")
SD21_REPO = "Manojb/stable-diffusion-2-1-base"
SD21_REV = "0094d483a120f3f33dafbd187ea4aa60d10de75c"


def _pixels_512(paths: list[Path]) -> torch.Tensor:
    imgs = []
    for p in paths:
        with Image.open(p) as im:
            arr = np.array(im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), copy=True, dtype=np.float32) / 127.5 - 1.0
            imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(imgs).cuda()


def _attach_unet_lora(unet: torch.nn.Module, r: int = 8, alpha: int = 8):
    from peft import LoraConfig, inject_adapter_in_model

    targets = [
        n
        for n, m in unet.named_modules()
        if isinstance(m, torch.nn.Linear) or (isinstance(m, torch.nn.Conv2d) and m.groups == 1 and m.kernel_size == (1, 1))
    ]
    require(bool(targets), "No SD2.1 UNet LoRA targets found")
    config = LoraConfig(r=int(r), lora_alpha=int(alpha), init_lora_weights="gaussian", target_modules=targets)
    if callable(getattr(unet, "add_adapter", None)):
        unet.add_adapter(config)
    else:
        inject_adapter_in_model(config, unet)
    named = {n: p for n, p in unet.named_parameters() if p.requires_grad}
    require(bool(named) and all("lora_" in n for n in named), "Unexpected SD2.1 trainable parameters")
    for p in named.values():
        p.data = p.data.float()
    return config, targets, named


def stage_prepare(root: Path, cfg: dict[str, Any], dataset_root: Path, train_folder_name: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    prompts = read_json(dataset_root / "prompts.json")
    train_sha = verify_image_folder(dataset_root / "images" / train_folder_name, prompts["train"])

    model_dir = root / "models/sd21"
    identity_p = root / "model_identity.json"
    if not identity_p.is_file():
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=cfg.get("hf_repo", SD21_REPO),
            revision=cfg.get("hf_revision", SD21_REV),
            local_dir=str(model_dir),
            allow_patterns=["*.json", "*.safetensors", "*.txt"],
            ignore_patterns=["*ema*", "*.ckpt", "*.bin", "*.onnx", "*.non_ema*"],
        )
        files = {p.relative_to(model_dir).as_posix(): sha256(p) for p in sorted(model_dir.rglob("*")) if p.is_file() and ".cache" not in p.parts}
        freeze(identity_p, {"repo": cfg.get("hf_repo", SD21_REPO), "revision": cfg.get("hf_revision", SD21_REV), "files": files})
    freeze(
        root / "experiment.json",
        {
            "method": "m2_sd21_base_512",
            "dataset_root": str(dataset_root.resolve()),
            "train_folder": train_folder_name,
            "train_manifest_sha256": train_sha,
            "prompts_sha256": sha256(dataset_root / "prompts.json"),
            "model_identity_sha256": sha256(identity_p),
            "code": code_identity(REPO_ROOT / "src/radio_var"),
            "cfg": cfg,
        },
    )
    print(f"[SD2.1 PREPARE OK] {root / 'experiment.json'}", flush=True)


def stage_cache(root: Path, dataset_root: Path, train_folder_name: str) -> None:
    from diffusers import AutoencoderKL
    from transformers import CLIPTextModel, CLIPTokenizer

    exp_sha = sha256(root / "experiment.json")
    cache_dir = root / "feature_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = root / "cache_complete.json"
    if marker.is_file():
        proof = read_json(marker)
        require(proof["experiment"] == exp_sha and all(sha256(cache_dir / n) == h for n, h in proof["files"].items()), "SD2.1 cache changed")
        print(f"[SKIP] SD2.1 feature cache verified ({proof['count']} samples)", flush=True)
        return

    rows = read_json(dataset_root / "prompts.json")["train"]
    train_folder = dataset_root / "images" / train_folder_name
    verify_image_folder(train_folder, rows)

    model_dir = root / "models/sd21"
    tokenizer = CLIPTokenizer.from_pretrained(str(model_dir), subfolder="tokenizer", local_files_only=True)
    text_enc = CLIPTextModel.from_pretrained(str(model_dir), subfolder="text_encoder", local_files_only=True).cuda().eval()
    vae = AutoencoderKL.from_pretrained(str(model_dir), subfolder="vae", local_files_only=True).cuda().eval()

    prog_p = root / "cache_progress.json"
    prog = read_json(prog_p) if prog_p.is_file() else {"experiment": exp_sha, "files": {}}
    files = {}
    for start in range(0, len(rows), 32):
        chunk_p = cache_dir / f"{start:05d}.pt"
        if chunk_p.name in prog["files"] and chunk_p.is_file() and sha256(chunk_p) == prog["files"][chunk_p.name]:
            files[chunk_p.name] = prog["files"][chunk_p.name]
            continue
        items = []
        for i in range(start, min(start + 32, len(rows)), 8):
            ids = list(range(i, min(i + 8, start + 32, len(rows))))
            with torch.inference_mode():
                toks = tokenizer(
                    [rows[j]["text"] for j in ids],
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                )
                emb = text_enc(toks.input_ids.cuda())[0]
                rgb = _pixels_512([train_folder / image_name(j) for j in ids])
                z = vae.encode(rgb).latent_dist.mode() * vae.config.scaling_factor
            items.extend({"index": j, "embedding": emb[k].float().cpu(), "latent": z[k].float().cpu()} for k, j in enumerate(ids))
        tmp = chunk_p.with_suffix(".partial")
        torch.save(items, tmp)
        tmp.replace(chunk_p)
        files[chunk_p.name] = sha256(chunk_p)
        prog["files"][chunk_p.name] = files[chunk_p.name]
        write_json(prog_p, prog)
        print(f"  [SD2.1 Cache] {min(start + 32, len(rows))}/{len(rows)}", flush=True)

    freeze(marker, {"experiment": exp_sha, "files": files, "count": len(rows)})


def _save_sd21_ckpt(root: Path, step: int, exp_sha: str, named: dict[str, torch.nn.Parameter], opt, rng, order, offset):
    from safetensors.torch import save_file

    ck_dir = root / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)
    dest = ck_dir / f"step_{step}"
    require(not dest.exists(), f"Checkpoint exists: {dest}")
    with tempfile.TemporaryDirectory(dir=str(ck_dir), prefix=".pending-") as tmp_s:
        tmp = Path(tmp_s)
        weights = {n: p.detach().cpu().contiguous() for n, p in named.items()}
        require(all(torch.isfinite(v).all().item() for v in weights.values()), "Nonfinite SD2.1 LoRA weights")
        save_file(weights, str(tmp / "trainable.safetensors"))
        torch.save(
            {
                "step": step,
                "experiment": exp_sha,
                "optimizer": opt.state_dict(),
                "rng": rng.get_state(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "order": order,
                "offset": offset,
            },
            tmp / "state.pt",
        )
        files = {p.relative_to(tmp).as_posix(): sha256(p) for p in tmp.rglob("*") if p.is_file()}
        write_json(tmp / "manifest.json", {"step": step, "experiment": exp_sha, "files": files})
        tmp.rename(dest)


def _verify_sd21_ckpt(cp: Path, exp_sha: str) -> dict[str, Any]:
    proof = read_json(cp / "manifest.json")
    require(proof["experiment"] == exp_sha and cp.name == f"step_{proof['step']}", f"Invalid SD2.1 checkpoint: {cp}")
    for fname, digest in proof["files"].items():
        require(sha256(cp / fname) == digest, f"Corrupted SD2.1 checkpoint file: {cp / fname}")
    return proof


def stage_train(root: Path, cfg: dict[str, Any]) -> None:
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from safetensors.torch import load_file

    exp_sha = sha256(root / "experiment.json")
    proof = read_json(root / "cache_complete.json")
    require(proof["experiment"] == exp_sha, "SD2.1 cache mismatch")

    data = []
    for name, digest in sorted(proof["files"].items()):
        p = root / "feature_cache" / name
        require(sha256(p) == digest, f"SD2.1 cache chunk changed: {name}")
        data.extend(torch.load(p, map_location="cpu", weights_only=True))
    n_samples = len(data)

    torch.manual_seed(int(cfg.get("seed", 0)))
    torch.cuda.manual_seed_all(int(cfg.get("seed", 0)))

    model_dir = root / "models/sd21"
    unet = UNet2DConditionModel.from_pretrained(
        str(model_dir), subfolder="unet", torch_dtype=torch.bfloat16, local_files_only=True
    ).cuda().requires_grad_(False)
    _, _, named = _attach_unet_lora(unet, r=int(cfg.get("lora_rank", 8)), alpha=int(cfg.get("lora_alpha", 8)))
    unet.enable_gradient_checkpointing()
    unet.train()

    scheduler = DDPMScheduler.from_pretrained(str(model_dir), subfolder="scheduler", local_files_only=True)
    pred_type = str(scheduler.config.prediction_type)

    lr_base = float(cfg.get("lr", 1e-4))
    max_steps = int(cfg["max_steps"])
    milestones = tuple(int(m) for m in cfg["milestones"])
    bs = int(cfg.get("batch_size", 4))
    warmup = int(cfg.get("warmup_steps", 100))
    save_every = int(cfg.get("save_every", 1000))

    opt = torch.optim.AdamW(named.values(), lr=lr_base, weight_decay=0.01)
    rng = torch.Generator("cpu").manual_seed(int(cfg.get("seed", 0)))
    start, order, offset = 0, [], 0

    ck_root = root / "checkpoints"
    existing = sorted((p for p in ck_root.glob("step_*") if p.name[5:].isdigit()), key=lambda p: int(p.name[5:])) if ck_root.exists() else []
    if existing:
        cp = existing[-1]
        _verify_sd21_ckpt(cp, exp_sha)
        weights = load_file(str(cp / "trainable.safetensors"))
        with torch.no_grad():
            for n, p in named.items():
                p.copy_(weights[n])
        st = torch.load(cp / "state.pt", map_location="cpu", weights_only=True)
        opt.load_state_dict(st["optimizer"])
        rng.set_state(st["rng"])
        torch.set_rng_state(st["cpu_rng"])
        torch.cuda.set_rng_state_all(st["cuda_rng"])
        start, order, offset = int(st["step"]), list(st["order"]), int(st["offset"])
        print(f"[SD2.1 RESUME] step {start}/{max_steps}", flush=True)

    if start >= max_steps:
        print(f"[SKIP] SD2.1 already trained to {max_steps}", flush=True)
        return

    log_csv = root / "losses.csv"
    prev_rows = []
    if log_csv.is_file():
        with log_csv.open(newline="", encoding="utf-8") as f:
            prev_rows = list(csv.DictReader(f))[:start]

    with log_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "loss", "lr"])
        writer.writeheader()
        writer.writerows(prev_rows)
        f.flush()
        for step in range(start, max_steps):
            if offset + bs > len(order):
                order = torch.randperm(n_samples, generator=rng).tolist()
                offset = 0
            ids = order[offset : offset + bs]
            offset += bs
            batch = [data[i] for i in ids]
            z = torch.stack([r["latent"] for r in batch]).cuda().to(torch.bfloat16)
            emb = torch.stack([r["embedding"] for r in batch]).cuda().to(torch.bfloat16)
            noise = torch.randn_like(z)
            t = torch.randint(0, scheduler.config.num_train_timesteps, (bs,), device="cuda").long()
            noisy = scheduler.add_noise(z, noise, t)
            target = scheduler.get_velocity(z, noise, t) if pred_type == "v_prediction" else noise

            lr_mult = min(1.0, (step + 1) / float(max(warmup, 1)))
            if step + 1 > warmup:
                prog = (step + 1 - warmup) / float(max(max_steps - warmup, 1))
                lr_mult = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            opt.param_groups[0]["lr"] = lr_base * lr_mult
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = unet(noisy, t, encoder_hidden_states=emb, return_dict=False)[0]
                loss = F.mse_loss(pred.float(), target.float())
            require(torch.isfinite(loss).item(), "Nonfinite SD2.1 loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(named.values()), 1.0, error_if_nonfinite=True)
            opt.step()

            writer.writerow({"step": step + 1, "loss": float(loss.detach().item()), "lr": opt.param_groups[0]["lr"]})
            f.flush()
            if (step + 1) % 100 == 0 or (step + 1) == max_steps:
                print(f"  [SD2.1 {step+1}/{max_steps}] loss={float(loss.detach().item()):.5f}", flush=True)
            if (step + 1) % save_every == 0 or (step + 1) in milestones or (step + 1) == max_steps:
                _save_sd21_ckpt(root, step + 1, exp_sha, named, opt, rng, order, offset)


def stage_generate(root: Path, cfg: dict[str, Any], dataset_root: Path) -> None:
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    from safetensors.torch import load_file

    exp_sha = sha256(root / "experiment.json")
    rows = read_json(dataset_root / "prompts.json")["test"]
    model_dir = root / "models/sd21"
    pipe = StableDiffusionPipeline.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, safety_checker=None, local_files_only=True
    ).to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    named = None
    rk = int(cfg.get("lora_rank", 8))
    bs = int(cfg.get("gen_batch_size", 4))

    for step in [None] + [int(m) for m in cfg["milestones"]]:
        label = "sd21_base" if step is None else f"sd21_r{rk}_{step}"
        ck_sha = None
        if step is not None:
            cp = root / "checkpoints" / f"step_{step}"
            _verify_sd21_ckpt(cp, exp_sha)
            ck_sha = sha256(cp / "manifest.json")
            if named is None:
                _, _, named = _attach_unet_lora(pipe.unet, r=rk, alpha=int(cfg.get("lora_alpha", 8)))
                pipe.unet.eval()
            weights = load_file(str(cp / "trainable.safetensors"))
            with torch.no_grad():
                for n, p in named.items():
                    p.copy_(weights[n])

        folder = root / "images" / label
        folder.mkdir(parents=True, exist_ok=True)
        freeze(folder / "generation.json", {"experiment": exp_sha, "checkpoint": ck_sha, "steps": 50, "cfg": 7.5, "size": 512, "seed": "500000+i"})
        prog_p = folder / "progress.json"
        prog = read_json(prog_p) if prog_p.is_file() else {}

        for start in range(0, len(rows), bs):
            ids = list(range(start, min(start + bs, len(rows))))
            names = [image_name(i) for i in ids]
            if all(n in prog and (folder / n).is_file() for n in names):
                continue
            with torch.inference_mode():
                images = pipe(
                    prompt=[rows[i]["text"] for i in ids],
                    height=512,
                    width=512,
                    num_inference_steps=50,
                    guidance_scale=7.5,
                    generator=[torch.Generator("cuda").manual_seed(500000 + i) for i in ids],
                ).images
            for name, im in zip(names, images):
                tmp = folder / f".{name}.partial.png"
                im.save(tmp)
                tmp.replace(folder / name)
                prog[name] = sha256(folder / name)
            write_json(prog_p, prog)
            if (start + len(ids)) % 100 == 0 or (start + len(ids)) == len(rows):
                print(f"  [Gen {label}] {start+len(ids)}/{len(rows)}", flush=True)

        freeze(
            folder / "image_hashes.json",
            [{"file_name": image_name(i), "text": rows[i]["text"], "sha256": prog[image_name(i)]} for i in range(len(rows))],
        )


def stage_evaluate(
    root: Path,
    cfg: dict[str, Any],
    dataset_root: Path,
    rdr_a_path: Path,
    rdr_b_path: Path,
    vae_path: Path,
    infinity_repo: Path,
) -> None:
    rows = read_json(dataset_root / "prompts.json")["test"]
    rk = int(cfg.get("lora_rank", 8))
    folders = [("sd21_base", root / "images/sd21_base")] + [
        (f"sd21_r{rk}_{int(m)}", root / "images" / f"sd21_r{rk}_{int(m)}") for m in cfg["milestones"]
    ]
    evaluate_student_run(
        run_root=root,
        prompts_test=rows,
        model_folders=folders,
        null_label="sd21_base",
        rdr_a_path=rdr_a_path,
        rdr_b_path=rdr_b_path,
        vae_path=vae_path,
        infinity_repo=infinity_repo,
        aggregate_sizes=tuple(int(s) for s in cfg.get("aggregate_sizes", [1, 16, 32, 64, 128, 256, 512])),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Distill Student SD2.1-base from Teacher M1 RGB")
    parser.add_argument("stage", nargs="?", default="all", choices=("all", *STAGES))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--train-folder", type=str, default="teacher_wm_train")
    parser.add_argument("--infinity-repo", type=Path, default=Path(os.environ.get("INFINITY_REPO", str(REPO_ROOT / "third_party/Infinity"))))
    parser.add_argument("--rdr-a", type=Path, required=True)
    parser.add_argument("--rdr-b", type=Path, required=True)
    parser.add_argument("--infinity-vae", type=Path, required=True)
    args = parser.parse_args(argv)

    cfg = read_json(args.config)
    if args.stage == "all":
        extra = [
            "--config", str(args.config),
            "--root", str(args.root),
            "--dataset-root", str(args.dataset_root),
            "--train-folder", args.train_folder,
            "--infinity-repo", str(args.infinity_repo),
            "--rdr-a", str(args.rdr_a),
            "--rdr-b", str(args.rdr_b),
            "--infinity-vae", str(args.infinity_vae),
        ]
        run_stages_isolated(args.root, "radio_var.m2.distill_sd21", STAGES, extra_args=extra, lock_name=".sd21.lock")
    elif args.stage == "prepare":
        stage_prepare(args.root, cfg, args.dataset_root, args.train_folder)
    elif args.stage == "cache":
        stage_cache(args.root, args.dataset_root, args.train_folder)
    elif args.stage == "train":
        stage_train(args.root, cfg)
    elif args.stage == "generate":
        stage_generate(args.root, cfg, args.dataset_root)
    elif args.stage == "evaluate":
        stage_evaluate(args.root, cfg, args.dataset_root, args.rdr_a, args.rdr_b, args.infinity_vae, args.infinity_repo)


if __name__ == "__main__":
    main()
