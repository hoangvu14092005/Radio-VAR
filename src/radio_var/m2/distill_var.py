"""Student M2 Distillation Pipeline for FoundationVision/VAR (`VAR-d16 256px` & `VAR-d36 512px`).

Stages (`prepare -> cache -> train -> generate -> evaluate`), following `Malicious_quantization`:
- `prepare`: Verify Teacher M1 dataset (`prompts.json`, `image_hashes.json`), clone/pin `FoundationVision/VAR`,
  download & hash `vae_ch160v4096z32.pth` and `var_d{16|30|36}.pth`.
- `cache`: Pre-tokenize all training RGB images into 10 multi-scale discrete VQ token maps (`train_tokens.pt`)
  so VQ-VAE encoder/decoder never occupy VRAM during Transformer training.
- `train`: Attach LoRA (supporting both `.weight` and `.forward` callsites in `VAR` `SelfAttention` & `FFN`)
  or full fine-tune, train with multi-scale cross-entropy (`cond_drop_rate=0.1`), atomic checkpoints + RNG resume.
- `generate`: Generate paired `var_base` and milestone checkpoints on `test` classes (`seed = 500000 + i`).
- `evaluate`: Dual evaluation (`>=24/32` coordinate aggregation + continuous `AUROC / TPR@1%` + paired `LPIPS / PSNR`).
"""
from __future__ import annotations

import argparse
import csv
import gc
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from radio_var.common import code_identity, freeze, image_name, read_json, require, run_stages_isolated, sha256, verify_image_folder, write_json
from radio_var.m2.evaluate import evaluate_student_run

REPO_ROOT = Path(__file__).resolve().parents[3]
STAGES = ("prepare", "cache", "train", "generate", "evaluate")
VAR_GIT_URL = "https://github.com/FoundationVision/VAR.git"
VAR_GIT_COMMIT = "78b95394fc5896192e3a003e4b295f8ea743c48f"


class VarLoRALinear(nn.Module):
    """LoRA adapter compatible with both `F.linear(x, layer.weight, ...)` and `layer(x)` in `VAR`."""

    def __init__(self, base_layer: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        dev = base_layer.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, base_layer.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base_layer.out_features, self.r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        if self.scaling == 0.0:
            return self.base_layer.weight
        delta = (self.lora_B @ self.lora_A) * self.scaling
        return self.base_layer.weight + delta.to(self.base_layer.weight.dtype)

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_layer.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


def attach_var_lora(var_model: nn.Module, r: int = 8, alpha: float = 16.0) -> dict[str, nn.Parameter]:
    target_kws = ("mat_qkv", "proj", "fc1", "fc2")
    for name, module in list(var_model.named_modules()):
        if isinstance(module, nn.Linear) and any(kw in name for kw in target_kws) and "head" not in name:
            parent_name, _, child_name = name.rpartition(".")
            parent = var_model.get_submodule(parent_name) if parent_name else var_model
            setattr(parent, child_name, VarLoRALinear(module, r=r, alpha=alpha))
    named = {n: p for n, p in var_model.named_parameters() if p.requires_grad}
    require(bool(named) and all("lora_" in n for n in named), "Unexpected trainable parameters in VAR LoRA")
    return named


def ensure_var_repo_and_weights(var_repo: Path, models_dir: Path, depth: int) -> tuple[Path, Path]:
    if not (var_repo / "models/__init__.py").is_file():
        subprocess.run(["git", "clone", "-q", VAR_GIT_URL, str(var_repo)], check=True)
        subprocess.run(["git", "-C", str(var_repo), "checkout", "--detach", VAR_GIT_COMMIT], check=True)
    from huggingface_hub import hf_hub_download

    models_dir.mkdir(parents=True, exist_ok=True)
    vq_name = "vae_ch160v4096z32.pth"
    gpt_name = f"var_d{int(depth)}.pth"
    vq_p = models_dir / vq_name
    gpt_p = models_dir / gpt_name
    if not vq_p.is_file():
        hf_hub_download(repo_id="FoundationVision/var", filename=vq_name, local_dir=str(models_dir))
    if not gpt_p.is_file():
        hf_hub_download(repo_id="FoundationVision/var", filename=gpt_name, local_dir=str(models_dir))
    require(vq_p.is_file() and gpt_p.is_file(), f"Missing VAR weights in {models_dir}")
    return vq_p, gpt_p


def build_var_pair(var_repo: Path, vq_p: Path, gpt_p: Path, depth: int, v_patch_nums: tuple[int, ...], device: str = "cuda"):
    if str(var_repo) not in sys.path:
        sys.path.insert(0, str(var_repo))
    from models import build_vae_var

    vae_local, var_wo_ddp = build_vae_var(
        V=4096,
        Cvae=32,
        ch=160,
        share_quant_resi=4,
        device=device,
        patch_nums=tuple(int(x) for x in v_patch_nums),
        num_classes=1000,
        depth=int(depth),
        shared_aln=bool(int(depth) == 36),
    )
    vae_local.load_state_dict(torch.load(vq_p, map_location="cpu"), strict=True)
    var_wo_ddp.load_state_dict(torch.load(gpt_p, map_location="cpu"), strict=True)
    vae_local.eval().requires_grad_(False)
    var_wo_ddp.eval().requires_grad_(False)
    return vae_local, var_wo_ddp


def stage_prepare(root: Path, cfg: dict[str, Any], dataset_root: Path, train_folder_name: str, var_repo: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    prompts = read_json(dataset_root / "prompts.json")
    train_folder = dataset_root / "images" / train_folder_name
    train_sha = verify_image_folder(train_folder, prompts["train"])
    require("class_id" in prompts["train"][0], "VAR requires class_id in prompts.json (use suite='imagenet1k')")

    vq_p, gpt_p = ensure_var_repo_and_weights(var_repo, root / "models", int(cfg["depth"]))
    identity = {
        "vqvae": {"file": vq_p.name, "sha256": sha256(vq_p)},
        "var_gpt": {"file": gpt_p.name, "sha256": sha256(gpt_p)},
    }
    freeze(root / "model_identity.json", identity)
    freeze(
        root / "experiment.json",
        {
            "method": f"m2_var_d{cfg['depth']}_{cfg['resolution']}",
            "dataset_root": str(dataset_root.resolve()),
            "train_folder": train_folder_name,
            "train_manifest_sha256": train_sha,
            "prompts_sha256": sha256(dataset_root / "prompts.json"),
            "model_identity_sha256": sha256(root / "model_identity.json"),
            "code": code_identity(REPO_ROOT / "src/radio_var"),
            "cfg": cfg,
        },
    )
    print(f"[VAR PREPARE OK] depth={cfg['depth']} res={cfg['resolution']} train={train_folder_name}", flush=True)


def stage_cache(root: Path, cfg: dict[str, Any], dataset_root: Path, train_folder_name: str, var_repo: Path) -> None:
    exp_sha = sha256(root / "experiment.json")
    tok_path = root / "train_tokens.pt"
    marker = root / "cache_complete.json"
    if marker.is_file() and tok_path.is_file():
        proof = read_json(marker)
        require(proof["experiment"] == exp_sha and proof["tokens_sha256"] == sha256(tok_path), "VAR token cache changed")
        print(f"[SKIP] VAR token cache verified: {tok_path}", flush=True)
        return

    prompts = read_json(dataset_root / "prompts.json")["train"]
    train_folder = dataset_root / "images" / train_folder_name
    verify_image_folder(train_folder, prompts)

    vq_p = root / "models/vae_ch160v4096z32.pth"
    if str(var_repo) not in sys.path:
        sys.path.insert(0, str(var_repo))
    from models.vqvae import VQVAE

    v_pnums = tuple(int(x) for x in cfg["v_patch_nums"])
    res_sz = int(cfg["resolution"])
    vae_local = VQVAE(vocab_size=4096, z_channels=32, ch=160, test_mode=True, share_quant_resi=4, v_patch_nums=v_pnums).cuda().eval()
    vae_local.load_state_dict(torch.load(vq_p, map_location="cpu"), strict=True)

    gt_rows: list[torch.Tensor] = []
    labels: list[int] = []
    bs = 16
    for start in range(0, len(prompts), bs):
        end = min(start + bs, len(prompts))
        ims = []
        for i in range(start, end):
            with Image.open(train_folder / image_name(i)) as im:
                arr = np.asarray(im.convert("RGB").resize((res_sz, res_sz), Image.Resampling.LANCZOS), dtype=np.float32) / 127.5 - 1.0
                ims.append(torch.from_numpy(arr).permute(2, 0, 1))
            labels.append(int(prompts[i]["class_id"]))
        with torch.inference_mode():
            idx_list = vae_local.img_to_idxBl(torch.stack(ims).cuda())
            gt_bl = torch.cat(idx_list, dim=1).to(torch.int16).cpu()
            gt_rows.append(gt_bl)
        if end % 200 == 0 or end == len(prompts):
            print(f"  [VAR Cache] {end}/{len(prompts)}", flush=True)

    payload = {
        "gt_bl": torch.cat(gt_rows, dim=0),
        "labels": torch.tensor(labels, dtype=torch.long),
        "v_patch_nums": list(v_pnums),
    }
    tmp = tok_path.with_suffix(".partial.pt")
    torch.save(payload, tmp)
    tmp.replace(tok_path)
    freeze(marker, {"experiment": exp_sha, "tokens_sha256": sha256(tok_path), "count": len(prompts)})
    print(f"[VAR CACHE OK] {tok_path} shape={tuple(payload['gt_bl'].shape)}", flush=True)


def _save_var_ckpt(root: Path, step: int, exp_sha: str, named: dict[str, nn.Parameter], opt, rng, order, offset):
    ck_dir = root / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)
    dest = ck_dir / f"step_{step}"
    require(not dest.exists(), f"Checkpoint exists: {dest}")
    with tempfile.TemporaryDirectory(dir=str(ck_dir), prefix=".pending-") as tmp_s:
        tmp = Path(tmp_s)
        weights = {n: p.detach().cpu().contiguous() for n, p in named.items()}
        require(all(torch.isfinite(v).all().item() for v in weights.values()), "Nonfinite VAR LoRA weights")
        torch.save(weights, tmp / "trainable.pt")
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
        files = {p.name: sha256(p) for p in tmp.iterdir() if p.is_file()}
        write_json(tmp / "manifest.json", {"step": step, "experiment": exp_sha, "files": files})
        tmp.rename(dest)


def _verify_var_ckpt(cp: Path, exp_sha: str) -> dict[str, Any]:
    proof = read_json(cp / "manifest.json")
    require(proof["experiment"] == exp_sha and cp.name == f"step_{proof['step']}", f"Invalid VAR checkpoint: {cp}")
    for fname, digest in proof["files"].items():
        require(sha256(cp / fname) == digest, f"Corrupted checkpoint file: {cp / fname}")
    return proof


def stage_train(root: Path, cfg: dict[str, Any], var_repo: Path) -> None:
    exp_sha = sha256(root / "experiment.json")
    proof = read_json(root / "cache_complete.json")
    require(proof["experiment"] == exp_sha and sha256(root / "train_tokens.pt") == proof["tokens_sha256"], "VAR cache mismatch")

    cache_data = torch.load(root / "train_tokens.pt", map_location="cpu", weights_only=True)
    gt_all: torch.Tensor = cache_data["gt_bl"]
    labels_all: torch.Tensor = cache_data["labels"]
    v_pnums = tuple(int(x) for x in cfg["v_patch_nums"])
    seg_lens = [p * p for p in v_pnums]
    n_samples = len(gt_all)

    torch.manual_seed(int(cfg.get("seed", 0)))
    torch.cuda.manual_seed_all(int(cfg.get("seed", 0)))

    vq_p = root / "models/vae_ch160v4096z32.pth"
    gpt_p = root / f"models/var_d{int(cfg['depth'])}.pth"
    vae_local, var_model = build_var_pair(var_repo, vq_p, gpt_p, int(cfg["depth"]), v_pnums, device="cuda")
    quantizer_only = vae_local.quantize
    del vae_local
    gc.collect()
    torch.cuda.empty_cache()

    named = attach_var_lora(var_model, r=int(cfg.get("lora_rank", 8)), alpha=float(cfg.get("lora_alpha", 16.0)))
    var_model.train()
    var_model.cond_drop_rate = float(cfg.get("cond_drop_rate", 0.1))

    max_steps = int(cfg["max_steps"])
    milestones = tuple(int(m) for m in cfg["milestones"])
    bs = int(cfg.get("batch_size", 8))
    lr_base = float(cfg.get("lr", 1e-4))
    warmup = int(cfg.get("warmup_steps", 100))

    opt = torch.optim.AdamW(named.values(), lr=lr_base, betas=(0.9, 0.95), weight_decay=0.01)
    rng = torch.Generator("cpu").manual_seed(int(cfg.get("seed", 0)))
    start, order, offset = 0, [], 0

    ck_root = root / "checkpoints"
    existing = sorted((p for p in ck_root.glob("step_*") if p.name[5:].isdigit()), key=lambda p: int(p.name[5:])) if ck_root.exists() else []
    if existing:
        cp = existing[-1]
        _verify_var_ckpt(cp, exp_sha)
        weights = torch.load(cp / "trainable.pt", map_location="cpu", weights_only=True)
        with torch.no_grad():
            for n, p in named.items():
                p.copy_(weights[n].to(p.device))
        st = torch.load(cp / "state.pt", map_location="cpu", weights_only=True)
        opt.load_state_dict(st["optimizer"])
        rng.set_state(st["rng"])
        torch.set_rng_state(st["cpu_rng"])
        torch.cuda.set_rng_state_all(st["cuda_rng"])
        start, order, offset = int(st["step"]), list(st["order"]), int(st["offset"])
        print(f"[VAR RESUME] step {start}/{max_steps}", flush=True)

    if start >= max_steps:
        print(f"[SKIP] VAR already trained to {max_steps}", flush=True)
        return

    log_csv = root / "losses.csv"
    prev_rows = []
    if log_csv.is_file():
        with log_csv.open(newline="", encoding="utf-8") as f:
            prev_rows = list(csv.DictReader(f))[:start]

    save_every = int(cfg.get("save_every", 500))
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

            gt_b = gt_all[ids].cuda().long()
            lbl_b = labels_all[ids].cuda().long()
            with torch.no_grad():
                idx_bl_list = list(gt_b.split(seg_lens, dim=1))
                x_wo_first = quantizer_only.idxBl_to_var_input(idx_bl_list)

            lr_mult = min(1.0, (step + 1) / float(max(warmup, 1)))
            if step + 1 > warmup:
                prog = (step + 1 - warmup) / float(max(max_steps - warmup, 1))
                lr_mult = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            opt.param_groups[0]["lr"] = lr_base * lr_mult
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_blv = var_model(lbl_b, x_wo_first)
                loss = F.cross_entropy(
                    logits_blv.float().reshape(-1, logits_blv.shape[-1]),
                    gt_b.reshape(-1),
                    label_smoothing=float(cfg.get("label_smoothing", 0.0)),
                )
            require(torch.isfinite(loss).item(), "Nonfinite VAR distillation loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(named.values()), 1.0, error_if_nonfinite=True)
            opt.step()

            writer.writerow({"step": step + 1, "loss": float(loss.detach().item()), "lr": opt.param_groups[0]["lr"]})
            f.flush()
            if (step + 1) % 50 == 0 or (step + 1) == max_steps:
                print(f"  [VAR {step+1}/{max_steps}] loss={float(loss.detach().item()):.4f} lr={opt.param_groups[0]['lr']:.2e}", flush=True)
            if (step + 1) % save_every == 0 or (step + 1) in milestones or (step + 1) == max_steps:
                _save_var_ckpt(root, step + 1, exp_sha, named, opt, rng, order, offset)


def stage_generate(root: Path, cfg: dict[str, Any], dataset_root: Path, var_repo: Path) -> None:
    exp_sha = sha256(root / "experiment.json")
    rows = read_json(dataset_root / "prompts.json")["test"]
    v_pnums = tuple(int(x) for x in cfg["v_patch_nums"])
    vq_p = root / "models/vae_ch160v4096z32.pth"
    gpt_p = root / f"models/var_d{int(cfg['depth'])}.pth"
    _, var_model = build_var_pair(var_repo, vq_p, gpt_p, int(cfg["depth"]), v_pnums, device="cuda")

    milestones = [None] + [int(m) for m in cfg["milestones"]]
    named = None
    bs = int(cfg.get("gen_batch_size", 8))
    cfg_infer = float(cfg.get("cfg_infer", 4.0))

    for step in milestones:
        label = "var_base" if step is None else f"var_lora_{step}"
        ck_sha = None
        if step is not None:
            cp = root / "checkpoints" / f"step_{step}"
            _verify_var_ckpt(cp, exp_sha)
            ck_sha = sha256(cp / "manifest.json")
            if named is None:
                named = attach_var_lora(var_model, r=int(cfg.get("lora_rank", 8)), alpha=float(cfg.get("lora_alpha", 16.0)))
                var_model.eval()
            weights = torch.load(cp / "trainable.pt", map_location="cpu", weights_only=True)
            with torch.no_grad():
                for n, p in named.items():
                    p.copy_(weights[n].to(p.device))

        folder = root / "images" / label
        folder.mkdir(parents=True, exist_ok=True)
        freeze(
            folder / "generation.json",
            {"experiment": exp_sha, "checkpoint": ck_sha, "cfg": cfg_infer, "count": len(rows), "seed": "500000+start"},
        )
        prog_p = folder / "progress.json"
        prog = read_json(prog_p) if prog_p.is_file() else {}

        for start in range(0, len(rows), bs):
            ids = list(range(start, min(start + bs, len(rows))))
            names = [image_name(i) for i in ids]
            if all(n in prog and (folder / n).is_file() for n in names):
                continue
            lbl_b = torch.tensor([int(rows[i]["class_id"]) for i in ids], device="cuda", dtype=torch.long)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                imgs_01 = var_model.autoregressive_infer_cfg(
                    B=len(ids), label_B=lbl_b, cfg=cfg_infer, top_k=900, top_p=0.95, more_smooth=False, g_seed=500000 + start
                )
            for name, img_t in zip(names, imgs_01):
                arr = (img_t.float().clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
                tmp = folder / f".{name}.partial.png"
                Image.fromarray(arr).save(tmp)
                tmp.replace(folder / name)
                prog[name] = sha256(folder / name)
            write_json(prog_p, prog)
            if (start + len(ids)) % 100 == 0 or (start + len(ids)) == len(rows):
                print(f"  [Gen {label}] {start+len(ids)}/{len(rows)}", flush=True)

        freeze(
            folder / "image_hashes.json",
            [{"file_name": image_name(i), "text": rows[i]["text"], "class_id": int(rows[i]["class_id"]), "sha256": prog[image_name(i)]} for i in range(len(rows))],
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
    folders = [("var_base", root / "images/var_base")] + [
        (f"var_lora_{int(m)}", root / "images" / f"var_lora_{int(m)}") for m in cfg["milestones"]
    ]
    evaluate_student_run(
        run_root=root,
        prompts_test=rows,
        model_folders=folders,
        null_label="var_base",
        rdr_a_path=rdr_a_path,
        rdr_b_path=rdr_b_path,
        vae_path=vae_path,
        infinity_repo=infinity_repo,
        aggregate_sizes=tuple(int(s) for s in cfg.get("aggregate_sizes", [1, 16, 32, 64, 128, 256, 512])),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Distill Student VAR (256px / 512px) from Teacher M1 RGB")
    parser.add_argument("stage", nargs="?", default="all", choices=("all", *STAGES))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--train-folder", type=str, default="teacher_wm_train")
    parser.add_argument("--var-repo", type=Path, default=Path(os.environ.get("VAR_REPO", str(REPO_ROOT / "third_party/VAR"))))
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
            "--var-repo", str(args.var_repo),
            "--infinity-repo", str(args.infinity_repo),
            "--rdr-a", str(args.rdr_a),
            "--rdr-b", str(args.rdr_b),
            "--infinity-vae", str(args.infinity_vae),
        ]
        run_stages_isolated(args.root, "radio_var.m2.distill_var", STAGES, extra_args=extra, lock_name=".var.lock")
    elif args.stage == "prepare":
        stage_prepare(args.root, cfg, args.dataset_root, args.train_folder, args.var_repo)
    elif args.stage == "cache":
        stage_cache(args.root, cfg, args.dataset_root, args.train_folder, args.var_repo)
    elif args.stage == "train":
        stage_train(args.root, cfg, args.var_repo)
    elif args.stage == "generate":
        stage_generate(args.root, cfg, args.dataset_root, args.var_repo)
    elif args.stage == "evaluate":
        stage_evaluate(args.root, cfg, args.dataset_root, args.rdr_a, args.rdr_b, args.infinity_vae, args.infinity_repo)


if __name__ == "__main__":
    main()
