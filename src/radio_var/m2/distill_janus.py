"""Student M2 Distillation Pipeline for `deepseek-ai/Janus-Pro-1B` (Discrete VQ-16x `384px`, `24x24 = 576` tokens).

Faithfully adapted from `tungserver99/Malicious_quantization/sd21_janus/janus_distill.py` & `pipeline.py`:
- `prepare`: Verify Teacher M1 dataset, clone/pin DeepSeek Janus library (`1daa72fa...`), snapshot-download
  `deepseek-ai/Janus-Pro-1B @ 960ab33191f61342a4c60ae74d8dc356a39fafcb`.
- `cache`: Pre-tokenize all training & validation RGB images (`384x384` LANCZOS -> `[N, 576]` VQ codes).
- `train`: Attach PEFT `LoraConfig(r=4, lora_alpha=4)` on `q/k/v/o/gate/up/down_proj`, train `12,500` steps
  (`batch=4`, `lr=1e-4`, `100`-step linear warmup, `10%` prompt dropout, atomic SHA-256 checkpoints + RNG resume).
- `generate`: Generate paired `janus_base` and milestone checkpoints (`CFG=5.0`, `seed = 100000 + start`).
- `evaluate`: Dual evaluation (`>=24/32` coordinate aggregation + continuous `AUROC / TPR@1%` + paired `LPIPS / PSNR`).
"""
from __future__ import annotations

import argparse
import collections
import collections.abc
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
from PIL import Image
import torch

from radio_var.common import code_identity, freeze, image_name, read_json, require, run_stages_isolated, sha256, verify_image_folder, write_json
from radio_var.m2.evaluate import evaluate_student_run

for _cname in ("Mapping", "MutableMapping", "Sequence"):
    if not hasattr(collections, _cname):
        setattr(collections, _cname, getattr(collections.abc, _cname))

REPO_ROOT = Path(__file__).resolve().parents[3]
STAGES = ("prepare", "cache", "train", "generate", "evaluate")
JANUS_HF_REPO = "deepseek-ai/Janus-Pro-1B"
JANUS_HF_REV = "960ab33191f61342a4c60ae74d8dc356a39fafcb"
JANUS_GIT_URL = "https://github.com/deepseek-ai/Janus.git"
JANUS_GIT_COMMIT = "1daa72fa409002d40931bd7b36a9280362469ead"


def _ensure_janus_vendor_and_snapshot(janus_lib: Path, model_dir: Path) -> None:
    if not (janus_lib / "janus/models/__init__.py").is_file():
        subprocess.run(["git", "clone", "-q", JANUS_GIT_URL, str(janus_lib)], check=True)
        subprocess.run(["git", "-C", str(janus_lib), "checkout", "--detach", JANUS_GIT_COMMIT], check=True)
    marker = model_dir / ".janus_snapshot.json"
    if marker.is_file():
        require(read_json(marker) == {"repository": JANUS_HF_REPO, "revision": JANUS_HF_REV}, f"Invalid Janus snapshot: {model_dir}")
        return
    from huggingface_hub import snapshot_download

    model_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=JANUS_HF_REPO,
        revision=JANUS_HF_REV,
        local_dir=str(model_dir),
        allow_patterns=["*.json", "*.bin", "*.safetensors", "*.model", "*.py", "*.txt"],
    )
    write_json(marker, {"repository": JANUS_HF_REPO, "revision": JANUS_HF_REV})


def _load_janus(janus_lib: Path, model_dir: Path):
    if str(janus_lib) not in sys.path:
        sys.path.insert(0, str(janus_lib))
    from janus.models import VLChatProcessor
    from transformers import AutoModelForCausalLM

    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    processor = VLChatProcessor.from_pretrained(str(model_dir))
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()
    model.requires_grad_(False)
    return processor, model


def _image_tensor_384(im: Image.Image, size: int = 384) -> torch.Tensor:
    im_r = im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(im_r, copy=True)).permute(2, 0, 1).float() / 127.5 - 1.0


def _prompt_ids(processor: Any, text: str) -> list[int]:
    conv = [{"role": "<|User|>", "content": text}, {"role": "<|Assistant|>", "content": ""}]
    sft = processor.apply_sft_template_for_multi_turn_prompts(conversations=conv, sft_format=processor.sft_format, system_prompt="") + processor.image_start_tag
    return processor.tokenizer.encode(sft)


def _prefixes(processor: Any, texts: list[str], drop: bool = False, cfg: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [_prompt_ids(processor, t) for t in texts]
    length = max(len(r) for r in rows)
    ids = torch.full((len(rows) * (2 if cfg else 1), length), processor.pad_id, device="cuda", dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(rows):
        j = 2 * i if cfg else i
        ids[j, -len(row) :] = torch.tensor(row, device="cuda")
        mask[j, -len(row) :] = 1
        if drop and torch.rand(()).item() < 0.1:
            ids[j, -len(row) + 1 : -1] = processor.pad_id
        if cfg:
            ids[j + 1] = ids[j]
            ids[j + 1, -len(row) + 1 : -1] = processor.pad_id
            mask[j + 1] = mask[j]
    return ids, mask


def _loss_for(processor: Any, model: Any, codes: torch.Tensor, rows: list[dict[str, Any]], drop: bool = False) -> torch.Tensor:
    codes = codes.clone()
    ids, mask = _prefixes(processor, [r["text"] for r in rows], drop=drop)
    text_emb = model.language_model.get_input_embeddings()(ids)
    img_emb = model.prepare_gen_img_embeds(codes[:, :-1])
    embeds = torch.cat([text_emb, img_emb], dim=1)
    attention = torch.cat([mask, torch.ones_like(codes[:, :-1])], dim=1)
    out = model.language_model.model(inputs_embeds=embeds, attention_mask=attention, use_cache=False).last_hidden_state
    logits = model.gen_head(out[:, ids.shape[1] - 1 :])
    require(logits.shape[:2] == codes.shape, f"Janus logits mismatch: {logits.shape} vs {codes.shape}")
    return torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), codes.reshape(-1))


def stage_prepare(root: Path, cfg: dict[str, Any], dataset_root: Path, train_folder_name: str, janus_lib: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    prompts = read_json(dataset_root / "prompts.json")
    train_sha = verify_image_folder(dataset_root / "images" / train_folder_name, prompts["train"])
    model_dir = root / "models/janus_pro_1b"
    _ensure_janus_vendor_and_snapshot(janus_lib, model_dir)
    files = {p.relative_to(model_dir).as_posix(): sha256(p) for p in sorted(model_dir.rglob("*")) if p.is_file() and ".cache" not in p.parts}
    freeze(root / "model_identity.json", {"repo": JANUS_HF_REPO, "revision": JANUS_HF_REV, "files": files})
    freeze(
        root / "experiment.json",
        {
            "method": "m2_janus_pro_1b_vq16x",
            "dataset_root": str(dataset_root.resolve()),
            "train_folder": train_folder_name,
            "train_manifest_sha256": train_sha,
            "prompts_sha256": sha256(dataset_root / "prompts.json"),
            "model_identity_sha256": sha256(root / "model_identity.json"),
            "code": code_identity(REPO_ROOT / "src/radio_var"),
            "cfg": cfg,
        },
    )
    print(f"[JANUS PREPARE OK] {root / 'experiment.json'}", flush=True)


def stage_cache(root: Path, dataset_root: Path, train_folder_name: str, janus_lib: Path) -> None:
    exp_sha = sha256(root / "experiment.json")
    tok_path = root / "train_tokens.pt"
    marker = root / "cache_complete.json"
    if marker.is_file() and tok_path.is_file():
        proof = read_json(marker)
        require(proof["experiment"] == exp_sha and proof["tokens_sha256"] == sha256(tok_path), "Janus token cache changed")
        print(f"[SKIP] Janus token cache verified: {tok_path}", flush=True)
        return

    rows = read_json(dataset_root / "prompts.json")["train"]
    train_folder = dataset_root / "images" / train_folder_name
    verify_image_folder(train_folder, rows)
    _, model = _load_janus(janus_lib, root / "models/janus_pro_1b")

    chunks = []
    for start in range(0, len(rows), 8):
        end = min(start + 8, len(rows))
        ims = []
        for i in range(start, end):
            with Image.open(train_folder / image_name(i)) as im:
                ims.append(_image_tensor_384(im, 384))
        with torch.inference_mode():
            _, _, info = model.gen_vision_model.encode(torch.stack(ims).cuda().to(torch.bfloat16))
        codes = info[2].reshape(len(ims), 576).cpu().long()
        chunks.append(codes)
        if end % 200 == 0 or end == len(rows):
            print(f"  [Janus Tokenize] {end}/{len(rows)}", flush=True)

    all_codes = torch.cat(chunks, dim=0)
    tmp = tok_path.with_suffix(".partial.pt")
    torch.save(all_codes, tmp)
    tmp.replace(tok_path)
    freeze(marker, {"experiment": exp_sha, "tokens_sha256": sha256(tok_path), "count": len(rows)})
    print(f"[JANUS CACHE OK] {tok_path} shape={tuple(all_codes.shape)}", flush=True)


def _save_janus_ckpt(root: Path, step: int, exp_sha: str, adapter: Any, opt: Any, rng: Any, order: list[int], offset: int) -> None:
    ck_dir = root / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)
    dest = ck_dir / f"step_{step}"
    require(not dest.exists(), f"Checkpoint exists: {dest}")
    with tempfile.TemporaryDirectory(dir=str(ck_dir), prefix=".pending-") as tmp_s:
        tmp = Path(tmp_s)
        adapter.save_pretrained(str(tmp))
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
            tmp / "training.pt",
        )
        files = {p.relative_to(tmp).as_posix(): sha256(p) for p in tmp.rglob("*") if p.is_file()}
        write_json(tmp / "manifest.json", {"step": step, "experiment": exp_sha, "files": files})
        tmp.rename(dest)


def _verify_janus_ckpt(cp: Path, exp_sha: str) -> dict[str, Any]:
    proof = read_json(cp / "manifest.json")
    require(proof["experiment"] == exp_sha and cp.name == f"step_{proof['step']}", f"Invalid Janus checkpoint: {cp}")
    for fname, digest in proof["files"].items():
        require(sha256(cp / fname) == digest, f"Corrupted Janus checkpoint file: {cp / fname}")
    return proof


def stage_train(root: Path, cfg: dict[str, Any], dataset_root: Path, janus_lib: Path) -> None:
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights

    exp_sha = sha256(root / "experiment.json")
    proof = read_json(root / "cache_complete.json")
    require(proof["experiment"] == exp_sha and sha256(root / "train_tokens.pt") == proof["tokens_sha256"], "Janus cache mismatch")

    codes_all: torch.Tensor = torch.load(root / "train_tokens.pt", map_location="cpu", weights_only=True)
    rows_train = read_json(dataset_root / "prompts.json")["train"]
    n_samples = len(codes_all)

    processor, model = _load_janus(janus_lib, root / "models/janus_pro_1b")
    lora_cfg = LoraConfig(
        r=int(cfg.get("lora_rank", 4)),
        lora_alpha=int(cfg.get("lora_alpha", 4)),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0,
        bias="none",
    )
    model.language_model.model = get_peft_model(model.language_model.model, lora_cfg)
    adapter = model.language_model.model
    params = [p for p in adapter.parameters() if p.requires_grad]

    max_steps = int(cfg["max_steps"])
    milestones = tuple(int(m) for m in cfg["milestones"])
    bs = int(cfg.get("batch_size", 4))
    lr_base = float(cfg.get("lr", 1e-4))
    warmup = int(cfg.get("warmup_steps", 100))
    save_every = int(cfg.get("save_every", 1250))

    opt = torch.optim.AdamW(params, lr=lr_base)
    rng = torch.Generator("cpu").manual_seed(int(cfg.get("seed", 0)))
    start, order, offset = 0, [], 0

    ck_root = root / "checkpoints"
    existing = sorted((p for p in ck_root.glob("step_*") if p.name[5:].isdigit()), key=lambda p: int(p.name[5:])) if ck_root.exists() else []
    if existing:
        cp = existing[-1]
        _verify_janus_ckpt(cp, exp_sha)
        set_peft_model_state_dict(adapter, load_peft_weights(str(cp), device="cpu"))
        st = torch.load(cp / "training.pt", map_location="cpu", weights_only=True)
        opt.load_state_dict(st["optimizer"])
        rng.set_state(st["rng"])
        torch.set_rng_state(st["cpu_rng"])
        torch.cuda.set_rng_state_all(st["cuda_rng"])
        start, order, offset = int(st["step"]), list(st["order"]), int(st["offset"])
        print(f"[JANUS RESUME] step {start}/{max_steps}", flush=True)
    else:
        torch.manual_seed(int(cfg.get("seed", 0)))
        torch.cuda.manual_seed_all(int(cfg.get("seed", 0)))

    if start >= max_steps:
        print(f"[SKIP] Janus already trained to {max_steps}", flush=True)
        return

    adapter.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    adapter.enable_input_require_grads()
    adapter.train()

    log_csv = root / "losses.csv"
    prev_rows = []
    if log_csv.is_file():
        with log_csv.open(newline="", encoding="utf-8") as f:
            prev_rows = list(csv.DictReader(f))[:start]

    with log_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "loss", "grad_norm", "lr"])
        writer.writeheader()
        writer.writerows(prev_rows)
        f.flush()
        for step in range(start, max_steps):
            if offset + bs > len(order):
                order = torch.randperm(n_samples, generator=rng).tolist()
                offset = 0
            ids = order[offset : offset + bs]
            offset += bs

            codes_b = codes_all[ids].cuda()
            rows_b = [rows_train[i] for i in ids]
            opt.zero_grad(set_to_none=True)
            loss = _loss_for(processor, model, codes_b, rows_b, drop=True)
            require(torch.isfinite(loss).item(), "Nonfinite Janus AR loss")
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            lr_now = lr_base * min(1.0, (step + 1) / float(max(warmup, 1)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.step()

            writer.writerow({"step": step + 1, "loss": float(loss.detach().item()), "grad_norm": float(gnorm), "lr": lr_now})
            f.flush()
            if (step + 1) % 100 == 0 or (step + 1) == max_steps:
                print(f"  [Janus {step+1}/{max_steps}] loss={float(loss.detach().item()):.4f}", flush=True)
            if (step + 1) % save_every == 0 or (step + 1) in milestones or (step + 1) == max_steps:
                _save_janus_ckpt(root, step + 1, exp_sha, adapter, opt, rng, order, offset)


def stage_generate(root: Path, cfg: dict[str, Any], dataset_root: Path, janus_lib: Path) -> None:
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights

    exp_sha = sha256(root / "experiment.json")
    rows = read_json(dataset_root / "prompts.json")["test"]
    processor, model = _load_janus(janus_lib, root / "models/janus_pro_1b")
    adapter = None
    bs = int(cfg.get("gen_batch_size", 8))
    cfg_w = float(cfg.get("cfg_infer", 5.0))

    for step in [None] + [int(m) for m in cfg["milestones"]]:
        label = "janus_base" if step is None else f"janus_r{cfg.get('lora_rank', 4)}_{step}"
        ck_sha = None
        if step is not None:
            cp = root / "checkpoints" / f"step_{step}"
            _verify_janus_ckpt(cp, exp_sha)
            ck_sha = sha256(cp / "manifest.json")
            if adapter is None:
                lora_cfg = LoraConfig(
                    r=int(cfg.get("lora_rank", 4)),
                    lora_alpha=int(cfg.get("lora_alpha", 4)),
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    lora_dropout=0.0,
                    bias="none",
                )
                model.language_model.model = get_peft_model(model.language_model.model, lora_cfg)
                adapter = model.language_model.model
                adapter.eval()
            set_peft_model_state_dict(adapter, load_peft_weights(str(cp), device="cpu"))

        folder = root / "images" / label
        folder.mkdir(parents=True, exist_ok=True)
        freeze(folder / "generation.json", {"experiment": exp_sha, "checkpoint": ck_sha, "cfg": cfg_w, "size": 384, "seed": "100000+start"})
        prog_p = folder / "progress.json"
        prog = read_json(prog_p) if prog_p.is_file() else {}

        for start in range(0, len(rows), bs):
            batch = rows[start : start + bs]
            names = [image_name(start + k) for k in range(len(batch))]
            if all(n in prog and (folder / n).is_file() for n in names):
                continue
            torch.manual_seed(100000 + start)
            torch.cuda.manual_seed_all(100000 + start)
            with torch.inference_mode():
                ids, mask = _prefixes(processor, [r["text"] for r in batch], cfg=True)
                embeds = model.language_model.get_input_embeddings()(ids)
                past = None
                codes = []
                for _ in range(576):
                    out = model.language_model.model(inputs_embeds=embeds, attention_mask=mask, use_cache=True, past_key_values=past)
                    past = out.past_key_values
                    logits = model.gen_head(out.last_hidden_state[:, -1])
                    cond, uncond = logits[::2], logits[1::2]
                    token = torch.multinomial(torch.softmax((uncond + cfg_w * (cond - uncond)).float(), dim=-1), 1)
                    codes.append(token)
                    embeds = model.prepare_gen_img_embeds(token.repeat_interleave(2, dim=0).reshape(-1)).unsqueeze(1)
                    mask = torch.cat([mask, torch.ones((len(ids), 1), device="cuda", dtype=mask.dtype)], dim=1)
                dec = model.gen_vision_model.decode_code(torch.cat(codes, dim=1).int(), shape=[len(batch), 8, 24, 24])
            for img_t, name in zip(dec, names):
                arr = ((img_t.float().detach().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).numpy().transpose(1, 2, 0).astype(np.uint8)
                tmp = folder / f".{name}.partial.png"
                Image.fromarray(arr).save(tmp)
                tmp.replace(folder / name)
                prog[name] = sha256(folder / name)
            write_json(prog_p, prog)
            if (start + len(batch)) % 100 == 0 or (start + len(batch)) == len(rows):
                print(f"  [Gen {label}] {start+len(batch)}/{len(rows)}", flush=True)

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
    rk = cfg.get("lora_rank", 4)
    folders = [("janus_base", root / "images/janus_base")] + [
        (f"janus_r{rk}_{int(m)}", root / "images" / f"janus_r{rk}_{int(m)}") for m in cfg["milestones"]
    ]
    evaluate_student_run(
        run_root=root,
        prompts_test=rows,
        model_folders=folders,
        null_label="janus_base",
        rdr_a_path=rdr_a_path,
        rdr_b_path=rdr_b_path,
        vae_path=vae_path,
        infinity_repo=infinity_repo,
        aggregate_sizes=tuple(int(s) for s in cfg.get("aggregate_sizes", [1, 16, 32, 64, 128, 256, 512])),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Distill Student Janus-Pro-1B from Teacher M1 RGB")
    parser.add_argument("stage", nargs="?", default="all", choices=("all", *STAGES))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--train-folder", type=str, default="teacher_wm_train")
    parser.add_argument("--janus-lib", type=Path, default=Path(os.environ.get("JANUS_LIB", str(REPO_ROOT / "third_party/Janus"))))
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
            "--janus-lib", str(args.janus_lib),
            "--infinity-repo", str(args.infinity_repo),
            "--rdr-a", str(args.rdr_a),
            "--rdr-b", str(args.rdr_b),
            "--infinity-vae", str(args.infinity_vae),
        ]
        run_stages_isolated(args.root, "radio_var.m2.distill_janus", STAGES, extra_args=extra, lock_name=".janus.lock")
    elif args.stage == "prepare":
        stage_prepare(args.root, cfg, args.dataset_root, args.train_folder, args.janus_lib)
    elif args.stage == "cache":
        stage_cache(args.root, args.dataset_root, args.train_folder, args.janus_lib)
    elif args.stage == "train":
        stage_train(args.root, cfg, args.dataset_root, args.janus_lib)
    elif args.stage == "generate":
        stage_generate(args.root, cfg, args.dataset_root, args.janus_lib)
    elif args.stage == "evaluate":
        stage_evaluate(args.root, cfg, args.dataset_root, args.rdr_a, args.rdr_b, args.infinity_vae, args.infinity_repo)


if __name__ == "__main__":
    main()
