"""Run the unmodified upstream Infinity full-student trainer on RGB/captions."""
import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image
import torch

from kmbc.data.contamination import contaminate
from kmbc.data.generate_dataset import write_examples
from kmbc.data.splits import verify_matched
from kmbc.utils.checkpoint import sha256
from kmbc.utils.device import Blocked
from kmbc.utils.logging import write_json


def prepare(cfg, clean, marked, output: Path):
    verify_matched(clean, marked)
    examples, watermarked = contaminate(clean[:cfg.max_images], marked[:cfg.max_images], cfg.contamination, cfg.seed)
    if cfg.prefix not in {"teacher-forced", "bsc"}:
        raise ValueError("Infinity full training supports its native teacher-forced or BSC RGB pipeline")
    global_chunk = cfg.distributed_processes * min(cfg.distributed_workers, cfg.distributed_local_batch) * cfg.distributed_local_batch
    if len(examples) < global_chunk:
        raise ValueError("Require at least one complete batch across all upstream workers and processes")
    rows = []
    for sample in examples:
        path = sample.rgb.resolve()
        with Image.open(path) as image:
            w, h = image.size
            if abs(h / w - cfg.pn_ratio) > 0.01:
                raise ValueError(f"Training image aspect ratio differs from configured bucket: {sample.sample_id}")
            image.verify()
        rows.append({"image_path": str(path), "h_div_w": h / w, "text": sample.prompt, "long_caption": sample.prompt,
                     "long_caption_type": "user_prompt"})
    data = output / "infinity_rgb"
    data.mkdir(parents=True, exist_ok=True)
    manifest = data / f"{cfg.pn_ratio:.3f}_{len(rows):09d}.jsonl"
    if any(path != manifest for path in data.glob("*.jsonl")):
        raise ValueError("Multiple input manifests would change the trainer budget. Use a fresh output.")
    with manifest.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    write_examples(output / "student_rgb.jsonl", examples)
    signature = {
        "kind": "M2-full", "seed": cfg.seed, "optimizer": "AdamW native Infinity FSDP", "epochs": cfg.distributed_epochs, "processes": cfg.distributed_processes,
        "batch_per_process": cfg.distributed_local_batch, "workers": cfg.distributed_workers, "prefix": cfg.prefix,
        "bsc_strength": cfg.bsc_strength, "bsc_layers": cfg.bsc_layers, "pn": cfg.pn, "pn_ratio": cfg.pn_ratio,
        "learning_rate": cfg.learning_rate, "accumulate": cfg.accumulate, "model": cfg.model, "tokenizer": cfg.tokenizer,
        "text_encoder": cfg.text_encoder, "identity": {"contamination_pct": cfg.contamination},
        "dataset": [(x.sample_id, x.prompt, x.group, x.seed, str(x.rgb.resolve()), sha256(x.rgb)) for x in examples],
    }
    result = {"upstream_rgb": str(manifest), "n": len(examples), "watermarked_n": watermarked, "signature": signature}
    write_json(output / "full_student_inputs.json", result)
    return result


def command(cfg, root, output):
    train_dir = output / "native"
    backup = output / "backup"
    train_dir.mkdir(exist_ok=True)
    backup.mkdir(exist_ok=True)
    if any(train_dir.glob("ar-ckpt*.pth")) or (output / "student_model.pth").exists():
        raise ValueError("Use a fresh native training output")
    bsc = cfg.prefix == "bsc"
    return [
        sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={cfg.distributed_processes}",
        str(root / "scripts/infinity_full_worker.py"), f"--ep={cfg.distributed_epochs}", "--opt=adamw", "--ada=0.9_0.97", "--sche=lin0",
        f"--ac={cfg.accumulate}", "--cum=3", "--fp16=2", f"--tclip={cfg.max_grad_norm}", "--flash=0", "--saln=1",
        "--enable_checkpointing=full-block", f"--local_out_path={train_dir}", f"--bed={backup}", "--task_type=t2i",
        f"--data_path={output / 'infinity_rgb'}", "--exp_name=kmbc-full-m2", f"--tblr={cfg.learning_rate}",
        f"--seed={cfg.seed}", f"--pn={cfg.pn}", "--model=2bc8", f"--lbs={cfg.distributed_local_batch}",
        f"--workers={cfg.distributed_workers}", "--short_cap_prob=0.5", "--online_t5=1", "--use_streaming_dataset=1",
        "--iterable_data_buffersize=30000", "--Ct5=2048", f"--t5_path={root / cfg.text_encoder}", "--vae_type=32",
        f"--vae_ckpt={root / cfg.tokenizer}", "--wp=0.00000001", "--wpe=1", "--dynamic_resolution_across_gpus=1",
        "--enable_dynamic_length_prompt=1", "--reweight_loss_by_scale=1", "--add_lvl_embeding_only_first_block=1",
        "--rope2d_each_sa_layer=1", "--rope2d_normalized_by_hw=2", "--use_fsdp_model_ema=0",
        "--always_training_scales=100", "--use_bit_label=1", "--zero=2", f"--noise_apply_strength={cfg.bsc_strength if bsc else 0}",
        f"--noise_apply_layers={cfg.bsc_layers if bsc else 0}", "--apply_spatial_patchify=0",
        "--use_flex_attn=False", "--pad_to_multiplier=128", "--checkpoint_type=torch", f"--rush_resume={root / cfg.model}",
    ]


def run(cfg, root, output, prepared):
    if sys.platform != "linux":
        raise Blocked("The native full-student FSDP runner requires Linux CUDA")
    if cfg.distributed_processes > torch.cuda.device_count():
        raise Blocked("Distributed processes exceed available CUDA devices")
    source = root / "third_party/Infinity"
    cmd = command(cfg, root, output)
    weights = output / "student_model.pth"
    env = {**os.environ, "PYTHONPATH": str(source), "WANDB_MODE": "offline",
           "KMBC_FULL_MODEL_OUTPUT": str(weights.resolve())}
    write_json(output / "native_launch.json", {"argv": cmd})
    with (output / "native.log").open("wb") as log:
        result = subprocess.run(cmd, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise Blocked(f"Upstream trainer exited {result.returncode}; inspect {output / 'native.log'}")
    if not weights.is_file():
        raise Blocked("Native training did not export its final predictor weights")
    metadata = {"signature": prepared["signature"], "step": cfg.distributed_epochs,
                "checkpoint_hash": sha256(weights), "model_file": weights.name, "step_unit": "epoch"}
    write_json(output / "full_student.json", metadata)
    return {"model": str(weights), "receipt": str(output / "full_student.json"),
            "epochs": cfg.distributed_epochs, "n": prepared["n"]}
