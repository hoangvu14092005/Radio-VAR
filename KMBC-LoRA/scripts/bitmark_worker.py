"""Invoke the pinned upstream Infinity fork and BitMark detector in isolation."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

import torch


def main():
    known = argparse.ArgumentParser(add_help=False)
    known.add_argument("--checkout", type=Path, required=True)
    known.add_argument("--prompts", type=Path, required=True)
    known.add_argument("--output", type=Path, required=True)
    known.add_argument("--budget", type=int, required=True)
    known.add_argument("--upstream-commit", required=True)
    known.add_argument("--kmbc-top-k", type=int, required=True)
    known.add_argument("--kmbc-top-p", type=float, required=True)
    config, upstream = known.parse_known_args()
    os.chdir(config.checkout)
    sys.path.insert(0, str(config.checkout))
    sys.argv = [sys.argv[0], *upstream]
    from architecture_wrapper import get_architecture, get_architecture_arguments, get_vae
    from detect_watermark import WatermarkInference, detect, get_detector
    from helper import save_single_image
    args = get_architecture_arguments().parse_args()
    args.cfg = float(args.cfg)
    examples = [json.loads(x) for x in config.prompts.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    if not examples:
        raise ValueError("No BitMark prompts")
    if len({x["id"].casefold() for x in examples}) != len(examples) or any(
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", x["id"]) for x in examples
    ):
        raise ValueError("Expected unique filesystem-safe sample IDs")
    if (config.output / "summary.json").exists():
        raise ValueError("Choose a fresh output directory for BitMark")
    vae = get_vae(args)
    arch = get_architecture(args, vae)
    import infinity
    if not all(Path(p).resolve().is_relative_to((config.checkout / "Infinity").resolve())
               for p in infinity.__path__):
        raise RuntimeError("The isolated BitMark worker imported an unexpected Infinity package")
    water = WatermarkInference(args, vae)
    detector = get_detector(args)
    measurements = []
    shots = config.output / "images"
    shots.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for row in examples[:config.budget]:
            name = row["id"]
            image_path = shots / f"{name}.png"
            _, bits, image = arch.gen_one_img(
                arch.infinity, vae.vae, arch.text_tokenizer, arch.text_encoder, prompt=[row["prompt"]],
                g_seed=row["seed"], gt_leak=0, gt_ls_Bl=None, cfg_list=args.cfg, tau_list=args.tau,
                scale_schedule=arch.scale_schedule, cfg_insertion_layer=[args.cfg_insertion_layer],
                vae_type=args.vae_type, sampling_per_bits=args.sampling_per_bits, watermark=water,
                top_k=config.kmbc_top_k, top_p=config.kmbc_top_p, decode_per_scale=False,
            )
            save_single_image(image, [str(image_path)])
            torch.save([x.cpu() for x in bits], shots / f"{name}.pt")
            values = detect(args, str(image_path), detector, vae, watermark_scales=water.scales)
            measurements.append({**row, "rgb": str(image_path), "z_score": float(values["z_score"]),
                                 "green_fraction": float(values["green_fraction"])})
    with (config.output / "samples.jsonl").open("w", encoding="utf-8") as out:
        for item in measurements:
            out.write(json.dumps({k: item[k] for k in ("id", "group", "seed", "prompt", "rgb")}) + "\n")
    with (config.output / "measurements.json").open("w", encoding="utf-8") as out:
        json.dump(measurements, out, indent=2, allow_nan=False)
    with (config.output / "summary.json").open("w", encoding="utf-8") as out:
        json.dump({"n": len(measurements), "delta": args.watermark_delta, "scales": list(water.scales),
                   "top_k_requested": config.kmbc_top_k, "top_p_requested": config.kmbc_top_p,
                   "upstream_commit": config.upstream_commit, "cfg": args.cfg, "temperature": args.tau,
                   "pn": args.pn, "pn_ratio": args.h_div_w_template, "samples": "samples.jsonl",
                   "scope": "upstream BitMark APIs, custom matched harness; equivalence to publication unverified"},
                  out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
