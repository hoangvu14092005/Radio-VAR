"""Unified CLI dispatcher for Radio-VAR Student M2 dataset generation, laundering, and distillation.

Examples:
  bash run_m2_distill.sh dataset prepare --dataset-root runs/m2_imagenet1k --suite imagenet1k --train-n 1000
  bash run_m2_distill.sh dataset generate --dataset-root runs/m2_imagenet1k --split train --variant wm --m1-ckpt ...
  bash run_m2_distill.sh dataset launder --dataset-root runs/m2_imagenet1k --launder-mode jpeg50_resize05
  bash run_m2_distill.sh var512 all --root runs/m2_var512 --dataset-root runs/m2_imagenet1k --rdr-a ... --rdr-b ... --infinity-vae ...
  bash run_m2_distill.sh sana600m all --root runs/m2_sana --dataset-root runs/m2_coco5k --rdr-a ... --rdr-b ... --infinity-vae ...
  bash run_m2_distill.sh janus1b all --root runs/m2_janus --dataset-root runs/m2_coco5k --rdr-a ... --rdr-b ... --infinity-vae ...
  bash run_m2_distill.sh sd21 all --root runs/m2_sd21 --dataset-root runs/m2_coco5k --rdr-a ... --rdr-b ... --infinity-vae ...
"""
from __future__ import annotations

from pathlib import Path
import sys

from radio_var.m2 import dataset_gen, distill_janus, distill_sana, distill_sd21, distill_var

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_MAP = {
    "var256": REPO_ROOT / "configs/m2_distill/var256.json",
    "var512": REPO_ROOT / "configs/m2_distill/var512.json",
    "janus1b": REPO_ROOT / "configs/m2_distill/janus1b.json",
    "sana600m": REPO_ROOT / "configs/m2_distill/sana600m.json",
    "sd21": REPO_ROOT / "configs/m2_distill/sd21.json",
}


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        print("Targets:", ", ".join(["dataset", *CONFIG_MAP.keys()]))
        return

    target, rest = args[0], args[1:]
    if target == "dataset":
        dataset_gen.main(rest)
        return

    if target not in CONFIG_MAP:
        raise SystemExit(f"Unknown M2 target '{target}'. Choose from: dataset, {', '.join(CONFIG_MAP.keys())}")

    if "--config" not in rest:
        rest = [*rest, "--config", str(CONFIG_MAP[target])]

    if target in ("var256", "var512"):
        distill_var.main(rest)
    elif target == "janus1b":
        distill_janus.main(rest)
    elif target == "sana600m":
        distill_sana.main(rest)
    elif target == "sd21":
        distill_sd21.main(rest)


if __name__ == "__main__":
    main()
