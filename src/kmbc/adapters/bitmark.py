"""Call pinned BitMark code without importing the bundled Infinity into KMBC."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import subprocess

import torch

from kmbc.utils.checkpoint import pinned_checkout
from kmbc.utils.device import Blocked


def upstream_detector(path: Path, green: tuple[str, ...] = ("01", "10")):
    spec = importlib.util.spec_from_file_location("kmbc_pinned_bitmark_processor", path / "extended_watermark_processor.py")
    if spec is None or spec.loader is None:
        raise Blocked("BitMark detector source is unavailable")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except (ImportError, OSError) as exc:
        raise Blocked(f"BitMark detector dependencies unavailable: {exc}") from exc
    with redirect_stdout(io.StringIO()):
        return module.WatermarkDetector(vocab=[0, 1], gamma=0.5, delta=2,
                                        device=torch.device("cpu"), ignore_repeated_ngrams=False,
                                        green_list=",".join(green))


def official_score(detector, bits):
    with redirect_stdout(io.StringIO()):
        result = detector.detect(tokenized_text=bits.reshape(-1).long().cpu())
    return {k: float(result[k]) for k in ("green_fraction", "z_score")}


def baseline(cfg, root: Path, output: Path, prompts: Path) -> dict:
    from .infinity import arguments, ensure_gpu
    ensure_gpu(cfg, root)
    if not cfg.bitmark_python:
        raise Blocked("Set bitmark_python to a separate environment with the pinned BitMark requirements")
    path = root / "third_party/BitMark"
    manifest = json.loads((root / "manifests/upstream_revisions.json").read_text())
    pinned_checkout(path, manifest["BitMark"]["commit"])
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    command = [
        str(Path(cfg.bitmark_python).resolve()), str(root / "scripts/bitmark_worker.py"),
        "--checkout", str(path), "--prompts", str(prompts.resolve()), "--output", str(output),
        "--upstream-commit", manifest["BitMark"]["commit"],
        "--budget", str(cfg.max_images), "--set", "01,10", "--architecture", "infinity",
        "--watermark_delta", str(cfg.bitmark_delta), "--watermark_scales", str(cfg.bitmark_scales),
        "--batch_size", "1", "--kmbc-top-k", str(cfg.top_k), "--kmbc-top-p", str(cfg.top_p),
        *arguments(cfg, root),
    ]
    with (output / "bitmark.log").open("wb") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=path)
    if result.returncode or not (output / "summary.json").is_file():
        raise Blocked(f"BitMark worker exited {result.returncode}; inspect {output / 'bitmark.log'}")
    return json.loads((output / "summary.json").read_text())
