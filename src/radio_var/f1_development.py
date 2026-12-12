"""Two-machine F1 development run. All paths and outputs are private."""

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from PIL import Image

from kmbc.adapters.infinity_codec import as_codec_bits
from kmbc.cli import guarded_real, reader_roles
from kmbc.config import load_config
from kmbc.data.prompts import canonical_prompt, load_examples
from kmbc.evaluation.experiments import (
    manifest_reader,
    validate_independence,
    validate_reader_sampling,
)
from kmbc.evaluation.robustness import TRANSFORMS, transformed
from kmbc.evaluation.statistics import correlations
from kmbc.reader.serialization import load_reader
from kmbc.reader.threshold import calibrate
from kmbc.training.teacher_forcing import (
    prefix_from_bits,
    predict,
    unpack_logits,
    codec_probabilities,
)
from kmbc.utils.checkpoint import sha256
from kmbc.utils.logging import write_json
from radio_var.recovery.remedies.variants import fit_ridge_covariance_detector
from radio_var.recovery.stats import roc_auc_fast
from radio_var.recovery.trace import f3_guidance_hook

SCALES = (2, 6, 8, 12)
CONDITIONS = (
    "original",
    *TRANSFORMS,
    "crop20",
    "crop30",
    "rotate5",
    "rotate15",
    "rotate30",
)
ROLES = ("fit_reader", "cal_clean", "eval_dev", "eval_clip", "parity", "bridge_dev")


def transform(image, condition, seed):
    if condition == "original":
        return image
    if condition in ("crop20", "crop30"):
        fraction = int(condition[4:]) / 100
        w, h = image.size
        x, y = int(w * fraction), int(h * fraction)
        return image.crop((x, y, w - x, h - y)).resize(
            image.size, Image.Resampling.BICUBIC
        )
    if condition in ("rotate5", "rotate15", "rotate30"):
        return image.rotate(
            int(condition[6:]), Image.Resampling.BICUBIC, fillcolor=(0, 0, 0)
        )
    return transformed(image, condition, seed)


def values(reader, features):
    weights = [s.weight for s in reader.scales]
    if tuple(s.index for s in reader.scales) != SCALES or 0 in weights:
        raise ValueError("Expected four nonzero base weights in scale order 2,6,8,12")
    weighted = reader.contributions(features)
    return weighted / weighted.new_tensor(weights)


def collect(runtime, bank, hard, soft, other, row, role, clip_score=None, preview=None):
    image, trace, _ = runtime.generate(
        row.prompt, row.seed, record=role in ("bridge_dev", "parity")
    )
    if trace is not None:
        bits = [as_codec_bits(x).to(runtime.device) for x in trace.codec_bits]
        with torch.no_grad():
            prefix = prefix_from_bits(runtime, bits)
            logits = predict(runtime, runtime.text(row.prompt), prefix, guided=True)
        pieces = [
            x.detach().requires_grad_(role == "parity")
            for x in unpack_logits(logits, runtime.schedule, logits.shape[-1] // 2)
        ]
        probs = codec_probabilities(pieces, runtime.schedule, runtime.cfg.patchify)
        soft_scores = values(soft, bank.extract(probs, soft=True))
        if role == "parity":
            reference = runtime.probabilities(trace, "guided_temperature_logits")
            err = [
                (probs[i].detach().cpu() - reference[i].cpu()).abs().max().item()
                for i in SCALES
            ]
            gradients = torch.autograd.grad(
                torch.nn.functional.softplus(-soft_scores.mean()),
                [pieces[i] for i in SCALES],
            )
            norms = [g.float().norm().item() for g in gradients]
            return {
                "error": err,
                "gradient_norm": norms,
                "passed": max(err) < 0.005
                and all(np.isfinite(norms))
                and min(norms) > 0,
            }
        hs = values(hard, bank.extract(runtime.encode(image)))
        return {
            f"{name}_s{i}": float(vector[0, j].detach())
            for name, vector in (("Soft", soft_scores), ("Hard", hs))
            for j, i in enumerate(SCALES)
        }

    arms = {"clean": image}
    if role != "cal_clean":
        with f3_guidance_hook(
            runtime, hard, target_scales=SCALES, groups=("F1",), kappa=0.50
        ):
            arms["marked"] = runtime.generate(row.prompt, row.seed, record=False)[0]
    if role == "eval_clip":
        if preview is not None:
            preview.parent.mkdir(parents=True, exist_ok=True)
            pair = Image.new("RGB", (512, 256))
            for index, arm in enumerate(("clean", "marked")):
                pair.paste(
                    arms[arm].resize((256, 256), Image.Resampling.LANCZOS),
                    (256 * index, 0),
                )
            pair.save(preview)
        return {
            "delta": clip_score(arms["marked"], row.prompt)
            - clip_score(image, row.prompt)
        }
    if role == "eval_dev":
        with f3_guidance_hook(
            runtime, other, target_scales=SCALES, groups=("F1",), kappa=0.50
        ):
            arms["wrong"] = runtime.generate(row.prompt, row.seed, record=False)[0]
    conditions = ("original", "crop") if role == "fit_reader" else CONDITIONS
    return {
        c: {
            arm: values(hard, bank.extract(runtime.encode(transform(im, c, row.seed))))
            .detach()
            .cpu()[0]
            .tolist()
            for arm, im in arms.items()
        }
        for c in conditions
    }


def fit(records):
    clean = np.array([r["crop"]["clean"] for r in records])
    marked = np.array([r["crop"]["marked"] for r in records])
    if len(records) < 5 or min(clean.std(axis=0)) <= 1e-6:
        raise ValueError("Ridge requires five or more groups and variable scale scores")
    model = fit_ridge_covariance_detector(clean, marked - clean, ridge_lambda=0.1)
    weights = np.array(model["weights"]) / np.array(model["std"])
    if not np.any(weights):
        raise ValueError("No measurable fit shift")
    return {
        "scales": list(SCALES),
        "weights": weights.tolist(),
        "bias": -float(weights @ model["mean"]),
        "lambda": 0.1,
    }


def evaluate(cal, dev, weights, bias, thresholds=None):
    def scores(rows, c, arm):
        return np.array([r[c][arm] for r in rows]) @ weights + bias

    result = {}
    for c in CONDITIONS:
        th = (
            thresholds[c]
            if thresholds is not None
            else calibrate(scores(cal, c, "clean")).require()
        )
        clean, pos, wrong = [scores(dev, c, a) for a in ("clean", "marked", "wrong")]
        result[c] = {
            "threshold": th,
            "n": len(pos),
            "tp": int(sum(pos > th)),
            "fp": int(sum(clean > th)),
            "tpr": float(np.mean(pos > th)),
            "fpr": float(np.mean(clean > th)),
            "auc_clean": roc_auc_fast(clean, pos),
            "auc_wrong": roc_auc_fast(wrong, pos),
            "auc_pooled_dev_equal_counts": roc_auc_fast(np.r_[clean, wrong], pos),
        }
    return result


def bridge(records, weights):
    soft, hard = [
        np.array([[r[f"{name}_s{i}"] for i in SCALES] for r in records])
        for name in ("Soft", "Hard")
    ]
    return {
        "by_scale": {
            str(i): correlations(soft[:, j], hard[:, j]) for j, i in enumerate(SCALES)
        },
        "uniform": correlations(soft.mean(1), hard.mean(1)),
        "ridge": correlations(soft @ weights, hard @ weights),
    }


def load_bridge_handoff(directory, identity):
    """Verify the frozen Hard Reader weights from the original F1 development run."""
    source_identity = json.loads((directory / "identity.json").read_text(encoding="utf-8"))
    source_campaign = hashlib.sha256(json.dumps(source_identity, sort_keys=True).encode()).hexdigest()
    # Soft replay changed independently of the Hard-only fit and calibration.
    # Require the recorded fit code and byte-identical inputs to that campaign.
    if (
        source_identity["code"] != "9869b7166f43b3ed06dba843dd47cae5ca45728f"
        or source_identity["implementation"] != "754bd1325e71c7c9bb4bf5421b4a4482bc53e7055905799cbfe895485790ce64"
        or any(source_identity[field] != identity[field] for field in ("config", "reader", "other", "ledgers"))
    ):
        raise ValueError("Handoff must use the original F1 fit and identical campaign inputs")
    path = directory / "weights.json"
    checksum = sha256(path)
    thresholds = json.loads((directory / "thresholds.json").read_text(encoding="utf-8"))
    model = json.loads(path.read_text(encoding="utf-8"))
    if (
        thresholds["weights_hash"] != checksum
        or model["campaign"] != source_campaign
        or model["scales"] != list(SCALES)
        or np.shape(model["weights"]) != (len(SCALES),)
        or not np.isfinite(model["weights"]).all()
    ):
        raise ValueError("Handoff weights disagree with the frozen F1 fit")
    return model, checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*ROLES, "preflight", "score", "join"))
    parser.add_argument("spec", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--weights-handoff", type=Path, help="Original F1 campaign directory for join")
    args = parser.parse_args()
    if args.weights_handoff and args.stage != "join":
        parser.error("--weights-handoff is only supported by join")
    spec = json.loads(args.spec.read_text(encoding="utf-8-sig"))
    resolve = lambda p: (args.spec.parent / p).resolve()
    paths = {role: resolve(spec[role]) for role in ROLES}
    splits = {role: load_examples(p) for role, p in paths.items()}
    if any(
        min(
            len({r.group for r in rows}),
            len({canonical_prompt(r.prompt) for r in rows}),
        )
        != len(rows)
        for rows in splits.values()
    ):
        raise ValueError("Use one prompt per independent group in each role")
    for name, low, high in (
        ("fit_reader", 5, None),
        ("eval_dev", 2, None),
        ("parity", 5, 10),
        ("bridge_dev", 100, 100),
        ("cal_clean", 200, 250),
        ("eval_clip", 50, 100),
    ):
        n = len(splits[name])
        if n < low or (high is not None and n > high):
            raise ValueError(f"Unexpected group count {n} for {name}")
    reader_path, other_path = [resolve(spec[k]) for k in ("reader", "wrong_reader")]
    base = json.loads(reader_path.read_text())
    other_base = json.loads(other_path.read_text())
    if base["hard_hash"] == other_base["hard_hash"]:
        raise ValueError("Wrong-key control needs a distinct base reader")
    reserved = {
        k: load_examples(resolve(spec[k])) for k in ("heldout_metadata", "smoke_train")
    }
    for bundle in (base, other_base):
        validate_independence({**reader_roles(bundle), **reserved, **splits})
    cfg = load_config(resolve(spec["config"]))
    identity = {
        "config": asdict(cfg),
        "reader": sha256(reader_path),
        "other": sha256(other_path),
        "ledgers": {r: sha256(resolve(spec[r])) for r in (*ROLES, *reserved)},
        "code": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "implementation": sha256(Path(__file__)),
    }
    token = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    out = args.out / token
    print("Campaign:", token)

    def receipt(role, row):
        record = json.loads(
            (out / role / (row.sample_id + ".json")).read_text(encoding="utf-8")
        )
        if (
            record["campaign"],
            record["mode"],
            record["id"],
            record["group"],
            record["seed"],
        ) != (token, role, row.sample_id, row.group, row.seed):
            raise ValueError(
                "Cached row belongs to a different campaign, role or sample"
            )
        return record

    def records(role):
        return [receipt(role, row)["values"] for row in splits[role]]

    if args.stage in ("score", "join"):
        if args.weights_handoff:
            model, checksum = load_bridge_handoff(args.weights_handoff, identity)
        else:
            model_path = out / "weights.json"
            model = json.loads(model_path.read_text())
            if model["campaign"] != token or model["scales"] != list(SCALES):
                raise ValueError("Incompatible weights")
            checksum = sha256(model_path)
        if args.stage == "join":
            if not all(r["passed"] for r in records("parity")):
                raise ValueError("Parity failed")
            report = bridge(records("bridge_dev"), model["weights"])
            if args.weights_handoff:
                report.update(weights_campaign=model["campaign"], weights_sha256=checksum)
        else:
            lock = json.loads((out / "thresholds.json").read_text())
            if lock["weights_hash"] != checksum:
                raise ValueError("Weights changed after calibration")
            cal, dev = records("cal_clean"), records("eval_dev")
            report = {
                "ridge": evaluate(
                    cal, dev, model["weights"], model["bias"], lock["ridge"]
                ),
                "uniform": evaluate(cal, dev, np.ones(4) / 4, 0, lock["uniform"]),
            }
        write_json(out / (args.stage + ".json"), report, private=True)
        return
    if args.stage == "preflight":
        print("Independent development manifests and sample counts verified")
        return
    if args.stage == "bridge_dev" and not all(r["passed"] for r in records("parity")):
        raise ValueError("Resolve four-scale parity before bridge diagnostics")
    if args.stage == "eval_dev":
        lock = json.loads((out / "thresholds.json").read_text())
        if lock["weights_hash"] != sha256(out / "weights.json"):
            raise ValueError("Weights changed after calibration")
    runtime = guarded_real(cfg)
    _, bank, hard = manifest_reader(runtime, reader_path, cfg)
    _, other_bank, other = manifest_reader(runtime, other_path, cfg)
    for bundle in (base, other_base):
        validate_reader_sampling(runtime, bundle)
    if (
        bank != other_bank
        or bank.groups != ("F1",)
        or bank.bit_order is not None
        or not bank.cyclic
        or bank.centered
        or tuple(s.index for s in other.scales) != SCALES
    ):
        raise ValueError(
            "Guidance requires matching cyclic uncentered natural-order F1 readers"
        )
    if all(
        torch.equal(a.effective, b.effective)
        for a, b in zip(hard.scales, other.scales, strict=True)
    ):
        raise ValueError("Both readers use the same effective key directions")
    soft = load_reader(reader_path.parent / base["soft"])
    if soft.branch != "soft" or soft.codec_id != hard.codec_id:
        raise ValueError("Soft branch does not match the frozen base reader")
    clip_score = None
    if args.stage == "eval_clip":
        from transformers import AutoProcessor, CLIPModel

        processor = AutoProcessor.from_pretrained("openai/clip-vit-base-patch32")
        clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()

        @torch.no_grad()
        def clip_score(im, prompt):
            v = clip(
                **processor(
                    text=[prompt], images=im, return_tensors="pt", truncation=True
                )
            )
            return float(
                torch.nn.functional.cosine_similarity(
                    v.image_embeds, v.text_embeds
                ).item()
            )

    write_json(out / "identity.json", identity, private=True)
    if args.stage in ("cal_clean", "eval_dev") and not (out / "weights.json").exists():
        raise ValueError("Freeze fit weights before calibration and evaluation")
    stage_rows = splits[args.stage]
    total_rows = len(stage_rows)
    already_cached = sum(
        1
        for idx, r in enumerate(stage_rows)
        if (out / args.stage / (r.sample_id + ".json")).exists()
        and not (args.stage == "eval_clip" and idx < 4 and not (out / "clip_previews" / f"{idx}.png").exists())
    )
    remaining_rows = total_rows - already_cached
    print(
        f"[f1_dev:{args.stage}] total={total_rows} | cached={already_cached} | remaining={remaining_rows}",
        flush=True,
    )
    t_stage_start = time.perf_counter()
    newly_done = 0
    for index, row in enumerate(stage_rows):
        dest = out / args.stage / (row.sample_id + ".json")
        preview = (
            out / "clip_previews" / f"{index}.png"
            if args.stage == "eval_clip" and index < 4
            else None
        )
        if not dest.exists() or (preview is not None and not preview.exists()):
            t_item = time.perf_counter()
            value = collect(
                runtime, bank, hard, soft, other, row, args.stage, clip_score, preview
            )
            write_json(
                dest,
                {
                    "campaign": token,
                    "group": row.group,
                    "seed": row.seed,
                    "id": row.sample_id,
                    "mode": args.stage,
                    "values": value,
                },
                private=True,
            )
            newly_done += 1
            item_s = time.perf_counter() - t_item
            elapsed_s = time.perf_counter() - t_stage_start
            done_total = already_cached + newly_done
            eta_s = (elapsed_s / newly_done) * max(0, remaining_rows - newly_done)
            print(
                f"[f1_dev:{args.stage}] {done_total}/{total_rows} ({100 * done_total / max(1, total_rows):.0f}%) "
                f"| id={row.sample_id} | {item_s:.1f}s | ETA={eta_s / 60:.1f}m",
                flush=True,
            )
            if newly_done % 10 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    if args.stage == "parity" and not all(r["passed"] for r in records("parity")):
        raise ValueError("Parity or gradient failed; inspect group receipts")
    if args.stage == "bridge_dev":
        table = [receipt(args.stage, r) for r in splits[args.stage]]
        write_json(out / "bridge_cases.private.json", table, private=True)
    if args.stage == "fit_reader":
        write_json(
            out / "weights.json",
            {**fit(records(args.stage)), "campaign": token},
            private=True,
        )
    if args.stage == "cal_clean":
        model = json.loads((out / "weights.json").read_text())
        locked = {"weights_hash": sha256(out / "weights.json")}
        rows = records("cal_clean")
        for name, w, b in (
            ("ridge", model["weights"], model["bias"]),
            ("uniform", np.ones(4) / 4, 0),
        ):
            locked[name] = {
                c: calibrate(np.array([r[c]["clean"] for r in rows]) @ w + b).require()
                for c in CONDITIONS
            }
        write_json(out / "thresholds.json", locked, private=True)
    if args.stage == "eval_clip":
        grid = Image.new("RGB", (512, 1024))
        for index in range(4):
            with Image.open(out / "clip_previews" / f"{index}.png") as pair:
                grid.paste(pair, (0, 256 * index))
        grid.save(out / "clip_grid.private.png")
        d = np.array([r["delta"] for r in records(args.stage)])
        lower = float(
            np.quantile(
                np.random.default_rng(20261210).choice(d, (2000, len(d))).mean(1), 0.05
            )
        )
        write_json(
            out / "clip.json",
            {
                "n": len(d),
                "mean": float(d.mean()),
                "lower95": lower,
                "passed": lower >= -0.01,
            },
            private=True,
        )


if __name__ == "__main__":
    main()
