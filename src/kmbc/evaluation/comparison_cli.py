"""Run validation scale ablations and method-specific detector controls."""
import json
from pathlib import Path

import numpy as np
import torch

from kmbc.adapters.bitmark import official_score, upstream_detector
from kmbc.data.prompts import load_examples
from kmbc.data.splits import verify_matched
from kmbc.reader.hard_reader import fit_reader
from kmbc.reader.key_manager import load_key
from kmbc.reader.threshold import calibrate
from kmbc.utils.checkpoint import pinned_checkout, sha256
from kmbc.utils.device import Blocked
from kmbc.utils.logging import write_json
from .controllability import quality_pass
from .detection import curves, detection
from .experiments import (
    bank_from, collect_codes, ensure_unique_calibration, load_generated, read, read_scores,
    validate_independence,
)
from .matched import bitmark_detection
from .plots import detection_figures
from .stage_b import scale_ablation
from .statistics import cluster_bootstrap_mean


def cases(rows):
    return [{"id": x.sample_id, "group": x.group, "prompt": x.prompt, "seed": x.seed} for x in rows]


def sampling(runtime):
    return {"codec": runtime.codec_id, **{x: getattr(runtime.cfg, x) for x in
            ("pn", "pn_ratio", "cfg", "temperature", "top_k", "top_p")}}


def wrong_key_rates(runtime, cfg, data, bank, hard, feature_cal, threshold_rows, clean, marked, paths):
    secrets = [load_key(x) for x in paths]
    if len(set(secrets)) != len(secrets):
        raise ValueError("Wrong-key controls require independent, distinct secrets")
    clean_cal = collect_codes(runtime, feature_cal)
    results = []
    for secret in secrets:
        wrong_bank = bank_from(cfg, key=secret) if data["bank"]["bit_order"] is not None else bank
        if data["bank"]["bit_order"] is not None and wrong_bank.bit_order is None:
            raise ValueError("Enable keyed_pairs and the original feature configuration to test wrong keys")
        scales = [s.index for s in hard.scales]
        projected = len(hard.scales[0].direction) if hard.scales[0].rows is not None else None
        wrong = fit_reader(wrong_bank.extract(clean_cal), secret, runtime.codec_id,
                           projected=projected, indices=scales)
        if len(wrong.scales) == len(hard.scales) and all(
            a.names == b.names and a.effective.shape == b.effective.shape
            and torch.equal(a.effective, b.effective) for a, b in zip(wrong.scales, hard.scales)
        ):
            raise ValueError("Wrong-key control duplicates the primary Reader direction")
        collection = [read_scores(runtime, examples, wrong_bank, wrong) for examples in (threshold_rows, clean, marked)]
        threshold = calibrate(collection[0], cfg.alpha)
        results.append(detection(*collection[1:], threshold.require()))
    return results


def evaluate_bitmark(runtime, cfg, out, root, generation_file, clean, marked, calibration):
    verify_matched(clean, marked)
    validate_independence({"threshold_calibration": calibration, "evaluation": clean + marked})
    ensure_unique_calibration(calibration)
    spec = json.loads(generation_file.read_text())
    source = root / "third_party/BitMark"
    revision = json.loads((root / "manifests/upstream_revisions.json").read_text())["BitMark"]["commit"]
    pinned_checkout(source, revision)
    expected = (cfg.pn, cfg.pn_ratio, cfg.cfg, cfg.temperature, cfg.top_k, cfg.top_p)
    actual = tuple(spec[k] for k in ("pn", "pn_ratio", "cfg", "temperature", "top_k_requested", "top_p_requested"))
    if spec["upstream_commit"] != revision or expected != actual:
        raise ValueError("BitMark inference provenance disagrees with the configured operating point")
    source_rows = load_examples(generation_file.parent / spec["samples"])
    is_student = len(cfg.student_seeds) == 1
    if not is_student:
        verify_matched(source_rows, marked)
        if any(sha256(x.rgb) != sha256(y.rgb) for x, y in zip(source_rows, marked, strict=True)):
            raise ValueError("Marked image payloads differ from the BitMark generation receipt")
    selected = spec["scales"]
    if not selected or sorted(set(selected)) != selected or selected[-1] >= len(runtime.schedule):
        raise ValueError("Invalid BitMark scale set")
    detector = upstream_detector(source)

    def z_values(arm):
        for example in arm:
            bit_grids = read(runtime, example)
            flat = torch.cat([bit_grids[scale].reshape(-1) for scale in selected])
            yield official_score(detector, flat)["z_score"]

    a, b, cal = [list(z_values(arm)) for arm in (clean, marked, calibration)]
    primary, threshold = bitmark_detection(a, b, cal, cfg.alpha)
    case_data = cases(clean)
    delta = np.asarray(b) - np.asarray(a)
    groups = [x.group for x in clean]
    primary["paired_prompt_ci95"] = cluster_bootstrap_mean(
        delta, groups, seed=cfg.seed
    ) if len(set(groups)) > 1 else None
    score_data = {"clean": a, "marked": b, "method": "BitMark", "cases": case_data, "sampling": sampling(runtime),
                  "calibration_digest": sha256(Path(cfg.threshold_data).resolve()) if Path(cfg.threshold_data).exists()
                  else sha256(root / cfg.threshold_data), "generation_provenance": sha256(generation_file),
                  "delta": spec["delta"], "scales": selected}
    result = {"fixed_threshold": primary, "calibration_n": threshold.n, "scope": spec["scope"],
              "status": "INCONCLUSIVE" if is_student or len(a) < cfg.gates.min_final_examples_per_arm else "PASS",
              "training_seed": cfg.student_seeds[0] if is_student else None}
    write_json(out / "scores.json", score_data)
    write_json(out / "detection.json", result)
    detection_figures(out / "figures", curves(a, b), a, b, threshold.require())
    return result


def select_scales(runtime, cfg, out, data, bank, reader, clean, marked, plan_path, quality_path):
    verify_matched(clean, marked)
    known = {key: load_examples(Path(p)) for key, p in data["roles"].items()}
    validate_independence({**known, "stage_b_validation": clean + marked})
    plan, quality = [json.loads(x.read_text()) for x in (plan_path, quality_path)]
    if quality["image_ids"] != [x.sample_id for x in clean]:
        raise ValueError("Stage B quality cases do not match the independent pilot pairs")
    rgb = [collect_codes(runtime, arm) for arm in (clean, marked, known["threshold_data"])]
    generated = [collect_codes(runtime, arm, generated=True) for arm in (clean, marked)]
    result = scale_ablation(reader, bank, *rgb, plan, cfg.alpha, cfg.gates.min_final_examples_per_arm)
    score_matrix = lambda codes: reader.contributions(bank.extract(codes)).numpy()
    before = (score_matrix(generated[1]) - score_matrix(generated[0])).mean(0)
    after = (score_matrix(rgb[1]) - score_matrix(rgb[0])).mean(0)
    shifts = {str(s.index): {"predecode_shift": float(before[i]), "reencoded_shift": float(after[i])}
              for i, s in enumerate(reader.scales)}
    eligible = [
        (int(key), row["standardized_shift"])
        for key, row in result["per_scale"].items() if int(key) in plan["stage_a_shortlist"]
        and row.get("standardized_shift") is not None and row["standardized_shift"] > 0
    ]
    eligible.sort(key=lambda item: (-item[1], item[0]))
    selected = [x[0] for x in eligible[:cfg.select_top]] if quality_pass(quality, cfg.gates) else []
    write_json(out / "scale_ablation.json", {"ablation": result, "shift": shifts, "n": len(clean)})
    # The final Reader can be refitted with the prescribed selected scale set before held-out scoring.
    status = "PASS" if selected else "INCONCLUSIVE"
    write_json(out / "selected_features.json", {**plan, "stage_b_status": status, "selected": selected,
                                                "scope": "pilot-only scale selection"})
    return {"status": status, "selected": selected, "n": len(clean)}
