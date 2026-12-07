"""Data-backed runners for the codec audit, fixed Reader and matched bridge."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from kmbc.adapters.infinity_codec import as_codec_bits
from kmbc.data.cache_codes import read_trace
from kmbc.data.splits import validate_splits, verify_matched
from kmbc.features.feature_bank import FeatureBank
from kmbc.reader.bridge import AffineBridge, fit_affine, fit_scale_linear
from kmbc.reader.hard_reader import Reader, fit_reader
from kmbc.reader.key_manager import keyed_order, load_key
from kmbc.reader.serialization import load_reader, save_reader
from kmbc.reader.threshold import calibrate
from kmbc.training.teacher_forcing import codec_probabilities, predict, prepare, unpack_logits
from kmbc.utils.device import Blocked
from kmbc.utils.checkpoint import sha256
from kmbc.utils.logging import write_json
from .bridge_validation import bridge_metrics
from .codec_retention import bit_agreement, feature_retention
from .controllability import bridge_gate
from .detection import curves, detection, group_evaluation
from .efficiency import measure
from .gradient_transfer import response
from .plots import bridge_figure, detection_figures
from .robustness import TRANSFORMS, transformed
from .scale_audit import characterize, covariance_and_redundancy, figures, raw_feature_provenance, write_csv
from .statistics import cluster_bootstrap_mean, correlations


def bank_from(cfg, *, key=None):
    if cfg.keyed_pairs and key is None:
        raise Blocked("Keyed pair order requires the external research key")
    order = keyed_order(key, cfg.vae_bits) if cfg.keyed_pairs else None
    return FeatureBank(tuple(cfg.groups), cfg.cyclic, cfg.centered, order)


def manifest_reader(runtime, path: Path, cfg):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    hard_path = path.parent / manifest["hard"]
    if sha256(hard_path) != manifest["hard_hash"] or sha256(path.parent / manifest["soft"]) != manifest["soft_hash"]:
        raise ValueError("Immutable Reader artifacts changed")
    for name, digest_key in (("normalization_audit", "normalization_audit_hash"),
                             ("projection_audit", "projection_audit_hash")):
        if digest_key in manifest and sha256(path.parent / manifest[name]) != manifest[digest_key]:
            raise ValueError(f"Immutable {name} artifact changed")
    reader = load_reader(hard_path)
    order = tuple(manifest["bank"]["bit_order"]) if manifest["bank"]["bit_order"] is not None else None
    bank = FeatureBank(tuple(manifest["bank"]["groups"]), manifest["bank"]["cyclic"],
                       manifest["bank"]["centered"], order)
    if reader.codec_id != runtime.codec_id:
        raise ValueError("Reader checkpoint or resolution does not match the configured runtime")
    if reader.branch != "hard" or manifest["alpha"] != cfg.alpha:
        raise ValueError("Reader score branch or calibration alpha does not match")
    return manifest, bank, reader


def unique_group_indices(examples):
    indices = {}
    for i, row in enumerate(examples):
        indices.setdefault(row.group, i)
    return np.asarray(list(indices.values()), dtype=int)


def ensure_unique_calibration(examples):
    from kmbc.data.prompts import canonical_prompt
    if len(unique_group_indices(examples)) != len(examples) or len({canonical_prompt(x.prompt) for x in examples}) != len(examples):
        raise ValueError("Threshold calibration requires one score per independent group and distinct prompt")


def validate_independence(splits):
    validate_splits(splits)
    owners = {}
    for label, examples in splits.items():
        for example in examples:
            if example.rgb is not None:
                fingerprint = sha256(example.rgb)
                if fingerprint in owners and owners[fingerprint] != label:
                    raise ValueError(f"Identical RGB content crosses {label} and {owners[fingerprint]}")
                owners[fingerprint] = label


def read(runtime, example, *, condition=None):
    if example.rgb is None:
        raise ValueError(f"Sample {example.sample_id} lacks an RGB path")
    with Image.open(example.rgb) as image:
        if condition:
            image = transformed(image, condition, example.seed)
        return [x.cpu() for x in runtime.encode(image)]


def load_generated(runtime, example):
    if example.codes is None:
        raise ValueError(f"{example.sample_id} has no captured full AR trace")
    payload = read_trace(example.codes)
    expected = {k: getattr(runtime.cfg, k) for k in ("cfg", "temperature", "top_k", "top_p")}
    if (payload["sample_id"], payload["prompt"], payload["seed"], payload["codec_id"], payload["sampling"]) != (
        example.sample_id, example.prompt, example.seed, runtime.codec_id, expected
    ):
        raise ValueError(f"Trace provenance or sampling does not match: {example.sample_id}")
    return payload


def collect_codes(runtime, examples, *, generated=False, condition=None):
    per_example = []
    for example in examples:
        bits = ([as_codec_bits(x) for x in load_generated(runtime, example)["codec_bits"]]
                if generated else read(runtime, example, condition=condition))
        per_example.append(bits)
    return [torch.cat(items) for items in zip(*per_example, strict=True)]


def score_features(bank, reader, codes):
    return reader.score(bank.extract(codes)).detach().cpu().numpy()


def read_scores(runtime, examples, bank, reader, *, condition=None, generated=False):
    return np.asarray([score_features(bank, reader, collect_codes(
        runtime, [x], generated=generated, condition=condition))[0] for x in examples], dtype=float)


def score_transforms(runtime, examples, bank, reader):
    out = {}
    for name in TRANSFORMS:
        out[name] = read_scores(runtime, examples, bank, reader, condition=name)
    return out


def pilot_scale_audit(runtime, examples, bank, output):
    if len(examples) < 2:
        raise ValueError("Scale audit requires at least two paired examples")
    with measure(runtime.device) as work:
        orig = collect_codes(runtime, examples, generated=True)
        re = collect_codes(runtime, examples)
        raw_provenance = {
            "schema_version": 1,
            "feature_groups": list(bank.groups),
            "feature_calculation": "signed tensors z = 2 * bit - 1",
            "retention_inputs": ["sampled_codec_bits", "rgb_reencoded_bits"],
            "covariance_input": "rgb_reencoded_bits",
            "sampled_codec_bits": raw_feature_provenance(
                orig, source="instrumented sampler-to-codec trace", groups=bank.groups,
                bit_order=bank.bit_order, cyclic=bank.cyclic,
            ),
            "rgb_reencoded_bits": raw_feature_provenance(
                re, source="RGB encoded by the configured codec", groups=bank.groups,
                bit_order=bank.bit_order, cyclic=bank.cyclic,
            ),
        }
        agreement = bit_agreement(orig, re)
        before, after = bank.extract(orig), bank.extract(re)
        retain = feature_retention(before, after)
        stability = {}
        for name in TRANSFORMS:
            rows = feature_retention(after, bank.extract(collect_codes(runtime, examples, condition=name)))
            for row in rows:
                if row["pearson"] is not None:
                    stability.setdefault(row["scale"], []).append(row["pearson"])
            write_csv(output / "metrics" / f"stability_{name}.csv", rows)
    covariance, scale_ids, matrix = covariance_and_redundancy(after)
    cfg = runtime.cfg
    ranking, selected = characterize(retain, min_variance=cfg.gates.min_feature_variance,
                                    min_pearson=cfg.gates.min_codec_pearson, budget=cfg.select_top,
                                    stability={k: float(np.mean(v)) for k, v in stability.items()})
    write_csv(output / "metrics/bit_agreement.csv", agreement)
    write_csv(output / "metrics/feature_retention.csv", retain)
    write_csv(output / "metrics/scale_audit.csv", ranking)
    write_json(output / "metrics/raw_feature_provenance.json", raw_provenance)
    write_json(output / "metrics/covariance.json", covariance)
    write_json(output / "metrics/cross_scale.json", {"scales": scale_ids, "pearson": matrix})
    write_json(output / "selected_features.json", selected)
    figures(output / "figures", agreement, retain, scale_ids, matrix)
    return {"n": len(examples), "timing": work, "stage_a": selected["stage_a_shortlist"],
            "stage_b": selected["stage_b_status"],
            "raw_feature_provenance": "metrics/raw_feature_provenance.json"}


def compare_feature_groups(runtime, examples, output, cfg):
    """Compare the four preregistered feature groups on the same cached codes."""
    if len(examples) < 2:
        raise ValueError("Feature-group comparison requires at least two paired examples")
    from kmbc.features.feature_bank import FeatureBank

    groups = {
        "F1_intra": ("F1",),
        "F2_spatial": ("F2",),
        "F3_intra_spatial": ("F3",),
        "F4_bitmark_style": ("F4",),
    }
    banks = {name: FeatureBank(value, cfg.cyclic, cfg.centered) for name, value in groups.items()}
    output.mkdir(parents=True, exist_ok=True)
    with measure(runtime.device) as work:
        sampled = collect_codes(runtime, examples, generated=True)
        reencoded = collect_codes(runtime, examples)
        common_agreement = bit_agreement(sampled, reencoded)
        before = {name: bank.extract(sampled) for name, bank in banks.items()}
        after = {name: bank.extract(reencoded) for name, bank in banks.items()}
        retention = {name: feature_retention(before[name], after[name]) for name in groups}
        stability_rows = {name: {transform: [] for transform in TRANSFORMS} for name in groups}
        for transform in TRANSFORMS:
            transformed_codes = collect_codes(runtime, examples, condition=transform)
            for name, bank in banks.items():
                stability_rows[name][transform] = feature_retention(
                    after[name], bank.extract(transformed_codes)
                )
            del transformed_codes

    comparison_rows = []
    group_results = {}
    for name, bank in banks.items():
        group_dir = output / name
        metrics_dir = group_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        feature_rows = retention[name]
        stability_means = {}
        for transform, rows_for_transform in stability_rows[name].items():
            write_csv(metrics_dir / f"stability_{transform}.csv", rows_for_transform)
            values = [row["pearson"] for row in rows_for_transform if row["pearson"] is not None]
            for row in rows_for_transform:
                if row["pearson"] is not None:
                    stability_means.setdefault(row["scale"], []).append(row["pearson"])
        stability_means = {scale: float(np.mean(values)) for scale, values in stability_means.items()}
        ranking, selected = characterize(
            feature_rows, min_variance=cfg.gates.min_feature_variance,
            min_pearson=cfg.gates.min_codec_pearson, budget=cfg.select_top,
            stability=stability_means,
        )
        write_csv(metrics_dir / "feature_retention.csv", feature_rows)
        write_csv(metrics_dir / "scale_audit.csv", ranking)
        write_csv(metrics_dir / "bit_agreement.csv", common_agreement)
        provenance = {
            "schema_version": 1, "feature_groups": list(bank.groups),
            "feature_calculation": "signed tensors z = 2 * bit - 1",
            "retention_inputs": ["sampled_codec_bits", "rgb_reencoded_bits"],
            "sampled_codec_bits": raw_feature_provenance(
                sampled, source="instrumented sampler-to-codec trace", groups=bank.groups,
                bit_order=bank.bit_order, cyclic=bank.cyclic,
            ),
            "rgb_reencoded_bits": raw_feature_provenance(
                reencoded, source="RGB encoded by the configured codec", groups=bank.groups,
                bit_order=bank.bit_order, cyclic=bank.cyclic,
            ),
        }
        write_json(metrics_dir / "raw_feature_provenance.json", provenance)
        write_json(group_dir / "selected_features.json", selected)
        scale_consistency_rows = []
        ranking_by_scale = {row["scale"]: row for row in ranking}
        for scale_id in range(len(sampled)):
            row = ranking_by_scale.get(scale_id, {
                "scale": scale_id, "valid_features": 0, "retained_features": 0,
                "pearson": None, "pearson_median": None, "pearson_min": None,
                "pearson_q10": None, "spearman_mean": None,
                "relative_l2_error_median": None, "relative_l2_error_q90": None,
                "robustness_pearson": None,
            })
            detail = {transform: None for transform in TRANSFORMS}
            for transform, rows_for_transform in stability_rows[name].items():
                values = [item["pearson"] for item in rows_for_transform
                          if item["scale"] == row["scale"] and item["pearson"] is not None]
                detail[transform] = float(np.mean(values)) if values else None
            per_scale = [item for item in feature_rows if item["scale"] == row["scale"]]
            pearson_values = [item["pearson"] for item in per_scale if item["pearson"] is not None]
            spearman_values = [item["spearman"] for item in per_scale if item["spearman"] is not None]
            error_values = [item["relative_l2_error"] for item in per_scale]
            nrmse_values = [item["nrmse_trace_std"] for item in per_scale]
            trace_variances = [item["variance"] for item in per_scale]
            rgb_variances = [item["rgb_variance"] for item in per_scale]
            variance_ratios = [item["variance_ratio_rgb_over_trace"] for item in per_scale]
            summary = {
                "feature_group": name, "groups": "+".join(bank.groups), "scale": row["scale"],
                "feature_dimensions": row["valid_features"],
                "retained_dimensions": row["retained_features"],
                "codec_retention_pearson": row["pearson"],
                "robustness_pearson_mean": row["robustness_pearson"],
                "feature_pearson_median": float(np.median(pearson_values)) if pearson_values else None,
                "feature_pearson_min": float(np.min(pearson_values)) if pearson_values else None,
                "feature_pearson_q10": float(np.quantile(pearson_values, .10)) if pearson_values else None,
                "feature_spearman_mean": float(np.mean(spearman_values)) if spearman_values else None,
                "relative_l2_error_median": float(np.median(error_values)) if error_values else None,
                "relative_l2_error_q90": float(np.quantile(error_values, .90)) if error_values else None,
                "nrmse_trace_std_median": float(np.median(nrmse_values)) if nrmse_values else None,
                "trace_variance_median": float(np.median(trace_variances)) if trace_variances else None,
                "rgb_variance_median": float(np.median(rgb_variances)) if rgb_variances else None,
                "variance_ratio_median": float(np.median(variance_ratios)) if variance_ratios else None,
                **{f"{transform}_pearson": detail[transform] for transform in TRANSFORMS},
                "exploratory_top_scales": ",".join(map(str, selected["stage_a_shortlist"])),
            }
            comparison_rows.append(summary)
            scale_consistency_rows.append(summary.copy())
        write_csv(metrics_dir / "scale_consistency.csv", scale_consistency_rows)
        group_results[name] = {
            "groups": list(bank.groups), "exploratory_top_scales": selected["stage_a_shortlist"],
            "metrics_directory": name + "/metrics", "stage_b": "NOT_RUN",
        }

    write_csv(output / "feature_group_comparison.csv", comparison_rows)
    write_csv(output / "metrics/bit_agreement.csv", common_agreement)
    result = {
        "command": "compare-feature-groups", "status": "PASS", "n": len(examples),
        "feature_groups": group_results,
        "comparison_csv": "feature_group_comparison.csv",
        "bit_agreement_csv": "metrics/bit_agreement.csv",
        "scope": "exploratory feature retention and robustness; no watermark detection claim",
        "timing": work,
    }
    write_json(output / "feature-group-comparison.result.json", result)
    return result


def fit_bundle(runtime, cfg, clean, soft_cal, threshold_rows, output, key, *, roles):
    validate_independence({"hard_calibration": clean, "soft_calibration": soft_cal,
                           "threshold_calibration": threshold_rows})
    bank = bank_from(cfg, key=key)
    codes = collect_codes(runtime, clean)
    hard_features = bank.extract(codes)
    hard = fit_reader(hard_features, key, runtime.codec_id, projected=cfg.projected or None,
                      indices=cfg.scales or None)
    soft_features = collect_soft(runtime, soft_cal, bank)
    from kmbc.reader.audit import normalization_provenance
    source_audit = {
        "role": "hard_calibration", "manifest": str(roles["calibration"]),
        "feature_source": "hard codec bits from RGB re-encoded with the configured codec",
        "manifest_sha256": sha256(roles["calibration"]), "sample_count": len(clean),
    }
    soft_source_audit = {
        "role": "soft_calibration", "manifest": str(roles["soft_calibration"]),
        "feature_source": "teacher-forced probabilities from the paired generation traces",
        "manifest_sha256": sha256(roles["soft_calibration"]), "sample_count": len(soft_cal),
    }
    normalization_audit = normalization_provenance(
        hard_features, soft_features, hard, hard_source=source_audit, soft_source=soft_source_audit,
    )
    write_json(output / "normalization_audit.private.json", normalization_audit, private=True)
    soft = fit_reader(soft_features, key, runtime.codec_id, branch="soft", reference=hard)
    normalization_audit = normalization_provenance(
        hard_features, soft_features, hard, hard_source=source_audit,
        soft_source=soft_source_audit, soft_reader=soft,
    )
    write_json(output / "normalization_audit.private.json", normalization_audit, private=True)
    from kmbc.reader.audit import projection_provenance
    projection_audit = projection_provenance(hard, soft)
    write_json(output / "projection_audit.json", projection_audit)
    if (not projection_audit["hard_soft_projection_parity"]
            or projection_audit["orthogonality_pass"] is False):
        raise ValueError("Hard and soft Readers must share an orthonormal keyed projection per scale")
    ensure_unique_calibration(threshold_rows)
    ts = read_scores(runtime, threshold_rows, bank, hard)
    threshold = calibrate(ts, cfg.alpha)
    # Detector directions and keyed feature ordering are private experiment artifacts.
    save_reader(output / "hard.private.json", hard)
    save_reader(output / "soft.private.json", soft)
    clean_std = float(np.std(ts, ddof=1)) if len(ts) > 1 else 0.0
    data = {"hard": "hard.private.json", "soft": "soft.private.json", "bank": asdict(bank),
            "threshold": asdict(threshold), "alpha": cfg.alpha, "calibration_std": clean_std,
            "hard_hash": sha256(output / "hard.private.json"), "soft_hash": sha256(output / "soft.private.json"),
            "normalization_audit": "normalization_audit.private.json",
            "normalization_audit_hash": sha256(output / "normalization_audit.private.json"),
            "projection_audit": "projection_audit.json",
            "projection_audit_hash": sha256(output / "projection_audit.json"),
            "sampling": [cfg.cfg, cfg.temperature, cfg.top_k, cfg.top_p], "prefix": cfg.prefix,
            "roles": {k: str(v) for k, v in roles.items()}}
    write_json(output / "reader.private.json", data, private=True)
    return {"threshold": asdict(threshold), "scale_ids": [s.index for s in hard.scales],
            "normalization_audit": "normalization_audit.private.json",
            "projection_audit": projection_audit,
            "status": "PASS" if threshold.value is not None else "INCONCLUSIVE"}


@torch.no_grad()
def collect_soft(runtime, examples, bank, kind="teacher-forced"):
    from kmbc.features.base import FeatureVector
    data = []
    for example in examples:
        payload = load_generated(runtime, example)
        generated = payload["codec_bits"]
        if kind == "teacher-forced":
            with Image.open(example.rgb) as image:
                prefix, target, bits = prepare(runtime, image, mode=runtime.cfg.prefix, generated=generated)
            raw = predict(runtime, runtime.text(example.prompt), prefix, guided=True)
            logits = unpack_logits(raw, runtime.schedule, target.shape[-1])
            probabilities = codec_probabilities(logits, runtime.schedule, runtime.cfg.patchify)
        else:
            from types import SimpleNamespace
            logits = getattr(SimpleNamespace(**payload), kind)
            from kmbc.adapters.infinity_codec import prediction_to_codec
            from kmbc.reader.soft_reader import bit_probability
            probabilities = [prediction_to_codec(bit_probability(x).reshape(1, h*w, -1), h, w, runtime.cfg.patchify)
                             for x, (_, h, w) in zip(logits, runtime.schedule, strict=True)]
            bits = [as_codec_bits(x) for x in generated]
        data.append(bank.extract(probabilities, soft=True, fixed_prefix=bits))
    return [FeatureVector(torch.cat([r.values.cpu() for r in group]), group[0].names, group[0].invalid)
            for group in zip(*data, strict=True)]


def validate_reader_sampling(runtime, manifest):
    cfg = runtime.cfg
    if manifest["sampling"] != [cfg.cfg, cfg.temperature, cfg.top_k, cfg.top_p] or manifest["prefix"] != cfg.prefix:
        raise ValueError("Soft calibration and experiment must share prefix, CFG, temperature and sampler")


def bridge_experiment(runtime, cfg, reader_path, fit, validation, output, updates_path=None):
    bundle, bank, hard = manifest_reader(runtime, reader_path, cfg)
    validate_reader_sampling(runtime, bundle)
    soft = load_reader(reader_path.parent / bundle["soft"])
    from kmbc.data.prompts import load_examples
    previous = {label: load_examples(Path(p)) for label, p in bundle["roles"].items()}
    validate_independence({**previous, "bridge_fit": fit, "bridge_validation": validation})
    fit_features, val_features = [collect_soft(runtime, rows, bank) for rows in (fit, validation)]
    sx, sv = [(soft.contributions(features).numpy()) for features in (fit_features, val_features)]
    hx, hv = [read_scores(runtime, rows, bank, hard) for rows in (fit, validation)]
    threshold = bundle["threshold"]["value"]
    clean_std = bundle["calibration_std"]
    if threshold is None or clean_std <= 0:
        raise Blocked("Independent hard threshold and score standard deviation are required")
    raw_fit, raw_val = sx.sum(1) + soft.bias, sv.sum(1) + soft.bias
    affine = fit_affine(raw_fit, hx)
    fit_prediction = affine.predict(raw_fit)
    pred = affine.predict(raw_val)
    metrics = lambda x: bridge_metrics(x, hv, clean_std=clean_std, tail_threshold=threshold)
    bridge_audit = {
        "schema_version": 1,
        "evidence": "runtime-observed paired bridge fit and held-out validation",
        "fit_inputs": {
            "source": "final aggregate Soft score",
            "formula": "sum(weighted Soft contributions over Reader scales) + Soft Reader bias",
            "target": "final aggregate Hard score",
            "target_formula": "frozen Hard Reader score over RGB re-encoded calibration images",
        },
        "parameters": {"alpha": affine.slope, "beta": affine.intercept,
                       "formula": "predicted_hard = alpha * final_soft_aggregate + beta"},
        "n_train": len(fit),
        "n_validation": len(validation),
        "train_metrics": bridge_metrics(fit_prediction, hx, clean_std=clean_std, tail_threshold=threshold),
        "validation_metrics": bridge_metrics(pred, hv, clean_std=clean_std, tail_threshold=threshold),
    }
    result = {"affine": asdict(affine), "identity": metrics(raw_val), "validation": metrics(pred),
              "bridge_audit": bridge_audit,
              "prefix": cfg.prefix, "train_probability_convention": "guided-temperature-pre-filter",
              "reader_bundle_hash": sha256(reader_path),
              "roles": {}, "scale_aware": None, "gradient_transfer": None}
    if len(sx) > sx.shape[1] + 1:
        try:
            scale = fit_scale_linear(sx, hx)
            result["scale_aware"] = {"coefficients": scale.tolist(),
                                     "validation": metrics(np.column_stack([sv, np.ones(len(sv))]) @ scale)}
        except ValueError as error:
            result["scale_aware"] = {"status": "INCONCLUSIVE", "reason": str(error)}
    raw_ar = collect_soft(runtime, validation, bank, "guided_temperature_logits")
    filtered_ar = collect_soft(runtime, validation, bank, "filtered_logits")
    hard_predecode = score_features(bank, hard, collect_codes(runtime, validation, generated=True))
    for name, features in (("ar_prefilter", raw_ar), ("ar_filtered", filtered_ar)):
        # Calibrate a separate branch before comparing absolute score accuracy.
        ar_score = soft.score(features).numpy()
        result[name] = {"n": len(ar_score), "vs_hard_rgb": correlations(ar_score, hv),
                        "vs_sampled_bits": correlations(ar_score, hard_predecode)}
    by_case = [{"id": x.sample_id, "group": x.group, "seed": x.seed, "cfg": cfg.cfg,
                "hard": float(paired), "soft": float(p), "prediction_error": float(prediction - paired)}
               for x, paired, p, prediction in zip(validation, hv, raw_val, pred)]
    write_json(output / "bridge_cases.json", by_case)
    bridge_figure(output / "figures", hv, pred)
    if updates_path is not None:
        measured = json.loads(updates_path.read_text())
        if measured["reader_bundle_hash"] != sha256(reader_path) or measured["prefix"] != cfg.prefix:
            raise ValueError("Gradient response must use the same frozen Reader and prefix convention")
        val_groups = {x.group for x in validation + fit + [x for rows in previous.values() for x in rows]}
        from kmbc.data.prompts import canonical_prompt
        val_prompts = {canonical_prompt(x.prompt) for x in validation + fit + [x for rows in previous.values() for x in rows]}
        if val_groups.intersection(measured["groups"]) or val_prompts.intersection(measured["prompts"]):
            raise ValueError("Gradient-response prompts/groups overlap bridge or calibration data")
        result["gradient_transfer"] = response(
            measured["delta_soft"], measured["delta_hard"], measured["groups"], seed=cfg.seed)
        result["gradient_transfer"]["matched_updates"] = measured["updates"]
    result["g3"] = bridge_gate(result["validation"], result["gradient_transfer"], cfg.gates).value
    if result["gradient_transfer"] and result["gradient_transfer"]["matched_updates"] < 2:
        result["g3"] = "INCONCLUSIVE"
    write_json(output / "bridge_audit.json", bridge_audit)
    result["bridge_audit_hash"] = sha256(output / "bridge_audit.json")
    write_json(output / "bridge.json", result)
    return result


def evaluate_pair(runtime, cfg, bank, hard: Reader, clean, marked, calibration, threshold, output, *, robust=True,
                  training_seed=None):
    verify_matched(clean, marked)
    validate_independence({"threshold_calibration": calibration, "final_test": clean})
    with measure(runtime.device) as reader_time:
        a, b, cal = [read_scores(runtime, arm, bank, hard) for arm in (clean, marked, calibration)]
    metrics = detection(a, b, threshold)
    diffs, groups = b - a, np.asarray([x.group for x in clean])
    metrics["paired_prompt_ci95"] = (
        cluster_bootstrap_mean(diffs, groups, seed=cfg.seed) if len(np.unique(groups)) > 1 else None
    )
    ordered = unique_group_indices(clean)
    first_cal = unique_group_indices(calibration)
    result = {"fixed_threshold": metrics, "reader_time": reader_time,
              "independent_group_representatives": detection(a[ordered], b[ordered], threshold),
              "group_detection": group_evaluation(cal[first_cal], a[ordered], b[ordered], alpha=cfg.alpha),
              "robustness": {}, "training_seed": training_seed}
    curve = curves(a, b)
    detection_figures(output / "figures", curve, a, b, threshold)
    write_json(output / "curves.json", curve)
    write_json(output / "scores.json", {"clean": a.tolist(), "marked": b.tolist(), "groups": groups.tolist()})
    if robust:
        for name in TRANSFORMS:
            ac, bm, ca = [read_scores(runtime, rows, bank, hard, condition=name) for rows in (clean, marked, calibration)]
            local = calibrate(ca, cfg.alpha)
            result["robustness"][name] = {
                "fixed": detection(ac, bm, threshold),
                "condition_matched": detection(ac, bm, local.value) if local.value is not None else None,
            }
        from kmbc.adapters.infinity_codec import decode_codes
        def recoded(rows):
            out = []
            for row in rows:
                with torch.no_grad():
                    bits = [x.to(runtime.device) for x in read(runtime, row)]
                    pixels = decode_codes(runtime.vae, bits, runtime.codec_schedule)[0]
                    pil = Image.fromarray(((pixels.movedim(0, -1) + 1) * 127.5).byte().cpu().numpy())
                    out.append(score_features(bank, hard, [x.cpu() for x in runtime.encode(pil)])[0])
            return out
        ac, bm = recoded(clean), recoded(marked)
        result["robustness"]["decode_reencode"] = {"fixed": detection(ac, bm, threshold)}
    return result, a, b
