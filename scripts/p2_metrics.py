"""Generate the preregistered Word Phase 2 acceptance report from CUDA features."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_tensor(path):
    return torch.load(path, map_location="cuda", weights_only=True)


def tensor(value, shape):
    if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
        raise ValueError(f"Expected tensor shape {shape}")
    value = value.to(device="cuda", dtype=torch.float64)
    if not bool(value.isfinite().all()):
        raise ValueError("Input tensor contains non-finite values")
    return value


def clipped_weights(agreement):
    if not bool(((agreement >= 0) & (agreement <= 1)).all()) or not bool(agreement.mean() > 0):
        raise ValueError("Invalid agreement probabilities")
    ratio = agreement / agreement.mean()
    low, high = 0.85 - ratio.max(), 1.15 - ratio.min()
    for _ in range(64):
        mid = (low + high) / 2
        above = (ratio + mid).clamp(0.85, 1.15).mean() > 1
        low, high = torch.where(above, low, mid), torch.where(above, mid, high)
    return (ratio + (low + high) / 2).clamp(0.85, 1.15)


def auc(positive, negative):
    pairs = positive[:, None] - negative[None, :]
    return float(((pairs > 0).to(pairs.dtype) + 0.5 * (pairs == 0)).mean())


def corr(left, right):
    left, right = left - left.mean(), right - right.mean()
    denominator = left.norm() * right.norm()
    return float(left.dot(right) / denominator) if bool(denominator > 0) else None


def score_config(cfg, parts, data, keys, transforms, minimum):
    norm, calibration, evaluation_clean, evaluation_marked = data
    center = {part: torch.quantile(norm[part], 0.5, dim=0) for part in parts}
    spread = {part: norm[part].std(dim=0).clamp_min(minimum) for part in parts}

    def standardize(split, fixed=False):
        return torch.stack([
            (split[part] - (center[part][0] if fixed else center[part]))
            / (spread[part][0] if fixed else spread[part])
            for part in parts
        ]).mean(dim=0)

    clean = standardize(evaluation_clean)
    marked = standardize(evaluation_marked)
    clean_fixed = standardize(evaluation_clean, fixed=True)
    marked_fixed = standardize(evaluation_marked, fixed=True)
    true_key = keys[0]
    calibration = standardize(calibration) * true_key
    # Layout for marked variants is [image, transform, key, dimension].
    signed_marked = marked.unsqueeze(2) * keys
    signed_marked_fixed = marked_fixed.unsqueeze(2) * keys
    signed_clean = (clean * true_key).unsqueeze(2)
    signed_clean_fixed = (clean_fixed * true_key).unsqueeze(2)
    signed_eval = torch.cat((signed_marked, signed_clean), dim=2)
    signed_eval_fixed = torch.cat((signed_marked_fixed, signed_clean_fixed), dim=2)
    scales = sorted({part.split("_", 1)[1] for part in parts})
    agreement = torch.stack([norm[f"agreement_{scale}"].mean(dim=0) for scale in scales]).mean(dim=0)

    for mode, weights in (("uniform", torch.ones_like(agreement)), ("agreement", clipped_weights(agreement))):
        score = (signed_eval * weights).mean(dim=-1)
        fixed_score = (signed_eval_fixed * weights).mean(dim=-1)
        cal_score = (calibration * weights).mean(dim=-1)
        cutoff = cal_score.kthvalue(99, dim=0).values
        count = (signed_eval > 0).sum(dim=-1)
        p_count = (cal_score[:, None, :, None] >= score[None, :, :, :]).sum(dim=0)
        p = (1 + p_count.to(dtype=torch.float64)) / (1 + cal_score.shape[0])
        paired_dim = ((signed_eval[:, :, 0] - signed_eval[:, :, -1]) * weights).mean(dim=0)
        for index, transform in enumerate(transforms):
            continuous = score[:, index]
            fixed = fixed_score[:, index]
            true, wrong, background = continuous[:, 0], continuous[:, 1:-1].flatten(), continuous[:, -1]
            mean_dim = paired_dim[index]
            energy = mean_dim.abs()
            top_share = float(energy.topk(2).values.sum() / energy.sum()) if bool(energy.sum() > 0) else None
            stats = dict(
                cfg_id=cfg, weighting=mode, transform=transform, n_images=true.numel(),
                n_wrong_scores=wrong.numel(), mean_true=float(true.mean()), mean_wrong=float(wrong.mean()),
                mean_clean=float(background.mean()), shift=float(true.mean() - wrong.mean()),
                shift_vs_clean=float((true - background).mean()),
                auroc=auc(true, torch.cat((wrong, background))),
                auroc_vs_wrong=auc(true, wrong), auroc_vs_clean=auc(true, background),
                threshold_fixed=float(cutoff[0]), threshold_bg=float(cutoff[index]),
                tpr_at_fpr_1pct_fixed=float((fixed[:, 0] > cutoff[0]).double().mean()),
                fpr_fixed_under_transform=float((fixed[:, -1] > cutoff[0]).double().mean()),
                tpr_at_fpr_1pct_bg=float((true > cutoff[index]).double().mean()),
                fpr_bg_under_transform=float((background > cutoff[index]).double().mean()),
                bit_acc_mean=float(count[:, index, 0].double().mean() / 32),
                frac_ge_24_of_32=float((count[:, index, 0] >= 24).double().mean()),
            )
            dims = dict(
                cfg_id=cfg, weighting=mode, transform=transform, dim_mean_vec=mean_dim.tolist(),
                dim_mean_shift=float(mean_dim.mean()), dim_std_across_dims=float(mean_dim.std(correction=0)),
                top2_energy_share=top_share, min_dim_shift=float(mean_dim.min()),
                agreement_correlation=corr(mean_dim, agreement), dim_weights=weights.tolist(),
            )
            yield stats, dims, dict(
                score=continuous.tolist(), score_fixed=fixed.tolist(), p_value=p[:, index].tolist(),
                matched_bits=count[:, index].tolist(), q=clean[:, index].tolist(),
                marked_q=marked[:, index].tolist(), aligned=signed_eval[:, index].tolist(),
            )


def evaluate_mode(metrics, dimensions):
    failures = []
    clean_tpr = metrics[0]["tpr_at_fpr_1pct_bg"]
    for row, dim in zip(metrics, dimensions, strict=True):
        tpr_required = max(0.50, clean_tpr - 0.20)
        checks = {
            "pooled AUROC": row["auroc"] >= 0.80,
            "AUROC vs wrong": row["auroc_vs_wrong"] >= 0.80,
            "AUROC vs clean": row["auroc_vs_clean"] >= 0.80,
            "TPR bg": row["tpr_at_fpr_1pct_bg"] >= tpr_required - 1e-12,
            "FPR bg": row["fpr_bg_under_transform"] <= 0.05,
            "mean shift": dim["dim_mean_shift"] > 0,
            "top-two share": dim["top2_energy_share"] is not None and dim["top2_energy_share"] <= 0.20,
            "weakest dimension": dim["min_dim_shift"] >= -0.25 * dim["dim_mean_shift"],
        }
        failures.extend(f"{row['transform']} – {check}" for check, passes in checks.items() if not passes)
    return dict(
        passes=not failures,
        failed_checks=failures,
        worst_tpr=min(row["tpr_at_fpr_1pct_bg"] for row in metrics),
        worst_auroc=min(row["auroc"] for row in metrics),
        worst_top2=max(row["top2_energy_share"] if row["top2_energy_share"] is not None else 1.0
                       for row in dimensions),
    )


def select(results, configs, full_matrix):
    assessed = []
    eps = 1e-12
    for cfg in configs:
        baseline, weighted = results[cfg, "uniform"], results[cfg, "agreement"]
        uniform_gate, agreement_gate = (evaluate_mode(*zip(*rows, strict=True)) for rows in (baseline, weighted))
        improved = (
            agreement_gate["worst_tpr"] - uniform_gate["worst_tpr"] >= 0.05 - eps
            or uniform_gate["worst_top2"] - agreement_gate["worst_top2"] >= 0.02 - eps
        )
        no_regression = all(
            aug_m["tpr_at_fpr_1pct_bg"] >= base_m["tpr_at_fpr_1pct_bg"] - 0.02 - eps
            and aug_m["auroc"] >= base_m["auroc"] - 0.01 - eps
            and (aug_d["top2_energy_share"] if aug_d["top2_energy_share"] is not None else 1)
                <= (base_d["top2_energy_share"] if base_d["top2_energy_share"] is not None else 1) + 0.02 + eps
            and abs(aug_d["dim_mean_shift"] - base_d["dim_mean_shift"]) <= 0.15 * abs(base_d["dim_mean_shift"]) + eps
            for (base_m, base_d), (aug_m, aug_d) in zip(baseline, weighted, strict=True)
        )
        use_weight = agreement_gate["passes"] and improved and no_regression
        assessed.append(dict(
            cfg_id=cfg, uniform=uniform_gate, agreement=agreement_gate, agreement_improved=improved,
            agreement_no_regression=no_regression, selected_weighting="agreement" if use_weight else "uniform",
        ))

    def candidate(row):
        return row[row["selected_weighting"]]

    def rank(row):
        gate = candidate(row)
        return (-gate["worst_tpr"], -gate["worst_auroc"], gate["worst_top2"], row["cfg_id"])

    ordered = sorted(assessed, key=rank)
    accepted = [row for row in ordered if candidate(row)["passes"]]
    winner = accepted[0] if full_matrix and accepted else None
    decision = "PASS" if winner else "NO_WINNER" if full_matrix else "INCOMPLETE_MATRIX"
    return dict(
        decision=decision, full_matrix=full_matrix, winner=winner, descriptive_leader=ordered[0],
        assessments=ordered, training_authorized=False,
    )


def validate_ledger(ledger, expected_counts):
    roles = {role: [row for row in ledger if row["role"] == role] for role in expected_counts}
    if len(ledger) != sum(expected_counts.values()) or any(
        len(roles[role]) != expected for role, expected in expected_counts.items()
    ):
        raise ValueError(f"Expected {expected_counts} across the three held-out roles")
    for field in ("id", "prompt", "seed"):
        if len({row[field] for row in ledger}) != len(ledger):
            raise ValueError(f"Ledger repeats {field} across samples")
    return roles


def load_features(root, rows, variant, components):
    batch = [load_tensor(root / "features" / str(row["id"]) / f"{variant}.pt") for row in rows]
    return {part: torch.stack([tensor(sample[part], shape) for sample in batch])
            for part, shape in components.items()}


def flat_rows(row, scores, images, wrong_keys):
    for image_index, image in enumerate(images):
        for key_index in range(wrong_keys + 2):
            status = "wm_true_key" if key_index == 0 else "clean_true_key" if key_index == wrong_keys + 1 else "wm_wrong_key"
            yield dict(
                id=image["id"], cfg_id=row["cfg_id"], weighting=row["weighting"], transform=row["transform"],
                status=status, wrong_key_index=key_index if status == "wm_wrong_key" else None,
                score=scores["score"][image_index][key_index], score_fixed=scores["score_fixed"][image_index][key_index],
                p_value=scores["p_value"][image_index][key_index], matched_bits=scores["matched_bits"][image_index][key_index],
                q=scores["q" if status == "clean_true_key" else "marked_q"][image_index],
                aligned=scores["aligned"][image_index][key_index],
            )


def draw_plots(root, cfg, mode, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root.mkdir(exist_ok=True)
    for suffix in ("score", "dimensions"):
        figure, axes = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
        for axis, (metrics, dims, values) in zip(axes.flat, rows, strict=True):
            axis.set_title(metrics["transform"])
            if suffix == "score":
                samples = values["score"]
                groups = [
                    [sample[0] for sample in samples],
                    [value for sample in samples for value in sample[1:-1]],
                    [sample[-1] for sample in samples],
                ]
                axis.hist(groups, bins=18, density=True, histtype="step", linewidth=1.5,
                          label=("Marked / true", "Marked / wrong", "Clean / true"))
                axis.axvline(metrics["threshold_bg"], color="#444", linestyle=":", label="Matched clean cutoff")
                axis.set(xlabel="Score", ylabel="Density")
            else:
                axis.bar(range(32), dims["dim_mean_vec"], width=0.8)
                axis.axhline(0, color="#444", linewidth=0.6)
                axis.set(xlabel="Key dimension", ylabel="Mean aligned paired shift")
        if suffix == "score":
            axes.flat[0].legend(fontsize=8)
        figure.suptitle(f"{cfg} / {mode}")
        figure.savefig(root / f"{cfg}_{mode}_{suffix}.png", dpi=150)
        plt.close(figure)


def write_word(path, metrics, dimensions, decision):
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.oxml import OxmlElement
    from docx.shared import Inches, Pt

    report = Document()
    section = report.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = Inches(11.7), Inches(8.3)
    section.left_margin = section.right_margin = Inches(0.55)
    section.top_margin = section.bottom_margin = Inches(0.55)
    report.styles["Normal"].font.name = "Times New Roman"
    report.styles["Normal"].font.size = Pt(10)
    report.add_heading("Phase 2 sanity check", 0)
    selected = decision["winner"] or decision["descriptive_leader"]
    report.add_paragraph(f"{decision['decision']} / {selected['cfg_id']} / {selected['selected_weighting']}")
    report.add_paragraph(
        "100 held-out images per transform. Matched cutoffs use calibration clean scores under the same transform. "
        "Fixed cutoffs and fixed scores use no-attack calibration and normalization. The 1% target applies to calibration."
    )

    def table(title, rows, keys, widths):
        report.add_heading(title, level=1)
        result = report.add_table(rows=1, cols=len(keys))
        result.autofit = False
        result.style = "Light Shading Accent 1"
        for column, width in zip(result.columns, widths, strict=True):
            column.width = Inches(width)
        header = result.rows[0]
        header._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for cell, (_, label), width in zip(header.cells, keys, widths, strict=True):
            cell.width = Inches(width)
            cell.text = label
        for row in rows:
            inserted = result.add_row()
            inserted._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for cell, (key, _), width in zip(inserted.cells, keys, widths, strict=True):
                cell.width = Inches(width)
                value = row[key]
                cell.text = "—" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)

    common = [("cfg_id", "Configuration"), ("weighting", "Weighting"), ("transform", "Transform")]
    table(
        "Table 1. Score separation and detection",
        metrics,
        common + [
            ("auroc", "AUROC pooled"), ("auroc_vs_wrong", "vs wrong"), ("auroc_vs_clean", "vs clean"),
            ("tpr_at_fpr_1pct_fixed", "Fixed TPR"), ("fpr_fixed_under_transform", "Fixed FPR"),
            ("tpr_at_fpr_1pct_bg", "Matched TPR"), ("fpr_bg_under_transform", "Matched FPR"),
            ("shift", "Shift vs wrong"), ("shift_vs_clean", "Shift vs clean"),
            ("bit_acc_mean", "Bit accuracy"), ("frac_ge_24_of_32", "≥24 of 32"),
        ],
        [1.9, .76, .69] + [.67] * 10 + [.54],
    )
    report.add_page_break()
    table(
        "Table 2. Paired shift across the 32 dimensions",
        dimensions,
        common + [
            ("dim_mean_shift", "Mean shift"), ("dim_std_across_dims", "SD across dimensions"),
            ("top2_energy_share", "Top-two share"), ("min_dim_shift", "Weakest shift"),
            ("agreement_correlation", "Agreement correlation"),
        ],
        [2.1, 1, 1, 1.1, 1.3, 1.2, 1.2, 1.5],
    )
    for outcome in decision["assessments"]:
        report.add_heading(outcome["cfg_id"], level=2)
        for mode in ("uniform", "agreement"):
            gate = outcome[mode]
            fails = ", ".join(gate["failed_checks"])
            report.add_paragraph(f"{mode} – {fails or 'passes both screening gates'}")
        comparison = (
            f"Agreement improves the worst-transform result: {outcome['agreement_improved']}. "
            f"Agreement meets all regression limits: {outcome['agreement_no_regression']}."
        )
        report.add_paragraph(comparison)
    report.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/p2"))
    parser.add_argument("--config", type=Path, default=Path("configs/p2_word.json"))
    parser.add_argument("--configs", nargs="+")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Phase 2 metrics require CUDA")

    import pandas as pd

    config = load_json(args.config)
    root = args.output
    identity = load_json(root / "identity.json")
    if identity["config_sha256"] != hashlib.sha256(args.config.read_bytes()).hexdigest():
        raise ValueError("The metrics config differs from the worker's frozen config")
    ledger_path = root / "ledger.json"
    ledger = load_json(ledger_path)
    roles = validate_ledger(ledger, {"norm": 32, "cal": 100, "eval": 100})
    transforms = config["transforms"]
    if transforms != ["clean", "jpeg", "resize", "crop", "blur", "noise"]:
        raise ValueError("Phase 2 requires the six preregistered transforms in order")
    declared = config["configs"]
    enabled = config.get("enabled_configs", list(declared))
    execution = load_json(root / "execution.json")
    expected_variants = len(ledger) + len(roles["eval"]) * len(enabled)
    if (execution.get("status") != "COMPLETE"
            or execution.get("completed_variants") != expected_variants
            or execution.get("total_variants") != expected_variants
            or execution.get("compute_device") != "cuda"
            or execution.get("training_authorized") is not False
            or execution.get("optimizer_steps") != 0):
        raise ValueError("Expected a complete CUDA-only generation receipt with zero optimizer steps")
    configs = args.configs or enabled
    if not configs or len(configs) != len(set(configs)) or not set(configs) <= set(enabled):
        raise ValueError("Select distinct configurations enabled in the frozen worker config")
    if config["wrong_keys"] != 5 or not float(config["min_std"]) > 0:
        raise ValueError("Phase 2 requires five wrong keys and a positive scale floor")
    keys = tensor(load_tensor(root / "keys.private.pt"), (6, 32))
    if not bool((keys.abs() == 1).all()) or len(torch.unique(keys, dim=0)) != 6:
        raise ValueError("Expected six distinct 32-dimensional sign keys")
    components = {part: (6, 32) for cfg in configs for part in declared[cfg]}
    agreement = {f"agreement_{part.split('_', 1)[1]}": (32,) for part in components}
    norm = load_features(root, roles["norm"], "clean", components | agreement)
    cal = load_features(root, roles["cal"], "clean", components)
    clean = load_features(root, roles["eval"], "clean", components)
    results, metrics, dims, scores = {}, [], [], []
    for cfg in configs:
        parts = declared[cfg]
        marked = load_features(root, roles["eval"], cfg, {part: components[part] for part in parts})
        plotted = {}
        for metric, dim, detail in score_config(cfg, parts, (norm, cal, clean, marked), keys, transforms, float(config["min_std"])):
            mode = metric["weighting"]
            results.setdefault((cfg, mode), []).append((metric, dim))
            plotted.setdefault(mode, []).append((metric, dim, detail))
            metrics.append(metric)
            dims.append(dim)
            scores.extend(flat_rows(metric, detail, roles["eval"], config["wrong_keys"]))
        for mode, rows in plotted.items():
            draw_plots(root / "plots", cfg, mode, rows)

    phase_matrix = {"F2_s12_norm", "F2_s2_s12_norm", "HYBRID_F1s2_F2s12", "F3_s2_s12_norm"}
    decision = select(results, configs, set(configs) == phase_matrix)
    protocol = Path(__file__).resolve().parents[1] / "docs/p2_evaluation_protocol.md"
    decision.update(
        device=torch.cuda.get_device_name(), identity=identity,
        generation_revision=execution["source_revision"], optimizer_steps=execution["optimizer_steps"],
        ledger_sha256=hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
        metrics_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    pd.DataFrame(metrics).to_csv(root / "metrics_summary.csv", index=False)
    pd.DataFrame(dims).to_csv(root / "dim_balance_summary.csv", index=False)
    pd.DataFrame(scores).to_parquet(root / "per_image_scores.parquet", index=False)
    write_word(root / "acceptance_tables.docx", metrics, dims, decision)
    (root / "decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{decision['decision']} – reports in {root}")


if __name__ == "__main__":
    main()
