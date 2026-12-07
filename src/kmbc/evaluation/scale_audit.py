"""Clean-only scale ranking, feature covariance and ablation definitions."""
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from kmbc.features.base import signed
from .statistics import correlations


def raw_feature_provenance(scales, *, source, groups=(), bit_order=None, cyclic=True):
    """Describe the hard bit grids and exact signed tensors consumed by features."""
    records = []
    groups = set(groups)
    for scale_id, bits in enumerate(scales):
        if bits.ndim != 4 or min(bits.shape) < 1:
            raise ValueError("Expected observed codec grids with shape [batch, height, width, bits]")
        z = signed(bits, soft=False)
        batch, height, width, bit_width = bits.shape
        order = tuple(range(bit_width)) if bit_order is None else tuple(bit_order)
        if sorted(order) != list(range(bit_width)):
            raise ValueError("Bit ordering must be a permutation of the tensor bit axis")
        right = order[1:] + (order[:1] if cyclic else ())
        left = order[:len(right)]
        pair_bytes = np.asarray(list(zip(left, right)), dtype="<i4").reshape(-1, 2).tobytes()
        observed = sorted(int(value) for value in torch.unique(bits.detach()).cpu().tolist())
        horizontal = height * max(width - 1, 0)
        vertical = max(height - 1, 0) * width
        intra_used = bool(groups & {"F1", "F3"})
        spatial_used = bool(groups & {"F2", "F3"})
        records.append({
            "scale_id": scale_id,
            "source": source,
            "binary_code": {
                "shape": list(bits.shape), "layout": "[batch, height, width, bits]",
                "dtype": str(bits.dtype).removeprefix("torch."), "device": str(bits.device),
                "bit_axis": 3, "bit_width": bit_width,
                "allowed_values": [0, 1], "observed_values": observed,
                "channel_order": "native codec output order; channel indices preserved without reordering",
            },
            "feature_tensor": {
                "used_by": [name for name, used in (("Intra", intra_used), ("Spatial", spatial_used)) if used],
                "shape": list(z.shape),
                "dtype": str(z.dtype).removeprefix("torch."), "value_mapping": "z = 2 * bit - 1",
                "observed_values": [2 * value - 1 for value in observed], "value_domain": [-1, 1],
            },
            "intra": {
                "status": "computed" if intra_used else "not_requested_by_feature_groups",
                "cyclic": cyclic, "pair_count": len(left),
                "ordering": "natural channel order" if bit_order is None else "keyed/custom channel order",
                "pair_order_sha256": sha256(pair_bytes).hexdigest(),
            },
            "spatial": {
                "status": "computed" if spatial_used else "not_requested_by_feature_groups",
                "mapping": "grid coordinates (i,j); row-major flatten index i*width+j",
                "horizontal_pairs_per_image": horizontal,
                "vertical_pairs_per_image": vertical,
                "total_pairs_per_image": horizontal + vertical,
                "total_pairs_in_batch": (horizontal + vertical) * batch,
                "aggregation": "equal mean of available horizontal/vertical direction means; no boundary wrap",
            },
        })
    return {"evidence": "runtime-observed tensor metadata", "scales": records}


def characterize(retention, *, min_variance, min_pearson, budget, stability=None):
    result = []
    for scale in sorted({row["scale"] for row in retention}):
        valid = [row for row in retention if row["scale"] == scale and row["rgb_variance"] >= min_variance
                 and row["pearson"] is not None]
        retained = [row for row in valid if row["pearson"] >= min_pearson]
        pearson_values = [row["pearson"] for row in valid]
        spearman_values = [row["spearman"] for row in valid if row["spearman"] is not None]
        relative_errors = [row["relative_l2_error"] for row in valid]
        result.append({"scale": scale, "valid_features": len(valid), "retained_features": len(retained),
                       "pearson": float(np.mean([row["pearson"] for row in valid])) if valid else None,
                       "pearson_median": float(np.median(pearson_values)) if pearson_values else None,
                       "pearson_min": float(np.min(pearson_values)) if pearson_values else None,
                       "pearson_q10": float(np.quantile(pearson_values, .10)) if pearson_values else None,
                       "spearman_mean": float(np.mean(spearman_values)) if spearman_values else None,
                       "relative_l2_error_median": float(np.median(relative_errors)) if relative_errors else None,
                       "relative_l2_error_q90": float(np.quantile(relative_errors, .90)) if relative_errors else None,
                       "robustness_pearson": None if stability is None else stability.get(scale)})
    valid_ids = [row["scale"] for row in result if row["valid_features"]]
    chunks = [x.tolist() for x in np.array_split(valid_ids, 3)]
    retained = [r for r in result if r["retained_features"] and r["pearson"] is not None]
    retained.sort(key=lambda row: (-min(row["pearson"], row["robustness_pearson"]
                                         if row["robustness_pearson"] is not None else row["pearson"]),
                                   -row["retained_features"], row["scale"]))
    shortlist = [r["scale"] for r in retained[:budget]]
    return result, {"early": chunks[0], "middle": chunks[1], "late": chunks[2],
                    "all_valid": valid_ids, "stage_a_shortlist": shortlist,
                    "stage_b_status": "NOT_RUN", "selected": None,
                    "leave_one_out": {str(s): [x for x in valid_ids if x != s] for s in valid_ids}}


def covariance_and_redundancy(features):
    covariance, summary = {}, {}
    for index, feature in enumerate(features):
        if not feature.names:
            continue
        x = feature.values.detach().cpu().numpy()
        covariance[str(index)] = {"names": feature.names, "matrix": np.atleast_2d(np.cov(x, rowvar=False)).tolist()}
        sd = x.std(0)
        live = sd > 1e-9
        if live.any():
            summary[index] = ((x[:, live] - x[:, live].mean(0)) / sd[live]).mean(1)
    indices = sorted(summary)
    matrix = [[correlations(summary[i], summary[j])["pearson"] for j in indices] for i in indices]
    return covariance, indices, matrix


def write_csv(path: Path, rows):
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figures(path, agreement, feature_rows, scale_ids, matrix):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    path.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot([r["scale"] for r in agreement], [r["agreement"] for r in agreement], "o-")
    plt.xlabel("Scale ID")
    plt.ylabel("Mean bit agreement")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(path / "bit_agreement_by_scale.png", dpi=140)
    plt.close()
    names = sorted({r["feature"] for r in feature_rows})
    scales = sorted({r["scale"] for r in feature_rows})
    select = {(r["scale"], r["feature"]): r["pearson"] for r in feature_rows}
    plots = [
        ("feature_retention_heatmap.png", [[select.get((i, n)) for n in names] for i in scales],
         [], scales, "Feature dimensions"),
        ("cross_scale_correlation.png", matrix, scale_ids, scale_ids, "Scale ID"),
    ]
    for filename, rows, xticks, yticks, label in plots:
        if not rows or not rows[0]:
            continue
        plt.figure(figsize=(9, 4))
        plt.imshow(np.asarray(rows, dtype=float), aspect="auto", vmin=-1, vmax=1, cmap="coolwarm")
        plt.yticks(range(len(yticks)), yticks)
        plt.xticks(range(len(xticks)), xticks)
        plt.xlabel(label)
        plt.ylabel("Scale ID")
        plt.colorbar(label="Pearson correlation")
        plt.tight_layout()
        plt.savefig(path / filename, dpi=140)
        plt.close()
