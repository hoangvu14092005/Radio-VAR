"""Safe, direction-free provenance for fitted keyed projections."""
from hashlib import sha256
import json

import numpy as np
import torch


def _array_digest(*tensors):
    digest = sha256()
    for tensor in tensors:
        if tensor is None:
            digest.update(b"none\0")
            continue
        array = tensor.detach().cpu().contiguous().numpy().astype("<f8", copy=False)
        digest.update(np.asarray(array.shape, dtype="<u8").tobytes())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def projection_provenance(hard, soft, *, orthogonality_tolerance=1e-10):
    """Report projection shapes, hashes and parity without exposing detector vectors."""
    hard_by_id = {scale.index: scale for scale in hard.scales}
    soft_by_id = {scale.index: scale for scale in soft.scales}
    if set(hard_by_id) != set(soft_by_id):
        raise ValueError("Hard and soft Readers must cover the same scale IDs")

    records = []
    for scale_id in sorted(hard_by_id):
        h, s = hard_by_id[scale_id], soft_by_id[scale_id]
        same_schema = (
            h.names == s.names and h.invalid == s.invalid
            and np.array_equal(h.mask.detach().cpu().numpy(), s.mask.detach().cpu().numpy())
        )
        same_matrix = (h.rows is None and s.rows is None) or (
            h.rows is not None and s.rows is not None and h.rows.shape == s.rows.shape
            and np.array_equal(h.rows.detach().cpu().numpy(), s.rows.detach().cpu().numpy())
        )
        same_direction = h.direction.shape == s.direction.shape and np.array_equal(
            h.direction.detach().cpu().numpy(), s.direction.detach().cpu().numpy(),
        )
        matrix_shape = None if h.rows is None else list(h.rows.shape)
        orthogonality_error = None
        orthogonality_pass = None
        if h.rows is not None:
            matrix = h.rows.detach().cpu().double().numpy()
            residual = matrix @ matrix.T - np.eye(matrix.shape[0])
            orthogonality_error = float(np.linalg.norm(residual, ord="fro"))
            orthogonality_pass = orthogonality_error <= orthogonality_tolerance
        schema = {"names": h.names, "invalid": h.invalid, "active_mask": h.mask.detach().cpu().tolist()}
        schema_digest = sha256(json.dumps(schema, separators=(",", ":")).encode()).hexdigest()
        tensor_digest = _array_digest(h.rows, h.direction)
        projection_id = sha256(
            f"scale={scale_id};schema={schema_digest};projection={tensor_digest}".encode()
        ).hexdigest()
        records.append({
            "scale_id": scale_id,
            "projection_mode": "orthonormal_matrix" if h.rows is not None else "single_direction",
            # `names` also carries placeholders for invalid features (for example
            # Spatial dimensions at the 1x1 first scale). The projection acts on
            # the value tensor, so d_raw is the mask/value width, not name count.
            "d_raw": int(h.mask.numel()),
            "feature_schema_name_count": len(h.names),
            "active_raw_dimensions": int(h.mask.sum().item()),
            "P_shape": matrix_shape,
            "P_orientation": "[projected_dimension, active_raw_dimension]" if h.rows is not None else None,
            "projected_dimension": int(h.direction.numel()) if h.rows is not None else 1,
            "P_sha256": None if h.rows is None else _array_digest(h.rows),
            "raw_feature_schema_sha256": schema_digest,
            "projection_id_sha256": projection_id,
            "projection_id_context": "scale_id + raw feature schema + projection tensor hashes",
            "P_rows_orthogonality_frobenius": orthogonality_error,
            "orthogonality_tolerance": orthogonality_tolerance if h.rows is not None else None,
            "orthogonality_pass": orthogonality_pass,
            "hard_soft_same_raw_schema": bool(same_schema),
            "hard_soft_same_P": bool(same_matrix),
            "hard_soft_same_direction": bool(same_direction),
            "hard_soft_same_projection": bool(same_schema and same_matrix and same_direction),
        })
    return {
        "schema_version": 1,
        "evidence": "fitted Reader tensors; hashes and diagnostics only",
        "normalization": "hard and soft branches fit separately",
        "scales": records,
        "hard_soft_projection_parity": all(row["hard_soft_same_projection"] for row in records),
        "orthogonality_checked": any(row["orthogonality_pass"] is not None for row in records),
        "orthogonality_pass": (
            all(row["orthogonality_pass"] for row in records if row["orthogonality_pass"] is not None)
            if any(row["orthogonality_pass"] is not None for row in records) else None
        ),
    }


def _feature_statistics(values, min_std):
    values = values.detach().cpu().double()
    if len(values) < 2 or not torch.isfinite(values).all():
        return None, None, None
    mean = values.mean(0)
    std = values.std(0, unbiased=True)
    keep = torch.isfinite(std) & (std >= min_std)
    return mean, std, keep


def normalization_provenance(
    hard_features, soft_features, hard_reader, *, hard_source, soft_source, soft_reader=None, min_std=1e-6,
):
    """Compare stored branch statistics to their own calibration feature tensors."""
    if hard_features and any(len(feature.values) != hard_source["sample_count"] for feature in hard_features):
        raise ValueError("Hard calibration sample count does not match the extracted features")
    if soft_features and any(len(feature.values) != soft_source["sample_count"] for feature in soft_features):
        raise ValueError("Soft calibration sample count does not match the extracted features")
    soft_by_id = {feature_index: feature for feature_index, feature in enumerate(soft_features)}
    soft_reader_by_id = {} if soft_reader is None else {scale.index: scale for scale in soft_reader.scales}
    records = []
    for scale in hard_reader.scales:
        hard_feature, soft_feature = hard_features[scale.index], soft_by_id[scale.index]
        if (hard_feature.names, hard_feature.invalid) != (scale.names, scale.invalid):
            raise ValueError(f"Hard calibration schema mismatch at scale {scale.index}")
        if (soft_feature.names, soft_feature.invalid) != (scale.names, scale.invalid):
            raise ValueError(f"Soft calibration schema mismatch at scale {scale.index}")
        hard_mean, hard_std, hard_keep = _feature_statistics(hard_feature.values, min_std)
        active = scale.mask.detach().cpu().bool()
        if hard_keep is None or not torch.equal(hard_keep, active):
            raise ValueError(f"Hard Reader mask does not match hard calibration variance at scale {scale.index}")
        soft_mean, soft_std, soft_keep = _feature_statistics(soft_feature.values[:, active], min_std)
        hard_used_mean, hard_used_std = hard_mean[active], hard_std[active]
        soft_fit_ok = soft_mean is not None and bool(soft_keep.all())
        hard_matches_reader = torch.equal(hard_used_mean, scale.mean.cpu().double()) and torch.equal(
            hard_used_std, scale.std.cpu().double(),
        )
        soft_matches_reader = None
        if soft_reader is not None:
            soft_scale = soft_reader_by_id.get(scale.index)
            soft_matches_reader = soft_scale is not None and soft_mean is not None and (
                torch.equal(soft_mean, soft_scale.mean.cpu().double())
                and torch.equal(soft_std, soft_scale.std.cpu().double())
            )
        cross_statistics_equal = soft_mean is not None and (
            torch.equal(hard_used_mean, soft_mean) and torch.equal(hard_used_std, soft_std)
        )
        names = list(scale.names)
        records.append({
            "scale_id": scale.index,
            # The feature schema can include invalid placeholder names that have
            # no corresponding value column at this scale.
            "d_raw": int(scale.mask.numel()),
            "feature_schema_name_count": len(scale.names),
            "d_active": int(active.sum().item()),
            "active_feature_names": [name for name, enabled in zip(names, active.tolist()) if enabled],
            "hard": {
                "mean": hard_used_mean.tolist(), "std": hard_used_std.tolist(),
                "low_variance_dimension_count": int((~hard_keep).sum().item()),
                "matches_hard_reader_statistics": bool(hard_matches_reader),
            },
            "soft": {
                "mean": None if soft_mean is None else soft_mean.tolist(),
                "std": None if soft_std is None else soft_std.tolist(),
                "low_variance_dimension_count": None if soft_keep is None else int((~soft_keep).sum().item()),
                "fit_variance_check_pass": bool(soft_fit_ok),
                "matches_soft_reader_statistics": soft_matches_reader,
            },
            "hard_soft_statistics_identical": bool(cross_statistics_equal),
        })
    hard_verified = all(row["hard"]["matches_hard_reader_statistics"] for row in records)
    soft_verified = (
        None if soft_reader is None
        else all(row["soft"]["matches_soft_reader_statistics"] is True for row in records)
    )
    return {
        "schema_version": 1,
        "evidence": "calibration features replayed against Reader normalization tensors",
        "variance_threshold_std": min_std,
        "hard_calibration": hard_source,
        "soft_calibration": soft_source,
        "hard_statistics_match_own_source": hard_verified,
        "soft_statistics_match_own_source": soft_verified,
        "branch_statistics_assignment_verified": hard_verified and soft_verified is True,
        "scales": records,
    }
