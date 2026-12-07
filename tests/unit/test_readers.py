from dataclasses import replace

import numpy as np
import pytest
import torch

from kmbc.evaluation.bridge_validation import bridge_metrics
from kmbc.evaluation.controllability import Status, bridge_gate
from kmbc.evaluation.detection import curves, detection, group_evaluation
from kmbc.evaluation.gradient_transfer import response
from kmbc.evaluation.signal_transfer import transfer
from kmbc.config import Gates
from kmbc.features.base import FeatureVector
from kmbc.reader.bridge import fit_affine
from kmbc.reader.audit import normalization_provenance, projection_provenance
from kmbc.reader.hard_reader import fit_reader
from kmbc.reader.serialization import load_reader, save_reader
from kmbc.reader.threshold import calibrate


def test_qr_effective_weight_validity_and_serialization(tmp_path):
    x = torch.tensor([[0, 1, 2], [1, 1, 1], [1, 1, 4], [2, 1, 0]], dtype=torch.float32)
    features = [FeatureVector(x, ("live-a", "constant", "live-b"))]
    key = bytes(range(32))
    reader = fit_reader(features, key, "test", projected=2)
    direct = fit_reader(features, key, "test")
    assert not torch.equal(direct.score(features), reader.score(features))
    s = reader.scales[0]
    assert s.mask.tolist() == [True, False, True]
    torch.testing.assert_close(s.rows @ s.rows.T, torch.eye(2, dtype=torch.float64))
    normalized = (x[:, s.mask].double() - s.mean) / s.std
    torch.testing.assert_close((normalized @ s.rows.T @ s.direction).float(), reader.score(features))
    with pytest.raises(ValueError, match="dimension"):
        fit_reader(features, key, "test", projected=3)
    save_reader(tmp_path / "reader.private.json", reader)
    recovered = load_reader(tmp_path / "reader.private.json")
    assert recovered.codec_id == "test" and torch.equal(reader.score(features), recovered.score(features))
    with pytest.raises(ValueError, match="schema"):
        reader.score([FeatureVector(x, tuple(reversed(features[0].names)))])


def test_projection_provenance_checks_shape_orthogonality_and_hard_soft_parity():
    x = torch.stack([torch.arange(10, dtype=torch.float32) ** power for power in range(1, 6)], dim=1)
    features = [FeatureVector(x, tuple(f"feature-{i}" for i in range(x.shape[1])))]
    hard = fit_reader(features, bytes(range(32)), "test", projected=3)
    soft = fit_reader(features, bytes(range(32)), "test", branch="soft", reference=hard)
    report = projection_provenance(hard, soft)
    scale = report["scales"][0]
    assert report["hard_soft_projection_parity"] and report["orthogonality_pass"]
    assert scale["d_raw"] == 5 and scale["active_raw_dimensions"] == 5
    assert scale["P_shape"] == [3, 5] and scale["projected_dimension"] == 3
    assert scale["P_rows_orthogonality_frobenius"] < 1e-10
    assert len(scale["P_sha256"]) == 64 and len(scale["projection_id_sha256"]) == 64
    assert "direction" not in scale and "rows" not in scale

    changed = replace(soft.scales[0], rows=soft.scales[0].rows.clone())
    changed.rows[0, 0] += 0.1
    mismatched = projection_provenance(hard, replace(soft, scales=(changed,)))
    assert not mismatched["scales"][0]["hard_soft_same_P"]
    assert not mismatched["hard_soft_projection_parity"]


def test_normalization_provenance_replays_branch_specific_calibration_stats():
    row = torch.arange(10, dtype=torch.float32)
    names = ("live-a", "constant", "live-b")
    hard_features = [FeatureVector(torch.stack([row, torch.ones_like(row), row.square()], dim=1), names)]
    soft_features = [FeatureVector(torch.stack([row * 2 + 1, row, row.square() * 0.5 + 3], dim=1), names)]
    hard = fit_reader(hard_features, bytes(range(32)), "test")
    soft = fit_reader(soft_features, bytes(range(32)), "test", branch="soft", reference=hard)
    report = normalization_provenance(
        hard_features, soft_features, hard, soft_reader=soft,
        hard_source={"role": "hard_calibration", "sample_count": 10},
        soft_source={"role": "soft_calibration", "sample_count": 10},
    )
    scale = report["scales"][0]
    assert report["hard_statistics_match_own_source"]
    assert report["soft_statistics_match_own_source"]
    assert report["branch_statistics_assignment_verified"]
    assert scale["hard"]["low_variance_dimension_count"] == 1
    assert scale["soft"]["low_variance_dimension_count"] == 0
    assert scale["hard"]["matches_hard_reader_statistics"]
    assert scale["soft"]["matches_soft_reader_statistics"]
    assert not scale["hard_soft_statistics_identical"]


def test_empirical_threshold_strict_ties_and_group_guard():
    assert calibrate(np.arange(98)).value is None
    point = calibrate(np.arange(99))
    assert point.value == 98 and point.n == 99
    measured = detection([97, 98, 99], [100, 101], point.require())
    assert measured["fpr"] == 1/3 and measured["tpr"] == 1
    assert measured["fpr_ci95"][0] < measured["fpr"] < measured["fpr_ci95"][1]
    assert curves([0, 1], [1, 2])["fpr"][-1] == 1
    assert group_evaluation(np.arange(100), np.arange(20), np.arange(20))["4"]["status"] == "INCONCLUSIVE"


def test_bridge_requires_hard_response_and_positive_cluster_uncertainty():
    fit = np.linspace(-1, 1, 50)
    bridge = fit_affine(fit, 2 * fit + 1)
    val = np.linspace(-2, 2, 120)
    result = bridge_metrics(bridge.predict(val), 2 * val + 1, clean_std=1, tail_threshold=3)
    assert np.isclose(result["rmse"], 0.0, atol=1e-12)
    assert np.isclose(result["nrmse"], 0.0, atol=1e-12)
    assert bridge_gate(result, None, Gates()) == Status.INCONCLUSIVE
    delta = np.arange(1, 41) / 100
    groups = np.arange(40) // 2
    positive = response(delta, delta * 3, groups, seed=42)
    assert bridge_gate(result, positive, Gates()) == Status.PASS
    negative = response(delta, -delta, groups, seed=42)
    assert bridge_gate(result, negative, Gates()) == Status.FAIL
    assert bridge_gate(result, {**positive, "n": 2}, Gates()) == Status.INCONCLUSIVE


def test_signal_ratio_requires_shared_convention_and_supported_denominator():
    row = {"clean": [0, 0, 0], "marked": [2, 2, 2], "groups": ["a", "b", "c"], "convention": "K"}
    half = {**row, "marked": [1, 1, 1]}
    result = transfer({"A": row, "B": half, "C": {**half, "convention": "different"}}, seed=4)
    assert result["B"]["retention_from_previous"] == .5
    assert "retention_from_previous" not in result["C"]
