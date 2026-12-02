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
