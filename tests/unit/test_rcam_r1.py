"""Synthetic checks for R1 projection/diagnostics; no RCAM weights are fit."""
from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from kmbc.features.base import FeatureVector
from kmbc.reader.hard_reader import fit_reader
from kmbc.evaluation.rcam_r1 import export_scale_scores, diagnose, energy


@pytest.fixture
def inputs():
    rng = np.random.default_rng(1901)
    f = [FeatureVector(torch.from_numpy(rng.normal(size=(32, 32))).float(),
                       tuple(f"mean:{i}" for i in range(32))) for _ in range(3)]
    reader = fit_reader(f, bytes(range(32)), "fixture/alt-t4-fp16", indices=[0, 1, 2])
    return reader, f


def test_q_replay_nonuniform_weights_and_nonzero_bias(inputs):
    reader, f = inputs
    reader = replace(reader, bias=2.5, scales=tuple(replace(s, weight=w) for s, w in zip(reader.scales, [.2,.3,.5])))
    before = [x.values.clone() for x in f]
    result = export_scale_scores(reader, f, codec_id=reader.codec_id)
    assert result["q"].shape == (32,3)
    expected = np.column_stack([(((x.values-s.mean.float())/s.std.float())@s.direction.float()).numpy()
                                for s,x in zip(reader.scales,f)])
    np.testing.assert_allclose(result["q"], expected, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(result["baseline_scores"], result["reconstructed_scores"], atol=1e-6, rtol=1e-6)
    assert result["replay_pass"] is True
    for x,old in zip(f,before): assert torch.equal(x.values,old)


@pytest.mark.parametrize("kind", ["codec","soft","scale_order","weight_zero","weight_nan","schema","nonfinite","reader_b"])
def test_reject_wrong_reader_contract(inputs, kind):
    reader, f = inputs
    codec = reader.codec_id
    if kind == "codec": codec = "wrong"
    elif kind == "soft": reader = replace(reader, branch="soft")
    elif kind == "scale_order": reader = replace(reader, scales=tuple(reversed(reader.scales)))
    elif kind.startswith("weight"):
        reader = replace(reader, scales=(replace(reader.scales[0],weight=0 if kind=="weight_zero" else float("nan")),*reader.scales[1:]))
    elif kind == "schema": f[0] = replace(f[0],names=tuple(reversed(f[0].names)))
    elif kind == "nonfinite": f[0].values[0,0] = float("nan")
    elif kind == "reader_b": reader = replace(reader, scales=(replace(reader.scales[0],rows=torch.eye(32)),*reader.scales[1:]))
    with pytest.raises(ValueError): export_scale_scores(reader,f,codec_id=codec)


def test_energy_extremes_and_rank_one_are_distinct():
    assert energy(np.ones(96))["H"] == pytest.approx(1/96)
    assert energy(np.ones(96))["d_eff"] == pytest.approx(96.)
    assert energy(np.eye(1,96)[0]) == {"H":1.,"d_eff":1.}
    assert energy(np.zeros(96)) == {"H":None,"d_eff":None}
    z = np.arange(8,dtype=float)[:,None,None]*np.ones((8,3,32))
    u = np.ones((3,32))/np.sqrt(32)
    result = diagnose(z,u,np.ones(3)/3)
    assert result["energy"]["d_eff"] == pytest.approx(96)
    assert result["covariance96"]["rank"] == 1
    assert result["covariance96"]["condition_number"] is None
    json.dumps(result,allow_nan=False)


def test_variance_decomposition_projection_and_scale_invariance(inputs):
    reader,f = inputs
    p = export_scale_scores(reader,f,codec_id=reader.codec_id)
    a = diagnose(p["z"],p["directions"],p["weights"])
    b = diagnose(p["z"],p["directions"],np.array([1/6,1/3,1/2]))
    v = a["variance"]
    assert v["diag"]+v["intra"]+v["inter"] == pytest.approx(v["total"],abs=1e-12)
    assert v["total"] == pytest.approx(v["score_sample_variance"],abs=1e-12)
    assert a["covariance_projection_max_abs_error"] < 1e-12
    for x,y in zip(a["scale_energy"],b["scale_energy"]):
        assert x["H"] == pytest.approx(y["H"],abs=1e-12)
        assert x["d_eff"] == pytest.approx(y["d_eff"],abs=1e-12)
    json.dumps(a,allow_nan=False)


def test_no_new_fit_and_nonfinite_diagnostics_rejected(inputs):
    reader,f = inputs
    p = export_scale_scores(reader,f,codec_id=reader.codec_id)
    bad = p["z"].copy(); bad[0,0,0] = np.inf
    with pytest.raises(ValueError): diagnose(bad,p["directions"],p["weights"])
    with pytest.raises(ValueError): diagnose(p["z"][:1],p["directions"],p["weights"])
