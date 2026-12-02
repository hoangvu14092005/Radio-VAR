from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from kmbc.adapters.bitmark import official_score, upstream_detector
from kmbc.adapters.infinity_sampler import capture
from kmbc.config import load_config
from kmbc.evaluation.architecture_audit import source_schedule
from kmbc.features.bitmark_style import green_fraction
from kmbc.utils.device import Blocked


ROOT = Path(__file__).resolve().parents[2]


def test_bitmark_feature_matches_actual_upstream_detector():
    path = ROOT / "third_party/BitMark"
    if not path.exists():
        pytest.skip("Run scripts/bootstrap.py first")
    try:
        detector = upstream_detector(path)
    except Blocked as exc:
        pytest.skip(str(exc))
    bits = torch.tensor([[[[0, 0, 1], [1, 0, 1]]], [[[1, 1, 1], [0, 0, 0]]]])
    f4 = green_fraction(bits).tolist()
    for i, example in enumerate(bits):
        n = example.numel() - 1
        actual = official_score(detector, example)
        assert actual["green_fraction"] == pytest.approx(f4[i], abs=1e-7)
        assert actual["z_score"] == pytest.approx((round(f4[i] * n) - .5*n) / (.25*n)**.5)


def test_source_shapes_from_pinned_checkout():
    if not (ROOT / "third_party/Infinity").is_dir():
        pytest.skip("Run scripts/bootstrap.py first")
    cfg = load_config(ROOT / "configs/infinity_2b.yaml")
    report = source_schedule(ROOT, cfg)
    assert report[0]["tokens"] == 1
    assert report[0]["valid_spatial_edges"] == 0
    assert report[-1]["prediction_width"] == 64
    assert {row["evidence"] for row in report} == {"source-derived"}


def test_sampler_capture_restores_hooks_and_rng_result():
    def sampler(x, **kwargs):
        x[..., 0] = -float("inf")
        return x.argmax(-1)[..., None]

    mod = SimpleNamespace(sample_with_top_k_top_p_also_inplace_modifying_logits_=sampler)
    head = lambda: torch.tensor([[[2.0, 1.0]]])
    lfq = SimpleNamespace(indices_to_codes=lambda value, label_type="int_label": value)
    model = SimpleNamespace(get_logits=head)
    with capture(model, mod, lfq) as trace:
        logits = model.get_logits()
        value = mod.sample_with_top_k_top_p_also_inplace_modifying_logits_(logits)
        lfq.indices_to_codes(value, label_type="bit_label")
    assert torch.equal(trace.raw_logits[0], head())
    assert torch.equal(trace.guided_temperature_logits[0], head())
    assert torch.isneginf(trace.filtered_logits[0][0, 0, 0])
    assert torch.equal(trace.codec_bits[0], value)
    assert mod.sample_with_top_k_top_p_also_inplace_modifying_logits_ is sampler
    assert model.get_logits is head

def test_pinned_sampler_filters_two_classes_and_preserves_seed():
    import ast
    source = ROOT / "third_party/Infinity/infinity/models/infinity.py"
    if not source.exists():
        pytest.skip("Run scripts/bootstrap.py first")
    name = "sample_with_top_k_top_p_also_inplace_modifying_logits_"
    node = next(n for n in ast.parse(source.read_text(encoding="utf-8")).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    # Load this standalone function without importing CUDA-only model dependencies.
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    upstream = namespace[name]
    expected = torch.tensor([0, 1])
    logits = torch.tensor([[[4.0, -1.0], [-1.0, 4.0]]])
    unfiltered = logits.clone()
    draws = upstream(logits, top_p=.90, rng=torch.Generator().manual_seed(17))
    assert torch.equal(draws[0, :, 0], expected)
    assert torch.equal(torch.isneginf(logits), torch.tensor([[[False, True], [True, False]]]))
    all_classes = upstream(unfiltered, top_k=900, rng=torch.Generator().manual_seed(17))
    assert all_classes.shape == (1, 2, 1) and torch.isfinite(unfiltered).all()
