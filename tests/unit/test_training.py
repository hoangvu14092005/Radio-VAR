from pathlib import Path

import pytest
import torch
from torch import nn

from kmbc.adapters.var import embedding_moments
from kmbc.data.contamination import RATIOS, contaminate
from kmbc.data.prompts import Example
from kmbc.data.splits import validate_splits
from kmbc.training.cycle import straight_through
from kmbc.training.lora import disabled, install_lora
from kmbc.training.losses import normal_bit_loss, preservation
from kmbc.training.trainer_m1 import _gradient_summary, _loss_gradient_report
from kmbc.training.teacher_forcing import unpack_logits


def test_lora_zero_update_disabled_and_gradients():
    model = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 4)).eval()
    x = torch.tensor([[1., 2., 3., 4.]])
    base = model(x).detach()
    adapters = install_lora(model, "0", 2)
    assert torch.equal(model(x), base)
    model(x).sum().backward()
    assert adapters["0"].b.grad.abs().sum() > 0
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 24
    with torch.no_grad():
        adapters["0"].b.fill_(.45)
    assert not torch.equal(model(x), base)
    with disabled(adapters):
        assert torch.equal(model(x), base)
    assert not torch.equal(model(x), base)


def test_preservation_detaches_base_and_bit_cross_entropy_convention():
    base = torch.tensor([[[[2., 1.]]]], requires_grad=True)
    updated = torch.tensor([[[[1., 2.]]]], requires_grad=True)
    loss = preservation([base], [updated])
    loss.backward()
    assert base.grad is None and updated.grad.abs().sum() > 0 and loss > 0
    raw = torch.tensor([[[0., 10., 10., 0.], [0., 10., 10., 0.]]])
    schedule = [(1, 1, 2)]
    binary = unpack_logits(raw, schedule, width=2)[0]
    labels = torch.tensor([[[1, 0], [1, 0]]])
    assert normal_bit_loss(binary, labels, schedule, reweight=True) < .001
    assert normal_bit_loss(binary, 1-labels, schedule) > 9.


def test_gradient_summary_reports_missing_nonfinite_and_zero_tensors():
    measured = _gradient_summary([torch.tensor([3., 4.]), None, torch.zeros(2)])
    assert measured["l2_norm"] == 5.0
    assert measured["none_tensor_count"] == 1
    assert measured["zero_tensor_count"] == 1
    assert measured["nonzero_tensor_count"] == 1
    assert not measured["all_connected"] and measured["finite"] and measured["nonzero"]
    invalid = _gradient_summary([torch.tensor([float("nan")])])
    assert invalid["nonfinite_tensor_count"] == 1
    assert invalid["l2_norm"] is None and not invalid["finite"]


def test_loss_gradient_audit_checks_synthetic_connected_path():
    connected = _gradient_summary([torch.tensor([1.0, 2.0])])
    result = {
        "step": 1, "watermark": 0.4, "mean_score": 1.3, "soft_aggregate_score": 0.8,
        "gradient_norm": 2.0, "gradient_none_parameter_count": 0,
        "gradient_nonzero_parameter_count": 1, "amp_gradients_finite": True,
        "gradient_audit": {"micro_batches": [{
            "expected_connected_logit_scale_ids": [0], "logits_by_scale": {"0": connected},
            "watermark_loss_to_lora": {"all": connected},
        }]},
    }
    report = _loss_gradient_report({"synthetic_fixture": True}, [result], enabled=True)
    assert report["status"] == "PASS"
    disconnected = {**connected, "all_connected": False}
    broken = {**result, "gradient_audit": {"micro_batches": [{
        "expected_connected_logit_scale_ids": [0], "logits_by_scale": {"0": disconnected},
        "watermark_loss_to_lora": {"all": disconnected},
    }]}}
    assert _loss_gradient_report({}, [broken], enabled=True)["status"] == "FAIL"


def test_contamination_preserves_rgb_order_and_discards_teacher_bits():
    clean = [Example(f"x{i}", f"prompt {i}", str(i), i, Path(f"a{i}.png")) for i in range(100)]
    marked = [Example(x.sample_id, x.prompt, x.group, x.seed, Path(f"b{i}.png"), Path("bits.pt"))
              for i, x in enumerate(clean)]
    last = set()
    for ratio in RATIOS:
        mixed, n = contaminate(clean, marked, ratio, 17)
        used = {i for i, x in enumerate(mixed) if x.rgb == marked[i].rgb}
        assert len(used) == n == ratio and last <= used
        assert [x.sample_id for x in mixed] == [x.sample_id for x in clean]
        assert all(x.codes is None for x in mixed)
        last = used
    with pytest.raises(ValueError, match="Overlapping"):
        validate_splits({"train": clean, "validation": marked})


def test_cycle_ste_and_var_categorical_second_moment():
    p = torch.tensor([.2, .8], requires_grad=True)
    target = torch.tensor([0, 1])
    value = straight_through(p, target)
    torch.testing.assert_close(value, target.float())
    value.sum().backward()
    assert torch.equal(p.grad, torch.ones_like(p))
    table = torch.tensor([[-1., -1.], [1., 1.]])
    mean, raw_second = embedding_moments(table=table, probabilities=torch.tensor([[.5, .5]]))
    assert mean.tolist() == [[0., 0.]] and raw_second.tolist() == [[1.]]
