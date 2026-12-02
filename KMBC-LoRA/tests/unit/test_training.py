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
