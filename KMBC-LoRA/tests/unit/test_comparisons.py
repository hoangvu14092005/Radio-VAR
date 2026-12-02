import json

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from kmbc.evaluation.matched import image_quality
from kmbc.evaluation.student_provenance import student_provenance
from kmbc.training.lora import disabled, install_lora


def test_direct_weight_access_preserves_lora_gradient():
    model = nn.Sequential(nn.Linear(4, 7, bias=False))
    x = torch.randn(2, 4)
    bias = torch.arange(7.).float()
    baseline = F.linear(x, model[0].weight, bias)
    adapter = install_lora(model, "0", 2)
    assert torch.equal(F.linear(x, model[0].weight, bias), baseline)
    F.linear(x, model[0].weight, bias).square().mean().backward()
    assert torch.linalg.vector_norm(adapter["0"].b.grad) > 0
    with torch.no_grad():
        adapter["0"].b.add_(.1)
    with disabled(adapter):
        assert torch.equal(F.linear(x, model[0].weight, bias), baseline)
    assert not torch.equal(F.linear(x, model[0].weight, bias), baseline)


def test_quality_vectors_are_aligned(tmp_path):
    rng = np.random.default_rng(4)
    a = rng.normal(size=(8, 3))
    path = tmp_path / "quality.npz"
    np.savez(path, inception_clean=a, inception_marked=a, inception_reference=a,
             clip_clean=np.ones(8), clip_marked=np.ones(8),
             image_ids=[str(i) for i in range(8)], extractor_id="test-only")
    result = image_quality(path, seed=5)
    assert result["fid_clean"] == pytest.approx(0, abs=1e-10)
    assert result["kid_increase"] == 0 and result["clip_marked"] == 1
    assert result["lpips"] is None


def test_student_evaluation_uses_checkpoint_metadata(tmp_path):
    from kmbc.data.prompts import Example
    image = tmp_path / "eval.png"
    image.write_bytes(b"student-provenance-test-only")
    sample = Example("one", "a new prompt", "eval", 1, image)
    paths = []
    for ratio in (0, 100):
        root = tmp_path / str(ratio)
        root.mkdir()
        paths.append(root / "samples.jsonl")
        save = {"codec_id": "toy", "sampling": {}, "weights": {
            "signature": {"dataset": [["initial", "train prompt", "train", 1, "file.png", "aa"]],
                          "identity": {"contamination_pct": ratio}, "seed": 5, "kind": "M2-LoRA-pilot"},
            "step": 10, "checkpoint_hash": str(ratio),
        }}
        (root / "generation.json").write_text(json.dumps(save))
    result = student_provenance(*paths, [sample], [sample], [5])
    assert result["training_seed"] == 5 and result["contamination_pct"] == 100
    with pytest.raises(ValueError, match="seed"):
        student_provenance(*paths, [sample], [sample], [17])
