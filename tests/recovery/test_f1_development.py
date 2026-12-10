import numpy as np
import pytest
import torch
from PIL import Image
from kmbc.features.feature_bank import FeatureBank
from kmbc.reader.hard_reader import fit_reader
from radio_var.f1_development import (
    CONDITIONS,
    SCALES,
    bridge,
    evaluate,
    fit,
    transform,
    values,
)


def test_dev_fit_evaluate_and_join():
    rng = np.random.default_rng(91)

    def records(n):
        rows = []
        for _ in range(n):
            row = {}
            for c in CONDITIONS:
                clean = rng.normal(size=4)
                row[c] = {"clean": clean, "marked": clean + 2, "wrong": clean}
            rows.append(row)
        return rows

    model = fit(records(24))
    cal, dev = records(200), records(48)
    result = evaluate(cal, dev, model["weights"], model["bias"])
    assert set(result) == set(CONDITIONS)
    assert all(x["tp"] >= x["fp"] and x["n"] == 48 for x in result.values())
    with pytest.raises(ValueError):
        evaluate(cal[:5], dev, model["weights"], model["bias"])
    pairs = [
        {f"{branch}_s{s}": i * s for branch in ("Soft", "Hard") for s in SCALES}
        for i in range(100)
    ]
    assert bridge(pairs, model["weights"])["ridge"]["pearson"] == pytest.approx(1)


def test_scale_export_and_transforms():
    generator = torch.Generator().manual_seed(42)
    bits = [torch.randint(2, (8, 3, 3, 8), generator=generator) for _ in range(13)]
    features = FeatureBank(("F1",)).extract(bits)
    reader = fit_reader(features, b"public-fixture", "fixture", indices=list(SCALES))
    torch.testing.assert_close(values(reader, features).mean(1), reader.score(features))
    image = Image.fromarray(np.arange(20 * 20 * 3, dtype=np.uint8).reshape(20, 20, 3))
    for c in CONDITIONS:
        assert transform(image, c, 123).size == image.size
    assert (
        transform(image, "crop20", 0).tobytes()
        != transform(image, "crop30", 0).tobytes()
    )


def test_two_machine_workflow_through_cli(tmp_path, monkeypatch):
    """Synthetic runner covers handoff, locked thresholds and checkpoint reuse."""
    import json
    import sys
    from types import SimpleNamespace
    from pathlib import Path
    from radio_var import f1_development as job

    spec = {"config": str(Path("configs/f1_development.yaml").resolve())}
    roles = {
        "fit_reader": 8,
        "cal_clean": 200,
        "eval_dev": 8,
        "eval_clip": 50,
        "parity": 5,
        "bridge_dev": 100,
        "heldout_metadata": 1,
        "smoke_train": 16,
    }
    for role, n in roles.items():
        path = tmp_path / (role + ".jsonl")
        path.write_text(
            "\n".join(
                json.dumps(
                    dict(
                        id=f"{role}_{i}",
                        group=f"{role}_{i}",
                        prompt=f"{role} {i}",
                        seed=i,
                    )
                )
                for i in range(n)
            )
        )
        spec[role] = path.name
    for key in ("reader", "wrong_reader"):
        path = tmp_path / (key + ".json")
        path.write_text(
            json.dumps({"roles": {}, "hard_hash": key, "soft": "soft.json"})
        )
        spec[key] = path.name
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec))
    bank = FeatureBank(("F1",))

    def get_reader(runtime, path, cfg):
        direction = 1 if path.name == "reader.json" else -1
        return (
            {},
            bank,
            SimpleNamespace(
                codec_id="fixture",
                scales=[
                    SimpleNamespace(index=s, effective=torch.tensor([direction]))
                    for s in SCALES
                ],
            ),
        )

    monkeypatch.setattr(job, "guarded_real", lambda cfg: object())
    monkeypatch.setattr(job, "manifest_reader", get_reader)
    monkeypatch.setattr(job, "validate_reader_sampling", lambda *a: None)
    monkeypatch.setattr(
        job, "load_reader", lambda p: SimpleNamespace(codec_id="fixture", branch="soft")
    )
    completed = []

    def collect(runtime, bank, hard, soft, other, row, role, clip, preview=None):
        completed.append(row.sample_id)
        if role == "parity":
            return {"passed": True}
        if role == "bridge_dev":
            return {f"{b}_s{s}": row.seed * s for b in ("Soft", "Hard") for s in SCALES}
        v = np.random.default_rng(row.seed).normal(size=4)
        return {
            c: {"clean": v.tolist(), "marked": (v + 2).tolist(), "wrong": v.tolist()}
            for c in CONDITIONS
        }

    monkeypatch.setattr(job, "collect", collect)

    def run(stage):
        monkeypatch.setattr(
            sys,
            "argv",
            ["f1_development", stage, str(spec_path), str(tmp_path / "out")],
        )
        job.main()

    for stage in (
        "preflight",
        "parity",
        "bridge_dev",
        "fit_reader",
        "cal_clean",
        "eval_dev",
        "score",
        "join",
    ):
        run(stage)
    n = len(completed)
    run("bridge_dev")
    assert len(completed) == n
    (out,) = (tmp_path / "out").iterdir()
    assert len(json.loads((out / "bridge_cases.private.json").read_text())) == 100
    assert json.loads((out / "score.json").read_text())["ridge"]["crop"]["n"] == 8
    weights = out / "weights.json"
    weights.write_text(weights.read_text() + " ")
    with pytest.raises(ValueError, match="changed after calibration"):
        run("score")
