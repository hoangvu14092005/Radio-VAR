"""Deterministic CPU feasibility run with an explicitly synthetic, factorized toy model."""
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from kmbc.data.contamination import contaminate
from kmbc.data.prompts import Example
from kmbc.features.feature_bank import FeatureBank
from kmbc.reader.bridge import fit_affine
from kmbc.reader.hard_reader import fit_reader
from kmbc.reader.serialization import load_reader, save_reader
from kmbc.reader.soft_reader import bit_probability
from kmbc.reader.threshold import calibrate
from kmbc.training.lora import install_lora
from kmbc.training.losses import preservation, watermark_loss
from kmbc.utils.logging import write_json
from kmbc.utils.reproducibility import seed_all
from .bridge_validation import bridge_metrics
from .detection import detection


def factorized_counterexample(seed: int, count: int = 10000):
    generator = torch.Generator().manual_seed(seed)
    first = torch.randint(0, 2, (count,), generator=generator)
    teacher = torch.stack((first, first), dim=-1).float()
    marginal = teacher.mean(dim=0)
    student = torch.rand(count, 2, generator=generator) < marginal
    pair = lambda x: float((x[:, 0] == x[:, 1]).float().mean())
    return {"n": count, "teacher_bit_means": marginal.tolist(),
            "student_bit_means": student.float().mean(0).tolist(),
            "teacher_match_fraction": pair(teacher), "factorized_student_match_fraction": pair(student)}


def smoke(cfg, output: Path) -> dict:
    seed_all(cfg.seed)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(cfg.seed)
    key = b"test-only public key for KMBC CPU smoke"
    bank = FeatureBank(("F0", "F3", "F4"))
    shape = (2, 3, 4)
    hard = torch.randint(0, 2, (256, *shape), generator=generator)
    hard2 = torch.randint(0, 2, (256, *shape), generator=generator)
    hard_features = bank.extract([hard])
    assert torch.equal(hard_features[0].values, bank.extract([hard], soft=True)[0].values)
    reader = fit_reader(hard_features, key, "synthetic-v1", projected=3)
    target_path = output / "toy-reader.private.json"
    save_reader(target_path, reader)
    readout = load_reader(target_path)
    assert torch.equal(reader.score(hard_features), readout.score(hard_features))
    assert torch.allclose(reader.scales[0].rows @ reader.scales[0].rows.T,
                          torch.eye(3, dtype=torch.float64), atol=1e-12)
    old = reader.score(hard_features).numpy()
    calibration_scores = reader.score(bank.extract([hard2])).numpy()
    threshold = calibrate(calibration_scores).require()
    threshold_small = calibrate(calibration_scores[:32]).value
    assert threshold_small is None
    p = torch.tensor([.15, .67, .8, .32]).view(1, 1, 1, 4)
    analytic = bank.extract([p], soft=True)[0].values[0]
    draws = torch.rand((30000, 1, 1, 4), generator=generator) < p
    empirical = bank.extract([draws])[0].values.mean(0)
    mc_error = float((empirical - analytic).abs().max())
    assert mc_error < .03
    train = nn.Sequential(nn.Linear(4, 8), nn.Unflatten(-1, (4, 2)))
    x = torch.randn((64, *shape[:2], 4), generator=generator)
    base = train(x).detach()
    fitp = bit_probability(base)
    soft_reader = fit_reader(bank.extract([fitp], soft=True), key, "synthetic-v1", branch="soft", reference=reader)
    lora = install_lora(train, "0", 2)
    assert torch.equal(train(x), base)
    score = lambda y: soft_reader.score(bank.extract([bit_probability(y)], soft=True))
    initial = float(score(base).mean())
    opt = torch.optim.AdamW(train.parameters(), lr=.03)
    gradient_norm = None
    for _ in range(12):
        opt.zero_grad()
        updated = train(x)
        objective = watermark_loss(score(updated), threshold, 1.) + .1 * preservation([base], [updated])
        objective.backward()
        gradient_norm = float(torch.linalg.vector_norm(lora["0"].b.grad))
        assert np.isfinite(gradient_norm) and gradient_norm > 0
        opt.step()
    final = float(score(train(x)).mean().detach())
    assert final > initial
    bridge = fit_affine(np.arange(20), 2 * np.arange(20) + .5)
    check = np.arange(20, 40)
    validation = bridge_metrics(bridge.predict(check), 2 * check + .5, clean_std=10, tail_threshold=65)
    clean = [Example(str(i), f"prompt {i}", str(i), i, Path(f"clean/{i}.png")) for i in range(100)]
    marked = [Example(str(i), f"prompt {i}", str(i), i, Path(f"marked/{i}.png"), Path("teacher.pt"))
              for i in range(100)]
    mixed, count = contaminate(clean, marked, 5, cfg.seed)
    assert count == 5 and all(x.codes is None for x in mixed)
    result = {
        "status": "PASS", "scope": "synthetic CPU only", "seed": cfg.seed,
        "threshold_calibration_n": len(calibration_scores), "tiny_calibration_value": threshold_small,
        "toy_detection": detection(old, old + 1, threshold), "conditional_monte_carlo_max_error": mc_error,
        "lora_toy_initial_soft_score": initial, "lora_toy_final_soft_score": final,
        "lora_toy_last_gradient_norm": gradient_norm, "known_affine_recovery": asdict(bridge),
        "known_affine_validation": validation, "contaminated_samples_5pct_out_of_100": count,
        "factorized_counterexample": factorized_counterexample(cfg.seed),
    }
    plot_counterexample(output / "figures" / "factorized_counterexample.png", result["factorized_counterexample"])
    write_json(output / "synthetic_smoke.json", result)
    return result



def plot_counterexample(path: Path, measured: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    x = np.arange(3)
    for j, model in enumerate(("teacher", "student")):
        joint = "teacher_match_fraction" if model == "teacher" else "factorized_student_match_fraction"
        values = [*measured[f"{model}_bit_means"], measured[joint]]
        ax.bar(x + (j - .5) * .36, values, .36,
               label=("Correlated teacher" if j == 0 else "Independent toy student"))
    ax.set(xticks=x, xticklabels=["P(bit 1 = 1)", "P(bit 2 = 1)", "P(bits match)"],
           ylim=(0, 1.08), ylabel="Observed fraction",
           title=f"Synthetic factorized-head experiment · {measured['n']:,} pairs")
    ax.legend(loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
