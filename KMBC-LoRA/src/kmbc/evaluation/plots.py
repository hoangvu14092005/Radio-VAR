"""Non-interactive research plots for recorded numeric observations."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def detection_figures(output: Path, curve, clean, marked, threshold):
    output.mkdir(parents=True, exist_ok=True)
    for filename, values, ylabel in (
        ("roc.png", curve["tpr"], "True positive rate"), ("det.png", curve["miss_rate"], "Miss rate"),
    ):
        fig, ax = plt.subplots()
        ax.plot(curve["fpr"], values)
        ax.set(xlabel="False positive rate", ylabel=ylabel, xlim=(0, 1), ylim=(0, 1))
        fig.tight_layout()
        fig.savefig(output / filename, dpi=140)
        plt.close(fig)
    fig, ax = plt.subplots()
    ax.hist(clean, alpha=.5, label="Clean")
    ax.hist(marked, alpha=.5, label="Marked")
    ax.axvline(threshold, color="black", linestyle="--", label="Fixed threshold")
    ax.set(xlabel="Score", ylabel="Images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "scores.png", dpi=140)
    plt.close(fig)


def bridge_figure(output: Path, hard, predicted):
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    ax.scatter(hard, predicted, s=12, alpha=.55)
    lo, hi = min(min(hard), min(predicted)), max(max(hard), max(predicted))
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="grey")
    ax.set(xlabel="Measured hard RGB score", ylabel="Predicted hard score")
    fig.tight_layout()
    fig.savefig(output / "bridge_validation.png", dpi=140)
    plt.close(fig)


def signal_figures(output: Path, rows, per_scale):
    output.mkdir(parents=True, exist_ok=True)
    if rows:
        fig, ax = plt.subplots()
        for i, (stage, info) in enumerate(rows.items()):
            ax.scatter(i, info["shift"], color="#24658a")
            if info["ci95"]:
                ax.vlines(i, *info["ci95"], color="#24658a")
        ax.axhline(0, color="grey", linewidth=1)
        ax.set(xticks=range(len(rows)), xticklabels=list(rows), ylabel="Marked − clean mean score")
        fig.tight_layout()
        fig.savefig(output / "signal_transfer.png", dpi=140)
        plt.close(fig)
    if per_scale:
        fig, ax = plt.subplots()
        stages = list(per_scale)
        values = np.asarray([per_scale[key] for key in stages])
        limit = max(float(np.abs(values).max()), 1e-9)
        picture = ax.imshow(values, aspect="auto", cmap="coolwarm", vmin=-limit, vmax=limit)
        ax.set(yticks=range(len(stages)), yticklabels=stages, xlabel="Reader scale position")
        fig.colorbar(picture, ax=ax, label="Mean score displacement")
        fig.tight_layout()
        fig.savefig(output / "signal_transfer_by_scale.png", dpi=140)
        plt.close(fig)
