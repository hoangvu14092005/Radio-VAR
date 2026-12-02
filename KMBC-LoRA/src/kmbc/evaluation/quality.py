"""FID and KID on precomputed Inception vectors, plus optional model-backed metrics."""
import numpy as np


def _features(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or min(len(a), len(b)) < 2
        or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Expected two finite feature banks with at least two examples each")
    return a, b


def fid(a, b):
    a, b = _features(a, b)
    x = (a - a.mean(0)) / np.sqrt(len(a) - 1)
    y = (b - b.mean(0)) / np.sqrt(len(b) - 1)
    if min(len(a), len(b)) <= a.shape[1]:
        trace_root = np.linalg.svd(x @ y.T, compute_uv=False).sum()
    else:
        cov_a, cov_b = x.T @ x, y.T @ y
        eig, vectors = np.linalg.eigh(cov_a)
        square_root = (vectors * np.sqrt(np.maximum(eig, 0))) @ vectors.T
        trace_root = np.sqrt(np.maximum(np.linalg.eigvalsh(square_root @ cov_b @ square_root), 0)).sum()
    return float(max(0, np.sum((a.mean(0) - b.mean(0))**2) + np.sum(x*x) + np.sum(y*y) - 2 * trace_root))


def kid(a, b, *, seed=42, subset=100, repeats=20):
    a, b = _features(a, b)
    n = min(len(a), len(b), subset)
    if n < 2 or repeats < 1:
        raise ValueError("KID subset and repeats are too small")
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(repeats):
        x, y = a[rng.choice(len(a), n, replace=False)], b[rng.choice(len(b), n, replace=False)]
        xx, yy, xy = ([(1 + z @ w.T / a.shape[1])**3 for z, w in ((x, x), (y, y), (x, y))])
        within = (xx.sum() - np.trace(xx) + yy.sum() - np.trace(yy)) / (n * (n - 1))
        estimates.append(within - 2 * xy.mean())
    return {"kid": float(np.mean(estimates)), "subset_sd": float(np.std(estimates)), "subset": n, "repeats": repeats}


def clip_alignment(model, preprocess, tokenize, images, prompts, device):
    import torch
    from torch.nn.functional import normalize
    if len(images) != len(prompts) or not images:
        raise ValueError("CLIP requires images paired with prompts")
    with torch.inference_mode():
        a = normalize(model.encode_image(torch.stack([preprocess(img) for img in images]).to(device)).float())
        b = normalize(model.encode_text(tokenize(prompts).to(device)).float())
        return (a * b).sum(-1).cpu().tolist()


def lpips_pairs(model, clean, marked):
    import torch
    if clean.shape != marked.shape or clean.ndim != 4:
        raise ValueError("LPIPS requires aligned [batch, RGB, height, width] pairs in [-1,1]")
    with torch.inference_mode():
        return model(clean, marked).flatten().cpu().tolist()
