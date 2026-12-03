"""Scale-aligned agreement and per-dimension statistics."""
import numpy as np

from .statistics import correlations


def spatial_edges(h: int, w: int) -> int:
    return h * (w - 1) + (h - 1) * w


def bit_agreement(original, reencoded):
    if len(original) != len(reencoded):
        raise ValueError("Codec scale counts differ")
    output = []
    for i, (a, b) in enumerate(zip(original, reencoded)):
        if a.shape != b.shape or a.ndim != 4:
            raise ValueError(f"Codec shapes differ at scale {i}")
        same = (a == b).float()
        per_image = same.flatten(1).mean(1)
        output.append({"scale": i, "n": len(a), "agreement": float(per_image.mean()),
                       "hamming_fraction": float((1 - per_image).mean()),
                       "agreement_per_channel": same.mean((0, 1, 2)).tolist(),
                       "valid_spatial_edges": spatial_edges(*a.shape[1:3])})
    return output


def feature_retention(original, reencoded):
    if len(original) != len(reencoded):
        raise ValueError("Feature scale counts differ")
    output = []
    for i, (a, b) in enumerate(zip(original, reencoded)):
        if a.names != b.names or a.values.shape != b.values.shape or len(a.values) < 2:
            raise ValueError(f"Feature retention needs matched samples and schema at scale {i}")
        for dim, name in enumerate(a.names):
            x, y = a.values[:, dim].detach().cpu().numpy(), b.values[:, dim].detach().cpu().numpy()
            output.append({"scale": i, "feature": name, "n": len(x),
                           "variance": float(np.var(x, ddof=1)), "rgb_variance": float(np.var(y, ddof=1)),
                           "rmse": float(np.sqrt(np.mean((x - y)**2))), **correlations(x, y)})
    return output
