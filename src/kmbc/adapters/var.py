"""Experimental features for categorical VQ embeddings, disabled in main profiles."""
import torch
from torch.nn import functional as F


def embedding_moments(*, table, indices=None, probabilities=None):
    if (indices is None) == (probabilities is None) or table.ndim != 2:
        raise ValueError("Provide one categorical representation and a codebook matrix")
    products = table[:, :-1] * table[:, 1:]
    if indices is not None:
        return F.embedding(indices, table), F.embedding(indices, products)
    if (probabilities.shape[-1] != len(table) or not torch.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not torch.allclose(probabilities.sum(-1), torch.ones_like(probabilities[..., 0]))):
        raise ValueError("Expected probabilities across the VQ dictionary")
    return probabilities @ table, probabilities @ products


def embedding_features(mean, second, previous=None):
    if mean.ndim != 4 or second.shape[:-1] != mean.shape[:-1]:
        raise ValueError("Use spatial codebook grids [batch, height, width, embedding]")
    result = {"mean": mean.mean((1, 2)), "within": second.mean((1, 2))}
    if mean.shape[2] > 1:
        result["horizontal"] = F.cosine_similarity(mean[:, :, 1:], mean[:, :, :-1], dim=-1).mean((1, 2))
    if mean.shape[1] > 1:
        result["vertical"] = F.cosine_similarity(mean[:, 1:], mean[:, :-1], dim=-1).mean((1, 2))
    if previous is not None:
        if previous.shape[0] != mean.shape[0] or previous.shape[-1] != mean.shape[-1]:
            raise ValueError("Incompatible neighboring embedding grid")
        aligned = F.interpolate(previous.movedim(-1, 1), size=mean.shape[1:3], mode="nearest").movedim(1, -1)
        result["cross_scale"] = F.cosine_similarity(aligned, mean, dim=-1).mean((1, 2))
    return result


def from_var_tokenizer(vae, rgb, schedule):
    indices = vae.img_to_idxBl(rgb, schedule)
    table = vae.quantize.embedding.weight.detach()
    result, previous = [], None
    for code, size in zip(indices, schedule, strict=True):
        h, w = (size, size) if isinstance(size, int) else size
        mean, second = embedding_moments(table=table, indices=code.reshape(len(code), h, w))
        result.append(embedding_features(mean, second, previous))
        previous = mean
    return result
