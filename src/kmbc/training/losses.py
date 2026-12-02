import torch
from torch.nn import functional as F


def watermark_loss(score, target: float, temperature: float):
    return F.softplus((target - score.float()) / temperature).mean()


def preservation(base_scales, current_scales):
    if len(base_scales) != len(current_scales) or not base_scales:
        raise ValueError("KL requires matched base and adapter scales")
    losses = []
    for base, current in zip(base_scales, current_scales):
        if base.shape != current.shape or current.shape[-1] != 2:
            raise ValueError("KL requires matching two-logit tensors")
        old = base.detach().float().log_softmax(-1)
        new = current.float().log_softmax(-1)
        losses.append((old.exp() * (old - new)).sum(-1).mean())
    return torch.stack(losses).mean()


def normal_bit_loss(logits, target, schedule, *, reweight: bool = False):
    if logits.shape[:-1] != target.shape or logits.shape[-1] != 2:
        raise ValueError("Bit logits and RGB-derived labels do not align")
    values = F.cross_entropy(logits.float().reshape(-1, 2), target.long().reshape(-1),
                             reduction="none").reshape_as(target).mean(-1)
    if not reweight:
        return values.mean()
    sizes = [t * h * w for t, h, w in schedule]
    counts = values.new_tensor([size ** -0.5 for size in sizes])
    weights = counts.repeat_interleave(torch.tensor(sizes, device=values.device))
    return (values * (weights / weights.sum())).sum(-1).mean()
