"""Student supervision depends on RGB images and captions only."""
from PIL import Image

from .losses import normal_bit_loss
from .teacher_forcing import predict, prepare, unpack_logits


def normal_objective(runtime, example, *, prefix):
    if example.rgb is None:
        raise ValueError("Student data must provide an RGB image path")
    with Image.open(example.rgb) as image:
        context, labels, _ = prepare(runtime, image, mode=prefix)
    logits = predict(runtime, runtime.text(example.prompt), context, guided=False)
    classes = unpack_logits(logits, runtime.schedule, labels.shape[-1])
    import torch
    return normal_bit_loss(torch.cat(classes, dim=1), labels, runtime.schedule, reweight=True)
