from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter


TRANSFORMS = ("jpeg", "resize", "crop", "blur", "noise")


def transformed(image, condition, seed: int):
    image = image.convert("RGB")
    w, h = image.size
    resize = Image.Resampling.BICUBIC
    if condition == "jpeg":
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=75)
        buffer.seek(0)
        with Image.open(buffer) as output:
            return output.convert("RGB")
    if condition == "resize":
        return image.resize((max(1, w // 2), max(1, h // 2)), resize).resize((w, h), resize)
    if condition == "crop":
        x, y = int(w * .1), int(h * .1)
        return image.crop((x, y, w - x, h - y)).resize((w, h), resize)
    if condition == "blur":
        return image.filter(ImageFilter.GaussianBlur(1.0))
    if condition == "noise":
        array = np.asarray(image, dtype=float)
        noise = np.random.default_rng(seed).normal(0, 5, array.shape)
        return Image.fromarray(np.clip(array + noise, 0, 255).astype(np.uint8))
    raise ValueError(f"Unknown robustness transform: {condition}")
