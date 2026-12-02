"""Matched substitution of image paths, independent of student training."""
from dataclasses import replace
import math
import random

from .prompts import Example
from .splits import verify_matched


RATIOS = (0, 1, 5, 10, 25, 50, 100)
PILOT_ORDER = (0, 100, 5, 10, 1, 25, 50)


def contaminate(clean: list[Example], marked: list[Example], percent: int, seed: int) -> tuple[list[Example], int]:
    verify_matched(clean, marked)
    if not clean or percent not in RATIOS or any(x.rgb is None for x in (*clean, *marked)):
        raise ValueError("Expected matched RGB paths and a registered contamination ratio")
    count = math.floor(len(clean) * percent / 100 + 0.5)
    order = list(range(len(clean)))
    random.Random(seed).shuffle(order)
    selected = set(order[:count])
    return [replace(x, rgb=marked[i].rgb if i in selected else x.rgb, codes=None)
            for i, x in enumerate(clean)], count
