import numpy as np

from .key_manager import uniform


def projection(key: bytes, scale: int, width: int, projected: int | None = None):
    if width < 1 or projected is not None and not 1 <= projected <= width:
        raise ValueError("Projected dimension must be at most the number of valid dimensions")
    if projected is None:
        direction = np.where(uniform(key, f"reader/A/{scale}", width) < 0.5, -1, 1)
        return None, direction / np.sqrt(width)
    matrix = uniform(key, f"reader/B/{scale}/matrix", width * projected).reshape(width, projected)
    q, r = np.linalg.qr(2 * matrix - 1, mode="reduced")
    rows = (q * np.where(np.diag(r) < 0, -1, 1)).T
    direction = np.where(uniform(key, f"reader/B/{scale}/direction", projected) < 0.5, -1, 1)
    return rows, direction / np.sqrt(projected)
