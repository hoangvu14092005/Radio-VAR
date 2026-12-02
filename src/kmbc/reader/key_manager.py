"""RFC 5869 extract/expand and domain-separated pseudorandom bytes."""
import hashlib
import hmac
from pathlib import Path

import numpy as np


def load_key(path: Path) -> bytes:
    secret = path.read_bytes()
    if len(secret) < 32:
        raise ValueError("A key file must contain at least 32 raw bytes")
    return secret


def hkdf(secret: bytes, context: bytes, length: int = 32, *, salt: bytes = b"kmbc-lora/v3") -> bytes:
    if not 0 < length <= 255 * 32:
        raise ValueError("Invalid HKDF output length")
    key = hmac.digest(salt, secret, "sha256")
    out = bytearray()
    last = b""
    for i in range(1, (length + 31) // 32 + 1):
        last = hmac.digest(key, last + context + bytes([i]), "sha256")
        out.extend(last)
    return bytes(out[:length])


def keyed_order(secret: bytes, width: int) -> tuple[int, ...]:
    key = hkdf(secret, b"features/intra-pairing")
    return tuple(sorted(range(width), key=lambda i: hmac.digest(key, i.to_bytes(8, "big"), "sha256")))


def uniform(secret: bytes, context: str, count: int) -> np.ndarray:
    key = hkdf(secret, context.encode())
    raw = hashlib.shake_256(key).digest(8 * count)
    words = np.frombuffer(raw, dtype=">u8") >> 11
    return (words.astype(np.float64) + 0.5) / (1 << 53)
