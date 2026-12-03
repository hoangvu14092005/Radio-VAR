"""Explicit prompt and independent group metadata."""
from dataclasses import dataclass
import json
from pathlib import Path
import re
import unicodedata


@dataclass(frozen=True)
class Example:
    sample_id: str
    prompt: str
    group: str
    seed: int
    rgb: Path | None = None
    codes: Path | None = None


def canonical_prompt(prompt: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())


def load_examples(path: Path) -> list[Example]:
    result = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        x = json.loads(line)
        sample_id, prompt, group, seed = (x[k] for k in ("id", "prompt", "group", "seed"))
        if (not isinstance(sample_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", sample_id)
            or not isinstance(prompt, str) or not prompt.strip() or not isinstance(group, str) or not group.strip()
            or type(seed) is not int or not 0 <= seed < 2**63):
            raise ValueError(f"Invalid sample ID, prompt, group, or seed in {path}")
        rgb = path.parent / x["rgb"] if x.get("rgb") else None
        codes = path.parent / x["codes"] if x.get("codes") else None
        result.append(Example(sample_id, prompt, group, seed, rgb, codes))
    if not result or len({x.sample_id.casefold() for x in result}) != len(result):
        raise ValueError(f"Expected nonempty, unique sample IDs in {path}")
    return result
