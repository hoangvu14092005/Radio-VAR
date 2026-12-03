"""Enforce group and normalized prompt isolation between experiment roles."""
from collections.abc import Mapping

from .prompts import Example, canonical_prompt


def validate_splits(splits: Mapping[str, list[Example]]) -> None:
    groups, prompts = {}, {}
    for split, rows in splits.items():
        for x in rows:
            for val, owners, name in ((x.group, groups, "group"), (canonical_prompt(x.prompt), prompts, "prompt")):
                if val in owners and owners[val] != split:
                    raise ValueError(f"Overlapping {name} in {split} and {owners[val]}")
                owners[val] = split


def verify_matched(clean: list[Example], marked: list[Example]) -> None:
    if [(x.sample_id, x.group, x.prompt, x.seed) for x in clean] != [
        (x.sample_id, x.group, x.prompt, x.seed) for x in marked
    ]:
        raise ValueError("Comparison arms must match ordered ID, group, prompt and seed")
