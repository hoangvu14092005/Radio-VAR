"""Disjoint prompt split builders (`imagenet1k` for VAR & `coco_disjoint` for SD2.1/SANA/Janus) + GPU sharding."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from radio_var.common import read_json, require


def normalize_prompt(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def shard_indices(total: int, num_shards: int = 1, shard_id: int = 0) -> list[int]:
    """Contiguous deterministic sharding so multiple Colab L4 instances never collide."""
    require(int(total) >= 0, f"Invalid total={total}")
    require(int(num_shards) >= 1 and 0 <= int(shard_id) < int(num_shards), f"Invalid shard {shard_id}/{num_shards}")
    base, rem = divmod(int(total), int(num_shards))
    start = int(shard_id) * base + min(int(shard_id), rem)
    end = start + base + (1 if int(shard_id) < rem else 0)
    return list(range(start, end))


def verify_zero_overlap(
    candidate_splits: dict[str, Sequence[dict[str, Any]]],
    forbidden_prompts: Iterable[str] = (),
) -> None:
    """Assert zero prompt overlap against M1 splits (`Train256 / Cal600 / Dev16 / Eval100`) and across M2 splits."""
    forb = {normalize_prompt(p) for p in forbidden_prompts if str(p).strip()}
    seen_by_split: dict[str, set[str]] = {}
    for split_name, rows in candidate_splits.items():
        cur = set()
        for row in rows:
            txt = normalize_prompt(row.get("text", row.get("prompt", "")))
            require(bool(txt), f"Empty prompt in M2 split '{split_name}'")
            require(txt not in forb, f"Prompt in M2 '{split_name}' overlaps M1 forbidden prompts: {txt[:60]}")
            cur.add(txt)
        for prev_split, prev_set in seen_by_split.items():
            overlap = cur & prev_set
            require(not overlap, f"M2 splits '{prev_split}' and '{split_name}' share {len(overlap)} prompts")
        seen_by_split[split_name] = cur


def load_imagenet1k_categories(custom_categories_json: str | Path | None = None) -> list[str]:
    """Load the official 1,000 ImageNet-1K class names (`torchvision` metadata or JSON list)."""
    if custom_categories_json is not None and Path(custom_categories_json).is_file():
        cats = read_json(custom_categories_json)
        require(isinstance(cats, list) and len(cats) == 1000, "custom_categories_json must be a 1000-element list")
        return [str(c) for c in cats]
    try:
        from torchvision.models import ResNet50_Weights

        cats = list(ResNet50_Weights.IMAGENET1K_V1.meta["categories"])
        if len(cats) == 1000:
            return [str(c) for c in cats]
    except Exception:
        pass
    raise RuntimeError(
        "Could not load ImageNet-1K class names from torchvision. Install torchvision or pass custom_categories_json."
    )


def build_imagenet1k_splits(
    train_per_class: int = 1,
    val_count: int = 128,
    test_per_class: int = 1,
    train_seed_base: int = 300000,
    val_seed_base: int = 450000,
    test_seed_base: int = 500000,
    categories: Sequence[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build deterministic ImageNet-1K class-conditional splits (`train=1000` matches BitMark Table 17 1:1)."""
    cats = list(categories) if categories is not None else load_imagenet1k_categories()
    require(len(cats) == 1000, f"Expected 1000 ImageNet categories, got {len(cats)}")

    templates = (
        "A realistic photo of a {name}.",
        "A clear natural photograph of a {name}.",
        "A high quality photo showing a {name}.",
        "A close-up natural view of a {name}.",
        "An outdoor or indoor photo of a {name}.",
    )

    train_rows: list[dict[str, Any]] = []
    idx = 0
    for rep in range(int(train_per_class)):
        tmpl = templates[rep % len(templates)]
        for cid, cname in enumerate(cats):
            train_rows.append(
                {
                    "index": idx,
                    "class_id": int(cid),
                    "class_name": cname,
                    "text": tmpl.format(name=cname),
                    "seed": int(train_seed_base + idx),
                }
            )
            idx += 1

    val_rows: list[dict[str, Any]] = []
    step_c = max(1000 // max(int(val_count), 1), 1)
    for vi in range(int(val_count)):
        cid = (vi * step_c) % 1000
        cname = cats[cid]
        val_rows.append(
            {
                "index": vi,
                "class_id": int(cid),
                "class_name": cname,
                "text": f"A detailed photograph of a {cname}.",
                "seed": int(val_seed_base + vi),
            }
        )

    test_rows: list[dict[str, Any]] = []
    t_idx = 0
    for rep in range(int(test_per_class)):
        for cid, cname in enumerate(cats):
            test_rows.append(
                {
                    "index": t_idx,
                    "class_id": int(cid),
                    "class_name": cname,
                    "text": f"A natural photo of a {cname}." if rep == 0 else f"A crisp photo of a {cname} ({rep}).",
                    "seed": int(test_seed_base + t_idx),
                }
            )
            t_idx += 1

    return {"train": train_rows, "validation": val_rows, "test": test_rows}


def build_or_load_coco_disjoint(
    coco_disjoint_json: str | Path | None = None,
    candidate_jsonl_paths: Sequence[str | Path] = (),
    forbidden_prompts: Iterable[str] = (),
    train_n: int = 5000,
    val_n: int = 128,
    test_n: int = 1000,
    train_seed_base: int = 300000,
    val_seed_base: int = 450000,
    test_seed_base: int = 500000,
) -> dict[str, list[dict[str, Any]]]:
    """Load `Malicious_quantization` `coco_disjoint.json` directly or slice a zero-overlap COCO caption pool."""
    forb = {normalize_prompt(p) for p in forbidden_prompts if str(p).strip()}

    if coco_disjoint_json is not None and Path(coco_disjoint_json).is_file():
        raw = read_json(coco_disjoint_json)
        out: dict[str, list[dict[str, Any]]] = {}
        limits = {"train": int(train_n), "validation": int(val_n), "test": int(test_n)}
        seed_bases = {"train": train_seed_base, "validation": val_seed_base, "test": test_seed_base}
        for sp, lim in limits.items():
            src_rows = [r for r in raw[sp] if normalize_prompt(r.get("text", r.get("prompt", ""))) not in forb]
            require(len(src_rows) >= lim, f"coco_disjoint[{sp}] has {len(src_rows)} non-forbidden prompts < {lim}")
            out[sp] = [
                {
                    "index": i,
                    "text": str(r.get("text", r.get("prompt", ""))).strip(),
                    "seed": int(r.get("seed", seed_bases[sp] + i)),
                }
                for i, r in enumerate(src_rows[:lim])
            ]
        verify_zero_overlap(out, forb)
        return out

    pool: list[str] = []
    seen = set(forb)
    for jp in candidate_jsonl_paths:
        p = Path(jp)
        if not p.is_file():
            continue
        if p.suffix == ".json":
            data = read_json(p)
            records = data.get("annotations", data) if isinstance(data, dict) else data
            for obj in records:
                txt = str(obj.get("caption", obj.get("prompt", obj.get("text", "")))).strip()
                nt = normalize_prompt(txt)
                if nt and nt not in seen:
                    seen.add(nt)
                    pool.append(txt)
        else:
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                txt = str(obj.get("prompt", obj.get("caption", obj.get("text", "")))).strip()
                nt = normalize_prompt(txt)
                if nt and nt not in seen:
                    seen.add(nt)
                    pool.append(txt)

    needed = int(train_n) + int(val_n) + int(test_n)
    require(len(pool) >= needed, f"Found only {len(pool)} disjoint captions, need {needed}")

    tr = [{"index": i, "text": pool[i], "seed": int(train_seed_base + i)} for i in range(int(train_n))]
    va = [{"index": i, "text": pool[int(train_n) + i], "seed": int(val_seed_base + i)} for i in range(int(val_n))]
    te = [
        {"index": i, "text": pool[int(train_n) + int(val_n) + i], "seed": int(test_seed_base + i)}
        for i in range(int(test_n))
    ]
    splits = {"train": tr, "validation": va, "test": te}
    verify_zero_overlap(splits, forb)
    return splits
