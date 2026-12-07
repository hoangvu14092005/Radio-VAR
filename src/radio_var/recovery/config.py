"""Configuration loading, hashing, and sharding specification for P2 Recovery."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ShardSpec:
    index: int = 0
    total: int = 1
    worker_name: str = "worker_all"

    def __post_init__(self) -> None:
        if self.total < 1 or not (0 <= self.index < self.total):
            raise ValueError(f"Invalid shard spec: {self.index}/{self.total}")

    @classmethod
    def parse(cls, text: str | None, worker_name: str | None = None) -> "ShardSpec":
        if not text:
            return cls(0, 1, worker_name or "worker_all")
        parts = text.strip().split("/")
        if len(parts) != 2:
            raise ValueError(f"Expected shard in format 'index/total' (e.g. '0/2'), got: {text!r}")
        idx, total = int(parts[0]), int(parts[1])
        default_name = f"worker_{chr(ord('A') + idx)}" if total <= 26 else f"worker_{idx}"
        return cls(idx, total, worker_name or default_name)

    def owns_index(self, item_index: int) -> bool:
        return (item_index % self.total) == self.index

    def filter_items(self, items: list[Any]) -> list[Any]:
        return [item for i, item in enumerate(items) if self.owns_index(i)]

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "total": self.total, "worker_name": self.worker_name}


@dataclass(frozen=True)
class RecoveryConfig:
    raw: dict[str, Any]
    source_path: Path
    config_hash: str

    @property
    def campaign(self) -> str:
        return str(self.raw["campaign"])

    @property
    def mode(self) -> str:
        return str(self.raw.get("mode", "autonomous_registered_branches"))

    @property
    def baseline(self) -> str:
        return str(self.raw.get("baseline", "f3_s2_s12_uniform"))

    @property
    def runtime(self) -> dict[str, Any]:
        return dict(self.raw.get("runtime", {}))

    @property
    def inputs(self) -> dict[str, Any]:
        return dict(self.raw.get("inputs", {}))

    @property
    def budget(self) -> dict[str, Any]:
        return dict(self.raw["budget"])

    @property
    def pilot(self) -> dict[str, Any]:
        return dict(self.raw["pilot"])

    @property
    def bitmark_control(self) -> dict[str, Any]:
        return dict(self.raw["bitmark_control"])

    @property
    def development(self) -> dict[str, Any]:
        return dict(self.raw["development"])

    @property
    def validation(self) -> dict[str, Any]:
        return dict(self.raw["validation"])

    @property
    def threshold(self) -> dict[str, Any]:
        return dict(self.raw["threshold"])

    @property
    def gates(self) -> dict[str, Any]:
        return dict(self.raw["gates"])

    @property
    def quality(self) -> dict[str, Any]:
        return dict(self.raw["quality"])

    @property
    def bootstrap(self) -> dict[str, Any]:
        return dict(self.raw["bootstrap"])

    @property
    def execution(self) -> dict[str, Any]:
        return dict(self.raw["execution"])


def canonical_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_recovery_config(path: Path, overrides: dict[str, Any] | None = None) -> RecoveryConfig:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config at {path} must be a YAML mapping")
    if overrides:
        for dotted_key, value in overrides.items():
            if value is None:
                continue
            target = raw
            parts = dotted_key.split(".")
            for key in parts[:-1]:
                target = target.setdefault(key, {})
            target[parts[-1]] = value
    required = ("campaign", "budget", "pilot", "bitmark_control", "development",
                "validation", "threshold", "gates", "quality", "bootstrap", "execution")
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"Missing required config sections: {missing}")
    if raw["execution"].get("open_p3", False):
        raise ValueError("open_p3 must remain false during P2 Recovery campaign")
    # Exclude runtime/input local path overrides from the scientific config hash
    # so Worker A and Worker B with different Drive mount paths share the same manifest hash.
    scientific_payload = {k: v for k, v in raw.items() if k not in {"inputs", "runtime"}}
    cfg_hash = canonical_hash(scientific_payload)
    return RecoveryConfig(raw=raw, source_path=path, config_hash=cfg_hash)


def load_yaml_file(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data
