"""State machine, atomic checkpointing, shard ledgers, key vault, and live dashboard."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
from typing import Any

from .config import RecoveryConfig, ShardSpec, canonical_hash


STAGES = (
    "PRECHECK",       # G0
    "REPLAY",         # G1
    "TRACE_CONTROL",  # G2
    "DIAGNOSE",       # G3
    "REMEDIATE",      # G4
    "QA_LOCK",        # G5
    "VALIDATE",       # G6
    "REPORT",         # G7
)

TERMINAL_STATUSES = {
    "PASS",
    "FAIL_NO_WINNER",
    "INCONCLUSIVE",
    "BLOCKED",
    "BLOCKED_INTEGRITY",
    "BLOCKED_BUDGET",
    "BLOCKED_DATA",
    "BLOCKED_CONFIG_MISMATCH",
    "PENDING_REVIEW",
    "PAUSED_GPU",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_work_id(
    campaign: str,
    stage: str,
    group_id: str,
    config_hash: str,
    key_fingerprint: str,
    transform: str = "all",
    version: str = "v1",
) -> str:
    raw = f"{campaign}|{stage}|{group_id}|{config_hash[:12]}|{key_fingerprint[:12]}|{transform}|{version}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class KeyVault:
    """Private key storage that exposes only key_id and SHA-256 fingerprints to logs."""

    def __init__(self, vault_dir: Path) -> None:
        self.vault_dir = Path(vault_dir)
        self.vault_dir.mkdir(parents=True, exist_ok=True)

    def ensure_key(self, key_id: str, *, seed_material: str | None = None) -> tuple[bytes, str]:
        """Return (raw_key_bytes, fingerprint). Deterministic if seed_material is provided for shared 2-worker runs."""
        key_path = self.vault_dir / f"{key_id}.key"
        if key_path.is_file():
            raw = key_path.read_bytes()
        else:
            if seed_material is not None:
                raw = hashlib.sha256(seed_material.encode("utf-8")).digest()
            else:
                raw = secrets.token_bytes(32)
            tmp = key_path.with_suffix(".tmp")
            with tmp.open("wb") as fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, key_path)
            try:
                os.chmod(key_path, 0o600)
            except OSError:
                pass
        fingerprint = hashlib.sha256(raw).hexdigest()[:16]
        return raw, fingerprint

    def fingerprint(self, key_id: str) -> str:
        key_path = self.vault_dir / f"{key_id}.key"
        return hashlib.sha256(key_path.read_bytes()).hexdigest()[:16]


@dataclass
class RunContext:
    run_id: str
    run_dir: Path
    config: RecoveryConfig
    shard: ShardSpec
    vault: KeyVault

    @property
    def manifest_dir(self) -> Path:
        return self.run_dir / "manifest"

    @property
    def state_dir(self) -> Path:
        return self.run_dir / "state"

    @property
    def ledger_dir(self) -> Path:
        return self.run_dir / "ledger"

    @property
    def cache_dir(self) -> Path:
        return self.run_dir / "cache"

    @property
    def metrics_dir(self) -> Path:
        return self.run_dir / "metrics"

    @property
    def logs_dir(self) -> Path:
        return self.run_dir / "logs"

    @property
    def reports_dir(self) -> Path:
        return self.run_dir / "reports"

    @property
    def shard_dir(self) -> Path:
        return self.run_dir / "shards" / self.shard.worker_name

    @property
    def shard_ledger_path(self) -> Path:
        return self.shard_dir / "ledger.jsonl"

    @property
    def shard_state_path(self) -> Path:
        return self.shard_dir / "worker_state.json"

    @property
    def global_state_path(self) -> Path:
        return self.state_dir / "state.json"

    @property
    def manifest_path(self) -> Path:
        return self.manifest_dir / "manifest.json"

    def ensure_dirs(self) -> None:
        for d in (
            self.manifest_dir,
            self.state_dir,
            self.ledger_dir,
            self.cache_dir,
            self.metrics_dir,
            self.logs_dir,
            self.reports_dir,
            self.shard_dir,
            self.shard_dir / "cache",
            self.shard_dir / "metrics",
        ):
            d.mkdir(parents=True, exist_ok=True)

    def init_or_verify_manifest(self) -> dict[str, Any]:
        self.ensure_dirs()
        if self.manifest_path.is_file():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if existing.get("config_hash") != self.config.config_hash:
                raise RuntimeError(
                    f"BLOCKED_CONFIG_MISMATCH: run {self.run_id} has config_hash="
                    f"{existing.get('config_hash')}, current={self.config.config_hash}"
                )
            return existing
        manifest = {
            "run_id": self.run_id,
            "campaign": self.config.campaign,
            "mode": self.config.mode,
            "baseline": self.config.baseline,
            "config_hash": self.config.config_hash,
            "created_at": utc_now(),
            "open_p3": False,
        }
        atomic_write_json(self.manifest_path, manifest)
        return manifest

    def load_state(self) -> dict[str, Any]:
        if self.global_state_path.is_file():
            return json.loads(self.global_state_path.read_text(encoding="utf-8"))
        return {
            "run_id": self.run_id,
            "campaign": self.config.campaign,
            "config_hash": self.config.config_hash,
            "current_stage": "PRECHECK",
            "status": "RUNNING",
            "reason_code": None,
            "stages": {s: {"status": "PENDING"} for s in STAGES},
            "gpu_seconds_consumed": 0.0,
            "wall_seconds_consumed": 0.0,
            "route": None,
            "best_dev_candidate": None,
            "candidate_hash": None,
            "updated_at": utc_now(),
        }

    def save_state(self, state: dict[str, Any]) -> None:
        state["updated_at"] = utc_now()
        atomic_write_json(self.global_state_path, state)
        self._write_dashboard(state)

    def load_completed_work_ids(self, *, all_shards: bool = False) -> set[str]:
        completed: set[str] = set()
        paths = list((self.run_dir / "shards").glob("*/ledger.jsonl")) if all_shards else [self.shard_ledger_path]
        for path in paths:
            if not path.is_file():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("status") == "COMPLETED" and rec.get("work_id"):
                    completed.add(rec["work_id"])
        return completed

    def append_ledger(self, record: dict[str, Any]) -> None:
        """Append-only shard ledger; never logs raw keys."""
        if any("raw_key" in k.lower() or "secret" in k.lower() for k in record):
            raise ValueError("Refusing to write secret material to ledger")
        entry = {
            "timestamp": utc_now(),
            "run_id": self.run_id,
            "worker": self.shard.worker_name,
            "shard": self.shard.to_dict(),
            "config_hash": self.config.config_hash,
            **record,
        }
        self.shard_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.shard_ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def update_worker_status(
        self,
        *,
        stage: str,
        status: str,
        planned: int,
        completed: int,
        failed: int = 0,
        skipped: int = 0,
        current_group_id: str | None = None,
        retries: int = 0,
        gpu_seconds: float = 0.0,
        vram_peak_bytes: int = 0,
        reason_code: str | None = None,
    ) -> dict[str, Any]:
        disk = shutil.disk_usage(self.run_dir)
        cap_sec = float(self.config.budget["gpu_hours_cap"]) * 3600.0
        rate = (gpu_seconds / completed) if completed > 0 and gpu_seconds > 0 else 0.0
        remaining_items = max(0, planned - completed - skipped)
        eta_sec = remaining_items * rate if rate > 0 else None
        payload = {
            "run_id": self.run_id,
            "worker": self.shard.worker_name,
            "shard": self.shard.to_dict(),
            "stage": stage,
            "status": status,
            "planned": planned,
            "completed": completed,
            "failed": failed,
            "skipped": skipped,
            "current_group_id": current_group_id,
            "retries": retries,
            "eta_seconds": eta_sec,
            "gpu_seconds_consumed": gpu_seconds,
            "gpu_seconds_remaining_cap": max(0.0, cap_sec - gpu_seconds),
            "vram_peak_bytes": vram_peak_bytes,
            "disk_free_gb": round(disk.free / (1 << 30), 3),
            "reason_code": reason_code,
            "updated_at": utc_now(),
        }
        atomic_write_json(self.shard_state_path, payload)
        return payload

    def _write_dashboard(self, state: dict[str, Any]) -> None:
        workers = {}
        shards_root = self.run_dir / "shards"
        if shards_root.is_dir():
            for ws in sorted(shards_root.glob("*/worker_state.json")):
                workers[ws.parent.name] = json.loads(ws.read_text(encoding="utf-8"))
        dashboard = {
            "run_id": self.run_id,
            "campaign": self.config.campaign,
            "status": state["status"],
            "current_stage": state["current_stage"],
            "reason_code": state.get("reason_code"),
            "route": state.get("route"),
            "best_dev_candidate": state.get("best_dev_candidate"),
            "gpu_hours_consumed": round(state.get("gpu_seconds_consumed", 0.0) / 3600.0, 4),
            "gpu_hours_cap": float(self.config.budget["gpu_hours_cap"]),
            "workers": workers,
            "stages": state.get("stages", {}),
            "updated_at": utc_now(),
        }
        atomic_write_json(self.state_dir / "status.json", dashboard)
        csv_path = self.state_dir / "status.csv"
        rows = []
        for s_name, s_info in state.get("stages", {}).items():
            rows.append({
                "stage": s_name,
                "status": s_info.get("status", "PENDING"),
                "reason_code": s_info.get("reason_code", ""),
                "updated_at": s_info.get("updated_at", ""),
            })
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["stage", "status", "reason_code", "updated_at"])
            writer.writeheader()
            writer.writerows(rows)


def resolve_run_context(
    config: RecoveryConfig,
    shard: ShardSpec,
    *,
    run_id: str | None = None,
    resume: str | None = None,
    runs_root: Path | None = None,
) -> RunContext:
    root = Path(runs_root or config.inputs.get("runs_root", "runs")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    chosen_id = run_id

    if not chosen_id and resume == "auto":
        candidates = []
        for manifest_file in sorted(root.glob("*/manifest/manifest.json")):
            try:
                m = json.loads(manifest_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            if m.get("campaign") == config.campaign and m.get("config_hash") == config.config_hash:
                candidates.append((m.get("created_at", ""), manifest_file.parents[1].name))
        if candidates:
            candidates.sort()
            chosen_id = candidates[-1][1]
    elif not chosen_id and resume and resume != "none":
        chosen_id = resume

    if not chosen_id:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        chosen_id = f"{config.campaign}_{stamp}_{config.config_hash[:8]}"

    run_dir = root / chosen_id
    vault_root = config.inputs.get("key_vault_dir") or str(run_dir / "private_vault")
    vault = KeyVault(Path(vault_root))
    ctx = RunContext(run_id=chosen_id, run_dir=run_dir, config=config, shard=shard, vault=vault)
    ctx.init_or_verify_manifest()
    return ctx
