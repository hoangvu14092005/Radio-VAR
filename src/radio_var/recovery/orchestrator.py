"""DAG Orchestrator for RADIO-VAR P2 Recovery (G0-G7, sharded 2-worker & one-pass modes)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .bitmark_worker import aggregate_bitmark_shards, run_bitmark_shard
from .config import RecoveryConfig, ShardSpec
from .diagnose import run_diagnose
from .merge import merge_stage_shards
from .preflight import run_preflight
from .quality import evaluate_signed_blind_review, lock_candidate
from .remedies.variants import aggregate_remediation_round, run_remediation_shard
from .replay import run_replay
from .report import build_handover_release
from .state import RunContext, STAGES, utc_now
from .trace import aggregate_trace_shards, run_trace_shard
from .validate import aggregate_validation_shards, run_validation_shard


def build_dry_run_plan(ctx: RunContext, repo_root: Path) -> dict[str, Any]:
    """Produce full execution plan, shard allocation, and cost envelope without loading models."""
    g0 = run_preflight(ctx, repo_root, dry_run=True, run_gpu_smoke=False)
    g1 = run_replay(ctx, dry_run=True)
    g2a = run_trace_shard(ctx, repo_root, dry_run=True)
    g2b = run_bitmark_shard(ctx, repo_root, dry_run=True)
    g4 = run_remediation_shard(ctx, repo_root, round_idx=1, branch_override="SAMPLER", dry_run=True)
    g6 = run_validation_shard(ctx, repo_root, dry_run=True)

    # Linear proxy from P2 benchmark: 20.65 s / image (with 6 transforms)
    total_shard_imgs = g2a["shard_images"] + g2b["shard_images"] + g4["shard_images"] + g6["shard_images"]
    est_gpu_hours = round((total_shard_imgs * 20.65) / 3600.0, 2)
    return {
        "mode": "DRY_RUN",
        "run_id": ctx.run_id,
        "campaign": ctx.config.campaign,
        "config_hash": ctx.config.config_hash,
        "shard": ctx.shard.to_dict(),
        "stages": {
            "G0_PRECHECK": g0["status"],
            "G1_REPLAY": g1,
            "G2a_F3_TRACE": g2a,
            "G2b_BITMARK": g2b,
            "G4_REMEDIATE_R1_EXAMPLE": g4,
            "G6_VALIDATE": g6,
        },
        "cost_estimate_this_shard": {
            "max_images_this_shard": total_shard_imgs,
            "estimated_gpu_hours_proxy": est_gpu_hours,
            "campaign_gpu_hours_cap": float(ctx.config.budget["gpu_hours_cap"]),
        },
    }


def run_stage(
    ctx: RunContext,
    repo_root: Path,
    stage: str,
    *,
    dry_run: bool = False,
    substage: str = "all",
    round_idx: int = 1,
    branch_override: str | None = None,
) -> dict[str, Any]:
    """Execute a specific stage (or shard of a stage) and update state."""
    stage = stage.upper()
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage}; expected one of {STAGES}")

    if stage == "PRECHECK":
        return run_preflight(ctx, repo_root, dry_run=dry_run)
    if stage == "REPLAY":
        return run_replay(ctx, dry_run=dry_run)
    if stage == "TRACE_CONTROL":
        out: dict[str, Any] = {"stage": "TRACE_CONTROL", "worker": ctx.shard.worker_name}
        if substage in ("all", "f3"):
            out["G2a_F3"] = run_trace_shard(ctx, repo_root, dry_run=dry_run)
        if substage in ("all", "bitmark"):
            out["G2b_BITMARK"] = run_bitmark_shard(ctx, repo_root, dry_run=dry_run)
        return out
    if stage == "DIAGNOSE":
        return run_diagnose(ctx, repo_root)
    if stage == "REMEDIATE":
        return run_remediation_shard(ctx, repo_root, round_idx=round_idx, branch_override=branch_override, dry_run=dry_run)
    if stage == "QA_LOCK":
        dev_file = ctx.metrics_dir / f"dev_round_{round_idx}_summary.json"
        dev_summary = json.loads(dev_file.read_text(encoding="utf-8")) if dev_file.is_file() else {}
        return lock_candidate(ctx, repo_root, dev_summary=dev_summary)
    if stage == "VALIDATE":
        return run_validation_shard(ctx, repo_root, dry_run=dry_run)
    if stage == "REPORT":
        return build_handover_release(ctx, repo_root)
    raise AssertionError("Unreachable")


def merge_and_advance(
    ctx: RunContext,
    repo_root: Path,
    stage: str,
    *,
    expected_shards: int = 2,
    round_idx: int = 1,
) -> dict[str, Any]:
    """Merge Worker A + Worker B shards for a stage and run its gate/aggregation."""
    stage = stage.upper()
    merged = merge_stage_shards(ctx, stage, expected_shards=expected_shards)
    state = ctx.load_state()
    state["gpu_seconds_consumed"] = float(state.get("gpu_seconds_consumed", 0.0)) + float(merged["total_gpu_seconds"])

    agg: dict[str, Any] = {"merged": merged}
    if stage == "TRACE_CONTROL":
        agg["trace_summary"] = aggregate_trace_shards(ctx)
        agg["bitmark_summary"] = aggregate_bitmark_shards(ctx)
        route = run_diagnose(ctx, repo_root)
        agg["diagnose_route"] = route
        state["route"] = route["route"]
        state["stages"]["TRACE_CONTROL"] = {"status": "PASS", "updated_at": utc_now()}
        state["stages"]["DIAGNOSE"] = {"status": route["status"], "reason_code": route["route"], "updated_at": utc_now()}
        state["current_stage"] = "REMEDIATE"
    elif stage == "REMEDIATE":
        dev_sum = aggregate_remediation_round(ctx, round_idx=round_idx)
        agg["dev_summary"] = dev_sum
        state["stages"]["REMEDIATE"] = {"status": dev_sum["status"], "updated_at": utc_now()}
        if dev_sum.get("selected_candidate"):
            state["best_dev_candidate"] = dev_sum["selected_candidate"]["variant_id"]
            lock = lock_candidate(ctx, repo_root, dev_summary=dev_sum)
            agg["qa_lock"] = lock
            state["stages"]["QA_LOCK"] = {"status": lock["status"], "updated_at": utc_now()}
            if lock["status"] == "PASS":
                state["candidate_hash"] = lock["candidate_hash"]
                state["current_stage"] = "VALIDATE"
            else:
                state["status"] = lock["status"]
                state["reason_code"] = lock.get("reason_code")
        else:
            state["status"] = "FAIL_NO_WINNER"
            state["reason_code"] = f"G4_ROUND_{round_idx}_NO_ELIGIBLE_CANDIDATE"
    elif stage == "VALIDATE":
        val_sum = aggregate_validation_shards(ctx)
        agg["validation_summary"] = val_sum
        state["stages"]["VALIDATE"] = {"status": val_sum["status"], "updated_at": utc_now()}
        state["status"] = val_sum["status"]
        state["current_stage"] = "REPORT"
        agg["release"] = build_handover_release(ctx, repo_root)
        state["stages"]["REPORT"] = {"status": "PASS", "updated_at": utc_now()}

    ctx.save_state(state)
    return agg


def run_autonomous_pipeline(
    ctx: RunContext,
    repo_root: Path,
    *,
    auto_route: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """One-pass autonomous orchestrator (single worker or shard-scoped execution)."""
    if dry_run:
        return build_dry_run_plan(ctx, repo_root)

    state = ctx.load_state()

    # G0
    g0 = run_preflight(ctx, repo_root, dry_run=False)
    state["stages"]["PRECHECK"] = {"status": g0["status"], "reason_code": g0.get("reason_code"), "updated_at": utc_now()}
    if g0["status"] != "PASS":
        state["status"] = g0["status"]
        state["reason_code"] = g0.get("reason_code")
        ctx.save_state(state)
        build_handover_release(ctx, repo_root)
        return state

    # G1 (only shard 0 / single worker runs replay)
    if ctx.shard.index == 0:
        g1 = run_replay(ctx, dry_run=False)
        state["stages"]["REPLAY"] = {"status": g1["status"], "reason_code": g1.get("reason_code"), "updated_at": utc_now()}

    # G2
    run_trace_shard(ctx, repo_root, dry_run=False)
    run_bitmark_shard(ctx, repo_root, dry_run=False)
    if ctx.shard.total > 1:
        state["status"] = "WAITING_PARTNER_SHARD"
        state["current_stage"] = "TRACE_CONTROL"
        ctx.save_state(state)
        return state

    # Single-worker continuation: merge -> G3 -> G4 -> G5 -> G6 -> G7
    merge_and_advance(ctx, repo_root, "TRACE_CONTROL", expected_shards=1)
    state = ctx.load_state()
    if not auto_route or state.get("route") in (None, "INCONCLUSIVE"):
        state["status"] = "INCONCLUSIVE"
        state["reason_code"] = "G3_INCONCLUSIVE_OR_NO_AUTO_ROUTE"
        ctx.save_state(state)
        build_handover_release(ctx, repo_root)
        return state

    run_remediation_shard(ctx, repo_root, round_idx=1, dry_run=False)
    merge_and_advance(ctx, repo_root, "REMEDIATE", expected_shards=1, round_idx=1)
    state = ctx.load_state()
    if state.get("current_stage") == "VALIDATE":
        run_validation_shard(ctx, repo_root, dry_run=False)
        merge_and_advance(ctx, repo_root, "VALIDATE", expected_shards=1)
    else:
        build_handover_release(ctx, repo_root)
    return ctx.load_state()
