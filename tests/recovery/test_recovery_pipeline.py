"""Unit, integration, sharding, merge, and resume tests for RADIO-VAR P2 Recovery."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from radio_var.recovery.config import ShardSpec, load_recovery_config, load_yaml_file
from radio_var.recovery.diagnose import diagnose_root_cause
from radio_var.recovery.merge import export_worker_shard_zip, import_partner_shard_zip, merge_stage_shards
from radio_var.recovery.preflight import run_unit_parity_checks
from radio_var.recovery.quality import evaluate_signed_blind_review, export_blind_review_pack, lock_candidate
from radio_var.recovery.remedies.variants import fit_ridge_covariance_detector, multiregion_aggregate
from radio_var.recovery.replay import DETECTOR_BLOCKS, EMBEDDERS_4, TRANSFORMS_6, evaluate_replay_payload
from radio_var.recovery.state import make_work_id, resolve_run_context
from radio_var.recovery.stats import (
    balance_metrics_32d,
    conformal_threshold,
    evaluate_p2_and_release_gates,
    historical_p2_threshold,
    swap_key_interaction,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_g0_unit_parity_passes():
    res = run_unit_parity_checks()
    assert res["passed"] is True
    assert all(res["checks"].values())


def test_thresholds_conformal_and_historical():
    vals = np.arange(1, 1001, dtype=np.float64)
    th = conformal_threshold(vals, alpha=0.01)
    assert th["order_k"] == 991
    assert th["value"] == 991.0
    assert abs(th["nominal_marginal_fpr"] - (10.0 / 1001.0)) < 1e-12
    # Strict greater: value == t is NOT detected
    assert int((vals > th["value"]).sum()) == 9

    # Small sample where k > n yields None
    small = conformal_threshold(np.arange(1, 51, dtype=np.float64), alpha=0.01)
    assert small["value"] is None

    hist = historical_p2_threshold(np.arange(1, 101, dtype=np.float64), order_k=99)
    assert hist["value"] == 99.0


def test_balance_32d_and_swap_key_interaction():
    vec = np.full(32, 0.5)
    bal = balance_metrics_32d(vec)
    assert bal["passed"] is True
    assert bal["top2_share"] <= 0.20

    rng = np.random.default_rng(7)
    n = 24
    s_aa = rng.normal(2.0, 0.3, n)
    s_bb = rng.normal(2.0, 0.3, n)
    s_ab = rng.normal(0.0, 0.3, n)
    s_ba = rng.normal(0.0, 0.3, n)
    s_ca = rng.normal(0.0, 0.3, n)
    s_cb = rng.normal(0.0, 0.3, n)
    res = swap_key_interaction(s_aa, s_ab, s_ba, s_bb, s_ca, s_cb, replicates=500, seed=42)
    assert res["key_specific_confirmed"] is True
    assert res["interaction_I"]["ci95"][0] > 0.0


def test_g1_replay_96_cells_and_384_factorial():
    rng = np.random.default_rng(123)
    d = 16
    blocks = ("f1_s2", "f2_s2", "f1_s12", "f2_s12")
    directions = {b: np.ones(d) / np.sqrt(d) for b in blocks}
    cache = {
        "directions": directions,
        "group_ids": [f"g{i:03d}" for i in range(12)],
        "norm_clean": {tr: {b: rng.normal(0, 1, (8, d)) for b in blocks} for tr in TRANSFORMS_6},
        "cal_clean": {tr: {b: rng.normal(0, 1, (100, d)) for b in blocks} for tr in TRANSFORMS_6},
        "eval_clean": {tr: {b: rng.normal(0, 1, (12, d)) for b in blocks} for tr in TRANSFORMS_6},
        "eval_marked": {
            emb: {tr: {b: rng.normal(1.2, 1, (12, d)) for b in blocks} for tr in TRANSFORMS_6}
            for emb in EMBEDDERS_4
        },
    }
    res = evaluate_replay_payload(cache, bootstrap_replicates=100, bootstrap_seed=42)
    assert len(res["matrix_rows"]) == 96
    assert len(res["factorial_rows"]) == 384


def test_g3_diagnose_priority_rules():
    reg = load_yaml_file(REPO_ROOT / "configs/branches/registry.yaml")
    ok_pre = {"unit_parity": {"passed": True}}
    ok_bm = {"original_auroc_clean": 0.95}

    # 1. BitMark weak -> BASELINE_PARITY
    r1 = diagnose_root_cause(
        preflight=ok_pre, replay={}, trace={}, bitmark={"original_auroc_clean": 0.55}, registry=reg,
    )
    assert r1["route"] == "BASELINE_PARITY"

    # 2. M1 confirmed, M1->M2 drop >= 30% -> CODEC_SURVIVAL
    trace_codec = {
        "M0_soft": {"soft_objective_increased": True},
        "M1_hard": {"key_specific_confirmed": True, "interaction_I": {"mean": 2.0}},
        "M2_rgb_reencode": {"interaction_I": {"mean": 0.8}},
        "M3_crop_reencode": {"interaction_I": {"mean": 0.7}},
        "M3_center_mask": {"interaction_I": {"mean": 1.8}},
        "drops": {"M1_to_M2_ci_positive": True, "M2_to_M3_ci_positive": False},
    }
    r2 = diagnose_root_cause(preflight=ok_pre, replay={}, trace=trace_codec, bitmark=ok_bm, registry=reg)
    assert r2["route"] == "CODEC_SURVIVAL"

    # 3. M2 survives, M3 drops >= 30%, center mask survives -> CROP_GEOMETRY
    trace_crop = {
        "M0_soft": {"soft_objective_increased": True},
        "M1_hard": {"key_specific_confirmed": True, "interaction_I": {"mean": 2.0}},
        "M2_rgb_reencode": {"interaction_I": {"mean": 1.9}},
        "M3_crop_reencode": {"interaction_I": {"mean": 0.4}},
        "M3_center_mask": {"interaction_I": {"mean": 1.7}},
        "drops": {"M1_to_M2_ci_positive": False, "M2_to_M3_ci_positive": True},
    }
    r3 = diagnose_root_cause(preflight=ok_pre, replay={}, trace=trace_crop, bitmark=ok_bm, registry=reg)
    assert r3["route"] == "CROP_GEOMETRY"


def test_g4_ridge_detector_and_multiregion():
    rng = np.random.default_rng(9)
    clean = rng.normal(0, 1, (32, 32))
    shifts = rng.normal(0.5, 0.2, (24, 32))
    with pytest.raises(ValueError):
        fit_ridge_covariance_detector(clean, shifts, ridge_lambda=0.0)
    det = fit_ridge_covariance_detector(clean, shifts, ridge_lambda=0.2)
    assert det["dim"] == 32
    assert np.isfinite(det["weights"]).all()

    reg_scores = np.array([[1.0, 2.0, 5.0], [0.0, 4.0, 2.0]])
    assert np.allclose(multiregion_aggregate(reg_scores, mode="top_k_mean", top_k=2), [3.5, 3.0])


def test_two_worker_sharding_merge_zip_and_resume(tmp_path: Path):
    cfg = load_recovery_config(REPO_ROOT / "configs/recovery_full.yaml", overrides={"inputs.runs_root": str(tmp_path / "runs")})
    shard_a = ShardSpec.parse("0/2", "worker_A")
    shard_b = ShardSpec.parse("1/2", "worker_B")

    items = [f"PILOT_{i:04d}" for i in range(24)]
    a_items = shard_a.filter_items(items)
    b_items = shard_b.filter_items(items)
    assert len(a_items) == 12 and len(b_items) == 12
    assert set(a_items).isdisjoint(set(b_items))
    assert set(a_items) | set(b_items) == set(items)

    # Worker A & B run in separate roots (simulating offline ZIP exchange)
    ctx_a = resolve_run_context(cfg, shard_a, run_id="shared_run_01", runs_root=tmp_path / "drive_A")
    ctx_b = resolve_run_context(cfg, shard_b, run_id="shared_run_01", runs_root=tmp_path / "drive_B")
    assert ctx_a.config.config_hash == ctx_b.config.config_hash

    for gid in a_items:
        wid = make_work_id(cfg.campaign, "TRACE_CONTROL", gid, cfg.config_hash, "fp")
        ctx_a.append_ledger({"work_id": wid, "stage": "TRACE_CONTROL", "group_id": gid, "status": "COMPLETED", "gpu_seconds": 5.0})
    for gid in b_items:
        wid = make_work_id(cfg.campaign, "TRACE_CONTROL", gid, cfg.config_hash, "fp")
        ctx_b.append_ledger({"work_id": wid, "stage": "TRACE_CONTROL", "group_id": gid, "status": "COMPLETED", "gpu_seconds": 5.0})

    # Resume skips completed items
    assert len(ctx_a.load_completed_work_ids()) == 12

    # Export Worker B shard ZIP and import into Worker A's run dir
    zpath = tmp_path / "worker_B_trace.zip"
    export_worker_shard_zip(ctx_b, "TRACE_CONTROL", zpath)
    imp = import_partner_shard_zip(ctx_a, zpath)
    assert imp["extracted_files"] >= 1

    merged = merge_stage_shards(ctx_a, "TRACE_CONTROL", expected_shards=2)
    assert merged["total_completed_records"] == 24
    assert sorted(merged["observed_workers"]) == ["worker_A", "worker_B"]
    assert merged["total_gpu_seconds"] == pytest.approx(120.0)


def test_cli_dry_run_worker_a_and_b(tmp_path: Path):
    for shard, worker in (("0/2", "worker_A"), ("1/2", "worker_B")):
        proc = subprocess.run(
            [
                sys.executable, "-m", "radio_var.recovery", "run",
                "--config", str(REPO_ROOT / "configs/recovery_full.yaml"),
                "--run-id", "dry_run_test_01",
                "--runs-root", str(tmp_path / "runs"),
                "--shard", shard,
                "--worker-name", worker,
                "--dry-run",
            ],
            cwd=REPO_ROOT,
            env={"PYTHONPATH": str(REPO_ROOT / "src")},
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout)
        assert out["mode"] == "DRY_RUN"
        assert out["stages"]["G2a_F3_TRACE"]["shard_groups"] == 12
        assert out["stages"]["G2b_BITMARK"]["shard_pairs"] == 12
        assert out["stages"]["G4_REMEDIATE_R1_EXAMPLE"]["shard_groups"] == 12
