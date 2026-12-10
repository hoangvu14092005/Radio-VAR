"""G3 — Deterministic Root Cause Rule Engine (Section 7 of P2 Recovery Plan)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import load_yaml_file
from .state import RunContext, atomic_write_json, atomic_write_text, utc_now


def diagnose_root_cause(
    *,
    preflight: dict[str, Any],
    replay: dict[str, Any],
    trace: dict[str, Any],
    bitmark: dict[str, Any],
    registry: dict[str, Any],
    drop_triage_ratio: float = 0.30,
    remaining_gpu_hours: float = 30.0,
) -> dict[str, Any]:
    """Apply strict priority rule engine to produce route.json."""
    evidence_ids: list[str] = []
    counter_evidence: list[str] = []

    def _emit(route: str, conclusion: str, confidence: str, details: dict[str, Any]) -> dict[str, Any]:
        registered = route in registry.get("branches", {}) or route == "INCONCLUSIVE"
        return {
            "stage": "DIAGNOSE",
            "status": "PASS" if registered else "BLOCKED",
            "route": route,
            "registered_branch": registered,
            "conclusion": conclusion,
            "confidence": confidence,
            "evidence_ids": evidence_ids,
            "counter_evidence": counter_evidence,
            "metrics_snapshot": details,
            "remaining_gpu_hours": round(remaining_gpu_hours, 3),
            "timestamp": utc_now(),
        }

    # Priority 1: Integrity / Hook / Bit-order / Parity
    if not preflight.get("unit_parity", {}).get("passed", False) or trace.get("hook_integrity_error", False):
        evidence_ids.append("G0:unit_parity_or_G2:hook_integrity")
        return _emit(
            "INTEGRATION_FIX",
            "Confirmed implementation/hook/bit-order defect on reproducible fixture.",
            "HIGH",
            {"preflight_unit_pass": preflight.get("unit_parity", {}).get("passed")},
        )

    # Priority 2: BitMark Positive Control Baseline Parity
    bm_orig_auc = bitmark.get("original_auroc_clean")
    if bm_orig_auc is not None and float(bm_orig_auc) < 0.80:
        evidence_ids.append(f"G2b:bitmark_original_auroc={bm_orig_auc:.4f}<0.80")
        return _emit(
            "BASELINE_PARITY",
            "BitMark positive control is weak on original images; shared pipeline/fork/setting issue must be resolved before blaming F3.",
            "HIGH",
            {"bitmark_original_auroc": bm_orig_auc},
        )
    if bm_orig_auc is not None:
        counter_evidence.append(f"G2b:bitmark_original_auroc={bm_orig_auc:.4f}>=0.80")

    # Priority 3: Key Integrity (A/B specificity at M1 hard bits)
    m1 = trace.get("M1_hard", {})
    m2 = trace.get("M2_rgb_reencode", {})
    m3 = trace.get("M3_crop_reencode", {})
    m3_mask = trace.get("M3_center_mask", {})
    m0 = trace.get("M0_soft", {})

    m1_confirmed = bool(m1.get("key_specific_confirmed", False))
    m0_positive = bool(m0.get("soft_objective_increased", False))

    if not m1_confirmed:
        if m0_positive:
            evidence_ids.append("G2a:M0_soft_positive_but_M1_hard_unconfirmed")
            return _emit(
                "SAMPLER",
                "Soft objective increased at M0, but hard-bit key specificity ΔA/ΔB/I at M1 is weak or unconfirmed; suspect soft->hard/sampler filter attenuation.",
                "MEDIUM",
                {"M0": m0, "M1": m1},
            )
        evidence_ids.append("G2a:M1_key_specificity_unconfirmed")
        return _emit(
            "KEY_INTEGRITY",
            "Keys A/B did not produce confirmed key-specific interaction I > 0 at M1.",
            "MEDIUM",
            {"M1": m1},
        )

    # Priority 4: First >= 30% drop with positive CI along M1 -> M2 -> M3
    m1_i = float(m1.get("interaction_I", {}).get("mean", 0.0))
    m2_i = float(m2.get("interaction_I", {}).get("mean", 0.0))
    m3_i = float(m3.get("interaction_I", {}).get("mean", 0.0))
    m3_mask_i = float(m3_mask.get("interaction_I", {}).get("mean", 0.0))

    m1_to_m2_drop = (m1_i - m2_i) / m1_i if m1_i > 0 else 0.0
    m2_to_m3_drop = (m2_i - m3_i) / m2_i if m2_i > 0 else 0.0
    m1_to_mask_drop = (m1_i - m3_mask_i) / m1_i if m1_i > 0 else 0.0

    m1_m2_ci_pos = bool(trace.get("drops", {}).get("M1_to_M2_ci_positive", m1_to_m2_drop >= drop_triage_ratio))
    m2_m3_ci_pos = bool(trace.get("drops", {}).get("M2_to_M3_ci_positive", m2_to_m3_drop >= drop_triage_ratio))

    if m1_i > 0 and m1_to_m2_drop >= drop_triage_ratio and m1_m2_ci_pos:
        evidence_ids.append(f"G2a:M1_to_M2_drop={m1_to_m2_drop:.2%}>={drop_triage_ratio:.0%}")
        return _emit(
            "CODEC_SURVIVAL",
            "Confirmed signal loss across VAE decode -> RGB 8-bit PNG -> VAE FP32 re-encode cycle.",
            "HIGH",
            {"m1_I": m1_i, "m2_I": m2_i, "drop_ratio": m1_to_m2_drop},
        )

    if m2_i > 0 and m2_to_m3_drop >= drop_triage_ratio and m2_m3_ci_pos:
        evidence_ids.append(f"G2a:M2_to_M3_drop={m2_to_m3_drop:.2%}>={drop_triage_ratio:.0%}")
        if m1_to_mask_drop >= drop_triage_ratio:
            evidence_ids.append(f"G2a:center_mask_drop={m1_to_mask_drop:.2%}")
            return _emit(
                "SCALE_DOSE",
                "Both crop and center-mask show severe attenuation; watermark spatial/scale allocation is implicated.",
                "MEDIUM",
                {"m2_I": m2_i, "m3_I": m3_i, "m3_mask_I": m3_mask_i},
            )
        counter_evidence.append(f"G2a:center_mask_retained_I={m3_mask_i:.4f}")
        return _emit(
            "CROP_GEOMETRY",
            "Signal survives M2 and center-mask control but drops sharply under P2 crop+resize+re-encode; grid misalignment implicated.",
            "HIGH",
            {"m2_I": m2_i, "m3_I": m3_i, "m3_mask_I": m3_mask_i, "drop_ratio": m2_to_m3_drop},
        )

    # Priority 5: Detector bottleneck from G1 replay
    det_hyp = replay.get("detector_hypothesis", {})
    if det_hyp.get("significant_crop_gain", False):
        evidence_ids.append(f"G1:detector_gain={det_hyp.get('nominated_detector')}")
        return _emit(
            "DETECTOR",
            "Replay shows significant crop AUROC gain on identical images using alternative detector readout.",
            "HIGH",
            det_hyp,
        )

    return _emit(
        "INCONCLUSIVE",
        "No single bottleneck cleared the triage threshold with positive 95% CI; avoid blind brute-force remediation.",
        "LOW",
        {"m1_I": m1_i, "m2_I": m2_i, "m3_I": m3_i},
    )


def run_diagnose(ctx: RunContext, repo_root: Path) -> dict[str, Any]:
    """Load G0/G1/G2 merged artifacts and run the G3 rule engine."""
    reg_path = repo_root / ctx.config.raw.get("branch_registry", "configs/branches/registry.yaml")
    registry = load_yaml_file(reg_path)

    def _load_or_empty(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    preflight_files = sorted((ctx.run_dir / "shards").glob("*/metrics/precheck_report.json"))
    preflight = _load_or_empty(preflight_files[0]) if preflight_files else {}
    replay = _load_or_empty(ctx.metrics_dir / "replay_result.json")
    trace = _load_or_empty(ctx.metrics_dir / "trace_summary.json")
    bitmark = _load_or_empty(ctx.metrics_dir / "bitmark_summary.json")

    state = ctx.load_state()
    cap_h = float(ctx.config.budget["gpu_hours_cap"])
    used_h = float(state.get("gpu_seconds_consumed", 0.0)) / 3600.0

    route = diagnose_root_cause(
        preflight=preflight,
        replay=replay,
        trace=trace,
        bitmark=bitmark,
        registry=registry,
        drop_triage_ratio=float(ctx.config.execution.get("diagnose_drop_triage_ratio", 0.30)),
        remaining_gpu_hours=max(0.0, cap_h - used_h),
    )
    route["scale_survival_hint"] = {
        k: (trace.get("scale_survival") or {}).get(k) for k in ("best_mid_scales", "best_overall_scales", "coverage_groups")
    }
    atomic_write_json(ctx.metrics_dir / "route.json", route)
    md = [
        "# G3 — Root Cause Diagnosis (`route.json`)",
        f"- **Selected Route:** `{route['route']}` (Confidence: `{route['confidence']}`)",
        f"- **Conclusion:** {route['conclusion']}",
        f"- **Evidence IDs:** `{route['evidence_ids']}`",
        f"- **Counter-Evidence:** `{route['counter_evidence']}`",
        f"- **Remaining GPU Budget:** `{route['remaining_gpu_hours']} h`",
    ]
    atomic_write_text(ctx.reports_dir / "root_cause.md", "\n".join(md) + "\n")
    return route
