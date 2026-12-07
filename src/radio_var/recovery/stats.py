"""Statistical gates, conformal thresholds, cluster bootstrap, balance metrics, and prompt cohorts."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import rankdata


def conformal_threshold(clean_scores: np.ndarray, alpha: float = 0.01) -> dict[str, Any]:
    """k = ceil((n+1)*(1-alpha)), detect when score > t. Returns None if k > n."""
    vals = np.asarray(clean_scores, dtype=np.float64)
    if vals.ndim != 1 or len(vals) == 0 or not np.isfinite(vals).all():
        raise ValueError("Calibration scores must be a nonempty 1D finite array")
    n = len(vals)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return {"value": None, "alpha": alpha, "n": n, "order_k": k, "nominal_marginal_fpr": None, "rule": "conformal_rank_strict_greater"}
    t = float(np.partition(vals, k - 1)[k - 1])
    marginal = (n - k + 1) / (n + 1)
    return {"value": t, "alpha": alpha, "n": n, "order_k": k, "nominal_marginal_fpr": marginal, "rule": "conformal_rank_strict_greater"}


def historical_p2_threshold(clean_scores: np.ndarray, order_k: int = 99) -> dict[str, Any]:
    """Historical P2 rule: 99th/100 ascending order statistic, strict >."""
    vals = np.asarray(clean_scores, dtype=np.float64)
    n = len(vals)
    if n < order_k:
        return {"value": None, "n": n, "order_k": order_k, "rule": "historical_rank_99_of_100"}
    t = float(np.partition(vals, order_k - 1)[order_k - 1])
    return {"value": t, "n": n, "order_k": order_k, "nominal_marginal_fpr": (n - order_k + 1) / (n + 1), "rule": "historical_rank_99_of_100"}


def clopper_pearson_two_sided(hits: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    if not (0 <= hits <= n) or n < 1:
        raise ValueError("Invalid binomial parameters")
    tail = (1.0 - confidence) / 2.0
    lo = float(beta_dist.ppf(tail, hits, n - hits + 1)) if hits > 0 else 0.0
    hi = float(beta_dist.ppf(1.0 - tail, hits + 1, n - hits)) if hits < n else 1.0
    return lo, hi


def clopper_pearson_one_sided_lower(hits: int, n: int, confidence: float = 0.95) -> float:
    if not (0 <= hits <= n) or n < 1:
        raise ValueError("Invalid binomial parameters")
    alpha = 1.0 - confidence
    return float(beta_dist.ppf(alpha, hits, n - hits + 1)) if hits > 0 else 0.0


def clopper_pearson_one_sided_upper(hits: int, n: int, confidence: float = 0.95) -> float:
    if not (0 <= hits <= n) or n < 1:
        raise ValueError("Invalid binomial parameters")
    alpha = 1.0 - confidence
    return float(beta_dist.ppf(1.0 - alpha, hits + 1, n - hits)) if hits < n else 1.0


def roc_auc_fast(neg: np.ndarray, pos: np.ndarray) -> float:
    neg = np.asarray(neg, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64)
    n, m = len(neg), len(pos)
    if n == 0 or m == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([neg, pos]))
    return float((ranks[n:].sum() - m * (m + 1) / 2.0) / (n * m))


def roc_low_fpr_tail(neg: np.ndarray, pos: np.ndarray, fpr_grid: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)) -> dict[str, float]:
    neg = np.asarray(neg, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64)
    out = {}
    for target in fpr_grid:
        q = float(np.quantile(neg, 1.0 - target))
        out[f"tpr_at_fpr_{target:.3f}"] = float((pos > q).mean()) if len(pos) else float("nan")
    return out


def cluster_bootstrap_metric(
    group_ids: list[str],
    metric_fn,
    *,
    replicates: int = 10000,
    confidence: float = 0.95,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Resample prompt/seed clusters with replacement to compute two-sided and one-sided CIs."""
    unique_groups = sorted(set(group_ids))
    if len(unique_groups) < 2:
        point = float(metric_fn(unique_groups))
        return {"point": point, "ci95": [point, point], "lower95": point, "upper95": point, "replicates": 0}
    rng = np.random.default_rng(seed)
    n_g = len(unique_groups)
    point = float(metric_fn(unique_groups))
    samples = np.empty(replicates, dtype=np.float64)
    for i in range(replicates):
        idx = rng.integers(0, n_g, size=n_g)
        sampled_groups = [unique_groups[j] for j in idx]
        samples[i] = float(metric_fn(sampled_groups))
    alpha = 1.0 - confidence
    return {
        "point": point,
        "ci95": [float(np.quantile(samples, alpha / 2.0)), float(np.quantile(samples, 1.0 - alpha / 2.0))],
        "lower95": float(np.quantile(samples, alpha)),
        "upper95": float(np.quantile(samples, 1.0 - alpha)),
        "replicates": replicates,
    }


def balance_metrics_32d(shift_vector: np.ndarray) -> dict[str, Any]:
    """Compute original 32D balance metrics: mean_shift > 0, Top2 <= 20%, weakest >= -0.25 * mean_shift."""
    vec = np.asarray(shift_vector, dtype=np.float64)
    if vec.ndim != 1 or len(vec) == 0:
        raise ValueError("Expected non-empty 1D shift vector")
    mean_shift = float(vec.mean())
    pos_sum = float(np.maximum(vec, 0.0).sum())
    if pos_sum > 0:
        top2 = float(np.sort(np.maximum(vec, 0.0))[-2:].sum() / pos_sum)
    else:
        top2 = 1.0
    weakest = float(vec.min())
    weakest_ratio = float(weakest / mean_shift) if mean_shift > 0 else float("-inf")
    return {
        "dim": int(len(vec)),
        "mean_shift": mean_shift,
        "top2_share": top2,
        "weakest_dim": weakest,
        "weakest_dim_ratio": weakest_ratio,
        "passed": bool(mean_shift > 0.0 and top2 <= 0.20 and weakest >= -0.25 * mean_shift),
    }


def swap_key_interaction(
    s_aa: np.ndarray,
    s_ab: np.ndarray,
    s_ba: np.ndarray,
    s_bb: np.ndarray,
    s_ca: np.ndarray,
    s_cb: np.ndarray,
    *,
    replicates: int = 10000,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Compute ΔA = S(A,A)-S(C,A), ΔB = S(B,B)-S(C,B), I = [S(A,A)-S(A,B)-S(B,A)+S(B,B)]/2 with cluster bootstrap."""
    da = np.asarray(s_aa, dtype=np.float64) - np.asarray(s_ca, dtype=np.float64)
    db = np.asarray(s_bb, dtype=np.float64) - np.asarray(s_cb, dtype=np.float64)
    inter = 0.5 * (
        np.asarray(s_aa, dtype=np.float64)
        - np.asarray(s_ab, dtype=np.float64)
        - np.asarray(s_ba, dtype=np.float64)
        + np.asarray(s_bb, dtype=np.float64)
    )
    n = len(da)
    rng = np.random.default_rng(seed)

    def _boot(arr: np.ndarray) -> dict[str, Any]:
        pt = float(arr.mean())
        if n < 2:
            return {"mean": pt, "ci95": [pt, pt], "positive_ci95": bool(pt > 0)}
        picks = rng.integers(0, n, size=(replicates, n))
        means = arr[picks].mean(axis=1)
        lo, hi = float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
        return {"mean": pt, "ci95": [lo, hi], "positive_ci95": bool(lo > 0.0)}

    res_da = _boot(da)
    res_db = _boot(db)
    res_i = _boot(inter)
    return {
        "n_groups": int(n),
        "delta_A": res_da,
        "delta_B": res_db,
        "interaction_I": res_i,
        "key_specific_confirmed": bool(res_da["positive_ci95"] and res_db["positive_ci95"] and res_i["positive_ci95"]),
    }


def evaluate_p2_and_release_gates(
    condition_metrics: dict[str, dict[str, Any]],
    gates_cfg: dict[str, Any],
    *,
    balance: dict[str, Any] | None = None,
    quality_passed: bool | None = None,
    reproducibility_passed: bool = True,
) -> dict[str, Any]:
    """Evaluate two-tier decision: P2_GATE (point estimates) and RELEASE_READY (one-sided 95% CI + quality + repro)."""
    min_tpr = float(gates_cfg.get("min_tpr", 0.50))
    min_auc = float(gates_cfg.get("min_auc_all", 0.80))
    max_fpr = float(gates_cfg.get("max_fpr", 0.05))
    max_drop = float(gates_cfg.get("max_tpr_drop", 0.20))

    orig_tpr = float(condition_metrics["original"]["tpr"])
    p2_failures: list[str] = []
    release_failures: list[str] = []

    for cond, m in condition_metrics.items():
        if m["tpr"] < min_tpr:
            p2_failures.append(f"{cond}:tpr={m['tpr']:.4f}<{min_tpr}")
        if m["fpr"] > max_fpr:
            p2_failures.append(f"{cond}:fpr={m['fpr']:.4f}>{max_fpr}")
        if (orig_tpr - m["tpr"]) > max_drop:
            p2_failures.append(f"{cond}:tpr_drop={orig_tpr - m['tpr']:.4f}>{max_drop}")
        for auc_key in ("auroc_clean", "auroc_wrong", "auroc_pooled"):
            val = m.get(auc_key)
            if val is not None and val < min_auc:
                p2_failures.append(f"{cond}:{auc_key}={val:.4f}<{min_auc}")
        # One-sided 95% CI checks for RELEASE_READY
        if m.get("tpr_lower95") is not None and m["tpr_lower95"] < min_tpr:
            release_failures.append(f"{cond}:tpr_lower95={m['tpr_lower95']:.4f}<{min_tpr}")
        if m.get("auroc_clean_lower95") is not None and m["auroc_clean_lower95"] < min_auc:
            release_failures.append(f"{cond}:auroc_clean_lower95={m['auroc_clean_lower95']:.4f}<{min_auc}")
        if m.get("fpr_upper95") is not None and m["fpr_upper95"] > max_fpr:
            release_failures.append(f"{cond}:fpr_upper95={m['fpr_upper95']:.4f}>{max_fpr}")

    if balance is not None and not balance.get("passed", False):
        p2_failures.append("balance_32d_failed")

    p2_pass = len(p2_failures) == 0
    if not reproducibility_passed:
        release_failures.append("reproducibility_failed")
    if quality_passed is False:
        release_failures.append("quality_failed")

    if not p2_pass:
        decision = "FAIL_NO_WINNER"
    elif quality_passed is None:
        decision = "PENDING_REVIEW"
    elif len(release_failures) > 0:
        decision = "INCONCLUSIVE"
    else:
        decision = "PASS"

    return {
        "p2_gate_pass": p2_pass,
        "p2_failures": p2_failures,
        "release_ready_pass": bool(p2_pass and quality_passed is True and len(release_failures) == 0),
        "release_failures": release_failures,
        "decision": decision,
    }


def build_prompt_cohort(
    stage: str,
    count: int,
    *,
    prompt_pool_path: Path | None = None,
    seed_offset: int = 100000,
    exclude_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic, deduplicated prompt/seed records for a cohort.
    For G6 validation (>= 2432 images), requires a real external prompt_pool_path (JSONL)
    if the built-in deterministic templates are insufficient.
    """
    exclude_ids = exclude_ids or set()
    rows: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    if prompt_pool_path and Path(prompt_pool_path).is_file():
        for line in Path(prompt_pool_path).read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            gid = str(item.get("group") or item.get("id"))
            prompt = str(item["prompt"]).strip()
            if gid in exclude_ids or prompt.casefold() in seen_prompts:
                continue
            seen_prompts.add(prompt.casefold())
            rows.append({
                "group_id": f"{stage}_{len(rows):04d}",
                "source_id": gid,
                "prompt": prompt,
                "seed": int(item.get("seed", seed_offset + len(rows))),
                "source": str(prompt_pool_path.name),
            })
            if len(rows) >= count:
                return rows

    if stage == "VALIDATE" and len(rows) < count:
        raise RuntimeError(
            f"BLOCKED_DATA: Validation requires {count} unique prompts/seeds, "
            f"but only {len(rows)} were supplied in prompt_pool_path={prompt_pool_path}. "
            "Provide a licensed caption JSONL (e.g. COCO/PartiPrompts/DrawBench) via inputs.prompt_pool_path."
        )

    # Deterministic compositional prompts for G0/G2/G4 when no external pool is provided
    subjects = [
        "a porcelain teapot", "a wooden sailboat", "a brass telescope", "a vintage bicycle",
        "a red fox", "a snowy owl", "a ceramic vase", "a stone lighthouse",
        "an antique compass", "a steam locomotive", "a glass lantern", "a leather satchel",
        "a terracotta pot", "a woven basket", "a paper origami crane", "a marble statue",
    ]
    settings = [
        "on a sunlit oak table", "beside a quiet mountain lake", "in a misty pine forest",
        "along a cobbled street at dusk", "near a weathered coastal pier", "inside a bright botanical conservatory",
        "on a linen cloth by a window", "under a clear autumn sky", "in a tranquil courtyard garden",
        "on a rocky alpine ridge", "in a warm library corner", "above a calm river valley",
    ]
    styles = [
        "natural morning light", "soft overcast daylight", "warm golden hour shadows",
        "crisp architectural photography", "shallow depth of field", "high detail film grain",
    ]
    idx = 0
    for s in subjects:
        for loc in settings:
            for st in styles:
                prompt = f"{s} {loc}, {st}"
                if prompt.casefold() in seen_prompts:
                    continue
                seen_prompts.add(prompt.casefold())
                seed = seed_offset + int(hashlib.sha256(f"{stage}:{idx}:{prompt}".encode()).hexdigest()[:7], 16) % 10_000_000
                rows.append({
                    "group_id": f"{stage}_{len(rows):04d}",
                    "source_id": f"builtin_{stage}_{idx:04d}",
                    "prompt": prompt,
                    "seed": seed,
                    "source": "builtin_deterministic_pool",
                })
                idx += 1
                if len(rows) >= count:
                    return rows
    return rows
