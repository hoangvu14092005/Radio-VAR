"""Evidence-backed comparisons for matched prompt and sampling conditions."""
import json
from pathlib import Path

import numpy as np

from kmbc.reader.threshold import calibrate, scores as score_array
from kmbc.utils.device import Blocked
from .controllability import quality_pass
from .detection import detection
from .quality import fid, kid
from .statistics import cluster_bootstrap_mean


def image_quality(path: Path, *, seed: int) -> dict:
    """Read measured features from a single pinned metric-extraction run."""
    with np.load(path, allow_pickle=False) as data:
        clean, marked, reference = [data[f"inception_{name}"] for name in ("clean", "marked", "reference")]
        clip_clean, clip_marked = [score_array(data[f"clip_{name}"]) for name in ("clean", "marked")]
        if len(clean) != len(clip_clean) or len(marked) != len(clip_marked):
            raise ValueError("Metric vectors must refer to the same image sets")
        if "image_ids" not in data or "extractor_id" not in data:
            raise ValueError("Quality inputs require ordered image IDs and extractor identity")
        ids = data["image_ids"].tolist()
        extractor = data["extractor_id"].item()
        if (len(clean) != len(marked) or not isinstance(ids, list) or len(ids) != len(clean)
            or any(not isinstance(x, str) for x in ids) or len(set(ids)) != len(ids)
            or not isinstance(extractor, str) or not extractor.strip()):
            raise ValueError("Expected matched image IDs and a nonempty extractor identity")
        base = kid(reference, clean, seed=seed)
        candidate = kid(reference, marked, seed=seed)
        pair = score_array(data["lpips"]) if "lpips" in data else None
        if pair is not None and len(pair) != len(ids):
            raise ValueError("LPIPS requires one value per matched pair")
        return {"extractor_id": extractor, "image_ids": ids, "n_clean": len(clean), "n_marked": len(marked),
                "n_reference": len(reference), "fid_clean": fid(reference, clean),
                "fid_marked": fid(reference, marked), "kid_clean": base, "kid_marked": candidate,
                "kid_increase": candidate["kid"] - base["kid"], "clip_clean": float(clip_clean.mean()),
                "clip_marked": float(clip_marked.mean()), "lpips": float(pair.mean()) if pair is not None else None}


def compare_receipts(kmbc_file, bitmark_file, quality_file, gates, *, seed: int) -> dict:
    k, b, q = [json.loads(Path(p).read_text()) for p in (kmbc_file, bitmark_file, quality_file)]
    k_score, b_score = [json.loads((Path(p).parent / "scores.json").read_text()) for p in (kmbc_file, bitmark_file)]
    if k_score["cases"] != b_score["cases"] or k_score["sampling"] != b_score["sampling"]:
        raise ValueError("The two methods must share held-out cases, sampler, checkpoint and seed policy")
    if k_score["method"] != "KMBC" or b_score["method"] != "BitMark":
        raise ValueError("Expected method-specific scores and independent threshold receipts")
    if not k_score["calibration_digest"] or not b_score["calibration_digest"]:
        raise ValueError("Missing independent calibration provenance")
    ids = [x["id"] for x in k_score["cases"]]
    if ids != q["image_ids"]:
        raise ValueError("Quality measurements must cover the same ordered cases")
    keys = ("delta", "scales", "generation_provenance")
    if any(not b_score.get(x) for x in keys):
        raise Blocked("Missing BitMark generation provenance for matched comparison")
    a, c = score_array(k_score["marked"]), score_array(b_score["marked"])
    k_t, b_t = k["fixed_threshold"]["threshold"], b["fixed_threshold"]["threshold"]
    delta = (a > k_t).astype(float) - (c > b_t).astype(float)
    groups = [x["group"] for x in k_score["cases"]]
    interval = cluster_bootstrap_mean(delta, groups, seed=seed) if len(set(groups)) > 1 else None
    result = {"n": len(delta), "status": "INCONCLUSIVE", "kmbc": k["fixed_threshold"],
              "bitmark": b["fixed_threshold"], "kmbc_minus_bitmark_tpr": float(delta.mean()),
              "kmbc_minus_bitmark_tpr_ci95": interval, "quality": q}
    if interval is None or len(delta) < gates.min_final_examples_per_arm:
        return result
    passes = (max(k["fixed_threshold"]["fpr_ci95"][1], b["fixed_threshold"]["fpr_ci95"][1]) <= gates.max_fpr
              and quality_pass(q, gates) and interval[0] > gates.min_bitmark_advantage)
    return {**result, "status": "PASS" if passes else "FAIL"}


def bitmark_detection(clean, marked, calibration, alpha):
    threshold = calibrate(calibration, alpha)
    if threshold.value is None:
        raise Blocked("Independent BitMark clean calibration has insufficient samples for the requested FPR")
    return detection(clean, marked, threshold.value), threshold
