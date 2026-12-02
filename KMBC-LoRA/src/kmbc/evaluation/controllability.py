"""Predeclared engineering gates over measured evidence."""
from enum import Enum


class Status(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    BLOCKED = "BLOCKED"
    INCONCLUSIVE = "INCONCLUSIVE"
    NOT_RUN = "NOT_RUN"


def bridge_gate(metrics, changes, gates):
    if changes is None:
        return Status.INCONCLUSIVE
    if (metrics["n"] < gates.min_bridge_pairs or changes["n"] < gates.min_update_pairs
        or changes["hard_change_ci95"] is None):
        return Status.INCONCLUSIVE
    if metrics["pearson"] is None or metrics["spearman"] is None:
        return Status.FAIL
    passed = (
        metrics["pearson"] >= gates.bridge_min_pearson
        and metrics["spearman"] >= gates.bridge_min_spearman
        and metrics["nrmse"] <= gates.bridge_max_nrmse
        and changes["directional_agreement"] >= gates.response_min_directional_agreement
        and changes["hard_change_ci95"][0] > 0
    )
    return Status.PASS if passed else Status.FAIL


def quality_pass(quality, gates):
    return (quality["clip_marked"] >= quality["clip_clean"] - gates.max_clip_loss
            and quality["kid_increase"] <= gates.max_kid_increase)


def m1_gate(metrics, quality, gates):
    if quality is None or min(metrics["clean_n"], metrics["marked_n"]) < gates.min_final_examples_per_arm:
        return Status.INCONCLUSIVE
    passed = (metrics["fpr_ci95"][1] <= gates.max_fpr and metrics["tpr_ci95"][0] >= gates.min_m1_tpr
              and quality_pass(quality, gates))
    return Status.PASS if passed else Status.FAIL
