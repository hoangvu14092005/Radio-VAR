"""Pilot-only scale selection and leave-one-out detection."""
import numpy as np

from kmbc.reader.threshold import calibrate
from .detection import detection


def scale_ablation(reader, bank, clean_codes, marked_codes, threshold_codes, plan, alpha, final_n):
    base, candidate, cal = [reader.contributions(bank.extract(codes)).numpy()
                            for codes in (clean_codes, marked_codes, threshold_codes)]
    positions = {s.index: i for i, s in enumerate(reader.scales)}

    def evaluate(scale_ids):
        retained = [positions[s] for s in scale_ids if s in positions]
        if not retained:
            return {"status": "NOT_RUN", "reason": "No enabled Reader scale in this set"}
        a, b, c = [x[:, retained].sum(1) / sum(reader.scales[i].weight for i in retained)
                   for x in (base, candidate, cal)]
        threshold = calibrate(c, alpha)
        if threshold.value is None:
            return {"status": "INCONCLUSIVE", "reason": "Insufficient independent threshold calibration"}
        return {**detection(a, b, threshold.value), "status": "PASS" if len(a) >= final_n else "INCONCLUSIVE"}

    output = {name: evaluate(plan[name]) for name in ("early", "middle", "late", "all_valid", "stage_a_shortlist")}
    output["leave_one_out"] = {k: evaluate(v) for k, v in plan["leave_one_out"].items()}
    output["per_scale"] = {str(s): evaluate([s]) for s in positions}
    return output
