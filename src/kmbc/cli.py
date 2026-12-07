"""KMBC-LoRA experiment commands with explicit failure and blocker exit codes."""
import argparse
from dataclasses import asdict, replace
import json
import logging
from pathlib import Path
import sys

import numpy as np
import torch

from kmbc.config import load_config
from kmbc.data.generate_dataset import generate, write_examples
from kmbc.data.prompts import canonical_prompt, load_examples
from kmbc.evaluation.architecture_audit import source_schedule
from kmbc.evaluation.controllability import Status, m1_gate
from kmbc.evaluation.experiments import (
    bank_from, bridge_experiment, collect_codes, collect_soft, compare_feature_groups, evaluate_pair, fit_bundle, manifest_reader,
    pilot_scale_audit, read_scores, validate_independence, validate_reader_sampling,
)
from kmbc.reader.serialization import load_reader
from kmbc.reader.bridge import AffineBridge
from kmbc.utils.checkpoint import checkpoints, sha256
from kmbc.utils.device import Blocked, environment
from kmbc.utils.logging import write_json
from kmbc.utils.reproducibility import seed_all


ROOT = Path(__file__).resolve().parents[2]
COMMANDS = (
    "doctor", "audit", "smoke-cpu", "smoke-gpu", "generate", "audit-features", "compare-feature-groups", "fit-reader",
    "fit-bridge", "gradient-transfer", "train-m1", "evaluate-m1", "baseline-bitmark", "train-m2",
    "evaluate-m2", "summarize-m2", "signal-transfer", "compare", "feasibility", "checkpoints",
    "quality", "evaluate-bitmark", "select-scales", "extract-quality", "prepare-m2-full", "train-m2-full",
    "audit-var", "checkpoints-var",
)
LOG = logging.getLogger("kmbc")


def path(value, *, label="input", required=True):
    if not value:
        if required:
            raise Blocked(f"Configure {label} before running this experiment")
        return None
    path_ = (ROOT / value).resolve()
    if not path_.exists():
        raise Blocked(f"Missing {label}: {path_}")
    return path_


def rows(cfg, label):
    return load_examples(path(getattr(cfg, label), label=label))


def reader_roles(data):
    return {name: load_examples(Path(v)) for name, v in data["roles"].items()}


def guarded_real(cfg, *, full_model=None):
    from kmbc.adapters.infinity import InfinityRuntime
    return InfinityRuntime(cfg, ROOT, full_model=full_model)


def student_training(runtime, cfg, out, *, evaluation):
    from kmbc.data.contamination import contaminate
    from kmbc.training.trainer_m1 import optimize
    from kmbc.training.trainer_m2 import normal_objective
    clean, marked = rows(cfg, "clean"), rows(cfg, "marked")
    # Use a common subset and fixed image ordering for all contamination levels.
    mixed, selected = contaminate(clean[:cfg.max_images], marked[:cfg.max_images],
                                  cfg.contamination, cfg.seed)
    validate_independence({"student_train": mixed, "student_validation": evaluation})
    out.mkdir(parents=True, exist_ok=True)
    write_examples(out / "student_rgb.jsonl", mixed)

    def objective(example, _adapters):
        loss = normal_objective(runtime, example, prefix=cfg.prefix)
        return loss, {"normal_bit_ce": loss}

    if cfg.prefix == "sampled-prefix":
        raise Blocked("M2 permits only RGB-derived conditioning: teacher-forced, corrupted, or BSC")
    result = optimize(runtime, cfg, mixed, out, objective, kind="M2-LoRA-pilot",
                      eval_prompts=evaluation, identity={"contamination_pct": cfg.contamination})
    return {**result, "requested_contamination_pct": cfg.contamination,
            "watermarked_n": selected, "training_n": len(mixed),
            "observed_contamination_pct": 100 * selected / len(mixed),
            "training_seed": cfg.seed}


def gradient_experiment(runtime, cfg, out):
    reader_path = path(cfg.reader, label="reader")
    data, bank, hard = manifest_reader(runtime, reader_path, cfg)
    validate_reader_sampling(runtime, data)
    soft = load_reader(reader_path.parent / data["soft"])
    return _gradient_records(runtime, cfg, out, data, bank, hard, soft, reader_path)


def _gradient_records(runtime, cfg, out, data, bank, hard, soft, reader_path):
    from kmbc.training.lora import disabled, load_state
    from kmbc.training.trainer_m1 import restore_adapter
    update_file = path(cfg.adapter, label="adapter manifest")
    sources = json.loads(update_file.read_text())
    if not isinstance(sources, list) or len(sources) < 2 or len(set(sources)) != len(sources):
        raise ValueError("Provide at least two distinct LoRA checkpoints in a JSON list")
    prompts = rows(cfg, "prompts")[:cfg.max_images]
    validate_independence({**reader_roles(data), "response": prompts})
    out.mkdir(parents=True, exist_ok=True)
    payload = {"reader_bundle_hash": sha256(reader_path), "prefix": cfg.prefix, "updates": len(sources),
               "delta_soft": [], "delta_hard": [], "groups": [], "prompts": [], "comparisons": []}

    def observe(label):
        generated = generate(runtime, prompts, out / label)
        examples = load_examples(Path(generated["manifest"]))
        estimate = soft.score(collect_soft(runtime, examples, bank)).numpy()
        actual = read_scores(runtime, examples, bank, hard)
        return estimate, actual

    first = (update_file.parent / sources[0]).resolve()
    adapters = restore_adapter(runtime, cfg, first)
    initial = torch.load(first, map_location="cpu", weights_only=True)
    with disabled(adapters):
        baseline = observe("base")
    digests = set()
    state_digests = set()
    import hashlib
    for i, filename in enumerate(sources):
        adapter = (update_file.parent / filename).resolve()
        digest = sha256(adapter)
        saved = torch.load(adapter, map_location="cpu", weights_only=True)
        signature = saved["signature"]
        if digest in digests or signature["kind"] != "M1-no-cycle" or any(
            signature[name] != initial["signature"][name] for name in ("rank", "module_pattern", "codec_id")
        ):
            raise ValueError("Gradient response requires distinct comparable M1 no-cycle updates")
        tensor_hash = hashlib.sha256()
        for module in sorted(saved["adapter"]):
            for tensor in ("a", "b"):
                tensor_hash.update(saved["adapter"][module][tensor].contiguous().numpy().tobytes())
        value_hash = tensor_hash.hexdigest()
        if value_hash in state_digests:
            raise ValueError("Gradient response requires distinct LoRA parameter updates")
        state_digests.add(value_hash)
        digests.add(digest)
        raw_training = signature["dataset"]
        if {x[2] for x in raw_training}.intersection(x.group for x in prompts) or {
            canonical_prompt(x[1]) for x in raw_training
        }.intersection(canonical_prompt(x.prompt) for x in prompts):
            raise ValueError("Response prompts overlap LoRA training data")
        load_state(adapters, saved["adapter"])
        current = observe(f"update_{i:02d}")
        payload["comparisons"].append({"checkpoint_sha256": digest, "step": saved["step"]})
        payload["delta_soft"].extend((current[0] - baseline[0]).tolist())
        payload["delta_hard"].extend((current[1] - baseline[1]).tolist())
        payload["groups"].extend(x.group for x in prompts)
        payload["prompts"].extend(canonical_prompt(x.prompt) for x in prompts)
    write_json(out / "gradient_updates.json", payload)
    from kmbc.evaluation.gradient_transfer import response
    return response(payload["delta_soft"], payload["delta_hard"], payload["groups"], seed=cfg.seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fetch", action="store_true", help="explicit download authorization for checkpoints")
    parser.add_argument("--static", action="store_true", help="source-only audit")
    parser.add_argument("--full-budget", action="store_true", help="authorize the explicit full-research config")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    output = None
    metadata = {"command": args.command}
    try:
        cfg = load_config(args.config)
        output = (ROOT / (args.output if args.output is not None else cfg.output)).resolve()
        metadata["configuration"] = {k: v for k, v in asdict(cfg).items() if k not in {"key_file", "wrong_key_files"}}
        if cfg.profile == "full-research" and not args.full_budget and args.command not in {
            "doctor", "audit", "checkpoints", "smoke-cpu",
        }:
            raise Blocked("Full research requires an explicit --full-budget for the configured limits")
        seed_all(cfg.seed)
        result = dispatch(args, cfg, output)
        result = {"status": Status.PASS.value, **result}
        rc = {"FAIL": 1, "BLOCKED": 2, "INCONCLUSIVE": 3, "NOT_RUN": 4}.get(result["status"], 0)
    except Blocked as exc:
        result, rc = {"status": "BLOCKED", "reason": str(exc)}, 2
        LOG.warning("%s", exc)
    except torch.cuda.OutOfMemoryError as exc:
        result, rc = {"status": "BLOCKED", "reason": f"CUDA out of memory: {exc}"}, 2
        LOG.warning("%s", exc)
    except Exception as exc:
        result, rc = {"status": "FAIL", "reason": f"{type(exc).__name__}: {exc}"}, 1
        LOG.exception("Command failed")
    receipt = {**metadata, **result}
    if output is not None:
        write_json(output / f"{args.command}.result.json", receipt)
    print(json.dumps(receipt, allow_nan=False))
    return rc


def dispatch(args, cfg, out):
    command = args.command
    if command == "doctor":
        return {"environment": environment()}
    if command == "checkpoints-var":
        from kmbc.utils.checkpoint import checkpoint_file
        spec = json.loads((ROOT / "manifests/var_checkpoint.json").read_text())
        checkpoint_file(ROOT, spec, args.fetch)
        return {"verified": True, "scope": "VAR tokenizer"}
    if command == "audit-var":
        from kmbc.evaluation.var_audit import audit
        return audit(ROOT, rows(cfg, "images")[:cfg.max_images], out, cfg.var_device)
    if command == "checkpoints":
        checkpoints(ROOT, fetch=args.fetch)
        return {"verified": True}
    if command == "smoke-cpu":
        from kmbc.evaluation.synthetic import smoke
        return smoke(cfg, out)
    if command == "compare":
        from kmbc.evaluation.matched import compare_receipts
        spec = json.loads(path(cfg.bitmark_comparison, label="bitmark_comparison").read_text())
        return compare_receipts(*(path(spec[k]) for k in ("kmbc", "bitmark", "quality")), cfg.gates, seed=cfg.seed)
    if command == "extract-quality":
        from kmbc.evaluation.quality_extract import extract, local_models
        inception = path(cfg.quality_inception, label="local Inception weights")
        clip = path(cfg.quality_clip, label="local CLIP snapshot")
        lpips = path(cfg.quality_lpips, label="local LPIPS TorchScript", required=False)
        models = local_models(inception, clip, lpips, cfg.quality_device)
        return extract(rows(cfg, "clean"), rows(cfg, "marked"), rows(cfg, "quality_reference"), out, *models)
    if command in {"prepare-m2-full", "train-m2-full"}:
        from kmbc.training.full_student import prepare as prepare_full, run as run_full
        if cfg.profile != "full-research" or not args.full_budget:
            raise Blocked("Full-trainer launch requires the full-research profile and --full-budget")
        if command == "train-m2-full":
            from kmbc.adapters.infinity import ensure_gpu
            ensure_gpu(cfg, ROOT)
        receipt = prepare_full(cfg, rows(cfg, "clean"), rows(cfg, "marked"), out)
        return run_full(cfg, ROOT, out, receipt) if command == "train-m2-full" else receipt
    if command == "quality":
        from kmbc.evaluation.matched import image_quality
        result = image_quality(path(cfg.quality_scores, label="quality features NPZ"), seed=cfg.seed)
        write_json(out / "quality.json", result)
        return result
    if command == "summarize-m2":
        from kmbc.evaluation.radioactivity import summarize_seeds
        src = path(cfg.score_stage_inputs, label="score_stage_inputs")
        entries = json.loads(src.read_text())
        runs, comparisons = {}, []
        for entry in entries:
            record = json.loads((src.parent / entry).read_text())
            seed = record["training_seed"]
            if seed is None or seed in runs:
                raise ValueError("Student run must identify a unique training seed")
            arm = json.loads(((src.parent / entry).parent / "scores.json").read_text())
            runs[seed] = (arm["clean"], arm["marked"])
            comparisons.append((record["reader_hash"], record["student_provenance"]["contamination_pct"],
                                record["fixed_threshold"]["threshold"], record["student_provenance"]["protocol"],
                                record["student_provenance"]["step_unit"], record["student_provenance"]["steps"],
                                arm["cases"], arm["sampling"]))
        if comparisons and any(item != comparisons[0] for item in comparisons[1:]):
            raise ValueError("Student seeds must share Reader, threshold, contamination, held-out cases and sampler")
        result = summarize_seeds(runs, seed=cfg.seed, min_seeds=cfg.gates.min_student_seeds)
        return {**result, "status": "PASS" if result["positive_signal"] else (
            "INCONCLUSIVE" if len(runs) < cfg.gates.min_student_seeds else "FAIL")}
    if command in ("audit", "smoke-gpu", "feasibility"):
        return architecture_command(args, cfg, out)
    if command == "baseline-bitmark":
        from kmbc.adapters.bitmark import baseline
        from kmbc.adapters.infinity import ensure_gpu
        ensure_gpu(cfg, ROOT)
        return baseline(cfg, ROOT, out, path(cfg.prompts, label="prompts"))
    weights, full_model = None, None
    if command == "generate" and cfg.full_student_receipt:
        if cfg.adapter:
            raise ValueError("Choose an adapter or a full student checkpoint")
        receipt = path(cfg.full_student_receipt, label="full_student_receipt")
        weights = json.loads(receipt.read_text())
        full_model = receipt.parent / weights["model_file"]
        if weights["signature"]["kind"] != "M2-full" or sha256(full_model) != weights["checkpoint_hash"]:
            raise ValueError("Full student checkpoint provenance or file hash did not match")
    runtime = guarded_real(cfg, full_model=full_model)
    if command == "evaluate-bitmark":
        from kmbc.evaluation.comparison_cli import evaluate_bitmark
        return evaluate_bitmark(runtime, cfg, out, ROOT, path(cfg.bitmark_generation, label="BitMark generation receipt"),
                                rows(cfg, "clean"), rows(cfg, "marked"), rows(cfg, "threshold_data"))
    if command == "select-scales":
        from kmbc.evaluation.comparison_cli import select_scales
        reader_path = path(cfg.reader, label="reader")
        data, bank, reader = manifest_reader(runtime, reader_path, cfg)
        return select_scales(runtime, cfg, out, data, bank, reader, rows(cfg, "clean"), rows(cfg, "marked"),
                             path(cfg.selection_plan, label="Stage A plan"), path(cfg.quality_scores, label="pilot quality"))
    if command == "generate":
        if cfg.adapter:
            from kmbc.training.trainer_m1 import restore_adapter
            adapter_file = path(cfg.adapter, label="adapter")
            restore_adapter(runtime, cfg, adapter_file)
            saved = torch.load(adapter_file, map_location="cpu", weights_only=True)
            weights = {"signature": saved["signature"], "step": saved["step"], "checkpoint_hash": sha256(adapter_file)}
        return generate(runtime, rows(cfg, "prompts")[:cfg.max_images], out, weights=weights)
    if command == "audit-features":
        from kmbc.reader.key_manager import load_key
        key = load_key(path(cfg.key_file, label="key_file")) if cfg.keyed_pairs else None
        return pilot_scale_audit(runtime, rows(cfg, "images")[:cfg.max_images], bank_from(cfg, key=key), out)
    if command == "compare-feature-groups":
        return compare_feature_groups(runtime, rows(cfg, "images")[:cfg.max_images], out, cfg)
    if command == "fit-reader":
        from kmbc.reader.key_manager import load_key
        roles = {label: path(getattr(cfg, label), label=label)
                 for label in ("calibration", "soft_calibration", "threshold_data")}
        return fit_bundle(runtime, cfg, *(load_examples(p) for p in roles.values()), out,
                          load_key(path(cfg.key_file, label="key_file")), roles=roles)
    if command == "fit-bridge":
        result = bridge_experiment(
            runtime, cfg, path(cfg.reader, label="reader"), rows(cfg, "bridge_fit"), rows(cfg, "bridge_validation"),
            out, path(cfg.gradient_updates, label="gradient_updates", required=False))
        # Keep role locations in the receipt for downstream leakage checks.
        result["roles"] = {label: str(path(getattr(cfg, label))) for label in ("bridge_fit", "bridge_validation")}
        write_json(out / "bridge.json", result)
        return {**result, "status": result["g3"]}
    if command == "gradient-transfer":
        return gradient_experiment(runtime, cfg, out)
    if command == "train-m2":
        return student_training(runtime, cfg, out, evaluation=rows(cfg, "eval_prompts")[:cfg.max_images]
                                if cfg.eval_every else [])
    if command == "train-m1":
        return teacher_training(runtime, cfg, out)
    if command in ("evaluate-m1", "evaluate-m2"):
        return evaluation_command(runtime, cfg, out, student=command == "evaluate-m2")
    if command == "signal-transfer":
        return stage_command(runtime, cfg, out)
    raise RuntimeError(f"Unhandled command: {command}")


def architecture_command(args, cfg, out):
    static = source_schedule(ROOT, cfg)
    write_json(out / "source_shapes.json", static)
    if args.static:
        return {"scope": "source audit", "runtime_shapes": False, "scale_count": len(static)}
    if cfg.experiment_tag == "alt-t4-fp16":
        runtime = guarded_real(cfg)
        image, trace, cost = runtime.generate("A blue ceramic cup on a wooden table", cfg.seed)
        image.save(out / "alt_t4_fp16.png")
        observed = runtime.runtime_shapes(trace)
        write_json(out / "runtime_shapes.json", observed)
        write_json(out / "lora_candidates.json", runtime.modules())
        result = {
            "scope": "alt-t4-fp16 exploratory runtime smoke",
            "experiment_tag": cfg.experiment_tag,
            "runtime_precision": cfg.runtime_precision,
            "attention_backend": cfg.attention_backend,
            "primary_benchmark": False,
            "official_output_comparison": "not_run; alternate backend",
            "instrumented_generation": cost,
            "runtime_scales": len(observed),
            "checkpoint": runtime.codec_id,
        }
        write_json(out / "alt_t4_fp16.result.json", result)
        return result
    from kmbc.adapters.infinity import official_inference
    try:
        official = official_inference(cfg, ROOT, out, "A blue ceramic cup on a wooden table")
    except Blocked as exc:
        if args.command != "feasibility":
            raise
        gates = {"G0": "BLOCKED", "G1": "INCONCLUSIVE", "G2": "BLOCKED", "G3": "BLOCKED",
                 "G4": "BLOCKED", "G5": "NOT_RUN", "G6": "NOT_RUN", "G7": "BLOCKED"}
        write_json(out / "gates.json", {"gates": gates, "g0_blocker": str(exc), "profile": cfg.profile})
        raise
    runtime = guarded_real(cfg)
    image, trace, cost = runtime.generate("A blue ceramic cup on a wooden table", cfg.seed)
    image.save(out / "instrumented.png")
    observed = runtime.runtime_shapes(trace)
    write_json(out / "runtime_shapes.json", observed)
    write_json(out / "lora_candidates.json", runtime.modules())
    from PIL import Image
    with Image.open(out / official["image"]) as base:
        same = np.array_equal(np.asarray(base.convert("RGB")), np.asarray(image))
    if not same:
        raise ValueError("Instrumented PNG differs from the same-seed official execution")
    measurement = {"official": official, "instrumented_generation": cost, "official_matches_trace_png": same,
                   "runtime_scales": len(observed), "checkpoint": runtime.codec_id}
    if args.command != "feasibility":
        return measurement
    audit = None
    if cfg.prompts:
        samples = generate(runtime, rows(cfg, "prompts")[:cfg.max_images], out / "pilot")
        data = load_examples(Path(samples["manifest"]))
        if len(data) >= 2:
            audit = pilot_scale_audit(runtime, data, bank_from(cfg), out / "codec")
    gates = {"G0": "PASS", "G1": "INCONCLUSIVE", "G2": "INCONCLUSIVE" if audit else "NOT_RUN",
             "G3": "NOT_RUN", "G4": "NOT_RUN", "G5": "NOT_RUN", "G6": "NOT_RUN", "G7": "NOT_RUN"}
    write_json(out / "gates.json", {"gates": gates, "scope": "bounded feasibility", "codec": audit})
    return {**measurement, "status": "INCONCLUSIVE", "gates": gates, "codec_audit": audit}


def teacher_training(runtime, cfg, out):
    from kmbc.training.trainer_m1 import optimize, watermark_objective
    from kmbc.training.trainer_m2 import normal_objective
    examples = rows(cfg, "images")[:cfg.max_images]
    independent = rows(cfg, "eval_prompts")[:cfg.max_images] if cfg.eval_every else []
    if cfg.training_mode == "ordinary":
        def objective(ex, _adapters):
            loss = normal_objective(runtime, ex, prefix=cfg.prefix)
            return loss, {"normal_bit_ce": loss}
        validate_independence({"train": examples, "periodic": independent})
        return optimize(runtime, cfg, examples, out, objective, kind="M1-ordinary-control", eval_prompts=independent)
    if cfg.training_mode not in {"no-cycle", "pilot-gradient", "cycle", "cycle-only", "post-codec"}:
        raise ValueError(f"Unsupported M1 training mode: {cfg.training_mode}")
    reader_path, bridge_path = path(cfg.reader, label="reader"), path(cfg.bridge, label="bridge")
    data, bank, hard = manifest_reader(runtime, reader_path, cfg)
    validate_reader_sampling(runtime, data)
    soft = load_reader(reader_path.parent / data["soft"])
    result = json.loads(bridge_path.read_text())
    if result["reader_bundle_hash"] != sha256(reader_path) or result["prefix"] != cfg.prefix:
        raise ValueError("Bridge and Reader use incompatible fit artifacts")
    validate_independence({**reader_roles(data), **{k: load_examples(Path(v)) for k, v in result["roles"].items()},
                           "m1_training": examples, "periodic": independent})
    if result["g3"] != "PASS":
        m, gates = result["validation"], cfg.gates
        pilot_limit = 16
        if (cfg.training_mode != "pilot-gradient" or cfg.steps * cfg.accumulate > pilot_limit
            or m["n"] < gates.min_bridge_pairs or m["pearson"] is None or m["spearman"] is None
            or m["pearson"] < gates.bridge_min_pearson or m["spearman"] < gates.bridge_min_spearman
            or m["nrmse"] > gates.bridge_max_nrmse):
            raise Blocked("The held-out bridge or gradient response gate has not passed for this training budget")
    threshold = data["threshold"]["value"]
    if threshold is None:
        raise Blocked("Reader requires independent threshold calibration")
    target = threshold + cfg.margin * data["calibration_std"]
    bridge = AffineBridge(**result["affine"])
    loss_audit = {
        "score_path": {
            "input": "final aggregate Soft Reader score",
            "formula": "sum(weighted per-scale contributions) + Soft Reader bias",
            "bridge": {"alpha": bridge.slope, "beta": bridge.intercept,
                       "formula": "alpha * soft_score + beta"},
            "watermark_score_is_post_bridge": True,
            "watermark_term_in_total_objective": cfg.training_mode != "cycle-only",
        },
        "watermark_loss": {
            "formula": "mean(softplus((target - bridged_score) / temperature))",
            "target": target,
            "temperature": cfg.watermark_temperature,
        },
        "objective_terms": {
            "kl_weight": cfg.beta_kl,
            "cycle_weight": cfg.cycle_weight if cfg.training_mode in {"cycle", "cycle-only"} else 0.0,
            "post_codec_weight": cfg.post_codec_weight if cfg.training_mode == "post-codec" else 0.0,
            "post_codec_watermark_uses_bridge": False if cfg.training_mode == "post-codec" else None,
            "post_codec_score_source": "Hard Reader after differentiable codec re-encode"
            if cfg.training_mode == "post-codec" else None,
        },
        "gradient_capture_enabled": cfg.log_gradient_norms,
    }

    def objective(ex, adapters):
        return watermark_objective(runtime, ex, adapters, bank, soft, bridge, target, hard_reader=hard)

    mode = "no-cycle" if cfg.training_mode == "pilot-gradient" else cfg.training_mode
    return optimize(runtime, cfg, examples, out, objective, kind=f"M1-{mode}", eval_prompts=independent,
                    identity={"reader": sha256(reader_path), "bridge": sha256(bridge_path), "target": target},
                    loss_audit=loss_audit)


def evaluation_command(runtime, cfg, out, *, student):
    from kmbc.evaluation.radioactivity import evaluate_student
    reader_path = path(cfg.reader, label="reader")
    data, bank, hard = manifest_reader(runtime, reader_path, cfg)
    validate_reader_sampling(runtime, data)
    previous = reader_roles(data)
    if cfg.bridge:
        bridge_file = path(cfg.bridge, label="bridge")
        bridge = json.loads(bridge_file.read_text())
        if bridge["reader_bundle_hash"] != sha256(reader_path):
            raise ValueError("Wrong bridge for frozen Reader")
        previous.update({label: load_examples(Path(value)) for label, value in bridge["roles"].items()})
    cal = previous["threshold_data"]
    threshold = data["threshold"]["value"]
    if threshold is None:
        raise Blocked("Reader has no finite independent M1 threshold")
    clean, marked = rows(cfg, "clean"), rows(cfg, "marked")
    validate_independence({**previous, "final": clean + marked})
    student_evidence = None
    if student:
        from kmbc.evaluation.student_provenance import student_provenance
        student_evidence = student_provenance(path(cfg.clean), path(cfg.marked), clean, marked, cfg.student_seeds)
    training_seed = student_evidence["training_seed"] if student_evidence else None
    result, a, b = evaluate_pair(runtime, cfg, bank, hard, clean, marked, cal, threshold, out,
                                 training_seed=training_seed)
    from kmbc.evaluation.comparison_cli import cases, sampling
    score_path = out / "scores.json"
    score_record = json.loads(score_path.read_text())
    score_record.update({"method": "KMBC", "cases": cases(clean), "sampling": sampling(runtime),
                         "calibration_digest": sha256(Path(data["roles"]["threshold_data"]))})
    write_json(score_path, score_record)
    if cfg.wrong_key_files:
        from kmbc.evaluation.comparison_cli import wrong_key_rates
        external = [path(x, label="wrong-key file") for x in cfg.wrong_key_files]
        result["wrong_keys"] = wrong_key_rates(runtime, cfg, data, bank, hard, previous["calibration"],
                                               cal, clean, marked, external)
    if student:
        secondary, cal_path = None, path(cfg.m2_calibration, label="m2_calibration", required=False)
        if cal_path:
            instances = load_examples(cal_path)
            validate_independence({**previous, "final": clean + marked, "m2_calibration": instances})
            from kmbc.evaluation.experiments import ensure_unique_calibration
            ensure_unique_calibration(instances)
            secondary = read_scores(runtime, instances, bank, hard)
        result["student_detection"] = evaluate_student(a, b, threshold, secondary, cfg.alpha)
        result["student_provenance"] = student_evidence
        result["reader_hash"] = sha256(reader_path)
        result["status"] = "INCONCLUSIVE"
        result["scope"] = "single paired student training seed"
    else:
        quality_path = path(cfg.quality_scores, label="quality_scores", required=False)
        quality = json.loads(quality_path.read_text()) if quality_path else None
        if quality and quality["image_ids"] != [x.sample_id for x in clean]:
            raise ValueError("Quality inputs do not cover the same matched test pairs")
        result["quality"] = quality
        result["status"] = m1_gate(result["independent_group_representatives"], quality, cfg.gates).value
    write_json(out / "detection.json", result)
    return result


def stage_command(runtime, cfg, out):
    from kmbc.data.splits import verify_matched
    from kmbc.evaluation.plots import signal_figures
    from kmbc.evaluation.signal_transfer import transfer
    spec = json.loads(path(cfg.score_stage_inputs, label="score_stage_inputs").read_text())
    reader_path = path(cfg.reader, label="reader")
    _data, bank, reader = manifest_reader(runtime, reader_path, cfg)
    stages, differences, features = {}, {}, {}
    for key, item in spec.items():
        if key not in {"A", "B", "C", "D", "E"}:
            raise ValueError(f"Unexpected stage {key}")
        clean, marked = [load_examples(path(item[k])) for k in ("clean", "marked")]
        verify_matched(clean, marked)
        values = [
            bank.extract(collect_codes(runtime, samples, generated=key in {"A", "D"}))
            for samples in (clean, marked)
        ]
        a, b = [reader.score(example).numpy() for example in values]
        convention = item.get("convention", "fixed-infinity-reader")
        stages[key] = {"clean": a, "marked": b, "groups": [x.group for x in clean], "convention": convention}
        differences[key] = (reader.contributions(values[1]) - reader.contributions(values[0])).mean(0).tolist()
        features[key] = {
            str(i): dict(zip(after.names, (after.values - before.values).mean(0).tolist()))
            for i, (before, after) in enumerate(zip(*values, strict=True))
        }
    result = transfer(stages, seed=cfg.seed)
    signal_figures(out / "figures", result, differences)
    write_json(out / "signal_transfer.json", {"stages": result, "by_scale": differences, "by_feature": features})
    return {"stages": result, "scope": "C requires exact RGB manifests used by the student", "status": (
        "PASS" if len(stages) == 5 else "INCONCLUSIVE")}


if __name__ == "__main__":
    sys.exit(main())
