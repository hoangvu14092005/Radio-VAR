"""Aggregate no-cycle watermark objective and resumable adapter optimization."""
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch

from kmbc.features.feature_bank import FeatureBank
from kmbc.training.lora import disabled, install_lora, load_state, state
from kmbc.utils.checkpoint import sha256
from kmbc.utils.reproducibility import seed_all
from kmbc.utils.logging import write_json
from .losses import preservation, watermark_loss
from .prefix_sampling import sample_prefix
from .teacher_forcing import codec_probabilities, predict, prepare, unpack_logits


def _gradient_summary(gradients):
    gradients = list(gradients)
    present = [gradient.detach() for gradient in gradients if gradient is not None]
    finite = all(bool(torch.isfinite(gradient).all()) for gradient in present)
    nonzero = sum(bool(torch.count_nonzero(gradient)) for gradient in present)
    norm = None
    if finite and present:
        squared = sum(gradient.double().cpu().square().sum() for gradient in present)
        norm = float(torch.sqrt(squared))
    elif finite:
        norm = 0.0
    return {
        "tensor_count": len(gradients),
        "none_tensor_count": sum(gradient is None for gradient in gradients),
        "nonfinite_tensor_count": sum(
            not bool(torch.isfinite(gradient).all()) for gradient in present
        ),
        "zero_tensor_count": sum(not bool(torch.count_nonzero(gradient)) for gradient in present),
        "nonzero_tensor_count": nonzero,
        "l2_norm": norm,
        "all_connected": len(present) == len(gradients),
        "finite": finite,
        "nonzero": nonzero > 0,
    }


def _lora_gradient_summary(gradients, names):
    groups = {"A": [], "B": []}
    for gradient, name in zip(gradients, names, strict=True):
        leaf = name.rsplit(".", 1)[-1]
        if leaf in groups:
            groups[leaf].append(gradient)
    return {"all": _gradient_summary(gradients), **{name: _gradient_summary(items) for name, items in groups.items()}}


def watermark_objective(runtime, example, adapters, bank: FeatureBank, soft_reader, bridge, target, *, hard_reader=None):
    cfg = runtime.cfg
    generated = None
    if cfg.prefix == "sampled-prefix":
        generated = sample_prefix(runtime, example.prompt, example.seed)
    with Image.open(example.rgb) as image:
        context, labels, prefix_bits = prepare(runtime, image, mode=cfg.prefix, generated=generated)
    text = runtime.text(example.prompt)
    with disabled(adapters), torch.no_grad():
        base = unpack_logits(predict(runtime, text, context, guided=True), runtime.schedule, labels.shape[-1])
    logits = unpack_logits(predict(runtime, text, context, guided=True), runtime.schedule, labels.shape[-1])
    probs = codec_probabilities(logits, runtime.schedule, cfg.patchify)
    features = bank.extract(probs, soft=True, fixed_prefix=prefix_bits)
    contributions = soft_reader.contributions(features)
    soft_aggregate = contributions.sum(-1) + soft_reader.bias
    score = bridge.predict(soft_aggregate)
    watermark = watermark_loss(score, target, cfg.watermark_temperature)
    kl = preservation(base, logits)
    loss = watermark + cfg.beta_kl * kl
    details = {
        "watermark": watermark, "kl": kl,
        "mean_score": float(score.detach().mean()),
        "soft_aggregate_score": float(soft_aggregate.detach().mean()),
        "soft_score_by_scale": contributions.detach().mean(0).cpu().tolist(),
    }
    if cfg.log_gradient_norms:
        differentiable_indices = [i for i, value in enumerate(logits) if value.requires_grad]
        logit_gradients = [None] * len(logits)
        if watermark.requires_grad and differentiable_indices:
            observed = torch.autograd.grad(
                watermark, tuple(logits[i] for i in differentiable_indices),
                retain_graph=True, allow_unused=True,
            )
            for index, gradient in zip(differentiable_indices, observed, strict=True):
                logit_gradients[index] = gradient
        details["_gradient_audit"] = {
            "logit_definition": "per-scale guided, temperature-scaled logits passed to bit_probability",
            "expected_connected_logit_scale_ids": [scale.index for scale in soft_reader.scales],
            "logits_by_scale": {str(i): _gradient_summary([gradient])
                                for i, gradient in enumerate(logit_gradients)},
        }
    from .cycle import codec_objectives
    if cfg.training_mode in {"cycle", "cycle-only", "post-codec"}:
        cycle, post_score = codec_objectives(runtime, bank, hard_reader, probs, prefix_bits)
        details["cycle"] = cycle
        if cfg.training_mode in {"cycle", "cycle-only"}:
            loss = cfg.beta_kl * kl if cfg.training_mode == "cycle-only" else loss
            loss = loss + cfg.cycle_weight * cycle
        else:
            post = watermark_loss(post_score, target, cfg.watermark_temperature)
            details["post_codec"] = post
            loss = loss + cfg.post_codec_weight * post
    return loss, details


def optimize(runtime, cfg, examples, output: Path, objective, *, kind: str, eval_prompts=(), identity=None,
             loss_audit=None):
    if not examples:
        raise ValueError("A training budget requires at least one example")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "adapter.pt"
    if checkpoint.exists() and not cfg.resume:
        raise ValueError("Choose a fresh run directory or provide resume")
    if cfg.experiment_tag != "main":
        kind = f"{cfg.experiment_tag}:{kind}"
    signature = {
        "module_pattern": cfg.lora_modules, "rank": cfg.rank, "learning_rate": cfg.learning_rate,
        "experiment_tag": cfg.experiment_tag, "runtime_precision": cfg.runtime_precision,
        "attention_backend": cfg.attention_backend,
        "prefix": cfg.prefix, "seed": cfg.seed, "kind": kind, "codec_id": runtime.codec_id,
        "accumulate": cfg.accumulate, "max_grad_norm": cfg.max_grad_norm, "beta_kl": cfg.beta_kl,
        "cfg": cfg.cfg, "temperature": cfg.temperature, "watermark_temperature": cfg.watermark_temperature,
        "checkpointer": cfg.checkpointer, "top_k": cfg.top_k, "top_p": cfg.top_p,
        "bsc_layers": cfg.bsc_layers, "bsc_strength": cfg.bsc_strength, "identity": identity,
        "training_mode": cfg.training_mode, "cycle_scales": cfg.cycle_scales, "cycle_weight": cfg.cycle_weight,
        "cycle_temperature": cfg.cycle_temperature, "post_codec_weight": cfg.post_codec_weight,
        "dataset": [(x.sample_id, x.prompt, x.group, x.seed, str(x.rgb), sha256(x.rgb)) for x in examples],
        "loss_audit": loss_audit,
    }
    seed_all(cfg.seed)
    adapters = install_lora(runtime.model, cfg.lora_modules, cfg.rank)
    named_params = [(name, parameter) for name, parameter in runtime.model.named_parameters()
                    if parameter.requires_grad]
    param_names = [name for name, _ in named_params]
    params = [parameter for _, parameter in named_params]
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate)
    use_grad_scaler = cfg.experiment_tag == "alt-t4-fp16"
    scaler = torch.cuda.amp.GradScaler(enabled=use_grad_scaler)
    if cfg.checkpointer:
        if runtime.model.checkpointing != "full-block":
            raise ValueError("Upstream full-block checkpointing is unavailable")
        # Infinity gates block checkpointing on its training flag. Keep frozen children in eval mode.
        runtime.model.training = True
    start, results = 0, []
    if cfg.resume:
        saved = torch.load(cfg.resume, map_location="cpu", weights_only=True)
        if saved["signature"] != signature:
            raise ValueError("Resume configuration or RGB manifest differs from checkpoint")
        load_state(adapters, saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        if use_grad_scaler and "grad_scaler" in saved:
            scaler.load_state_dict(saved["grad_scaler"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], device=runtime.device)
        random.setstate(saved["python_rng"])
        name, words, index, flag, remainder = saved["numpy_rng"]
        np.random.set_state((name, np.asarray(words, dtype=np.uint32), index, flag, remainder))
        start, results = saved["step"], saved["metrics"]
        if cfg.steps < start:
            raise ValueError("Requested step budget predates the resume checkpoint")
    initial_lora = {
        name: (adapter.a.detach().clone(), adapter.b.detach().clone())
        for name, adapter in adapters.items()
    }
    for step in range(start, cfg.steps):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(runtime.device)
        torch.cuda.reset_peak_memory_stats(runtime.device)
        began = time.perf_counter()
        numeric, gradients, micro_gradient_audit = {}, {}, []
        for micro in range(cfg.accumulate):
            example = examples[(step * cfg.accumulate + micro) % len(examples)]
            loss, details = objective(example, adapters)
            objective_gradient_audit = details.pop("_gradient_audit", None)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step + 1}")
            micro_record = None if objective_gradient_audit is None else dict(objective_gradient_audit)
            for label, value in {"loss": loss, **details}.items():
                if isinstance(value, list):
                    accumulated = numeric.get(label, [0.0] * len(value))
                    numeric[label] = [a + x / cfg.accumulate for a, x in zip(accumulated, value)]
                else:
                    numeric[label] = numeric.get(label, 0.0) + float(
                        value.detach() if torch.is_tensor(value) else value
                    ) / cfg.accumulate
                if torch.is_tensor(value) and cfg.log_gradient_norms and label != "loss":
                    parts = (torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
                             if value.requires_grad else (None,) * len(params))
                    component_summary = _lora_gradient_summary(parts, param_names)
                    norm = component_summary["all"]["l2_norm"]
                    gradients[label] = (None if norm is None else
                                        (gradients.get(label, 0.0) or 0.0) + norm / cfg.accumulate)
                    if micro_record is not None:
                        micro_record.setdefault("lora_gradients_by_loss", {})[label] = component_summary
                        if label == "watermark":
                            micro_record["watermark_loss_to_lora"] = component_summary
            if micro_record is not None:
                micro_gradient_audit.append(micro_record)
            scaler.scale(loss / cfg.accumulate).backward()
        if use_grad_scaler:
            scaler.unscale_(optimizer)
        gradients_finite = all(
            parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
            for parameter in params
        )
        gradient_none_parameters = sum(parameter.grad is None for parameter in params)
        gradient_nonzero_parameters = sum(
            parameter.grad is not None and bool(torch.count_nonzero(parameter.grad)) for parameter in params
        )
        if use_grad_scaler:
            grad_values = [parameter.grad.detach() for parameter in params if parameter.grad is not None]
            grad_elements = sum(value.numel() for value in grad_values)
            zero_grad_elements = sum(int((value == 0).sum()) for value in grad_values)
            zero_gradient_fraction = zero_grad_elements / grad_elements if grad_elements else 1.0
        else:
            zero_gradient_fraction = None
        grad_norm_a = grad_norm_b = None
        if use_grad_scaler:
            grads_a = [a.grad.detach().float().square().sum() for a, _ in
                       ( (adapter.a, adapter.b) for adapter in adapters.values())
                       if a.grad is not None]
            grads_b = [b.grad.detach().float().square().sum() for _, b in
                       ( (adapter.a, adapter.b) for adapter in adapters.values())
                       if b.grad is not None]
            grad_norm_a = float(torch.stack(grads_a).sum().sqrt()) if grads_a else 0.0
            grad_norm_b = float(torch.stack(grads_b).sum().sqrt()) if grads_b else 0.0
        norm_tensor = torch.nn.utils.clip_grad_norm_(
            params, cfg.max_grad_norm, error_if_nonfinite=not use_grad_scaler
        )
        norm = float(norm_tensor) if torch.isfinite(norm_tensor) else None
        old_scale = float(scaler.get_scale()) if use_grad_scaler else 1.0
        scaler.step(optimizer)
        scaler.update()
        new_scale = float(scaler.get_scale()) if use_grad_scaler else 1.0
        amp_overflow = bool(use_grad_scaler and (new_scale < old_scale or not gradients_finite))
        torch.cuda.synchronize(runtime.device)
        adapter_changed_a = any(not torch.equal(adapter.a.detach(), initial_lora[name][0])
                                 for name, adapter in adapters.items())
        adapter_changed_b = any(not torch.equal(adapter.b.detach(), initial_lora[name][1])
                                 for name, adapter in adapters.items())
        results.append({"step": step + 1, **numeric, "gradient_norm": norm, "loss_gradient_norms": gradients,
                        "grad_norm_A": grad_norm_a, "grad_norm_B": grad_norm_b,
                        "A_changed": adapter_changed_a, "B_changed": adapter_changed_b,
                        "experiment_tag": cfg.experiment_tag, "runtime_precision": cfg.runtime_precision,
                        "attention_backend": cfg.attention_backend, "amp_scale": new_scale,
                        "amp_overflow_skipped_step": amp_overflow,
                        "amp_gradients_finite": gradients_finite,
                        "gradient_none_parameter_count": gradient_none_parameters,
                        "gradient_nonzero_parameter_count": gradient_nonzero_parameters,
                        "amp_zero_gradient_fraction": zero_gradient_fraction,
                        **({"gradient_audit": {"micro_batches": micro_gradient_audit}}
                           if loss_audit is not None and cfg.log_gradient_norms else {}),
                        "step_seconds": time.perf_counter() - began,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(runtime.device),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(runtime.device)})
        if cfg.eval_every and (step + 1) % cfg.eval_every == 0:
            runtime.model.training = False
            target = output / "periodic" / str(step + 1)
            try:
                target.mkdir(parents=True, exist_ok=True)
                for item in eval_prompts:
                    image, _, _ = runtime.generate(item.prompt, item.seed, record=False)
                    image.save(target / (item.sample_id + ".png"))
            finally:
                runtime.model.training = cfg.checkpointer
        name, words, index, flag, remainder = np.random.get_state()
        temporary = checkpoint.with_suffix(".tmp")
        torch.save({
            "signature": signature, "adapter": state(adapters), "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(runtime.device),
            "grad_scaler": scaler.state_dict(),
            "python_rng": random.getstate(), "numpy_rng": (name, words.tolist(), index, flag, remainder),
            "step": step + 1, "metrics": results,
        }, temporary)
        temporary.replace(checkpoint)
    if start == cfg.steps and cfg.resume and not checkpoint.exists():
        from shutil import copyfile
        copyfile(cfg.resume, checkpoint)
    summary = {"trainable_parameters": sum(p.numel() for p in params), "modules": list(adapters),
            "kind": kind, "checkpoint": str(checkpoint), "steps": results}
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    load_state(adapters, saved["adapter"])
    summary["adapter_reload_ok"] = all(
        torch.equal(getattr(adapters[name], key).detach().cpu(), saved["adapter"][name][key])
        for name in adapters for key in ("a", "b")
    )
    if loss_audit is not None:
        audit = _loss_gradient_report(loss_audit, results, enabled=cfg.log_gradient_norms)
        audit_path = output / "loss_gradient_audit.json"
        write_json(audit_path, audit)
        summary["loss_gradient_audit"] = "loss_gradient_audit.json"
        summary["loss_gradient_audit_hash"] = sha256(audit_path)
    write_json(output / "optimization.json", summary)
    return summary


def _loss_gradient_report(loss_audit, results, *, enabled):
    steps = []
    checks = {
        "selected_logit_gradients_connected": [],
        "selected_logit_gradients_finite": [],
        "selected_logit_gradients_nonzero": [],
        "watermark_lora_gradients_connected": [],
        "watermark_lora_gradients_finite": [],
        "watermark_lora_gradient_nonzero": [],
        "full_objective_gradients_connected": [],
        "full_objective_gradients_finite": [],
        "full_objective_gradient_nonzero": [],
    }
    for result in results:
        audit = result.get("gradient_audit")
        if audit is None:
            continue
        steps.append({
            "step": result["step"],
            "mean_watermark_loss": result.get("watermark"),
            "mean_final_soft_aggregate": result.get("soft_aggregate_score"),
            "mean_bridged_score": result.get("mean_score"),
            "full_objective_lora_gradient_norm_before_clip": result.get("gradient_norm"),
            "full_objective_gradient_none_parameter_count": result.get("gradient_none_parameter_count"),
            "full_objective_gradient_nonzero_parameter_count": result.get("gradient_nonzero_parameter_count"),
            "full_objective_gradients_finite": result.get("amp_gradients_finite"),
            "micro_batches": audit["micro_batches"],
        })
        checks["full_objective_gradients_connected"].append(
            result.get("gradient_none_parameter_count") == 0
        )
        checks["full_objective_gradients_finite"].append(result.get("amp_gradients_finite") is True)
        checks["full_objective_gradient_nonzero"].append(
            result.get("gradient_nonzero_parameter_count", 0) > 0
        )
        for micro in audit["micro_batches"]:
            expected = micro["expected_connected_logit_scale_ids"]
            logits_by_scale = micro["logits_by_scale"]
            for scale_id in expected:
                metric = logits_by_scale[str(scale_id)]
                checks["selected_logit_gradients_connected"].append(metric["all_connected"])
                checks["selected_logit_gradients_finite"].append(metric["finite"])
                checks["selected_logit_gradients_nonzero"].append(metric["nonzero"])
            lora = micro.get("watermark_loss_to_lora")
            if lora is not None:
                checks["watermark_lora_gradients_connected"].append(lora["all"]["all_connected"])
                checks["watermark_lora_gradients_finite"].append(lora["all"]["finite"])
                checks["watermark_lora_gradient_nonzero"].append(lora["all"]["nonzero"])
    checked = {name: bool(values) and all(values) for name, values in checks.items()}
    if not enabled or not steps:
        status = "NOT_COLLECTED"
    elif all(checked.values()) and len(steps) == len(results):
        status = "PASS"
    elif not all(checked.values()):
        status = "FAIL"
    else:
        status = "PARTIAL"
    return {
        "schema_version": 1,
        "evidence": "runtime-observed training gradients",
        "status": status,
        "objective": loss_audit,
        "steps": steps,
        "checks": checked,
        "zero_gradient_note": "LoRA A can have zero gradient on the first step because LoRA B initializes to zero; total watermark-to-LoRA gradient must remain nonzero.",
    }


def restore_adapter(runtime, cfg, path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    signature = payload["signature"]
    if runtime.codec_id != signature["codec_id"]:
        raise ValueError("Adapter and runtime profiles use different codec/schedule")
    adapters = install_lora(runtime.model, signature["module_pattern"], signature["rank"])
    load_state(adapters, payload["adapter"])
    return adapters
