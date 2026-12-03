"""Strict YAML configuration for the supported research profiles."""
from dataclasses import dataclass, field, fields
import math
from pathlib import Path
from typing import get_type_hints

import yaml


@dataclass(frozen=True)
class Gates:
    bridge_min_pearson: float = 0.30
    bridge_min_spearman: float = 0.25
    bridge_max_nrmse: float = 1.0
    response_min_directional_agreement: float = 0.60
    min_bridge_pairs: int = 100
    min_update_pairs: int = 30
    min_final_examples_per_arm: int = 1000
    max_fpr: float = 0.02
    min_m1_tpr: float = 0.50
    min_student_seeds: int = 3
    min_codec_pearson: float = 0.30
    min_feature_variance: float = 1e-6
    max_clip_loss: float = 0.02
    max_kid_increase: float = 0.01
    min_cycle_delta: float = 0.0
    min_bitmark_advantage: float = 0.0


@dataclass(frozen=True)
class Config:
    profile: str = "gpu-pilot"
    # Alternate runtime settings are explicitly isolated from the pinned main path.
    experiment_tag: str = "main"
    runtime_precision: str = "bf16"
    attention_backend: str = "upstream"
    seed: int = 42
    output: str = "outputs/pilot"
    pn: str = "1M"
    pn_ratio: float = 1.0
    cfg: float = 3.0
    temperature: float = 1.0
    top_k: int = 900
    top_p: float = 0.97
    vae_bits: int = 32
    patchify: bool = False
    checkpointer: bool = False
    model: str = "checkpoints/infinity_2b_reg.pth"
    tokenizer: str = "checkpoints/infinity_vae_d32reg.pth"
    text_encoder: str = "checkpoints/flan-t5-xl"
    prompts: str = ""
    images: str = ""
    clean: str = ""
    marked: str = ""
    calibration: str = ""
    soft_calibration: str = ""
    threshold_data: str = ""
    bridge_fit: str = ""
    bridge_validation: str = ""
    gradient_updates: str = ""
    m2_calibration: str = ""
    reader: str = ""
    bridge: str = ""
    adapter: str = ""
    full_student_receipt: str = ""
    resume: str = ""
    key_file: str = ""
    groups: list[str] = field(default_factory=lambda: ["F0"])
    scales: list[int] = field(default_factory=list)
    projected: int = 0
    cyclic: bool = True
    centered: bool = False
    keyed_pairs: bool = False
    alpha: float = 0.01
    max_images: int = 32
    rank: int = 4
    steps: int = 4
    accumulate: int = 1
    log_gradient_norms: bool = False
    eval_every: int = 0
    eval_prompts: str = ""
    learning_rate: float = 0.0001
    max_grad_norm: float = 1.0
    beta_kl: float = 0.1
    margin: float = 0.5
    watermark_temperature: float = 1.0
    lora_modules: str = r"^head$"
    training_mode: str = "no-cycle"
    cycle_scales: list[int] = field(default_factory=list)
    cycle_weight: float = 0.1
    cycle_temperature: float = 0.1
    post_codec_weight: float = 1.0
    prefix: str = "teacher-forced"
    bsc_layers: int = 0
    bsc_strength: float = 0.0
    contamination: int = 0
    bitmark_python: str = ""
    bitmark_scales: int = 0
    bitmark_delta: float = 2.0
    bitmark_generation: str = ""
    wrong_key_files: list[str] = field(default_factory=list)
    selection_plan: str = ""
    student_seeds: list[int] = field(default_factory=list)
    select_top: int = 3
    score_stage_inputs: str = ""
    quality_scores: str = ""
    quality_reference: str = ""
    quality_inception: str = ""
    quality_clip: str = ""
    quality_lpips: str = ""
    quality_device: str = "cpu"
    var_device: str = "cpu"
    distributed_epochs: int = 1
    distributed_processes: int = 1
    distributed_local_batch: int = 1
    distributed_workers: int = 1
    bitmark_comparison: str = ""
    gates: Gates = field(default_factory=Gates)


def load_config(path: Path | None) -> Config:
    def resolve(p: Path, seen: set[Path]) -> dict:
        p = p.resolve()
        if p in seen:
            raise ValueError("Circular YAML inheritance")
        settings = yaml.safe_load(p.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise ValueError("Configuration must be a YAML mapping")
        parent = settings.pop("extends", None)
        inherited = resolve(p.parent / parent, seen | {p}) if parent else {}
        if "gates" in settings and "gates" in inherited:
            settings["gates"] = {**inherited["gates"], **settings["gates"]}
        return {**inherited, **settings}

    def typed(cls, values):
        if not isinstance(values, dict):
            raise ValueError(f"{cls.__name__} must be a mapping")
        hints = get_type_hints(cls)
        unknown = values.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration entries: {sorted(unknown)}")
        for key, item in values.items():
            expected = hints[key]
            if expected is Gates:
                values[key] = typed(Gates, item)
            elif expected in (list[int], list[str]):
                subtype = expected.__args__[0]
                if type(item) is not list or any(type(x) is not subtype for x in item):
                    raise ValueError(f"Invalid list type for {key}")
            elif expected is float:
                if type(item) not in (int, float) or not math.isfinite(item):
                    raise ValueError(f"{key} must be a finite number")
            elif type(item) is not expected:
                raise ValueError(f"Invalid type for {key}: expected {expected.__name__}")
        return cls(**values)

    cfg = typed(Config, resolve(path, set()) if path else {})
    if cfg.profile not in ("cpu-smoke", "gpu-pilot", "full-research"):
        raise ValueError("Unknown execution profile")
    if cfg.experiment_tag not in {"main", "alt-t4-fp16"}:
        raise ValueError("experiment_tag must be 'main' or 'alt-t4-fp16'")
    if cfg.experiment_tag == "main" and (cfg.runtime_precision, cfg.attention_backend) != ("bf16", "upstream"):
        raise ValueError("Main experiments use the pinned bf16/upstream runtime")
    if cfg.experiment_tag == "alt-t4-fp16" and (cfg.runtime_precision, cfg.attention_backend) != ("fp16", "sdpa"):
        raise ValueError("alt-t4-fp16 requires fp16 precision and SDPA attention")
    if (min(cfg.max_images, cfg.steps, cfg.accumulate, cfg.vae_bits, cfg.rank, cfg.select_top) < 1
        or min(cfg.top_k, cfg.projected, cfg.bsc_layers, cfg.eval_every) < 0
        or not 0 < cfg.alpha < 1 or not 0 <= cfg.top_p <= 1 or not 0 <= cfg.bsc_strength <= 1
        or min(cfg.temperature, cfg.watermark_temperature, cfg.learning_rate, cfg.max_grad_norm) <= 0
        or cfg.beta_kl < 0 or cfg.margin < 0 or cfg.pn_ratio <= 0
        or not 0 <= cfg.contamination <= 100 or cfg.seed < 0):
        raise ValueError("Invalid experiment budget, sampling, or training parameter")
    if min(cfg.cycle_weight, cfg.post_codec_weight) < 0 or cfg.cycle_temperature <= 0:
        raise ValueError("Invalid codec loss coefficients")
    if min(cfg.distributed_epochs, cfg.distributed_processes, cfg.distributed_local_batch, cfg.distributed_workers) < 1:
        raise ValueError("Distributed budgets must be positive")
    return cfg
