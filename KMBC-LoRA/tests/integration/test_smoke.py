import json
from pathlib import Path

import torch

from kmbc.cli import main


ROOT = Path(__file__).resolve().parents[2]


def test_smoke_writes_real_cpu_receipt(tmp_path):
    assert main(["smoke-cpu", "--config", str(ROOT / "configs/smoke_cpu.yaml"), "--output", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "synthetic_smoke.json").read_text())
    assert data["scope"] == "synthetic CPU only"
    assert data["lora_toy_final_soft_score"] > data["lora_toy_initial_soft_score"]
    assert data["factorized_counterexample"]["teacher_match_fraction"] == 1
    assert data["factorized_counterexample"]["factorized_student_match_fraction"] < .55
    assert data["tiny_calibration_value"] is None


def test_real_run_returns_explicit_blocker_when_no_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    exit_code = main(["generate", "--config", str(ROOT / "configs/pilot_gpu.yaml"), "--output", str(tmp_path)])
    assert exit_code == 2
    data = json.loads((tmp_path / "generate.result.json").read_text())
    assert data["status"] == "BLOCKED" and "CUDA" in data["reason"]
