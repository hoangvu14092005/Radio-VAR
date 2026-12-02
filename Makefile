PYTHON ?= python
GPU_CONFIG ?= configs/pilot_gpu.yaml
INFINITY_CONFIG ?= configs/infinity_2b.yaml
.PHONY: bootstrap doctor test smoke-cpu smoke-gpu audit feasibility report
bootstrap:
	$(PYTHON) -m pip install -e '.[test]'
	$(PYTHON) scripts/bootstrap.py
doctor:
	$(PYTHON) -m kmbc.cli doctor
test:
	$(PYTHON) -m pytest
smoke-cpu:
	$(PYTHON) -m kmbc.cli smoke-cpu --config configs/smoke_cpu.yaml
smoke-gpu:
	$(PYTHON) -m kmbc.cli smoke-gpu --config $(GPU_CONFIG)
audit:
	$(PYTHON) -m kmbc.cli audit --config $(INFINITY_CONFIG) --static
feasibility:
	$(PYTHON) -m kmbc.cli feasibility --config $(GPU_CONFIG)
report:
	$(PYTHON) -c "from pathlib import Path; print(Path('reports/feasibility.md').read_text(encoding='utf-8'))"
