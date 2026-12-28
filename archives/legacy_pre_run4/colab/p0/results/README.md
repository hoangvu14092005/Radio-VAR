# Stage 0 · T4 fallback artifacts

**Documentation version 1.0.0 · 2026-12-05.** The artifact descriptions below retain their original scope. For later Stage A/Reader-fit evidence and its limits, see [Reader readiness](../../../reports/reader_readiness_20261205.md). [RCAM-LW](../../../docs/rcam_lw_reader_v2.md) is a planned Reader comparison, not an outcome of these runtime/training smoke artifacts.

These are exploratory `alt-t4-fp16` artifacts from Google Colab, not primary BF16 benchmark results.

## Runtime smoke (`stage0_alt_t4_runtime/`)

- `smoke-gpu.result.json`: command receipt; status PASS.
- `alt_t4_fp16.result.json`: alternate runtime summary; 13 scales, SDPA/FP16, not primary benchmark.
- `alt_t4_fp16.png`: generated 1024×1024 smoke image.
- `source_shapes.json`, `runtime_shapes.json`, `lora_candidates.json`: source/runtime shapes and candidate linear modules.

## Training smoke (`stage0_alt_t4_training/`)

- `train-m1.result.json`, `optimization.json`, `adapter.pt`: 20-step ordinary-control LoRA stability smoke, rank 4 on `head`, `pn=0.06M`, one mirrored fixture image.
- `alt_t4_fp16_train_stability.yaml`, `alt_t4_fp16_train.yaml`, `alt_t4_smoke.jsonl`, `alt_t4_smoke/`: config and tiny engineering fixture. The mirrored fixture is not research data.

These runs demonstrate exploratory pipeline execution only. They do not establish watermark effectiveness or pass the primary BF16 runtime gate. Checkpoints for Infinity/T5 are intentionally not included.
