# Radio-VAR · KMBC-LoRA V3

**Phiên bản tài liệu 1.5.2 · 10/12/2026.** [Kế hoạch hai máy 10–12/12](docs/plan_20261210.md) · [Danh mục tài liệu](docs/README.md) · [Lịch sử thay đổi](docs/documentation_changelog.md).

KMBC-LoRA kiểm tra một watermark zero-bit trên Infinity-2B. M1 là mô hình sinh ảnh được gắn LoRA. M2 học từ ảnh RGB M1 và prompt bằng loss sinh ảnh thông thường. Nghiên cứu đo riêng khả năng phát hiện ảnh M1, mức tín hiệu còn sau vòng codec và mức student M2 học lại. Phép so chính ở mức trộn 5% và 10% dùng BitMark và ngân sách chất lượng chung.

**Tình trạng rà ngày 05/12/2026**. Đã có runtime alternate `alt-t4-fp16`, audit clean 13 scale và Reader A/F0 fit trên scale 0/1/2, giữ 96 đặc trưng. Đây chưa là kết quả so sánh watermark ba scale hoặc radioactivity M2; primary BF16 vẫn cần bằng chứng riêng. [Readiness và số liệu](reports/reader_readiness_20261205.md). [Báo cáo 02/12](reports/feasibility.md) giữ nguyên phạm vi lịch sử.

**Hướng Reader tiếp theo — RCAM-LW**. Có [đặc tả Reader v2](docs/rcam_lw_reader_v2.md), [hướng dẫn R0–R5](docs/rcam_lw_implementation_plan.md) và công cụ R0. [Recovery/R0 rerun](reports/rcam_r0_recovery_20261205.md) lấy đủ 376 pilot PNG/trace, xác minh 408 RGB gồm Stage A và khóa prospective ledger 1.832 group mới. [R1 đã PASS](reports/rcam_r1_20261205.md): Colab re-encode 376/376 RGB bằng đúng codec baseline, cache/parity và frozen anchors đạt; diagnostics chỉ trên hard32 cũ (in-sample). Chưa fit RCAM hoặc trọng số mới; dừng trước R2, chưa train M1/M2. Full-data gate vẫn BLOCKED vì dữ liệu RCAM mới chưa sinh/train. Giữ kiến trúc Infinity → M1 LoRA → RGB → M2, key/carrier và baseline; rà từng bước trước khi tiếp tục.

**Bổ sung feature comparison ngày 06/12/2026**. Đã nhập [kết quả F1–F4](reports/feature_comparison_import_20261206.md) từ ZIP người dùng: 32 ảnh clean theo receipt, 52 dòng group/scale, 561 phép tính lại aggregate khớp. F2 scale 12 có codec Pearson 0,6472 và robustness 0,8268 nhưng NRMSE 5,5633; chưa có kiểm tra watermark theo key, raw replay hoặc Reader mới. Baseline và điểm dừng trước R2/M1/M2 giữ nguyên.

**Sanity trước training**. Có [protocol nhúng/gradient F1 scale 2](docs/embedding_sanity_protocol.md), [execution report](reports/embedding_sanity_20261206.md) và [RCAM plan đã đồng bộ](docs/rcam_lw_implementation_plan.md). CUDA-v2 đã hoàn tất 16 cặp: numerical PASS; kappa .25 tăng hậu RGB 6/8 nhóm, nhưng specificity yếu và pixel distortion lớn. Chưa duyệt cấu hình/train; M1/M2/R2 vẫn chưa chạy.

**P2 Recovery ngày 10/12.** Hai vòng G4 đều `FAIL_NO_WINNER`. F1 `[2, 6, 8, 12]` ở `kappa=0.50` là ứng viên để Minh kiểm tra Reader và Vũ chuẩn bị P3 cùng thử nghiệm khả thi LoRA. Ở Crop 10%, ứng viên đạt TPR 43,75% và FPR đo được 4,17% tại ngưỡng hiệu chuẩn danh nghĩa 1% trên development. [Kết quả đã đối chiếu](reports/p2_recovery_20261210.md)

## Bố cục

```text
Radio-VAR/
├── configs/                         # CPU, GPU pilot và full research
├── manifests/                       # Nguồn, checkpoint, phiên bản và môi trường
├── third_party/{Infinity,BitMark,VAR}/
├── src/kmbc/
│   ├── adapters/                    # Infinity, codec, sampler, BitMark, VAR
│   ├── features/                    # F0–F5
│   ├── reader/                      # Hard/soft Reader, khóa, projection, bridge, ngưỡng
│   ├── training/                    # LoRA M1, RGB-only M2, loss, prefix và cycle qua codec
│   ├── data/                        # Manifest ảnh/prompt, trace, split, trộn ảnh
│   ├── evaluation/                  # Codec và scale, detection, chất lượng, signal transfer
│   └── cli.py
├── scripts/                         # Bootstrap và các lệnh từng giai đoạn
├── tests/{unit,integration}/
├── docs/
├── reports/{metrics,figures,logs}/
└── data/  checkpoints/  outputs/    # Tài nguyên cục bộ ngoài Git
```

## Chạy CPU

Clone nhánh `main` cùng ba submodule Infinity, BitMark và VAR. Chạy các lệnh cài đặt và kiểm thử ngay tại gốc `Radio-VAR`.

```bash
git clone --recurse-submodules https://github.com/hoangvu14092005/Radio-VAR.git
cd Radio-VAR
```

Nếu đã clone, cập nhật các submodule bằng `git submodule update --init --recursive`. Môi trường CPU có thể chạy riêng với GPU.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[test,bitmark-detector]'
.\.venv\Scripts\python.exe scripts/bootstrap.py
.\.venv\Scripts\python.exe -m kmbc.cli doctor
.\.venv\Scripts\python.exe -m pytest -q -rs
.\.venv\Scripts\python.exe -m kmbc.cli smoke-cpu --config configs/smoke_cpu.yaml
.\.venv\Scripts\python.exe -m kmbc.cli audit --config configs/infinity_2b.yaml --static
```

Trên Linux dùng `.venv/bin/python` hoặc `make bootstrap`, `make test` và `make smoke-cpu`. Cài `.[bitmark-detector]` nếu muốn đối chiếu trực tiếp upstream detector trong test. `scripts/bootstrap.py` ghi đúng ba commit tại [manifest](manifests/upstream_revisions.json).

## Chạy trên máy Linux có CUDA

Tạo môi trường riêng cho Infinity và BitMark. Đối chiếu yêu cầu CUDA/PyTorch/FlashAttention với driver và các file `requirements.txt` tại upstream đã ghim. Infinity ghi PyTorch 2.5.1 và FlashAttention trong danh sách yêu cầu, BitMark có lockfile và fork riêng. Môi trường đó vẫn cần xác minh trên GPU. Các lệnh dưới dùng interpreter của môi trường Infinity.

```bash
python -m pip install -e '.[test]'
python scripts/bootstrap.py
python -m kmbc.cli doctor --output outputs/gpu-doctor
python -m kmbc.cli checkpoints --fetch
python -m kmbc.cli smoke-gpu --config configs/infinity_2b.yaml
python -m kmbc.cli feasibility --config configs/pilot_gpu.yaml
```

Lệnh tải xác minh SHA-256 của checkpoint. Ba thành phần chiếm tổng cộng khoảng 21,8 GB theo metadata. Feasibility trên GPU chạy mẫu Infinity chính thức và mẫu có trace. Profile GPU pilot cấp 32 prompt thử pipeline. Đặt `prompts` thành manifest của phép đo riêng khi cần. Các phép fit/train/eval tiếp theo được gọi riêng theo tập dữ liệu và gate. [Giao thức thí nghiệm](docs/experimental_protocol.md).

### Các điểm vào từng giai đoạn

```bash
python -m kmbc.cli generate --config configs/pilot_gpu.yaml
python -m kmbc.cli audit-features --config configs/feature_audit.yaml
python -m kmbc.cli fit-reader --config configs/feature_audit.yaml
python -m kmbc.cli fit-bridge --config configs/bridge.yaml
python -m kmbc.cli train-m1 --config configs/lora_no_cycle.yaml
python -m kmbc.cli gradient-transfer --config configs/bridge.yaml
python -m kmbc.cli select-scales --config configs/feature_audit.yaml
python -m kmbc.cli evaluate-m1 --config configs/lora_no_cycle.yaml
python -m kmbc.cli baseline-bitmark --config configs/bitmark_baseline.yaml
python -m kmbc.cli evaluate-bitmark --config configs/bitmark_baseline.yaml
python -m kmbc.cli extract-quality --config configs/lora_no_cycle.yaml
python -m kmbc.cli quality --config configs/lora_no_cycle.yaml
python -m kmbc.cli compare --config configs/bitmark_baseline.yaml
python -m kmbc.cli train-m2 --config configs/radioactivity.yaml
python -m kmbc.cli prepare-m2-full --config configs/radioactivity_full.yaml --full-budget
python -m kmbc.cli train-m2-full --config configs/radioactivity_full.yaml --full-budget
python -m kmbc.cli evaluate-m2 --config configs/radioactivity.yaml
python -m kmbc.cli summarize-m2 --config configs/radioactivity.yaml
python -m kmbc.cli signal-transfer --config configs/radioactivity.yaml
```

Các YAML mẫu để trống đường dẫn tập calibration và test, checkpoint adapter và khóa. Dùng file local kế thừa YAML mẫu và điền các trường theo giao thức. Dùng `--output` nếu muốn đổi nơi lưu. CLI trả `0 PASS`, `1 FAIL`, `2 BLOCKED`, `3 INCONCLUSIVE` và `4 NOT_RUN` cùng receipt JSON. Profile full-research cần `--full-budget`.

Các kết quả từng chạy và khoảng trống nằm trong báo cáo. Git bỏ qua checkpoint, ảnh nghiên cứu, khóa và bộ đọc riêng tư. Các upstream là submodule, có lịch sử và giấy phép riêng.

VAR có đường chạy độc lập. Sau khi chuẩn bị manifest RGB, chạy `python -m kmbc.cli checkpoints-var --fetch` và `python -m kmbc.cli audit-var --config configs/var_extension.yaml`. Cấu hình VAR không bật trong nghiên cứu Infinity.
