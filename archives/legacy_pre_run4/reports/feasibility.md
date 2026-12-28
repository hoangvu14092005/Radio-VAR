# KMBC-LoRA V3 · Báo cáo khả thi

**Phiên bản biên tập tài liệu 1.0.0 · 05/12/2026.** Nội dung kết quả dưới đây là snapshot ngày 02/12/2026, không được viết lại thành kết quả mới. Đã có alternate T4 runtime, Stage A và Reader fit sau snapshot; xem [readiness 05/12](reader_readiness_20261205.md). [RCAM-LW](../docs/rcam_lw_reader_v2.md) vẫn là thiết kế chưa thực thi.

**Ngày 02/12/2026 · CONDITIONAL GO**

Tiếp tục kiểm tra kỹ thuật trên máy có CUDA hoạt động. Mã CPU đã chạy, kể cả phép đối chiếu trực tiếp với detector BitMark và bài tập LoRA giả lập. Ba mục tiêu thực nghiệm trên Infinity-2B, gồm dịch chuyển watermark M1, mức sống qua RGB và học lại qua M2, còn chờ dữ liệu thật.

## Môi trường và nguồn

- Windows 10 build 26300, Python 3.10.11 và PyTorch 2.10.0+cpu. PyTorch báo 0 thiết bị CUDA. Windows thấy NVIDIA GeForce RTX 4060 Laptop GPU ở trạng thái Error, PnP Code 43. `nvidia-smi` trên Windows báo quyền không đủ, còn Ubuntu 22.04 WSL báo NVML initialization failed. VRAM sử dụng được chưa đo. [Môi trường](../manifests/environment.json) · [Log phần cứng](logs/gpu_hardware.log).
- Infinity `9f9fcd1de7ead377ddf1106db1249a35f3a59143`, BitMark `dd21db32dc86ac70526229e678a027cc06f5c296` và VAR `78b95394fc5896192e3a003e4b295f8ea743c48f` được clone và kiểm tra lại trong checkout. SHA-256 trọng số lấy từ metadata của snapshot. Các file trọng số chưa có tại máy. [Revisions](../manifests/upstream_revisions.json) · [Checkpoint](../manifests/checkpoints.json) · [Bootstrap](logs/bootstrap.log).
- Đề xuất V2 được đọc sau khi người dùng bổ sung DOCX. V3 chi phối các thay đổi về feature, gradient transfer và tiêu chí M2. [Đối chiếu V2 và V3](../docs/research_decisions.md).

## Kiến trúc và shape

Nguồn Infinity cho profile 2B-reg vuông `1M` có 13 lưới, từ 1×1 tới 64×64. Profile đặt 32 bit codec và tắt patchify. Head hai logits mỗi bit dự kiến cho kích thước `[B,H×W,64]`, sau đó sampler dùng `[B,H×W×32,2]`. Audit source cũng xác nhận cách ghép CFG và phát hiện danh sách bit BSQ không nằm trong giá trị trả về của API AR ở revision đã ghim. [Audit upstream](../docs/upstream_audit.md) · [Bảng shape tĩnh](metrics/audit/source_shapes.json).

**Shape runtime, dtype, VRAM và ảnh sinh thật** chưa có. Lệnh smoke Infinity và feasibility thực tế trả exit 2 ở CUDA preflight. [Infinity smoke](logs/infinity_smoke.log) · [Feasibility](logs/feasibility.log).

## Kết quả đã đo trên CPU

| Kiểm tra | Quan sát | Phạm vi |
|---|---|---|
| Kiểm thử unit và integration | 28 bài đạt, 0 bài lỗi, 0 bỏ qua | Toán học, wiring CPU và API detector upstream |
| Feature và layout | Feature per-image nhất quán ở xác suất 0/1, bỏ cạnh 1×1, chuyển layout patchify/bit ordering qua test | Tensor kiểm thử |
| Kỳ vọng soft | Sai số tuyệt đối lớn nhất 0,01060 trên 30.000 mẫu Monte Carlo | Bit sinh từ xác suất được biết trước |
| Reader và ngưỡng | QR trực chuẩn, trọng số hiệu dụng và serialization qua test. Tập giả lập N=32 không cho ngưỡng 1% hữu hạn | Kỹ thuật trên CPU |
| LoRA giả lập | Soft score trung bình từ khoảng 0,0000011 lên 5,3795 sau 12 cập nhật. Gradient norm cuối 0,5088 | Objective synthetic, không có codec |
| Affine bridge minh họa | Khôi phục slope 2, intercept 0,5 và RMSE chuẩn hóa 0 trên 20 cặp của quan hệ affine đã tạo trước | Quan hệ số học giả lập |
| Trộn ảnh | 5/100 vị trí ở cấu hình 5%, giữ thứ tự và bỏ teacher code | Manifest synthetic |
| Factorized head minh họa | Với 10.000 cặp, tỷ lệ hai bit bằng nhau là 100% ở teacher giả lập và 50,75% ở student lấy mẫu độc lập. Marginal mỗi bit khoảng 50% ở cả hai bên | Phản ví dụ về joint dependence trong mô hình toy |
| VAR tokenizer | Checkpoint chính thức đã được đối chiếu SHA-256 và mã hóa một ảnh hình học trên CPU, trả đủ 10 scale | Kiểm tra codec độc lập |
| BitMark F4 | Detector chính thức cho chuỗi kiểm soát tỷ lệ green 0,8 và z-score 1,34164. V3 khớp tỷ lệ trên hai chuỗi kiểm thử | Parity detector CPU |

[Log kiểm thử](logs/pytest.log) · [Kết quả smoke CPU dạng JSON](metrics/cpu/synthetic_smoke.json).

## Kết quả thực nghiệm Infinity cần bổ sung

| Hạng mục | Kết quả trong đợt này |
|---|---|
| Codec retention, JPEG/resize/crop/blur/noise, chọn scale | Chưa có ảnh thật để sinh CSV/heatmap theo scale, kiểm tra Stage A/B hoặc đo độ dịch chuyển mất qua codec. |
| Hard Reader | Kiểm thử CPU đạt. Chưa hiệu chuẩn trên RGB thật. |
| Bridge held-out và gradient-transfer | Mã thực thi và kiểm thử thống kê đã có, chưa chạy trên Infinity hoặc checkpoint LoRA thật. |
| M1 detection, CLIP, FID, KID, LPIPS | Chưa có ảnh sạch và watermark thật để đo. |
| BitMark reproduction | Đối chiếu detector CPU đạt. GPU baseline exit 2. Worker gọi upstream fork qua harness riêng, cần xác minh tương đương trước khi so công bố. |
| M2 và signal transfer A–E | Có luồng RGB/prompt cho cả pilot LoRA và native FSDP. Chưa train seed thật nào, chưa đo tỷ lệ nhiễm 5% hoặc 10%. |
| GPU latency, peak VRAM, chi phí train | Chưa đo. |
| Cycle | Đã kiểm tra đường gradient qua codec giả lập trên CPU. CLI cần CUDA để kiểm tra lại với Infinity. |

[BitMark GPU](logs/bitmark_gpu.log) · [Cycle gate](logs/cycle_gate.log) · [VAR CPU](logs/var_cpu.log).

## Gate

| Gate | Trạng thái | Bằng chứng cần thêm |
|---|---|---|
| G0 · Architecture/runtime | BLOCKED | CUDA, checkpoint và ảnh smoke chính thức |
| G1 · Hard Reader | INCONCLUSIVE | Đọc và lặp lại trên ảnh RGB thật |
| G2 · Features và codec | BLOCKED | Cặp generated bits/RGB và độ dịch chuyển định lượng |
| G3 · Bridge và gradient response | BLOCKED | Bridge held-out và nhiều update LoRA full AR |
| G4 · M1 ở chất lượng chấp nhận được | BLOCKED | TPR/FPR và quality cùng cấu hình |
| G5 · Cycle utility | NOT_RUN | Gradient được xác minh và phép so với no-cycle |
| G6 · M2 radioactivity | NOT_RUN | Đối chứng 0%, mức nhiễm ghép cặp và đủ seed |
| G7 · BitMark matched quality | BLOCKED | Baseline sinh ảnh thật và ngưỡng riêng của hai detector |

[Gate JSON](metrics/pilot_gate/gates.json) · [Tiêu chí khai báo trước](../configs/base.yaml).

## Quyết định

Về lý thuyết, watermark thống kê và LoRA cho phép đặt giả thuyết có thể kiểm định. Về triển khai, bộ phận CPU hoạt động trong các case đã đo và phần tích hợp GPU cần được chạy lần đầu trên máy phù hợp. Về tài nguyên, môi trường hiện tại chưa cho phép chạy Infinity. Hiệu quả M1, codec survival và M2 vẫn để ngỏ. Bước kế tiếp có giá trị nhất là chạy một ảnh Infinity chính thức có cùng seed với bản instrumented, rồi làm pilot 32 ảnh để kiểm tra codec và đường dữ liệu trước khi hiệu chuẩn quy mô lớn.
