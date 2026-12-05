# Giới hạn hiện tại

**Phiên bản tài liệu 1.2.0 · 05/12/2026.** [Readiness có số liệu và nguồn](../reports/reader_readiness_20261205.md) · [Recovery và R0 rerun](../reports/rcam_r0_recovery_20261205.md).

- Máy local dùng CPU; đã có inference/codec alternate T4 FP16/SDPA, Stage A clean 32 mẫu trên 13 scale và Reader pilot fit 0/1/2. Các kết quả này không thay gate primary BF16/FlashAttention. Bridge/gradient transfer watermark, hiệu quả M1, học lại M2 và chất lượng nghiên cứu trong chuỗi hiện tại còn thiếu execution evidence.
- Các receipt alternate chỉ mô tả đúng cấu hình/ngân sách của chúng. Không ngoại suy sức chứa full research, tính tương đương primary hoặc hiệu quả watermark từ runtime/training smoke. Stage A raw trace archive còn thiếu nên replay toàn bộ audit từ raw chưa hoàn chỉnh.
- BitMark detector đã đối chiếu trên bit CPU. Trình sinh baseline gọi API từ fork ghim riêng và cần smoke GPU. Sự tương đương với toàn bộ giao thức công bố cần được xem xét riêng.
- Cycle và post-codec có kiểm tra gradient trước khi tối ưu. Kiểm thử CPU dùng codec giả lập. Cycle Infinity và M2 full FSDP còn cần xác nhận trên CUDA. Huấn luyện chéo kiến trúc nằm ngoài thử nghiệm Infinity mặc định.
- `extract-quality` đọc ảnh bằng Inception, CLIP và LPIPS tùy chọn từ trọng số local. `quality` tổng hợp kết quả. Chạy trên ảnh nghiên cứu cần chuẩn bị cùng nguồn tham chiếu và lưu hash extractor.
- Công cụ kiểm tra trùng prompt chuẩn hóa, group và hash file RGB y hệt. Với corpus thật, group phải được lập từ nguồn/ảnh gốc và gom near-duplicate trước khi lập manifest.
- M2 pilot LoRA chỉ cho phép kết luận trong chính ngân sách LoRA. Cần ít nhất ba seed và nhánh 0% đối chứng ở mỗi mức nhiễm, sau đó mới cân nhắc phép so full fine-tuning theo công bố.
- Key tạo direction cho bộ đọc, giúp đo tính đặc hiệu thực nghiệm. File Reader chứa tham số phát hiện nhạy cảm và nên giữ trong thư mục riêng.
- [RCAM-LW](rcam_lw_reader_v2.md) có preflight R0 và 25 test R0; chưa có module fit/score hoặc efficacy. Đã khôi phục đủ 376 pilot PNG/trace và xác minh 408 RGB gồm Stage A. Trước hard RGB replay R1 còn cần codec encoding hoặc cache post-RGB đã xác minh; raw AR bits không thay được. Full-data gate BLOCKED vì sáu role RCAM mới chỉ có prospective metadata, chưa sinh ảnh/Student runs. Reference code trong proposal không thay implementation R1–R5.
- Hiện thiếu Student pilot signal: R-prior chỉ tối ưu dưới giả định delta đều. Scale weighting không sửa channel dominance nội bộ, không khôi phục tín hiệu đã mất qua tokenizer, không bảo đảm chống distribution shift.
- Ngưỡng ảnh N=100 ở alpha=1% không chứng minh FPR thực tế hoặc model-level FPR. Model-level rank calibration cần independent clean Student training runs; nhiều ảnh của một run không đủ thay thế. Khi ngân sách không đủ, báo exploratory/INCONCLUSIVE thay vì promote Reader.
