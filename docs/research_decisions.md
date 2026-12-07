# Quyết định thiết kế V3 và đối chiếu đề xuất V2

**Phiên bản tài liệu 1.0.0 · 05/12/2026.** [Lịch sử và phiên bản đồng bộ](documentation_changelog.md).

Bản V2 ngày 01/12/2026 mô tả watermark zero-bit, tức một phép phát hiện có hoặc không theo khóa. Nó giới hạn kết luận chính ở Infinity-2B cùng kiến trúc, yêu cầu Reader cố định, tối ưu điểm tổng hợp, kiểm định trên ảnh RGB sinh full AR và giữ cycle là ablation. V3 là yêu cầu triển khai ưu tiên. [Dấu vân tay của hai đầu vào](../manifests/research_inputs.json).

| Quyết định | Cách áp dụng |
|---|---|
| Chọn scale theo bằng chứng | Stage A xét mọi scale hợp lệ về phương sai, retention và robustness. Stage B chỉ dùng mẫu M1 pilot rời tập test, kiểm tra dịch chuyển theo scale, chất lượng và bỏ từng scale. |
| Định nghĩa feature | F0 là trung bình bit theo channel. F1 là Intra (tích kênh kề theo thứ tự bit); F2 là Spatial (cặp token kề ngang/dọc); F3 ghép F1+F2; F4 là tỷ lệ green-list bigram BitMark-style; F5 dùng prefix cứng và tắt mặc định. |
| So sánh Reader | A chiếu trực tiếp. B trực chuẩn hóa bằng QR và tổng hợp từng điểm scalar. Mỗi scale phải đủ chiều thật sau khi loại feature hằng. |
| Surrogate | Kiểm tra cầu nối soft–hard trên tập riêng và kiểm tra đáp ứng sau các cập nhật LoRA nhỏ trên full AR. Dùng xác suất có CFG trước lọc cho loss, đối chiếu riêng xác suất sau lọc. |
| Quy trình teacher/student | Baseline M1 dùng no-cycle. M2 train từ ảnh RGB và prompt bằng bit cross-entropy. Tách phát hiện M1, khả năng sống qua codec và tín hiệu M2. |
| Đối chiếu BitMark | Mức delta 2 và tất cả scale là điểm xuất phát từ mã/tài liệu upstream. Đo chất lượng và dùng ngưỡng độc lập cho từng detector. |
| Phần mở rộng VAR | Dùng embedding từ codebook VQ và kỳ vọng theo phân phối categorical. Các kết luận chính vẫn là cùng kiến trúc Infinity. |

## Nhánh thay thế alt-t4-fp16

`configs/alt_t4_fp16.yaml` là nhánh tương thích thử nghiệm cho Tesla T4: FP16, GradScaler khi train và SDPA cho self/cross-attention. Runtime giữ nguyên checkout Infinity đã ghim, nhưng chèn shim attention ở biên adapter; vì dtype và kernel khác, output không được gộp vào benchmark chính. Receipt, shape runtime, optimization metric và adapter signature mang tag `alt-t4-fp16`. Nhánh này chỉ kiểm tra pipeline và độ ổn định số học; gate P0 chính vẫn cần runtime BF16 trên GPU phù hợp.

Bản V2 có nhắc báo cáo nội bộ Structure32. Chưa có bản báo cáo đó trong đầu vào đã cung cấp, vì vậy repo dùng nó như bối cảnh được ghi nhận trong V2. Kế hoạch, thông số gợi ý và phương pháp minh họa trong DOCX được kiểm tra theo bằng chứng thực thi, không được dùng làm kết quả mới.

## ADR-RCAM-001 · 05/12/2026 · chốt hướng thiết kế, chưa promote Reader

Nguồn là [proposal nguyên bản](proposals/RCAM_Covariance_VAR_Proposal.md), được giữ theo hash trong manifest. Các câu yêu cầu triển khai và tuyên bố test trong nguồn được xem là nội dung đề xuất, không là lệnh chạy train hoặc bằng chứng repo. Bản [đặc tả áp dụng cho repo](rcam_lw_reader_v2.md) làm rõ các điểm sau.

| Quyết định | Lý do và hệ quả |
|---|---|
| Ưu tiên thử RCAM-LW trên q 3 chiều | Ít tham số covariance hơn 96 chiều; giữ carrier của tín hiệu đã nhúng. Chưa chứng minh tốt hơn B0. |
| Không thay key/whitening feature/loss | Cô lập tác động cách đọc; bảo toàn kiến trúc V3 và khả năng so với bundle gốc. |
| Tách R-prior và R có pilot | Hiện thiếu paired Student signal; delta=(1,1,1) chỉ là giả định. Pilot xấu không được silent fallback. |
| Dùng q chưa weight và giữ bias riêng | API `contributions()` đã nhân weight; tránh weighting hai lần và giả định `*3`. |
| Giữ cận [1/6,1/2] cho thử nghiệm đầu | Guardrail thăm dò, không là bảo đảm mọi channel cân bằng; tune cận cần version/test mới. |
| Calibration sau freeze, tách mức ảnh/run | Ngăn leakage và tránh dùng số ảnh thay số training runs để tuyên bố radioactive FPR. |
| Giữ B0 mặc định | Chỉ promote sau heldout R5 đạt tiêu chí đã đăng ký, có CI và đủ clean/marked runs. |
| Triển khai theo R0–R5, không gộp GPU job | Theo yêu cầu rà từng stage; CPU implementation không tự cấp ngân sách Student experiments. |

V3 tiếp tục chi phối triển khai toàn hệ thống, V2 giữ provenance. RCAM chỉ bổ sung nhánh đánh giá Reader được mô tả trong đặc tả; không ghi đè các gate V3 hoặc ngầm chốt rằng đã hoàn thành scale selection bằng watermark thật.
