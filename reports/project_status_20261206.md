# Radio-VAR · tổng hợp thực nghiệm ngày 06/12/2026

**Quyết định hiện tại — giữ F1 scale 2, κ=0,25 làm đối chứng phát triển. Chưa duyệt train M1/M2.** Trên cùng 8 prompt và seed, cả hai mức nhúng đều tăng điểm ở mã sinh ban đầu. Sau khi xuất ảnh và đọc lại, tín hiệu yếu đi và key đúng ít khi nổi bật hơn các key sai.

![Số nhóm có tín hiệu ở từng bước](figures/sanity_gpu_v2_groups.svg)

| Trên 8 nhóm đánh giá | κ=0,25 | κ=0,5 |
|---|---:|---:|
| Điểm tăng trung bình trước → sau RGB | +0,390 → +0,130 | +0,786 → −0,056 |
| Trung vị mức tăng sau RGB | +0,068 | +0,302 |
| Độ lệch pixel trung bình (MAE trên 255) | 25,19 | 26,51 |
| PSNR trung bình | 16,06 dB | 15,69 dB |

Ở κ=0,5, có ảnh giảm tới 1,347 điểm, đủ kéo trung bình xuống dưới 0 dù đa số ảnh tăng. Cả 16 cặp đều có PSNR dưới mốc theo dõi 25 dB. Chưa có đánh giá chất lượng ngữ nghĩa hoặc ngưỡng độc lập để ước lượng tỷ lệ báo nhầm.

| Mốc theo kế hoạch | Kết quả đã có | Phần còn mở |
|---|---|---|
| Kiểm tra nền và Stage 0 | Source audit và smoke tổng hợp đạt. Colab T4 FP16/SDPA sinh ảnh 1024×1024, 13 scale | Profile chính BF16/FlashAttention và đối chứng BitMark cùng chất lượng |
| Stage A và Stage 1–3 | 32 ảnh sạch × 13 scale. Chọn F0 tại 0/1/2. Reader fit hard/soft/threshold trên 32/32/100 nhóm, ngưỡng 1,93197. Sai số xác suất prefix tối đa 0,000839 trên một mẫu | So sánh watermark thực từng scale 0/1/2 chưa có |
| RCAM R0–R1 | Khôi phục 376 ảnh. Re-encode đúng codec ở 13 scale, replay sai số điểm tối đa khoảng 7,45×10⁻⁸. R1 đạt | 1.832 nhóm mới trong kế hoạch chưa sinh. R2 dừng, thiếu cặp Student để fit signal-aware |
| So sánh feature sạch | Trên 32 mẫu, F1 s2 có Pearson 0,7115 và NRMSE 0,7844. F2 s12 có robustness 0,8268 nhưng NRMSE 5,5633 | Bảng nguồn là aggregate. F2 s12 chưa có thí nghiệm nhúng trên RGB |
| Sanity nhúng và gradient | 8 nhóm chuẩn hóa riêng, 8 nhóm đánh giá × 2 mức. Zero-dose khớp bit và RGB trên mẫu đối chứng. 5/5 phép kiểm gradient và Monte Carlo đạt. Shadow head sai lệch đạo hàm 0,00228%. CUDA replay 16 cặp, sai số tối đa 3,16×10⁻⁷. 12 test CUDA đạt | Chưa xác nhận gradient qua toàn Transformer, chất lượng ngữ nghĩa, detection của M1 hoặc radioactivity của M2 |

Hai lượt sanity trước GPU-v2 lần lượt dừng do lỗi collector và do chuyển sang GPU-only, đều có 0 cặp đánh giá. Lượt cuối hoàn thành trong 720,16 giây gồm 228,33 giây nạp model. Thời gian cấp GPU đến lúc worker xong khoảng 64 phút, vượt mục tiêu ban đầu 1 giờ. Tổng thời gian đến lúc Colab thu hồi runtime chưa xác minh.

**Thứ tự chuẩn bị cho M1/M2**

1. Rà 8 bộ ảnh sạch/nhúng đã lưu, đối chiếu theo từng prompt đoạn mã sinh → RGB → VAE, kiểm chất lượng ngữ nghĩa. Dùng kết quả để định nghĩa trước mức chất lượng và tiêu chí key đúng vượt key sai cho pilot kế tiếp.
2. Chạy pilot trên bộ development và nhiều key mới sau khi chốt ngân sách. Giữ cùng prompt/seed giữa các phương án. Dùng κ=0,25 làm mốc. Chỉ thử F2 s12 trong nhánh so sánh riêng. Chốt feature/scale khi hiệu ứng hậu RGB và chất lượng cùng đạt.
3. Khóa Reader và ngưỡng bằng tập calibration riêng. Đo chênh lệch Hard/Soft Reader trên holdout. Chỉ fit Bridge nếu có chênh lệch cần sửa. Kiểm tra gradient qua các adapter mục tiêu trong full Transformer trên GPU trước khi duyệt G3.
4. Sau xác nhận chính thức và ngân sách riêng, chạy pilot M1 có đối chứng sạch, đo TPR tại FPR đã chốt và chất lượng trên tập độc lập. Chỉ chuyển sang M2 khi Teacher đạt các tiêu chí đã đăng ký.
5. Với M2, ghép Student train từ RGB theo seed giữa mức nhiễm 0% và các mức đã đăng ký. Đánh giá trên nhiều training run độc lập, tách calibration/test cấp run. Báo khoảng bất định và baseline BitMark ở mức chất lượng tương đương trước kết luận cuối.

[Bằng chứng Reader](reader_readiness_20261205.md) · [R1](rcam_r1_20261205.md) · [Feature comparison](feature_comparison_import_20261206.md) · [Sanity đầy đủ](embedding_sanity_20261206.md) · [Kế hoạch RCAM](../docs/rcam_lw_implementation_plan.md) · [Bản lưu toàn bộ ZIP](../archives/sanity_gpu_v2_20261206/README.md)
