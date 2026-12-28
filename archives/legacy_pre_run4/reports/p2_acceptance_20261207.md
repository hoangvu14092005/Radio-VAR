# Radio-VAR · Báo cáo nghiệm thu P2

**Bản 1.0 · 07/12/2026 · Đã chạy đủ dữ liệu, quyết định nghiệm thu `NO_WINNER`.** Chưa có feature và scale đủ điều kiện khóa cho P3. F3 ở scale 2 và 12 với trọng số đều đứng đầu theo quy tắc xếp hạng đã đăng ký. Giữ cấu hình này làm mốc phân tích. P3, M1 và M2 chưa chạy.

## Phạm vi thực nghiệm

| Hạng mục | Bằng chứng thực thi |
|---|---|
| Dữ liệu | 32 nhóm clean để chuẩn hóa, 100 nhóm clean để hiệu chuẩn ngưỡng và 100 nhóm đánh giá. Ba tập có prompt và seed riêng. |
| So sánh ghép cặp | Mỗi nhóm đánh giá có 1 ảnh đối chứng clean và 4 ảnh nhúng tương ứng bốn cấu hình, dùng cùng prompt và seed. Tổng lượt sinh và trích đặc trưng là `32 + 100 + 100 × 5 = 632`. |
| Biến đổi trên RGB | Ảnh gốc, JPEG Q75, thu xuống 50% rồi phóng lại, crop 10% mỗi mép rồi phóng lại, blur Gaussian σ=1 và nhiễu Gaussian σ=5/255. Đủ `632 × 6 = 3.792` lượt re-encode. Nhiễu dùng seed ghép cặp giữa các biến thể. |
| Đối chứng và đầu ra | Mỗi cấu hình và điều kiện có 100 điểm đúng khóa, 500 điểm sai khóa từ chính 100 ảnh đã nhúng, và 100 điểm ảnh sạch. Hai cách tính trọng số tạo 48 dòng mỗi bảng và 33.600 dòng điểm chi tiết. |
| Runtime | Tesla T4, `torch 2.11.0+cu130`, CUDA 13.0, Infinity 2B và VAE re-encode ở FP32. Khôi phục nguyên checkpoint 417, hoàn tất 215 lượt còn lại trong khoảng 74 phút tính theo biên nhận worker. CUDA chấm điểm bằng float64. `optimizer_steps=0`. |

P2 dùng **hướng dẫn khi sinh ảnh**. Ở mỗi scale được chọn, worker lấy gradient của điểm đặc trưng theo logits và giới hạn mức dịch log-odds tối đa ở κ=0,25. Mô hình Infinity được đóng băng. Ảnh RGB 8-bit sau khi sinh đi qua biến đổi, VAE mã hóa lại rồi mới tính điểm. [Cấu hình khóa](../configs/p2_word.json) · [Worker sinh ảnh](../scripts/p2_generate.py)

### Cách đọc chỉ số và ngưỡng

- **TPR** là phần trăm ảnh có nhúng vượt ngưỡng. **FPR** là phần trăm ảnh đối chứng sạch vượt cùng ngưỡng. Mỗi 1 điểm phần trăm tương ứng một ảnh trong tập đánh giá của điều kiện đó.
- **AUROC** đo khả năng xếp điểm đúng khóa cao hơn một nhóm đối chứng, trên mọi ngưỡng. Báo riêng đối chứng sai khóa và ảnh sạch. AUROC gộp có 500 điểm sai khóa và 100 điểm ảnh sạch, nên có thể che khuất tình trạng khó phân biệt với ảnh sạch.
- **Cố định** dùng chuẩn hóa và ngưỡng hiệu chuẩn từ ảnh gốc cho cả sáu điều kiện. **Theo biến đổi** dùng đặc trưng đã chuẩn hóa và ngưỡng từ ảnh sạch chịu chính biến đổi đó. Cả hai lấy thứ hạng 99 trên 100 ảnh hiệu chuẩn và chỉ nhận điểm lớn hơn ngưỡng. Mục tiêu FPR 1% trên tập hiệu chuẩn chưa xác lập FPR 1% khi triển khai.
- Mỗi thành phần được trừ median và chia độ lệch chuẩn mẫu theo từng chiều trên 32 nhóm clean, với sàn `10⁻⁶`. Các thành phần đã chuẩn hóa được lấy trung bình để ra vector 32 chiều. Điểm là trung bình của các chiều đã nhân dấu theo khóa và nhân trọng số nếu bật agreement.
- **Cổng phát hiện** yêu cầu cả AUROC gộp, AUROC so với sai khóa và AUROC so với ảnh sạch đều ≥0,80 ở mọi điều kiện. TPR theo biến đổi phải ≥50% và giảm tối đa 20 điểm phần trăm so với điều kiện ảnh gốc. FPR theo biến đổi phải ≤5%.
- **Cổng cân bằng** yêu cầu độ dịch trung bình ghép cặp dương, tổng độ dịch tuyệt đối của hai chiều mạnh nhất chiếm ≤20%, và độ dịch chiều yếu nhất không thấp hơn `−0,25 × độ dịch trung bình`.

[Giao thức đăng ký trước khi chấm điểm](../docs/p2_evaluation_protocol.md) · [Mã tính metric](../scripts/p2_metrics.py)

## Kết quả so sánh bốn cấu hình

![TPR theo biến đổi và AUROC gộp của bốn cấu hình P2](figures/p2_acceptance_20261207.png)

Mỗi ô ghi **TPR theo biến đổi / AUROC gộp**, dùng trọng số đều. F1 đo quan hệ giữa các kênh tại cùng vị trí trên lưới mã. F2 đo quan hệ giữa các vị trí lân cận. F3 là trung bình của bốn thành phần đã chuẩn hóa `F1_s2`, `F2_s2`, `F1_s12` và `F2_s12`. Hai scale là vị trí trong lịch codec 13 scale.

| Cấu hình | Ảnh gốc | JPEG | Resize | Crop | Blur | Noise |
|---|---:|---:|---:|---:|---:|---:|
| **F3 · scale 2 và 12** | 18% / 0,812 | 11% / 0,728 | 12% / 0,802 | 7% / 0,623 | 20% / 0,747 | 10% / 0,674 |
| F1 scale 2 + F2 scale 12 | 15% / 0,657 | 4% / 0,599 | 8% / 0,650 | 8% / 0,608 | 10% / 0,625 | 7% / 0,571 |
| F2 · scale 12 | 5% / 0,707 | 7% / 0,639 | 5% / 0,652 | 5% / 0,593 | 3% / 0,643 | 6% / 0,591 |
| F2 · scale 2 và 12 | 12% / 0,732 | 11% / 0,668 | 1% / 0,698 | 3% / 0,613 | 1% / 0,673 | 2% / 0,615 |

**24/24 dòng trọng số đều và 24/24 dòng agreement đều dưới TPR 50%.** F3 có AUROC gộp cao nhất ở cả sáu điều kiện và TPR thấp nhất cao nhất trong bốn cấu hình. Thứ hạng ưu tiên TPR thấp nhất trước, rồi đến AUROC gộp thấp nhất và độ tập trung của hai chiều mạnh nhất. Hybrid phát hiện 8% khi crop, cao hơn F3 một ảnh trên 100, nhưng có TPR thấp nhất chỉ 4% ở JPEG.

Thêm scale 2 vào F2 tăng TPR trên ảnh gốc từ 5% lên 12% và tăng AUROC gộp ở cả sáu điều kiện. Đồng thời TPR giảm xuống 1% ở resize và blur. Kết quả này cho thấy cải thiện xếp hạng tổng thể chưa chuyển thành phát hiện tốt hơn tại ngưỡng đã chọn.

## Bảng 1 · Phân tách đúng khóa, sai khóa và ảnh sạch

### F3 scale 2 và 12 với trọng số đều

| Điều kiện | AUROC gộp | AUROC với sai khóa | AUROC với ảnh sạch | TPR/FPR cố định | TPR/FPR theo biến đổi | Dấu khớp trung bình | Ảnh đạt ≥24/32 dấu |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ảnh gốc | 0,8122 | 0,8057 | 0,8444 | 18% / 0% | 18% / 0% | 60,25% | 4% |
| JPEG | 0,7284 | 0,7200 | 0,7702 | 8% / 1% | 11% / 2% | 56,19% | 2% |
| Resize | 0,8019 | 0,8059 | 0,7821 | 20% / 0% | 12% / 0% | 60,22% | 3% |
| Crop | 0,6234 | 0,6461 | 0,5100 | 19% / 18% | 7% / 7% | 54,00% | 3% |
| Blur | 0,7466 | 0,7358 | 0,8002 | 24% / 4% | 20% / 2% | 57,59% | 4% |
| Noise | 0,6744 | 0,6687 | 0,7029 | 9% / 1% | 10% / 1% | 56,03% | 3% |

Trên ảnh gốc, P2 ghi nhận tín hiệu xếp hạng cho F3. Cả ba AUROC vượt 0,80, nhưng ngưỡng hiệu chuẩn chỉ phát hiện 18/100 ảnh nhúng. Resize có AUROC gộp 0,802 trong khi AUROC với ảnh sạch là 0,782, tức vẫn trượt cổng phân tách. Tỷ lệ ≥24/32 cao nhất của bốn cấu hình lần lượt là 4% ở F3, 3% ở hybrid, 2% ở F2 scale 12 và 1% ở F2 hai scale. Đây là số dấu của đặc trưng đã chuẩn hóa và ghép thành 32 chiều trùng với khóa, chưa phải tỷ lệ giải mã payload độc lập.

### Crop trên cả bốn cấu hình

| Cấu hình | AUROC gộp / sai khóa / ảnh sạch | TPR/FPR cố định | TPR/FPR theo biến đổi | Độ dịch ghép cặp trung bình |
|---|---:|---:|---:|---:|
| F3 · scale 2 và 12 | 0,6234 / 0,6461 / 0,5100 | 19% / 18% | 7% / 7% | +0,00373 |
| F1 scale 2 + F2 scale 12 | 0,6081 / 0,6233 / 0,5321 | 26% / 25% | 8% / 7% | +0,01768 |
| F2 · scale 12 | 0,5935 / 0,6023 / 0,5495 | 22% / 21% | 5% / 5% | +0,02582 |
| F2 · scale 2 và 12 | 0,6126 / 0,6241 / 0,5555 | 40% / 32% | 3% / 5% | +0,01556 |

Crop đẩy tỷ lệ báo nhầm ở cấu hình cố định lên **18–32/100 ảnh sạch**. Hiệu chuẩn và chuẩn hóa theo crop hạ mức này về **5–7/100**, đồng thời chỉ còn **3–8/100 ảnh nhúng** được phát hiện. Ở F3, điểm đúng khóa trung bình sau crop là 0,05242, gần điểm ảnh sạch 0,04869. Độ dịch ghép cặp giảm từ +0,11975 trên ảnh gốc xuống +0,00373 sau crop. AUROC 0,510 với ảnh sạch củng cố kết luận rằng hai nhóm gần như không phân tách được trong điều kiện đó. Vì hai cách chấm thay đổi đồng thời chuẩn hóa và ngưỡng, chênh lệch giữa chúng chưa xác định riêng tác dụng của từng thay đổi.

## Bảng 2 · Cân bằng 32 chiều và tác dụng của agreement

Mỗi chiều lấy trung bình của hiệu đặc trưng ảnh nhúng trừ ảnh sạch cùng prompt/seed, sau khi căn dấu theo khóa. Tỷ trọng hai chiều mạnh nhất dùng tổng **độ dịch tuyệt đối**. Một tỷ trọng thấp vẫn có thể đi cùng tín hiệu tổng nhỏ hoặc vài chiều bị đẩy sai hướng.

| Cấu hình | Tỷ trọng hai chiều lớn nhất, mức cao nhất qua sáu điều kiện · đều → agreement | Điều kiện trượt tiêu chí chiều yếu nhất, trọng số đều | TPR thấp nhất · đều → agreement |
|---|---:|---|---:|
| F3 · scale 2 và 12 | 20,78% → 20,75% | Crop, noise | 7% → 7% |
| F1 scale 2 + F2 scale 12 | 15,32% → 15,42% | JPEG, resize, crop, blur, noise | 4% → 4% |
| F2 · scale 12 | 14,88% → 14,87% | Crop | 3% → 3% |
| F2 · scale 2 và 12 | 20,19% → 20,36% | Cả sáu | 1% → 1% |

Độ dịch ghép cặp trung bình dương ở cả bốn cấu hình qua sáu điều kiện. Với F3 tại crop, hai chiều mạnh nhất chiếm 20,78%, độ lệch chuẩn giữa 32 chiều là 0,04110 và chiều yếu nhất dịch −0,12672. Yêu cầu cho chiều yếu nhất ở dòng này là khoảng −0,00093. Đây là dấu hiệu mất cân bằng ngay khi độ dịch tổng còn rất nhỏ.

Agreement lấy tỷ lệ bit codec giữ nguyên sau vòng decode và re-encode ảnh gốc trên tập chuẩn hóa, ghép đều theo các scale được dùng rồi giới hạn trọng số trong `[0,85; 1,15]` với trung bình 1. Agreement chấm lại cùng các ảnh P2. TPR theo biến đổi giữ nguyên ở **24/24 cặp cấu hình và điều kiện**, và số dấu khớp giữ nguyên vì các trọng số đều dương. Mức cải thiện cần để duyệt là tăng TPR thấp nhất ít nhất 5 điểm phần trăm hoặc giảm tỷ trọng hai chiều mạnh nhất ít nhất 2 điểm phần trăm, kèm đạt hai cổng. Cả bốn đều không đạt. Kết quả chỉ áp dụng cho quy tắc và biên độ trọng số đã thử.

## Kết luận và thứ tự xem xét tiếp

1. **Giữ F3 scale 2 và 12 với trọng số đều làm đối chứng. Chưa khóa đầu vào P3.** F3 có tín hiệu tốt nhất theo tiêu chí xếp hạng, nhưng thất bại quyết định nằm ở TPR thấp ngay trên ảnh gốc và khó phân tách đối chứng sạch sau crop. Thử nghiệm đổi trọng số hiện tại chưa xử lý được hai điểm này.
2. **Nếu được duyệt chạy tiếp, kiểm tra tín hiệu mất ở bước nào trên một tập development riêng.** Ghép cùng prompt, seed và nhiều khóa mới. Đo điểm trên mã lấy mẫu, sau vòng RGB–VAE và sau crop, với cùng quy ước chấm điểm. Giữ ảnh sinh cố định khi so cách trích đặc trưng và giữ cách chấm cố định khi so thay đổi lúc sinh. P2 hiện so từng cấu hình đầu-cuối, nơi cả hướng dẫn lúc sinh và cách đọc cùng thay đổi. Cấu hình hai scale tác động vào hai vị trí lấy mẫu, nên P2 chưa cô lập ảnh hưởng của từng scale hoặc tổng cường độ nhúng.
3. **Khóa lại tiêu chí trước một lần xác nhận mới.** Dùng cohort và khóa độc lập, báo chất lượng ảnh riêng bên cạnh phát hiện, sau đó mới xét Bridge nếu P2 đạt. P2 dùng một khóa đúng và năm khóa sai cố định trên cả cohort. 100 nhóm giúp đo sàng lọc, nhưng điểm sai khóa ghép từ cùng ảnh và sáu biến đổi trên cùng ảnh không tạo thành mẫu độc lập. Lượt P2 này chưa đo chất lượng ngữ nghĩa, M1 hoặc radioactivity của M2.

## Vị trí trong kế hoạch Word

| Mốc | Kết quả liên quan |
|---|---|
| P0–P1 | Profile T4 chạy được codec 13 scale. Stage A khảo sát 32 ảnh sạch. Reader F0 baseline đã fit trên các scale 0/1/2. |
| RCAM R1 | Re-encode 376 ảnh RGB và replay Reader F0. Đây là kiểm tra tính nhất quán của codec và điểm baseline. |
| Sanity trước P2 | Pilot F1 scale 2 có 8 nhóm đánh giá với hai mức cường độ. Probe gradient và CUDA replay đạt, còn đáp ứng hậu RGB và phân tách đúng/sai khóa yếu. |
| **P2** | **4/4 cấu hình đã đánh giá đầy đủ, 0/4 đạt cổng chọn.** |
| P3, M1, M2 | Chưa mở Bridge cho feature mới và chưa huấn luyện M1/M2. |

[Tổng hợp trước P2 theo bộ Word](project_status_20261206.md) · [Báo cáo RCAM R1](rcam_r1_20261205.md) · [Sanity nhúng và gradient](embedding_sanity_20261206.md)

## Bằng chứng và đầu ra đã lưu

- Bản sao đầy đủ `P2-results.private.zip` nằm trong kho riêng ngoài repo. SHA-256 `8088170d257439894f5b18101f0584e45b8b6ccac92d83eb9e6fe1df45fd6577`. Đã kiểm tra SHA-256 và CRC, xác nhận 632 feature và 420 mục bất biến từ checkpoint 417, gồm feature cũ, ledger, định danh và khóa. Biên nhận ghi `COMPLETE`, Tesla T4 và 0 bước optimizer.
- `P2-final-tables` chứa `acceptance_tables.docx` với hai bảng, `metrics_summary.csv`, `dim_balance_summary.csv` và `decision.json`. ZIP riêng có thêm 16 biểu đồ, `per_image_scores.parquet` với 33.600 dòng và đầy đủ trạng thái P2.
- Nguồn sinh `4d87a8cdda802495ec03d1450bd9e787a60e7c85`, nguồn chấm `b3aec96a45e80cb96cd4d33ce4cd71ae54b66f34`. Hash mã chấm và giao thức khớp biên nhận quyết định. Báo cáo tổng hợp đối chiếu các đầu ra này ngày 07/12/2026.
