# Giao thức thí nghiệm

**Phiên bản tài liệu 1.5.0 · 06/12/2026.**

## Cách áp dụng theo từng bước

Danh sách bên dưới là giao thức tổng thể V3, không phải script chạy liền các bước. Sau mỗi bước, lưu receipt, rà đầu vào/đầu ra/gate rồi mới tiếp tục. Hiện Reader pilot đã fit; watermark efficacy, bridge/gradient-to-LoRA và Student transfer trong chuỗi này chưa được xác nhận. [Bằng chứng hiện có](../reports/reader_readiness_20261205.md).

RCAM-LW là nhánh Reader-only tách riêng, theo [R0–R5](rcam_lw_implementation_plan.md). Giữ baseline, key/carrier và các holdout hiện có. Bắt đầu bằng adapter/diagnostics/solver CPU; R-prior không mở gate radioactivity. Muốn fit signal-aware cần cặp Student pilot thật theo V3 và ngân sách riêng. Không đưa detector vào loss/student supervision.

## Dữ liệu và thứ tự

Mỗi tập dùng JSONL với một dòng cho mỗi mẫu. `group` là nhóm độc lập theo nguồn ảnh hoặc prompt. Các ảnh gần trùng cần gom trước. Tạo file riêng cho train LoRA M1, hard feature calibration, soft feature calibration, feature/scale validation, bridge fit, bridge validation, gradient response, threshold calibration, final M1, train M2, validation M2, threshold calibration M2 và final M2. Hai arm để so matched giữ cùng ID, group, prompt, seed và thứ tự. Mỗi group ở tập threshold có đúng một mẫu. Dùng PNG để có thể đo retokenization của dữ liệu RGB được lưu.

```json
{"id":"case-001","group":"source-001","prompt":"A ceramic cup","seed":123,"rgb":"images/case-001.png","codes":"codes/case-001.pt"}
```

Đối với file prompt đầu vào, bỏ trường `rgb` và `codes`. Với file ảnh huấn luyện, trường `rgb` là đường dẫn tương đối theo manifest. Trình huấn luyện M2 tái-tokenize các ảnh RGB ở mỗi lần đọc và bỏ trường code trước huấn luyện. Tập train cố định qua các mức trộn. Dùng cùng seed huấn luyện để ghép 0% với từng arm nhiễm.

1. Chạy `smoke-gpu` và so PNG từ runner gốc với bản có trace. Xác nhận shapes và log VRAM. Dùng `generate` và `audit-features` trên tập validation để lập Stage A. Mặc định cấu hình được chạy với tất cả scale hợp lệ. Audit ghi `metrics/raw_feature_provenance.json` cho cả code trace và code từ RGB encode lại; metadata này xác nhận tensor, dtype, giá trị, thứ tự bit, mapping không gian và cặp kề thực sự đã dùng. Cell audit lại F3 trên manifest Stage A có sẵn để quan sát Intra + Spatial mà không sinh lại ảnh; kết quả F3 là diagnostic tách biệt, không thay shortlist F0. Các fixture test chỉ là bằng chứng synthetic, không thay cho report runtime.
2. Dùng `fit-reader` với ba tập calibration rời nhau. Các key chỉ truyền bằng file bí mật bên ngoài. Dùng `projected: 0` cho A, số nguyên dương cho B. `normalization_audit.private.json` ghi mean/std được Reader dùng, nguồn và hash manifest từng nhánh, số mẫu, số chiều dưới ngưỡng phương sai và phép replay để xác nhận mỗi nhánh nhận đúng statistics. `projection_audit.json` ghi `d_raw` (số cột feature thực), số chiều active sau variance mask, số tên schema gồm cả placeholder invalid, shape và hash projection, `||P Pᵀ-I||_F`, cùng kiểm tra Hard/Soft chia sẻ cùng schema, projection và hướng; không lưu matrix/direction. Với Reader B, P có shape `[d_projected, d_active]`; không nhất thiết `[d_projected, d_raw]` khi variance mask bỏ cột. Tiếp tục dùng bản provisional Reader để khảo sát các scale. Sau khi có pilot M1 và chất lượng, dùng `select-scales` với `selection_plan` trỏ Stage A, `clean` và `marked` trỏ validation và `quality_scores` trỏ chất lượng của chính cặp đó.
3. `fit-bridge` ghi `bridge_audit.json`: final aggregate Soft score làm đầu vào, final aggregate Hard score làm target, hệ số affine `alpha/beta`, Pearson/Spearman/R²/RMSE/NRMSE và số mẫu train/validation. Cùng prompt, seed, cấu hình và ảnh đầu ra mới được ghép. Tập held-out phải đủ ít nhất 100 cặp và đạt tiêu chí tĩnh trước khi chạy `training_mode: pilot-gradient` với tối đa 16 microstep. Chạy ít nhất hai cập nhật nhỏ, mỗi khi lưu adapter dùng output riêng. `gradient-transfer` dùng mảng tên adapter trong file `adapter`, lấy mẫu cùng prompt/seed cho bản base và từng update đã tách khỏi train. `fit-bridge` đọc file `gradient_updates` để quyết định G3.
4. Cấu hình `lora_no_cycle.yaml` bật `log_gradient_norms`. `train-m1` ghi `loss_gradient_audit.json` gồm score trước/sau Bridge, watermark loss, gradient norm theo scale tại logits và norm tại LoRA A/B/toàn bộ tham số; report đếm gradient `None`, không hữu hạn và bằng 0, đồng thời ghi trạng thái kiểm tra. Gradient LoRA A bằng 0 ở bước đầu được ghi là trường hợp dự kiến do LoRA B khởi tạo bằng 0. Với cấu hình khác, bật `log_gradient_norms` để thu thập audit này.
5. Khi G3 đạt, train M1 no-cycle, kiểm tra full AR với các rank 4/8/16 và nhánh `training_mode: ordinary` dùng loss gốc. Tập test chỉ mở sau khi khóa scale, feature, Reader, bridge, ngưỡng và quality budget. Dùng `evaluate-m1` với `wrong_key_files` khi cần ablation khóa sai.
6. Tạo tập BitMark với mức delta 2 và nhiều mức khai báo trước. Dùng `evaluate-bitmark` với tập clean calibration riêng và `bitmark_generation` trỏ `summary.json` từ worker. So sánh bằng `compare`, với một JSON chứa `kmbc`, `bitmark`, `quality` trỏ các receipt. Quality receipt của phép so phải đặt BitMark và KMBC làm hai arm trên cùng tập ảnh tham chiếu và dùng cùng extractor. Giữ link mapping bên cạnh artifact.
7. Chạy M2 theo thứ tự 0%, 100%, rồi 5% và 10% nếu có tín hiệu ban đầu. Các mức còn lại là 1%, 25% và 50%. `train-m2` chấp nhận chỉ RGB/prompt và lưu checkpoint có provenance. Lặp generate và `evaluate-m2` trên test rời. `summarize-m2` lấy danh sách receipt của các seed qua `score_stage_inputs`. Tập hiệu chuẩn M2 độc lập cấp cho `m2_calibration`. Primary dùng cố định ngưỡng gốc của từng detector.
8. `signal-transfer` đọc JSON `score_stage_inputs` có khóa A–E, mỗi khóa có `clean`, `marked` và tùy chọn `convention`. A, D đọc bits thật trước decode, B, E đọc re-encoded PNG. C trỏ đúng manifest RGB mà student nhận. Nếu thay codec hoặc tiền xử lý, ghi thang điểm khác để tránh tỷ lệ không tương thích.

## Chất lượng, robustness và ngưỡng

`quality` đọc NPZ gồm `inception_clean`, `inception_marked`, `inception_reference`, `clip_clean`, `clip_marked`, danh sách `image_ids`, chuỗi `extractor_id` và mảng `lpips` nếu có. Các vector cần được đo bằng extractor đã ghim và tiền xử lý chung. FID/KID/CLIP/LPIPS từ lượng ảnh nhỏ chỉ dùng để debug. Có thể tạo NPZ bằng `extract-quality`. Cài `.[quality]` và khai báo `quality_inception` cho trọng số torch-fidelity Inception, `quality_clip` cho snapshot CLIP local dạng safetensors, `quality_reference` cho manifest RGB độc lập, và `quality_lpips` nếu có model TorchScript trả khoảng cách trên cặp ảnh [-1,1]. Trình trích xuất lưu danh tính và hash trọng số local.

Robustness cố định gồm JPEG quality 75, resize 50% rồi phóng lại, crop giữa khoảng 80%, blur Gaussian radius 1, noise Gaussian sigma 5 trên thang 8 bit và decode–re-encode. FPR và TPR tại ngưỡng primary được lưu cùng biến thể ngưỡng riêng theo điều kiện khi hiệu chuẩn đủ. Báo cáo group mean ở 1/4/16/64 dùng nhóm ảnh không chồng lặp và ngưỡng riêng.

Các ngưỡng gate trong [base.yaml](../configs/base.yaml) là mục tiêu kỹ thuật khai báo trước. Thay ngưỡng cần ghi protocol mới và giữ nguyên tập test. Cảnh báo về độ lệch bridge khi dùng teacher forcing vẫn áp dụng ngay cả khi thống kê mẫu trước codec tốt.

## Sanity check theo khóa và theo chiều

**Bổ sung ngày 06/12/2026.** Danh sách ứng viên ban đầu là đề xuất; trạng thái sanity GPU-v2 thực thi đọc tại [báo cáo riêng](../reports/embedding_sanity_20261206.md), không suy tất cả ứng viên đã chạy. Nguồn là `Dac_Ta_Thuc_Nghiem_Sanity_Check.docx`, SHA-256 `133a9c14b3e726772d1d6040c400f39e0605d84028dd450c456ba29279941b50`.

Phép thử sàng lọc hai câu hỏi trước khi chốt cấu hình ứng viên cho Bridge và Reader. Ảnh đã nhúng có được chấm điểm cao hơn khi dùng đúng khóa, và độ dịch theo khóa có trải đều trên 32 tọa độ hay tập trung vào vài chiều? Kết quả dùng để chọn cấu hình cho một lượt đánh giá tiếp theo. Reader A/F0 trên scale 0, 1, 2 tiếp tục là baseline đã khóa.

| Hạng mục | Câu hỏi và bằng chứng hiện có |
|---|---|
| F0 | Phép lấy trung bình bit có dấu theo từng kênh và từng scale. [Mã tính](../src/kmbc/features/first_order.py) |
| Stage A `audit-features` | Khảo sát độ giữ bit và feature sau codec trên 32 ảnh clean. Lượt đã lưu dùng F0 trên 13 scale, cho danh sách ứng viên 0, 1, 2. [Kết quả Stage A](../reports/reader_readiness_20261205.md) |
| RCAM R1 | Trích F0 hậu RGB cho 376 ảnh và tái hiện Reader baseline trên các scale đã khóa. Phân tích độ tập trung của điểm clean trên hard32 là mô tả trong tập fit. [Kết quả R1](../reports/rcam_r1_20261205.md) |
| Feature comparison F1–F4 | ZIP `feature_comparison_20261205_085154.zip` báo 32 ảnh clean, 4 nhóm × 13 scale; đã đối chiếu 561 aggregate checks, chưa raw replay hoặc watermark. [Báo cáo nhập ngày 06/12](../reports/feature_comparison_import_20261206.md) |
| Sanity check theo khóa | So ảnh đã nhúng và ảnh sạch ghép cặp, chấm theo đúng khóa và sai khóa, đo độ dịch theo chiều trên các cấu hình ứng viên. |

Stage 2 probability sanity hiện có là kiểm tra toán học trên logits tổng hợp. Phép thử ở đây cần cặp PNG đã nhúng và PNG sạch có nguồn gốc kiểm chứng được. [Kết quả Stage 2](../reports/reader_readiness_20261205.md)

### Bài sanity đã triển khai theo yêu cầu riêng

Theo [protocol embedding GPU-v2](embedding_sanity_protocol.md), ưu tiên F1 scale 2 để chẩn đoán cơ chế trước, F2 scale 12 là challenger robustness kế tiếp. [Báo cáo](../reports/embedding_sanity_20261206.md) phân biệt toán tổng hợp local với model/Colab execution. Dùng logits gradient của chính feature mục tiêu. GPU-v2 hoàn tất 16 cặp và đạt kiểm tra số học. Specificity và chất lượng chưa đủ để duyệt cấu hình.

P2 ngày 07/12/2026 đã chạy đủ 632 lượt cho bốn cấu hình dưới đây. Worker P2 chuẩn hóa từng thành phần rồi lấy trung bình về 32 chiều theo [giao thức nghiệm thu](p2_evaluation_protocol.md). Cả bốn cấu hình đều dưới ngưỡng, với F3 scale 2 và 12 dẫn đầu theo xếp hạng. P3 chờ cấu hình đạt. Huấn luyện M1/M2 cần xác nhận chính thức trước khi thực thi. [Báo cáo P2](../reports/p2_acceptance_20261207.md)

[Kế hoạch phục hồi P2 v1.2](p2_recovery_implementation_plan.md) phân công hai người chuẩn bị song song, sau đó chạy nhánh F3 và BitMark theo ledger chung. Nhánh sửa và xác nhận dùng các mốc bàn giao đã khóa. Ngưỡng hiệu chuẩn và cổng xác nhận mới áp dụng cho lượt nghiên cứu mới. Điểm và quy tắc nghiệm thu lịch sử được ghi trong báo cáo P2.

### Cấu hình ứng viên

| Cấu hình | Feature và scale | Mục đích |
|---|---|---|
| `F2_s12_norm` | F2 tại scale 12 | Kiểm tra tương quan không gian giữa các vị trí lân cận ở lưới chi tiết. |
| `F2_s2_s12_norm` | F2 tại scale 2 và 12 | Chuẩn hóa riêng từng scale rồi kiểm tra kết hợp cân bằng thô và chi tiết. |
| `HYBRID_F1s2_F2s12` | F1 tại scale 2 và F2 tại scale 12 | Ghép tương quan giữa các kênh tại cùng vị trí với tương quan giữa các vị trí lân cận. |
| `F3_s2_s12_norm` | F3 gồm F1 và F2 tại scale 2 và 12 | Kiểm tra hiệu quả khi giữ cả hai loại quan hệ ở mỗi scale. |

Bằng chứng mới từ [feature comparison](../reports/feature_comparison_import_20261206.md) bổ sung retention/robustness trực tiếp theo feature, không chỉ bit agreement/số cạnh. F2 scale 12 có codec Pearson 0,6472, robustness mean 0,8268 và crop 0,7352, nhưng NRMSE theo trace-std 5,5633 và relative-L2 median 3,1881; cần xử lý lệch trị số nếu tiếp tục Bridge/Reader. F1 scale 2 có codec Pearson 0,7115, robustness 0,6881. Shortlist producer cho F2 là `[12,11,2]`; scale 11 chưa bị loại chỉ vì bit agreement 67,10%. Mọi shortlist đều exploratory, `selected=null`, Stage B NOT_RUN; không chứng minh đáp ứng theo key. Bảng bit trong ZIP byte-identical với [Stage A](../colab/p0/stage_a_t4_pilot_20261203_165658-2/audit/metrics/bit_agreement.csv), chưa tự xác minh danh tính cohort 32 ảnh hoặc raw tensors.

Sau phân tích bổ sung, pilot cơ chế đầu tiên chọn `F1_s2_norm`: codec Pearson 0,7115, NRMSE 0,7844 và ít dịch mean hơn. `F2_s12_norm` là challenger robustness tiếp theo; phần lớn NRMSE của nó trên clean32 là dịch mean (median tỷ lệ bias-MSE 96,3%), chưa chứng minh normalization mới sẽ khắc phục ngoài mẫu. Đây là thứ tự kiểm chứng, không chọn Reader cuối cùng. Các cấu hình ghép vẫn cần chốt ánh xạ. Trong artifact nhập, `feature_dimensions` đếm Pearson hữu hạn: F1/F3 scale 0 có 32 feature thô nhưng chỉ 30 Pearson hữu hạn do chiều có variance bằng 0. Không sửa công thức feature hoặc normalization baseline theo con số đó. Khảo sát feature mới tách khỏi RCAM-LW chỉ đổi weights ba score F0.

### Dữ liệu và cách chấm

1. Dự kiến khoảng 100 cặp ảnh đã nhúng và ảnh sạch, ghép theo ID, group, prompt và seed. Trên cùng một ảnh đã nhúng, chấm bằng khóa đúng (`wm_true_key`) và 5–8 khóa sai cố định cho lượt chạy (`wm_wrong_key`). Chấm ảnh sạch ghép cặp bằng khóa đúng (`clean_true_key`). Số khóa và nguồn ảnh đã nhúng cần được chốt trước. Giữ từng ảnh hoặc group làm đơn vị phân tích khi lặp nhiều khóa. Dùng các nhóm riêng để fit chuẩn hóa, hiệu chuẩn ngưỡng và sàng lọc ứng viên. Giữ nguyên vai trò các tập held-out của V3 và RCAM.
2. Đưa cả hai ảnh qua RGB 8-bit, áp dụng `clean`, `jpeg`, `resize`, `crop`, `blur`, `noise`, rồi mã hóa lại bằng codec đã ghim. Dùng cùng tham số và seed biến đổi cho cặp ảnh. [Cài đặt transform V3](../src/kmbc/evaluation/robustness.py)
3. Chốt cách chuẩn hóa từng chiều, chọn z-score hoặc median/MAD và ghi cách xử lý khi độ phân tán bằng 0. Với phép đo ngưỡng cố định, áp dụng cả chuẩn hóa và ngưỡng đã hiệu chuẩn trên ảnh sạch không biến đổi. Với phép đo theo nền từng biến đổi, hiệu chuẩn chuẩn hóa và ngưỡng từ tập clean độc lập chịu đúng biến đổi đó. Ghi riêng hai kết quả, nhất là với crop.
4. Khóa dấu có 32 tọa độ. Cần chốt ánh xạ từ feature sang vector đáp ứng `q` 32 chiều trước khi áp khóa. Với thiết lập cyclic hiện tại và phép nối trực tiếp, hai khối F2 hoặc tổ hợp F1/F2 cho 64 giá trị, còn F3 trên hai scale cho 128. Ánh xạ về 32 tọa độ của các cấu hình ghép vẫn là quyết định mở. [Cách ghép khối feature](../src/kmbc/features/feature_bank.py)
5. Tính đóng góp `u_j = s_j * q_j` và điểm ảnh `sum(w_j * u_j) / 32`. Điểm mặc định dùng `w_j = 1`. Nhánh trọng số theo `agreement_per_channel` cần định nghĩa cách ánh xạ từ kênh bit sang tọa độ chấm của từng cấu hình, giữ trung bình trọng số bằng 1 và từng giá trị trong `[0.85, 1.15]`. Tính độ dịch có dấu từng chiều từ cặp ảnh bằng `s_j * (q_marked_j - q_clean_j)` và ghi riêng với điểm ảnh. Nếu báo p-value một phía, ghi tập nền tham chiếu và quy tắc tính đuôi đã chốt trước.

### Đầu ra và điều kiện kết luận

| Đầu ra dự kiến | Nội dung |
|---|---|
| `per_image_scores.parquet` | ID, điều kiện, cấu hình, loại khóa, điểm, p-value khi có tập nền hợp lệ, vector 32 chiều. Dữ liệu chi tiết để dưới `outputs/` riêng tư. |
| `metrics_summary.csv` | Điểm trung bình đúng khóa, sai khóa và ảnh sạch. Độ dịch giữa các nhóm, AUROC với nền gộp theo quy tắc đã chốt, TPR và FPR thực đo cho cả ngưỡng cố định lẫn ngưỡng theo biến đổi. Thêm tỷ lệ chiều cùng dấu và tỷ lệ ảnh đạt ít nhất 24/32 chiều. |
| `dim_balance_summary.csv` | Độ dịch trung bình từng chiều, độ lệch chuẩn qua 32 chiều, tỷ trọng tổng độ lớn của hai chiều mạnh nhất, độ dịch chiều yếu nhất và tương quan với agreement khi có ánh xạ hợp lệ. |
| `plots/*.png` và receipt | Phân phối điểm theo ba trạng thái, biểu đồ 32 chiều, danh tính cấu hình và codec, seed, tập dữ liệu, số ảnh độc lập và số khóa. |

So đồng thời khả năng tách đúng khóa khỏi hai nhóm nền, độ bền qua biến đổi và độ phân bổ tín hiệu. Đánh giá trọng số kênh bằng cặp chạy dùng cùng dữ liệu với trọng số đều. Chốt tiêu chí số và ngân sách trước khi chạy. Với khoảng 100 ảnh sạch độc lập, một lần báo nhầm đã tương ứng khoảng một điểm phần trăm FPR. Báo số đếm và tỷ lệ quan sát ở mục tiêu 1% như kết quả thăm dò. Khi thiếu cặp ảnh đã nhúng hợp lệ, ánh xạ 32 chiều hoặc tập hiệu chuẩn độc lập, ghi `INCONCLUSIVE` cho kết luận liên quan.

## Cycle, full student và VAR

- `lora_cycle.yaml` giữ no-cycle là đường nghiên cứu chính. `training_mode: cycle` thêm Huber giữa feature trước và sau codec. `cycle-only` bỏ loss watermark surrogate, còn `post-codec` thêm loss watermark sau codec. `cycle_scales` chỉ định các scale lấy mẫu mới, các scale còn lại điền từ prefix. Đây là rollout theo prefix cố định. Step đầu phải có gradient hữu hạn và khác 0 qua codec tới xác suất bit.
- `prepare-m2-full` tạo JSONL RGB/prompt theo schema Infinity thật. `train-m2-full` dùng trainer FSDP upstream với ngân sách epoch/process đã khai báo. Gán `full_student_receipt` trỏ đến `full_student.json` khi chạy `generate` rồi dùng `evaluate-m2`. Báo cáo tách protocol FSDP và LoRA.
- `audit-var` dùng chính tokenizer VQ của VAR và trích xuất feature không gian từ codebook embeddings. Chạy riêng qua `var_extension.yaml`.

## Nhánh thí nghiệm RCAM-LW

R0 đăng ký cov-fit/development/pilot/calibration/final roles riêng; không lấy threshold=100 hoặc bridge_val/validation baseline để tune Reader. R1–R2 kiểm tra replay q và thuật toán trên CPU. R3 chỉ dùng pilot Student runs độc lập để fit delta và freeze. R4 calibrate sau freeze; R5 mở final test một lần, so B0/B1/R trên cùng ảnh/run và báo CI.

Primary radioactive power của RCAM là endpoint so sánh bổ sung ở mức training run. Chốt alpha/rho/statistic/số ảnh mỗi run/CI/margin/FPR tolerance trước test; không ghi đè endpoint V3 dùng ngưỡng M1 gốc. Image calibration và clean Student run calibration là hai bộ khác nhau. Chưa đủ số run để low-FPR inference thì báo exploratory/INCONCLUSIVE và giữ baseline. [Điều kiện promotion cụ thể](rcam_lw_reader_v2.md#8-nghiệm-thu-và-quyết-định-sử-dụng).

Không dùng kết quả test để sửa weights, cận, key hoặc split rồi báo lại trên cùng test. Mọi thay đổi protocol sau freeze cần phiên bản mới, reason và holdout mới nếu đã xem kết quả. Không khởi chạy thêm thí nghiệm GPU chỉ vì đã thêm hướng dẫn vào repo.
