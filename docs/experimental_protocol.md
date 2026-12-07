# Giao thức thí nghiệm

**Phiên bản tài liệu 1.0.0 · 05/12/2026.**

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

## Cycle, full student và VAR

- `lora_cycle.yaml` giữ no-cycle là đường nghiên cứu chính. `training_mode: cycle` thêm Huber giữa feature trước và sau codec. `cycle-only` bỏ loss watermark surrogate, còn `post-codec` thêm loss watermark sau codec. `cycle_scales` chỉ định các scale lấy mẫu mới, các scale còn lại điền từ prefix. Đây là rollout theo prefix cố định. Step đầu phải có gradient hữu hạn và khác 0 qua codec tới xác suất bit.
- `prepare-m2-full` tạo JSONL RGB/prompt theo schema Infinity thật. `train-m2-full` dùng trainer FSDP upstream với ngân sách epoch/process đã khai báo. Gán `full_student_receipt` trỏ đến `full_student.json` khi chạy `generate` rồi dùng `evaluate-m2`. Báo cáo tách protocol FSDP và LoRA.
- `audit-var` dùng chính tokenizer VQ của VAR và trích xuất feature không gian từ codebook embeddings. Chạy riêng qua `var_extension.yaml`.

## Nhánh thí nghiệm RCAM-LW

R0 đăng ký cov-fit/development/pilot/calibration/final roles riêng; không lấy threshold=100 hoặc bridge_val/validation baseline để tune Reader. R1–R2 kiểm tra replay q và thuật toán trên CPU. R3 chỉ dùng pilot Student runs độc lập để fit delta và freeze. R4 calibrate sau freeze; R5 mở final test một lần, so B0/B1/R trên cùng ảnh/run và báo CI.

Primary radioactive power của RCAM là endpoint so sánh bổ sung ở mức training run. Chốt alpha/rho/statistic/số ảnh mỗi run/CI/margin/FPR tolerance trước test; không ghi đè endpoint V3 dùng ngưỡng M1 gốc. Image calibration và clean Student run calibration là hai bộ khác nhau. Chưa đủ số run để low-FPR inference thì báo exploratory/INCONCLUSIVE và giữ baseline. [Điều kiện promotion cụ thể](rcam_lw_reader_v2.md#8-nghiệm-thu-và-quyết-định-sử-dụng).

Không dùng kết quả test để sửa weights, cận, key hoặc split rồi báo lại trên cùng test. Mọi thay đổi protocol sau freeze cần phiên bản mới, reason và holdout mới nếu đã xem kết quả. Không khởi chạy thêm thí nghiệm GPU chỉ vì đã thêm hướng dẫn vào repo.
