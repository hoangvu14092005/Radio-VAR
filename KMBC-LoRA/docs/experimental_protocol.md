# Giao thức thí nghiệm

## Dữ liệu và thứ tự

Mỗi tập dùng JSONL với một dòng cho mỗi mẫu. `group` là nhóm độc lập theo nguồn ảnh hoặc prompt. Các ảnh gần trùng cần gom trước. Tạo file riêng cho train LoRA M1, hard feature calibration, soft feature calibration, feature/scale validation, bridge fit, bridge validation, gradient response, threshold calibration, final M1, train M2, validation M2, threshold calibration M2 và final M2. Hai arm để so matched giữ cùng ID, group, prompt, seed và thứ tự. Mỗi group ở tập threshold có đúng một mẫu. Dùng PNG để có thể đo retokenization của dữ liệu RGB được lưu.

```json
{"id":"case-001","group":"source-001","prompt":"A ceramic cup","seed":123,"rgb":"images/case-001.png","codes":"codes/case-001.pt"}
```

Đối với file prompt đầu vào, bỏ trường `rgb` và `codes`. Với file ảnh huấn luyện, trường `rgb` là đường dẫn tương đối theo manifest. Trình huấn luyện M2 tái-tokenize các ảnh RGB ở mỗi lần đọc và bỏ trường code trước huấn luyện. Tập train cố định qua các mức trộn. Dùng cùng seed huấn luyện để ghép 0% với từng arm nhiễm.

1. Chạy `smoke-gpu` và so PNG từ runner gốc với bản có trace. Xác nhận shapes và log VRAM. Dùng `generate` và `audit-features` trên tập validation để lập Stage A. Mặc định cấu hình được chạy với tất cả scale hợp lệ.
2. Dùng `fit-reader` với ba tập calibration rời nhau. Các key chỉ truyền bằng file bí mật bên ngoài. Dùng `projected: 0` cho A, số nguyên dương cho B. Tiếp tục dùng bản provisional Reader để khảo sát các scale. Sau khi có pilot M1 và chất lượng, dùng `select-scales` với `selection_plan` trỏ Stage A, `clean` và `marked` trỏ validation và `quality_scores` trỏ chất lượng của chính cặp đó.
3. `fit-bridge` ghi cầu nối vô hướng, identity, scale-aware và kiểm tra liên hệ giữa hard RGB với trace AR trước/sau lọc. Cùng prompt, seed, cấu hình và ảnh đầu ra mới được ghép. Tập held-out phải đủ ít nhất 100 cặp và đạt tiêu chí tĩnh trước khi chạy `training_mode: pilot-gradient` với tối đa 16 microstep. Chạy ít nhất hai cập nhật nhỏ, mỗi khi lưu adapter dùng output riêng. `gradient-transfer` dùng mảng tên adapter trong file `adapter`, lấy mẫu cùng prompt/seed cho bản base và từng update đã tách khỏi train. `fit-bridge` đọc file `gradient_updates` để quyết định G3.
4. Khi G3 đạt, train M1 no-cycle, kiểm tra full AR với các rank 4/8/16 và nhánh `training_mode: ordinary` dùng loss gốc. Tập test chỉ mở sau khi khóa scale, feature, Reader, bridge, ngưỡng và quality budget. Dùng `evaluate-m1` với `wrong_key_files` khi cần ablation khóa sai.
5. Tạo tập BitMark với mức delta 2 và nhiều mức khai báo trước. Dùng `evaluate-bitmark` với tập clean calibration riêng và `bitmark_generation` trỏ `summary.json` từ worker. So sánh bằng `compare`, với một JSON chứa `kmbc`, `bitmark`, `quality` trỏ các receipt. Quality receipt của phép so phải đặt BitMark và KMBC làm hai arm trên cùng tập ảnh tham chiếu và dùng cùng extractor. Giữ link mapping bên cạnh artifact.
6. Chạy M2 theo thứ tự 0%, 100%, rồi 5% và 10% nếu có tín hiệu ban đầu. Các mức còn lại là 1%, 25% và 50%. `train-m2` chấp nhận chỉ RGB/prompt và lưu checkpoint có provenance. Lặp generate và `evaluate-m2` trên test rời. `summarize-m2` lấy danh sách receipt của các seed qua `score_stage_inputs`. Tập hiệu chuẩn M2 độc lập cấp cho `m2_calibration`. Primary dùng cố định ngưỡng gốc của từng detector.
7. `signal-transfer` đọc JSON `score_stage_inputs` có khóa A–E, mỗi khóa có `clean`, `marked` và tùy chọn `convention`. A, D đọc bits thật trước decode, B, E đọc re-encoded PNG. C trỏ đúng manifest RGB mà student nhận. Nếu thay codec hoặc tiền xử lý, ghi thang điểm khác để tránh tỷ lệ không tương thích.

## Chất lượng, robustness và ngưỡng

`quality` đọc NPZ gồm `inception_clean`, `inception_marked`, `inception_reference`, `clip_clean`, `clip_marked`, danh sách `image_ids`, chuỗi `extractor_id` và mảng `lpips` nếu có. Các vector cần được đo bằng extractor đã ghim và tiền xử lý chung. FID/KID/CLIP/LPIPS từ lượng ảnh nhỏ chỉ dùng để debug. Có thể tạo NPZ bằng `extract-quality`. Cài `.[quality]` và khai báo `quality_inception` cho trọng số torch-fidelity Inception, `quality_clip` cho snapshot CLIP local dạng safetensors, `quality_reference` cho manifest RGB độc lập, và `quality_lpips` nếu có model TorchScript trả khoảng cách trên cặp ảnh [-1,1]. Trình trích xuất lưu danh tính và hash trọng số local.

Robustness cố định gồm JPEG quality 75, resize 50% rồi phóng lại, crop giữa khoảng 80%, blur Gaussian radius 1, noise Gaussian sigma 5 trên thang 8 bit và decode–re-encode. FPR và TPR tại ngưỡng primary được lưu cùng biến thể ngưỡng riêng theo điều kiện khi hiệu chuẩn đủ. Báo cáo group mean ở 1/4/16/64 dùng nhóm ảnh không chồng lặp và ngưỡng riêng.

Các ngưỡng gate trong [base.yaml](../configs/base.yaml) là mục tiêu kỹ thuật khai báo trước. Thay ngưỡng cần ghi protocol mới và giữ nguyên tập test. Cảnh báo về độ lệch bridge khi dùng teacher forcing vẫn áp dụng ngay cả khi thống kê mẫu trước codec tốt.

## Cycle, full student và VAR

- `lora_cycle.yaml` giữ no-cycle là đường nghiên cứu chính. `training_mode: cycle` thêm Huber giữa feature trước và sau codec. `cycle-only` bỏ loss watermark surrogate, còn `post-codec` thêm loss watermark sau codec. `cycle_scales` chỉ định các scale lấy mẫu mới, các scale còn lại điền từ prefix. Đây là rollout theo prefix cố định. Step đầu phải có gradient hữu hạn và khác 0 qua codec tới xác suất bit.
- `prepare-m2-full` tạo JSONL RGB/prompt theo schema Infinity thật. `train-m2-full` dùng trainer FSDP upstream với ngân sách epoch/process đã khai báo. Gán `full_student_receipt` trỏ đến `full_student.json` khi chạy `generate` rồi dùng `evaluate-m2`. Báo cáo tách protocol FSDP và LoRA.
- `audit-var` dùng chính tokenizer VQ của VAR và trích xuất feature không gian từ codebook embeddings. Chạy riêng qua `var_extension.yaml`.
