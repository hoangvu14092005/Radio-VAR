# RCAM R0 — khôi phục Kaggle, khóa ledger và chạy lại

**Phiên bản tài liệu 1.2.0 · 05/12/2026 · RECOVERY_PASS / POST_RGB_FEATURES_PENDING / FULL_DATA_GATE_BLOCKED.**

Đã lấy lại dữ liệu từ output COMPLETE của `vuhoang1409/radio-var-012-clean-continued-49ae560`, session `378025394`. Kaggle truy cập được nên không cần fallback Colab. Không gửi kernel mới, không dùng GPU, không train hoặc sinh thêm ảnh. R1 chưa được thực hiện.

## 1. Đã khôi phục được gì?

| Thành phần | Số lượng xác minh | Cách kiểm tra |
|---|---:|---|
| File tải về | 1.508 | Hoàn thành 10 trang listing, không file lỗi; length/hash ghi trong download manifest |
| Ảnh clean PNG | 376 | PNG/RGB/1024×1024 hợp lệ, 376 byte hashes khác nhau |
| Trace full AR | 376 | Load CPU `weights_only=True`; ID/prompt/seed/codec/sampling đúng; đủ 13 scale với codec-bit shapes tương ứng |
| Manifest mẫu | 376 | Mỗi file đúng một record, khớp ID/group/prompt/seed và đường dẫn ảnh/trace |
| Metadata generation | 376 | Codec/profile và CFG=3, T=1, top-k=900, top-p=0.97 đúng; weights=None |
| Metadata bundle | 4 | roles.json, run.json, complete_0.json, complete_1.json; role hash khớp frozen plan, tổng 188+188=376 |

Tổng tải **4.530.507.662 byte ≈ 4,22 GiB**, khoảng 11 phút 27 giây. Bước xác minh ảnh/trace/metadata khoảng 27 giây CPU. Đây là phục hồi output cũ, không phải kết quả sinh/huấn luyện mới. Trace chứa cả logits nhưng đợt này không tính feature, q, Reader score hoặc khả năng phát hiện watermark.

Nguồn generation vẫn là revision `4d718d0d3ce2d9f30692b2da37000146ca1de751`, profile `alt-t4-fp16`. Trace chứa bit trước decode; **không phải cache bit/feature sau khi mã hóa lại RGB** mà Hard Reader baseline dùng. Muốn numerical replay R1 cần chạy đúng tokenizer/codec trên PNG hoặc phục hồi cache post-RGB đã xác minh. T5 conditioning ở remote chưa tải trong lần này; hard RGB encoding cần codec, không cần T5/Transformer sinh ảnh. Soft-forward/training sau này cần conditioning/model artifacts riêng.

## 2. Baseline được giữ nguyên như thế nào?

Giữ nguyên 376 phân vai: hard=32, soft=32, threshold=100, bridge_fit=32, bridge_val=100, train=16, quality_ref=32, validation=32. Không chuyển threshold/bridge_val/validation sang cov-fit/development mới. Key, carrier, normalization, mask, weights và threshold Reader không thay đổi.

Các manifest frozen vẫn chứa đường dẫn Kaggle cũ và không được sửa. Registry riêng nối đúng ID/role/group/prompt/seed sang đường dẫn local, kèm hash RGB/trace và codec/profile. R0 xác minh registry rồi áp đường dẫn trong bộ nhớ. Registry hash được khóa trong ledger; các file private ở `outputs/`, không vào Git.

## 3. Ledger RCAM đã chốt ở mức nào?

Đã khóa **prospective metadata ledger v1.0.0**, selection seed `20261205`, tổng **1.832 source-image groups** từ `yerevann/coco-karpathy`, split validation 5.000 record, revision `448fdb1bc7b2d09e46881c4541a14d796a3d41e8`. Chọn theo source ID, loại group và prompt canonical đã dùng ở 376 pilot + 32 Stage A, không trùng giữa các role mới. Source parquet và planning fingerprint được lưu riêng tư.

| Role đăng ký trước | Nhóm nguồn/prompt đã dành | Dữ liệu mới đã sinh/train |
|---|---:|---:|
| cov_fit | 256 | 0 |
| pilot_signal | 128 prompt groups | 0 paired Student runs |
| development | 128 | 0 |
| image_calibration | 1.000 | 0 |
| run_calibration | 64 prompt groups dùng cho statistic mỗi run | 0 clean Student runs |
| final_test | 256 prompt groups | 0 |

Đây là **danh sách dành trước**, chưa phải dataset ảnh. Các row mang `PLANNED_NOT_GENERATED`, nằm trong `planned_roles`; `roles` chỉ chứa dữ liệu thực sẵn sàng và hiện vẫn rỗng. R0 không tính planned rows thành samples hoặc Student training runs.

Kế hoạch Student ghi 3 cặp pilot là mốc thăm dò, chưa được cấp ngân sách hay chạy. Model-level rank calibration ở alpha=1% cần ít nhất 99 clean Student runs cho độ phân giải p-value; **64 prompt không thay được 99 runs**, và 99 chỉ là độ phân giải chứ không đủ tự chứng minh FPR. Số final Student runs phải lập power/resource plan trước. Không tự khởi chạy thí nghiệm để lấp ledger.

## 4. R0 chạy lại ra sao?

| Gate / phạm vi | Kết quả mới | So với lần R0 trước |
|---|---|---|
| Baseline bundle/key/schema/profile/upstream | PASS | Tiếp tục khớp frozen inputs |
| Recovery registry | PASS, 376 samples | Trước chưa có local overlay |
| RGB hash coverage của dữ liệu đã có | **408/408**, không thiếu | Trước chỉ 32/408 |
| Overlap metadata/byte hashes giữa các role | 0 | Kiểm tra thêm được toàn bộ RGB pilot |
| Prospective ledger | PASS_METADATA_ONLY | Có 1.832 group đăng ký trước, chưa có generated data |
| `baseline_replay_assets_ready` | **true** | Chỉ xác nhận raw RGB/trace assets, không xác nhận numerical replay |
| Post-RGB hard feature cache / codec execution | Chưa xác minh cache; chưa chạy codec | R1 cần re-encode hoặc cache post-RGB đúng baseline |
| Input files thay đổi trong audit | Không | Bao gồm frozen baseline và recovered assets |
| Overall full-data readiness | **BLOCKED**, exit 2 | Sáu role dữ liệu RCAM thật chưa sẵn sàng |
| R1 / train / generation mới | NOT_EXECUTED | Không tự chuyển stage |

Không đổi điều kiện PASS toàn bộ để làm đẹp kết quả. Cờ baseline replay assets chỉ báo raw files đã phục hồi; `hard_rgb_feature_cache_verified=false` và `r1_hard_rgb_replay_status=REENCODE_OR_VERIFIED_POST_RGB_CACHE_REQUIRED` ngăn hiểu thành Hard Reader replay đã sẵn sàng/chạy. Không thay gate full RCAM hoặc cấp quyền tự chạy R1.

## 5. Còn thiếu gì trước và sau R1?

**Trước R1 trên bộ pilot đã có:** không còn thiếu PNG, trace AR hoặc metadata của 376 mẫu. Còn cần môi trường codec/weights đúng profile để re-encode RGB, hoặc một cache post-RGB đã xác minh; không được dùng `codec_bits` trong trace AR thay thế mà gọi là replay Hard Reader. Đã rà 10 file output của phiên Reader-fit trên Kaggle, không thấy cache post-RGB; chỉ có Reader/manifests/key và receipts. R0 chưa thực hiện encoding/feature extraction này. Adapter q/diagnostics cũng chưa viết/chạy vì thuộc R1. Archive trace raw của 32 Stage A cũ vẫn chưa có; không dùng nó để tuyên bố replay toàn bộ Stage A.

**Cho fit/evaluation RCAM tiếp theo:** còn thiếu ảnh/trace mới của cov-fit/development/calibration/final groups, paired Student pilot để tính delta, independent clean Student calibration runs, final Student runs và ngân sách/power plan. Image calibration phải khớp đúng H0/domain; không dùng clean Teacher thay clean Student calibration. Phải rà source/near-duplicate theo protocol trước khi coi cohort mới đủ độc lập. Hiện chỉ xác nhận ID/group/prompt/byte-hash separation, không chứng minh độc lập ngữ nghĩa hoặc cải thiện watermark.

Kết luận vận hành: raw pilot assets đã sẵn; chốt cách cung cấp post-RGB codes/features khi giao R1. Có thể dùng codec trên Kaggle/Colab hoặc CPU phù hợp, không cần train M1/M2. Giữ B0 và dừng để người dùng xem kết quả; chưa tự khởi chạy codec/GPU hoặc R1.

## 6. Đầu ra, lệnh và kiểm tra

- Private data: `outputs/rcam_recovery/download/clean_bundle/`.
- Private chain of custody: `download_manifest.private.json`, `restored_registry.private.json`, `recovery_receipt.json` trong `outputs/rcam_recovery/`. Signed download URLs giữ riêng, không công bố.
- Ledger hiện hành: `outputs/rcam_r0/ledger.private.json`; bản trước recovery được giữ tại `outputs/rcam_recovery/ledger_before_recovery.private.json`.
- R0 receipts mới: `outputs/rcam_r0/recovered_20261205/{input_contract,split_audit,resource_plan,r0_result}.json`. Receipt ghi revision/hash code và trạng thái working tree để kiểm tra nguồn thực thi.

```powershell
python -m kmbc.evaluation.rcam_r0 --config configs/rcam_r0.json --output outputs/rcam_r0/recovered_20261205
```

`python -m pytest`: **56 passed**, gồm 25 test R0, thêm kiểm tra overlay không làm đổi frozen files, metadata/asset thiếu hoặc bị sửa, planned data không bị đếm thành dữ liệu thật. Kiểm tra 21 mục tài liệu, 93 local links/anchors, versions/JSON và hash proposal cũng đạt. Synthetic tests không là efficacy evidence. **0 GPU-giờ mới, 0 đồng**. Không merge thêm PR hoặc chuyển R1 trong bước recovery này.
