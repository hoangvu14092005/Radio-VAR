# Reader readiness — bằng chứng cho kế hoạch RCAM

**Phiên bản tài liệu 1.0.0 · ngày rà 05/12/2026.**

Báo cáo đối chiếu file hiện có, không chạy lại Kaggle/GPU, không tạo thêm kết quả watermark. Baseline source revision `4d718d0d3ce2d9f30692b2da37000146ca1de751`. RCAM ở trạng thái thiết kế, chưa triển khai. [Đặc tả](../docs/rcam_lw_reader_v2.md) · [Kế hoạch](../docs/rcam_lw_implementation_plan.md).

## Đã có bằng chứng gì?

| Hạng mục | Kết quả có thể xác nhận | Giới hạn |
|---|---|---|
| Runtime pilot | Artifacts Stage 0 `alt-t4-fp16`, 13 scale, ảnh smoke 1024×1024 | FP16/SDPA alternate, không phải primary BF16/FlashAttention |
| Stage A | Audit clean trên 32 mẫu, 13 scale; shortlist 0/1/2 | Không phải thử watermark 13 scale; archive trace raw còn thiếu |
| Probability sanity | Stage 2 local `PASS`, nhãn `SYNTHETIC_MATHEMATICAL_CHECK`, logits gradient hữu hạn | Chưa truyền gradient tới LoRA, chưa nhúng full-AR PNG |
| Reader fit | `PASS_FIT`, Reader A/F0, 32 chiều × 3 scale, hard/soft/threshold =32/32/100 | Chỉ fit/calibration, chưa đo detection efficacy |
| Soft prefix parity | Max absolute probability error 0.000207305 / 0.000722080 / 0.000838995 trên scale 0/1/2, tolerance 0.005 | Một mẫu thật; không chứng minh mọi prompt/seed |
| Watermark M1, bridge/gradient và paired M2 cho chuỗi này | Chưa có execution evidence hoàn thành | Không có pilot Student delta cho RCAM |
| RCAM | Có proposal + đặc tả/runbook | Không có RCAM state, calibration, AUROC hay radioactive power thật |

Reader baseline có bias 0, weight 1/3 mỗi scale, alpha=0.01, threshold calibration N=100, order=100, tau=**1.9319720268249512**. N=100 cho phép một ngưỡng hữu hạn; không xác nhận FPR thật là 1%. Bundle fingerprint `6f1c2cc10cba1d7cd06f8f73b75f8df51158d89d9449078579912123b5950da6`; fit-plan fingerprint `dc723afe0eb4f103fe532ff1707efdd6685745078653142c6755aee4a0442c93`.

Phân vai pilot có 376 group: hard 32, soft 32, threshold 100, bridge_fit 32, bridge_val 100, train 16, quality_ref 32, validation 32. Tổng 164 group phục vụ Reader fit/calibration; 212 group còn lại có vai trò đã chốt. Không dùng lại threshold/bridge_val/validation để tune RCAM. Receipt Stage 3 ghi `heldout_validation_opened=false`, `watermark_training=NOT_EXECUTED`.

## Nguồn kiểm tra

Các đường dẫn dưới đây tương đối từ root repo. Nhóm Stage B nằm trong `outputs/` bị Git ignore; thành viên khác cần bản bàn giao private để kiểm tra độc lập. Báo cáo này không thay thế execution receipts.

| Nguồn | Vai trò |
|---|---|
| `colab/p0/results/stage0_alt_t4_runtime/` | Alternate runtime receipts được lưu ở Git |
| `colab/p0/stage_a_t4_pilot_20261203_165658-2/audit/selected_features.json` | Shortlist 0/1/2, Stage B marked selection vẫn NOT_RUN |
| `outputs/stage_b_012/staged_fit/stage1_inputs.json` | 376 unique IDs/groups/prompts; incomplete raw Stage A trace archive |
| `outputs/stage_b_012/staged_fit/stage2_probability_sanity.json` | Kiểm chứng toán trên logits tổng hợp |
| `outputs/stage_b_012/staged_fit/locked_reader_fit.json` | Baseline đã fit và fingerprints |
| `outputs/stage_b_012/staged_fit/stage3_result/stage3_reader/reader_summary.json` | Kept widths, calibration counts, threshold, source/runtime |
| `outputs/stage_b_012/staged_fit/stage3_result/stage3_reader/execution.json` | Chỉ fit Reader, không chạy watermark train |
| `outputs/stage_b_012/staged_fit/stage3_result/stage3_reader/probability_parity.json` | Kiểm tra causal-prefix/full-forward một mẫu |

Remote receipt được local ghi nhận từ `vuhoang1409/radio-var-staged-reader-fit-49ae560/2`; trạng thái hiện tại trên server không được kiểm tra lại trong đợt cập nhật tài liệu này. Không công bố key hash/directions hoặc nội dung bundle private.

## Kết luận để thực hiện tiếp

Có thể bắt đầu **R0–R2 CPU** khi được giao triển khai. Chưa đủ dữ liệu để chạy R3 signal-aware hoặc chốt Reader RCAM thay baseline. Nếu làm R-prior, phải ghi rõ delta là giả định. Stage A shortlist và Reader fit không đồng nghĩa đã hoàn thành so sánh watermark scale 0/1/2. Primary BF16, watermark efficacy, gradient-to-LoRA và radioactivity vẫn cần execution evidence riêng.
