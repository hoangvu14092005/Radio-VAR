# RCAM-LW — hướng dẫn triển khai theo từng bước

**Phiên bản tài liệu 1.5.0 · 06/12/2026 · R1_PASS, SANITY_SEPARATE, STOP_BEFORE_R2.**

Đọc [đặc tả](rcam_lw_reader_v2.md) trước khi code. Kế hoạch này không cấp ngân sách GPU mới hoặc cho phép gộp các bước thành một job train. Có [báo cáo R0 ban đầu](../reports/rcam_r0_20261205.md) và [lần khôi phục/chạy lại](../reports/rcam_r0_recovery_20261205.md); có [R1 PASS](../reports/rcam_r1_20261205.md), dừng trước R2. Dùng prefix `R0–R5` để không nhầm với Stage 0–6 cũ hoặc Stage A/B.

## 1. Điểm xuất phát và thứ tự

```mermaid
flowchart TD
    A[Baseline Reader đã fit · giữ nguyên] --> R0[R0 · khóa input và split ledger]
    R0 --> R1[R1 · adapter q và diagnostics CPU]
    R1 --> R2[R2 · solver và state CPU]
    R2 --> P[R-prior · chỉ prototype nếu chưa có pilot]
    R2 --> G[Prerequisite · M1 và Student pilot thật\nquy trình V3 riêng và ngân sách riêng]
    G --> R3[R3 · fit signal-aware và freeze]
    P --> W[Dừng ở prototype · không thay baseline]
    R3 --> R4[R4 · calibration độc lập]
    R4 --> R5[R5 · test đóng băng và quyết định]
```

Không dùng kết quả prototype làm lý do tự động bắt đầu train. Quy trình V3 vẫn cần bridge/gradient gates trước watermark M1, sau đó RGB-only M2. RCAM là nhánh hậu kiểm Reader; không thay mục tiêu LoRA để tạo dữ liệu có lợi cho R.

### Đồng bộ nhánh sanity mới với RCAM

[Feature comparison nhập ngày 06/12](../reports/feature_comparison_import_20261206.md) là khảo sát clean F1–F4, không phải R2 hoặc Student pilot. [Protocol sanity embedding/gradient](embedding_sanity_protocol.md) kiểm tra F1 scale 2 trước, F2 scale 12 là challenger sau. Hai nhánh phải ghi receipt riêng:

```text
Baseline F0 0/1/2 đã khóa → R0 → R1 PASS → [DỪNG trước R2]
                                  |
                                  +→ Sanity F1 s2: toán → nhúng lúc inference → hard RGB → gradient probe
                                      → báo kết quả → người dùng xác nhận
                                      → chưa tự train M1/M2 hoặc đổi baseline/RCAM
```

F1/F2 là feature candidates khác không gian F0, không được truyền ba điểm mới vào RCAM state/frozen threshold cũ. Nếu được chọn sau independent validation, cần baseline version/schema/normalization/carrier/calibration và protocol mới trước áp dụng RCAM. RCAM-LW hiện vẫn chỉ kết hợp ba score F0 baseline; không nhét channel weighting/whitening/key thích nghi vào R2 âm thầm.

| Sanity riêng | Phạm vi và đầu ra | Gate và giới hạn |
|---|---|---|
| Kiểm cấu hình | [Config GPU-v2](../configs/sanity_embedding_gpu_v2.json), nguồn/checkpoint pins, fresh prompt ledger, resource cutoff | Không dùng 376/Stage A holdout để chọn feature/key/normalization |
| Kiểm toán CUDA | Closed-form/FP64 gradcheck/finite difference/zero dose/stationary case; CPU chỉ là lịch sử | PASS số học không là embedding efficacy |
| Pilot Colab frozen model | 8 clean normalization, 8 eval group, kappa .25/.5, 5 wrong keys; sampler intervention, không optimizer | PNG re-encode đúng codec, zero-dose parity, lưu cả dose và mọi thất bại |
| Probe gradient | Logits thực và FP32 shadow output head với activations thực | Head-only không là full Transformer G3; grad A=0 tại B=0 là kỳ vọng |
| Báo cáo + dừng | Public aggregate/private RGB+keys+vectors; numerical status riêng signal/quality | Không gọi train-m1/train-m2, không dùng PASS để tự cấp quyền train |

**Kết quả sanity GPU-v2 ngày 06/12:** 16/16 cặp hoàn tất, CUDA numerical/replay PASS. F1 s2 kappa .25 có hậu-RGB shift dương 6/8, .5 có 5/8 và mean âm; cả hai chỉ 1/8 group vượt mọi wrong key, PSNR trung bình ~16 dB. Chưa chốt feature/scale hoặc mở training. [Phân tích và số liệu](../reports/embedding_sanity_20261206.md); giữ R1 PASS và STOP trước R2.

Parameter hợp lệ về shape hoặc hash chưa chứng minh tín hiệu. Kappa .25/.5 là độ dịch log-odds tối đa, khác margin/learning-rate/LoRA strength. Với sampler bit hai lớp, top-k 900 clamp về 2; top-p .97 có thể làm support một lớp và làm gradient surrogate khác hard response. Những điểm này phải đo, không sửa sampler sau xem kết quả rồi gộp vào cùng protocol.

**Yêu cầu GPU-only mới nhất được ưu tiên:** kiểm toán CPU của v1 là evidence lịch sử trước khi người dùng đổi yêu cầu. Từ GPU-v2, mọi phép tính model/features/normalization/gradient/MC/metrics chạy CUDA, không numerical CPU fallback; dùng [config v2](../configs/sanity_embedding_gpu_v2.json), [CUDA preflight](../scripts/gpu_sanity_preflight.py) và [CUDA receipt checker](../scripts/check_embedding_sanity_cuda.py). CPU host làm tokenization/I/O/điều phối và chứa weights offload, không chạy forward/probe. Không đánh đồng 80 tests CPU lịch sử với full v2 validation; đọc actual CUDA receipts. Full-data gate RCAM và no-training gate không đổi.

## 2. Split ledger bắt buộc

Bộ hiện có 376 group gồm hard=32, soft=32, threshold=100, bridge_fit=32, bridge_val=100, train=16, quality_ref=32, validation=32. Xem [readiness](../reports/reader_readiness_20261205.md). Đây là phân vai baseline, không phải một kho 376 ảnh tùy ý dùng lại cho RCAM.

| Vai trò mới | Đầu vào | Quy tắc |
|---|---|---|
| baseline | Bundle Reader đã khóa | Chỉ đọc; normalization/mask/carrier không fit lại |
| cov_fit | Clean q từ group mới | Mốc kế hoạch 256+; nếu reuse hard-fit 32 thì nhãn prototype/adaptive-fit, không kết luận confirmatory |
| pilot_signal | Cặp clean/marked Student training runs | Tách cả training runs và dữ liệu nguồn khỏi final/calibration runs |
| development | Clean/marked diagnostics | Dùng chốt guardrail/ổn định; không dùng hiệu chuẩn hay final |
| image_calibration | Clean image groups | Độc lập với mọi lựa chọn data-adaptive của R; đúng miền H0 |
| run_calibration | Clean Student training runs | Chỉ cho model-level; không thay bằng ảnh từ một run |
| final_test | Clean/marked Teacher, round-trip, Student và wrong-key | Chỉ mở sau freeze; không fit/tune lại |

Ledger cần role, source/group ID, prompt canonicalization policy, generation seed, training-run ID, codec/profile, content hash và provenance. Kiểm tra giao nhau theo group/source, prompt, RGB hash và quan hệ training-run; near-duplicate cần gom nhóm trước. Khác seed nhưng cùng ảnh nguồn vẫn có thể leakage.

Giữ nguyên threshold=100, bridge_val=100 và validation=32 của baseline; không chuyển sang cov-fit, chọn delta hoặc chọn guardrail. Split mới phải được đăng ký riêng trước khi sử dụng. Bộ holdout đã mở để chọn mô hình trở thành development; muốn kiểm chứng cuối cần holdout mới. Hash không tự chứng minh tính độc lập thống kê.

## 3. Các gói công việc và đầu ra

| Bước | Đầu vào | Việc thực hiện | Đầu ra và gate | Trạng thái hiện tại |
|---|---|---|---|---|
| R0 | Baseline bundle + proposal + split ledger | Kiểm tra hash, scale order, schema, branch, profile; lập resource plan | `input_contract.json`, `split_audit.json`; không thiếu/mismatch/leakage | Contract PASS, full data readiness BLOCKED; giữ snapshot R0 |
| R1 | Bundle chỉ đọc + features hợp lệ | Xuất q chưa weight; replay B0; H/d_eff, covariance và decomposition | `projection_check.json`, diagnostics private; parity và invariants đạt | PASS: cache 376/376 + replay, diagnostics hard32 in-sample; chưa fit RCAM |
| R2 | Fixture tổng hợp + q_cov_fit đã duyệt | Ledoit–Wolf, QP, serialization, calibration lifecycle | Unit/integration CPU đạt; `fit_receipt.json`; R-prior nếu chưa có pilot | Chưa có module RCAM |
| R3 | Pilot run pairs độc lập + cov-fit/development | Fit delta và weights, CI theo run, kiểm tra ổn định; freeze | `frozen_state` + complete provenance; đủ tín hiệu và dữ liệu hoặc INCONCLUSIVE | BLOCKED_NO_STUDENT_PILOT |
| R4 | Frozen R + calibration mới | Calibrate riêng image/run, đúng key/domain/Reader | `calibration_receipt.json`; kiểm tra độ phân giải alpha và split | NOT_EXECUTED |
| R5 | Freeze + endpoint đã đăng ký + final heldout | B0/B1/R trên cùng ảnh/run; CI, FPR, power, wrong-key | `evaluation.json`, báo cáo quyết định giữ B0/promote R | NOT_EXECUTED |

Mỗi bước ghi input hashes, source revision, start/end, dependencies, resource consumed, output hashes và reason status. Dùng exit/status conventions hiện có: PASS=0, FAIL=1, BLOCKED=2, INCONCLUSIVE=3, NOT_RUN=4. `PASS_CPU`/`PASS_FIT` chỉ là chi tiết phạm vi, không thay thành `PASS_RADIOACTIVITY`. Sau mỗi bước dừng để rà kết quả; không tự nối sang train hoặc mở heldout.

## 4. Mapping vào repo và dependency

R1 hiện có adapter/diagnostics [rcam_r1.py](../src/kmbc/evaluation/rcam_r1.py), [checker](../scripts/check_rcam_r1.py), [codec worker tham số hóa](../scripts/reencode_rcam_r1.py) và [tests](../tests/unit/test_rcam_r1.py). R1 dùng cache hậu RGB đã xác minh, giữ frozen normalization/key/weights và chỉ mô tả hard32; không làm estimator R2.

```powershell
python scripts/check_rcam_r1.py --cache outputs/rcam_r1/result --output outputs/rcam_r1/check
```

R0 hiện có tại [rcam_r0.py](../src/kmbc/evaluation/rcam_r0.py), config [rcam_r0.json](../configs/rcam_r0.json). Module estimator/state R2 bên dưới vẫn dự kiến, không nằm trong R0/R1.

```powershell
python -m kmbc.evaluation.rcam_r0 --config configs/rcam_r0.json --output outputs/rcam_r0/recovered_20261205
```

Config chỉ chứa đường dẫn/fingerprint công khai. Cần private baseline artifacts và ledger riêng tại `outputs/rcam_r0/ledger.private.json`, không đưa chúng lên Git. Ledger schema 1 gồm baseline_roles_sha256 (canonical JSON), profile, codec_id và mapping `roles` cho cov_fit/pilot_signal/development/image_calibration/run_calibration/final_test. Ledger hiện ghi sáu role rỗng vì chưa có dữ liệu riêng; không tự lấp bằng holdout baseline. R0 trả exit 2/BLOCKED khi thiếu dữ liệu/lineage, exit 1/FAIL khi sai fingerprint/schema hoặc có overlap. Nó không gọi R1, extractor, score, solver hay GPU.

R0 kiểm tra metadata cả 376 pilot samples và 32 Stage A samples đã dùng chọn scale, chỉ hash RGB có sẵn. Không đọc tensor trace, không tính score trên heldout. Hash/nội dung file đầu vào được kiểm tra giữ nguyên; receipt ghi source revision, module hash và dirty-worktree flag để không nhầm code đang sửa với commit đã khóa. Metadata disjoint không chứng minh near-duplicate/source independence.

### Khôi phục đường dẫn và đóng băng ledger

Config có đầu vào tùy chọn `baseline_assets`, trỏ tới `outputs/rcam_recovery/restored_registry.private.json`. Registry schema 1 lưu `entries` cho đúng 376 ID/role/group/prompt/seed, codec/profile, đường dẫn tương đối local RGB/trace và SHA-256 của hai file. Ledger giữ `baseline_assets_sha256` để khóa registry. R0 kiểm tra đầy đủ ID/metadata/hash rồi chỉ đổi đường dẫn **trong bộ nhớ**; không sửa ba calibration manifest có đường dẫn Kaggle hoặc bundle baseline.

Ledger tách `roles` (dữ liệu thực đã sẵn sàng) với `planned_roles` (đăng ký trước). Mỗi planned row có `data_status=PLANNED_NOT_GENERATED`, không có đường dẫn RGB/trace hoặc actual training-run ID. R0 rà overlap prospective nhưng không tính các dòng này là dữ liệu fit/calibration/test đã có. Kế hoạch hiện dành 1.832 source-image groups độc lập theo metadata: cov-fit 256, pilot-signal prompts 128, development 128, image-calibration 1.000, run-calibration prompts 64, final-test prompts 256. **64 prompt không phải 64 clean Student runs.** Run budget/power vẫn phải chốt trước các bước dùng Student.

`baseline_replay_assets_ready` trong receipt R0 lịch sử chỉ xác nhận raw RGB/trace đã phục hồi. R0 không encode nên cờ `hard_rgb_feature_cache_verified=false` là trạng thái tại thời điểm R0, không phải kết luận hiện tại. R1 sau đó đã re-encode 376 RGB và replay PASS; handoff private `outputs/rcam_r1/handoff.private.json` ràng buộc cache/result với bundle/ledger. Không viết lại receipt/ledger lịch sử hoặc nâng overall R0 full-data gate khi sáu role mới chưa có dữ liệu. Trace AR trước decode không thay cache hậu RGB. Sanity F1 mới cũng không lấp dữ liệu RCAM còn thiếu.

| Thành phần | Hiện có | Bổ sung dự kiến |
|---|---|---|
| Score baseline | `src/kmbc/reader/hard_reader.py` | R1 đã có `evaluation/rcam_r1.py`, không sửa score/manifest gốc |
| State | `src/kmbc/reader/serialization.py` schema 1 | Serializer RCAM riêng, schema 1 với method tag và baseline fingerprint |
| Covariance/solver | NumPy/SciPy trong pyproject | `src/kmbc/reader/rcam_lw.py`; dependency scikit-learn cần khai báo và ghi phiên bản |
| Diagnostics | Feature/scale audit hiện có | R1 đã có `evaluation/rcam_r1.py`; chưa có estimator |
| CLI | `src/kmbc/cli.py` | Handler `src/kmbc/evaluation/rcam_cli.py`, config riêng |
| Test | `tests/unit`, `tests/integration` | Kiểm thử hợp đồng RCAM, không dùng dữ liệu riêng tư làm fixture |

Tên CLI dự kiến `diagnose-reader`, `fit-rcam-reader`, `calibrate-rcam-reader`, `evaluate-rcam-reader`. **Chưa phải các lệnh chạy được**; chỉ thêm vào README quickstart sau khi có parser, config validation, tests và `--help` thật. Không thêm YAML trông như đã dùng được khi module còn thiếu. Dùng source ở gốc repo, không sửa bản sao `radio_var_p0_upload/` hoặc ZIP cũ làm source chính.

Khi code, tách thành commit adapter/diagnostics, estimator/solver/state, rồi CLI/evaluation. Mỗi commit có acceptance evidence tương ứng; công việc GPU hoặc pilot Student cần kế hoạch và ngân sách được xác nhận riêng.

Sanity được người dùng giao riêng ngày 06/12 dùng Colab free T4 với [budget/cutoff GPU-v2](../configs/sanity_embedding_gpu_v2.json); không kế thừa quyền train từ ngân sách R1 cũ. Trạng thái execution tại [báo cáo sanity](../reports/embedding_sanity_20261206.md).

## 5. Kiểm thử cần viết khi triển khai

1. Replay q/B0 với weights không đều, bias khác 0 và scale order; reject zero weight, sai schema/mask/profile/key. Không hard-code `*3`.
2. Fit covariance đúng MLE 1/N; diagnostics ddof=1; test rank thiếu, singular nonzero và zero-variation fail. Cholesky và số hữu hạn sau ridge.
3. Cr tỷ lệ identity và delta đều cho w đều. Fixture mục 5 đặc tả cho `(5/12,5/12,1/6)`; kiểm tra objective bằng oracle độc lập.
4. Ràng buộc sum/cận/positive-signal, mixed-sign delta khả thi, delta không khả thi và solver thất bại; không silent prior fallback.
5. H/d_eff với năng lượng đều, one-hot, zero; covariance rank-1 nhưng năng lượng đều; internal-scale invariance; variance decomposition khớp variance score.
6. Score affine dương giữ ranking/AUROC. Ties p-value đúng; empty calibration, alpha không đủ phân giải, nonfinite input bị chặn.
7. Refit xóa calibration; serialize/reload khớp score/pvalue. Atomic write; mismatch baseline/key/profile/split/calibration phải fail.
8. Ledger reject role overlap, cùng nguồn/training-run và final Student lọt vào pilot. Không coi different seeds tự động là độc lập.
9. Integration CPU bằng fixture tổng hợp chạy export → diagnose → fit → freeze → calibrate → evaluate; ghi `evidence_kind=SYNTHETIC`, không ghi ảnh/model thật.
10. Khi có dữ liệu thật mới thêm kiểm chứng end-to-end private theo R3–R5, tách khỏi unit test và ngân sách CI.

Lệnh kiểm tra repo hiện có:

```powershell
python -m pytest
```

Test repo pass chỉ xác nhận code hiện có, không xác nhận các test RCAM liệt kê ở trên đã được viết/chạy. Tuyên bố smoke-test trong proposal gốc vẫn là tuyên bố của nguồn cho đến khi được tái hiện có receipt.

## 6. Ngân sách, bảo mật và bàn giao

R1 lần này được người dùng giao re-encode riêng: Kaggle Queued đã hủy, Colab T4 hoàn tất 376 ảnh, job 626,175 giây gồm setup worker, encode 414,209 giây; không train. Tổng thời gian allocation gồm idle chưa được đo đầy đủ; người dùng xác nhận runtime đã tự ngắt. Báo cáo R1 phân biệt thời gian job và allocation. Không tự chạy lại GPU hoặc R2. Ngân sách Kaggle cũ 0 đồng/tối đa 4 GPU-giờ cho pilot hiện hữu không tự mở rộng sang nhiều Student runs. Trước R3, tách chi phí generate, M1, paired M2, calibration và final test; tính theo tổng device-GPU-hours, có cutoff và output resume được. Không hứa đủ model-level FPR 1% trong ngân sách 4 giờ.

State/private arrays/checkpoints/RGB/key/directions giữ ngoài Git. Public report ghi aggregate, schema, versions, scope và lỗi; không đưa private manifest/dump vào log. Người bàn giao cung cấp vị trí private artifacts qua kênh được phép, không commit bí mật để người khác replay.

Khi kết thúc từng bước, cập nhật [changelog](documentation_changelog.md), [release manifest](../manifests/documentation_release.json) và evidence report. Mọi đổi toán, split, guardrail hoặc endpoint sau freeze cần phiên bản mới và final holdout mới nếu đã xem kết quả. Giữ B0 là mặc định cho đến khi có quyết định promotion dựa trên R5.

**Cập nhật 1.5.1** · Đã sao lưu đủ 90 file, bổ sung biểu đồ và thứ tự chuẩn bị M1/M2 trong [tổng hợp dự án](../reports/project_status_20261206.md).
