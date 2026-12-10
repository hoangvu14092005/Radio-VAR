# Lịch sử và phiên bản tài liệu

**Phiên bản tài liệu 1.5.2 · 10/12/2026.** Danh sách máy đọc được nằm trong [manifest](../manifests/documentation_release.json).

## Release 1.5.2 · Kế hoạch hai máy và bằng chứng P2 Recovery

Đưa phân công Minh/Vũ và lịch bàn giao 10–12/12 từ kế hoạch Word vào [kế hoạch hiện hành](plan_20261210.md). Bổ sung [báo cáo đối chiếu P2 Recovery](../reports/p2_recovery_20261210.md) từ gói riêng. Ghi tỷ lệ báo nhầm quan sát bên cạnh ngưỡng hiệu chuẩn danh nghĩa và giữ P3/P4/G6 ở trạng thái kế hoạch.

## Kế hoạch phục hồi P2 v1.2 — 07/12/2026

Phân công [hai người chạy song song](p2_recovery_implementation_plan.md#phân-công-hai-người-làm-song-song). Một người giữ cache P2 và chạy trace F3, người còn lại chạy đối chứng BitMark và kiểm chất lượng. G6 chia ledger theo nhóm với hai checkpoint riêng và chấm tập trung sau khi ghép đủ dữ liệu. [Hướng dẫn bàn giao v1.0](p2_g0_g3_parallel_runbook.md) cụ thể hóa phạm vi hiện tại đến G3, điều kiện mở pilot trên ledger chung và mẫu báo tiến độ. Kế hoạch chưa thực thi.

## Kế hoạch phục hồi P2 v1.1 — 07/12/2026

Tích hợp đề xuất người dùng cung cấp ở bản 1.0 thành [kế hoạch thực thi v1.1](p2_recovery_implementation_plan.md), ghi cả SHA-256 nguồn. Giữ G0–G7 và chia hai đợt tại G3. Ưu tiên phép thử từ cache để giảm chi phí GPU, chuyển smoke có tải model sang G2, tách sàng lọc khỏi xác nhận độc lập và ghi lại điểm dừng theo từng chặng. Hai bảng và cổng lịch sử tiếp tục tra ở báo cáo nghiệm thu P2. Các đề xuất ngưỡng, cỡ mẫu và ngân sách v1.1 cần duyệt trước thực thi. Đồng bộ liên kết trong mục lục, giao thức thực nghiệm và runbook Colab.

## Release 1.5.0 — sanity embedding/gradient và đồng bộ RCAM plan

Người dùng giao rà tham số, phân tích các họ nhúng, triển khai sanity trên Colab và đồng bộ `rcam_lw_implementation_plan.md`; M1/M2 vẫn khóa đến xác nhận chính thức. Có yêu cầu tạm dừng để restart ChatGPT rồi tiếp tục; không coi pause là hủy công việc.

| File / nhóm | Thay đổi và lý do | Phạm vi |
|---|---|---|
| `configs/sanity_embedding_v1.json` | Chốt feature/scale/dose/prompt roles/seeds/gates/cutoff trước khi xem kết quả | Inference pilot v1; không training config |
| `evaluation/embedding_sanity.py`, 11 tests mới | F1 log-odds gradient guidance, F0–F3 expectations, closed-form/finite difference/zero/stationary/invalid input checks | Không optimizer, không sửa baseline |
| Colab bootstrap/worker/checker scripts | Pinned source/checkpoint runtime, fresh split, paired hard RGB, gradient probe, bounded resources và receipts | Sanity riêng; head-only scope ghi rõ |
| `docs/embedding_sanity_protocol.md` | Tính hợp lệ tham số, lựa chọn triển khai, expected stability/performance, acceptance và failure gates | Protocol GPU-v2; v1 giữ làm lịch sử |
| `reports/embedding_sanity_20261206.md` | CPU numerical results và actual Colab status, không trộn synthetic/runtime evidence | Evidence report cập nhật theo receipts |
| `docs/rcam_lw_implementation_plan.md` | Tách sanity F1 mới khỏi RCAM F0 R0–R5; giải thích cờ R0 lịch sử khác R1 PASS hiện có | R2 vẫn chưa chạy |
| README/index/experimental protocol/limitations/manifests | Đồng bộ F1 s2 trước, F2 s12 challenger, no-training gate, links/version | 1.5.0 |

Yêu cầu GPU-only mới thay backend v1 bằng v2: T5 forward/features/MC/gradient/metrics dùng CUDA, không fallback CPU. Bootstrap và receipt checker đã đồng bộ; bootstrap từ chối ghi đè attempt cũ. Kết quả CPU được giữ nhãn lịch sử.

Evidence cuối: CUDA-v2 16 cặp COMPLETE/exit0, 12 CUDA tests PASS, numerical/replay PASS; .25 có 6/8 post-RGB shift dương nhưng specificity chỉ1/8 và PSNR~16 dB. Quyết định chưa duyệt training/config. Thêm public aggregate receipt; private archive đã tải và kiểm tra đủ 90 file.

Đổi thứ tự ứng viên không đổi baseline. Không dùng heldout cũ để tune feature/key/dose. Kappa .25/.5 là log-odds bound, không phải margin/learning rate. Head shadow gradient không chứng minh full Transformer/G3; 8 eval groups không đủ FPR1%. Chỉ báo actual execution đã đọc được receipt, không lấy ô notebook Executing làm bằng chứng hoàn tất.

## Release 1.4.0 — nhập feature comparison và cập nhật sanity protocol

Nhập ZIP `feature_comparison_20261205_085154.zip` người dùng cung cấp ngày 06/12. Giữ bản sanity draft người dùng vừa bổ sung, cập nhật phần bằng chứng clean theo các CSV đã có; không thực thi các yêu cầu thử nghiệm ghi trong nguồn.

| File / nhóm | Thay đổi và lý do | Phiên bản / trạng thái |
|---|---|---|
| `reports/feature_comparison_import_20261206.md` | Kết quả F1–F4, NRMSE/correlation, ngữ nghĩa aggregate và giới hạn provenance | 1.4.0, IMPORTED_AGGREGATES_ONLY |
| `reports/metrics/feature_comparison_20261205.csv` | Giữ nguyên bytes bảng nguồn 52 dòng, bảo vệ bằng `.gitattributes` | SOURCE_AGGREGATE_COPY |
| `reports/metrics/feature_comparison_20261205.json` | SHA-256 archive/48 members, 561 phép kiểm aggregate, thiếu raw/source/runtime được ghi rõ | 1.4.0, INTERNAL_CONSISTENCY_PASS |
| `docs/experimental_protocol.md` | Ghi feature comparison đã có, sanity theo key vẫn chưa chạy; F2 s12 có lệch trị số, không loại tuyệt đối s11 | 1.4.0, PROPOSED_SANITY_NOT_EXECUTED |
| README, index, limitations | Đồng bộ bằng chứng mới và giới hạn; không đếm thêm cohort, không đổi baseline | 1.4.0 |
| Research inputs và release inventory | Truy nguồn ZIP, hash, version/status; giữ RCAM R1 và các báo cáo cũ | 1.4.0 |

Không có raw tensor hoặc sample manifest trong ZIP nên không tuyên bố raw replay/sample-lineage PASS. `compare-feature-groups` chưa có trong source checkout này. Trọng số/key/carrier/threshold/ledger và role assignments giữ nguyên; không chạy R2, train M1/M2 hoặc dùng GPU. Private archive và toàn bộ metadata giữ ngoài Git, chỉ xuất aggregate an toàn.

## Release 1.3.0 — R1 re-encode, replay và diagnostics; dừng trước R2

Người dùng giao R1 riêng: ưu tiên Kaggle, fallback Colab, re-encode đúng 376 RGB bằng codec baseline, kiểm tra và dừng trước R2/M1/M2. Kaggle Queued đã hủy; Colab T4 encode hoàn tất, cache được tải về và kiểm tra độc lập trên CPU. Không đổi thuật toán nhúng, key/carrier, baseline normalization, weights, threshold hoặc ledger.

| File / nhóm | Thay đổi và lý do | Phiên bản / trạng thái |
|---|---|---|
| `src/kmbc/evaluation/rcam_r1.py` | Adapter q chia saved weight, replay giữ FP32, energy/covariance/variance diagnostics mô tả | R1 only; không estimator/solver |
| `scripts/reencode_rcam_r1.py` | Worker VAE-only codec baseline, checkpoint/source/runtime pins và repeat check; private input plan | Tái hiện phương pháp, không chứa private payload |
| `scripts/check_rcam_r1.py` | Kiểm hash/376 ID/13 binary grids/F0; replay frozen hard32 và threshold100 anchors, không retune | Real cache PASS |
| `tests/unit/test_rcam_r1.py` | 12 bài tổng hợp: weights không đều, bias, contract rejection, energy/rank và variance invariants | Repo 68 tests PASS |
| `reports/rcam_r1_20261205.md`, `reports/metrics/rcam_r1_20261205.json` | Bằng chứng thực 376/376, sai số replay, số liệu hard32, resource scope và điểm dừng | 1.3.0, R1_PASS_IN_SAMPLE_ONLY |
| README, chỉ mục, đặc tả, runbook, limitations | Tách hard32 in-sample khỏi cov-fit/development mới và efficacy | 1.3.0 |
| Research inputs, release manifest, changelog | Inventory/version/provenance và lý do; giữ R0 reports/ledger làm snapshot | 1.3.0 |

H/d_eff gộp trên chính tập hard-fit gần đều do normalization; không coi đó là xác nhận độc lập. Sáu role RCAM mới vẫn chưa có dữ liệu. Không fit Ledoit–Wolf/weights, không whitening, không mở R2 và không train M1/M2. Private cache/q/z/keys/RGB/temporary URLs vẫn ngoài Git. Handoff private R1 ràng buộc cache/result với baseline và ledger, không sửa frozen ledger để nâng gate R0.

## Release 1.2.0 — khôi phục pilot và khóa prospective ledger

Theo yêu cầu khôi phục Kaggle, chốt ledger và chạy lại R0; không tự chạy R1. Tải output của phiên clean COMPLETE, không gửi kernel/train mới. Colab chỉ là fallback khi Kaggle không truy cập được; lần này không cần dùng.

| File / nhóm | Thay đổi và lý do | Phiên bản / trạng thái |
|---|---|---|
| `src/kmbc/evaluation/rcam_r0.py` | Registry overlay có hash, kiểm tra đúng ID/role/metadata và asset bytes, tách prospective metadata khỏi generated samples | R0 only; không đổi gate full RCAM |
| `configs/rcam_r0.json` | Thêm private baseline_assets registry | Schema 1, không chứa dữ liệu/secret |
| `tests/unit/test_rcam_r0.py` | 3 bài mới về overlay, dữ liệu sai/thiếu và planned-vs-actual; tổng 56 test repo | SYNTHETIC TESTS |
| `reports/rcam_r0_recovery_20261205.md` | Bằng chứng recovery, prospective ledger, R0 rerun và những phần còn thiếu | 1.2.0, recovery evidence |
| README, chỉ mục, đặc tả, runbook, limitations | Đổi trạng thái mới; raw asset readiness khác numerical post-RGB replay và full data readiness | 1.2.0 |
| Hai manifests và changelog này | Versions/status/provenance, giữ báo cáo R0 đầu tiên làm snapshot | 1.2.0 |

Không thay baseline key, normalization, carrier, frozen calibration manifests, 376 role assignments hoặc heldout. Dữ liệu tải về, signed download URLs, hashes registry/ledger riêng tư và trace tensors giữ dưới `outputs/`, không lên Git. Prospective 1.832 source groups được đăng ký trước; tất cả vẫn NOT_GENERATED và không mở gate dữ liệu thật. Không coi 64 prompt calibration là 64 Student runs. Báo cáo recovery ghi các kết quả đã kiểm tra; không gộp với watermark/radioactivity efficacy.

## Release 1.1.0 — R0 preflight, dừng trước R1

PR tài liệu #1 đã merge vào main tại `eb1ae0f413b7cf482866282531da1559af6cc25d` theo yêu cầu người dùng. R0 được triển khai/chạy riêng, không khởi chạy R1–R5. Không đổi thiết kế score/loss/kiến trúc V3 hoặc private baseline.

| File / nhóm | Nội dung và lý do | Phiên bản / trạng thái |
|---|---|---|
| `src/kmbc/evaluation/rcam_r0.py` | Preflight chỉ đọc: hash/schema/key/profile/pinned sources, split overlap, asset availability, private receipts và điều kiện dừng | R0 implemented; data gate BLOCKED |
| `configs/rcam_r0.json` | Contract đường dẫn và fingerprints cho pilot đang có; không chứa private key/carrier | Config schema 1 |
| `tests/unit/test_rcam_r0.py` | 22 bài kiểm tra tính đúng và các trường hợp từ chối; ngăn false PASS khi thiếu dữ liệu hoặc leakage | SYNTHETIC TESTS, PASS |
| `reports/rcam_r0_20261205.md` | 408 metadata records được bảo vệ, baseline PASS, missing assets/roles và test/resource evidence | 1.1.0, R0_RESULT_BLOCKED |
| `README.md`, `docs/README.md`, `docs/limitations.md` | Phân biệt preflight R0 đã có với score/fit RCAM chưa triển khai | 1.1.0 |
| `docs/rcam_lw_reader_v2.md`, `docs/rcam_lw_implementation_plan.md` | Trạng thái R0, lệnh thật, private ledger, source hash và điểm dừng từng bước | 1.1.0 |
| `manifests/research_inputs.json`, `manifests/documentation_release.json`, changelog này | Inventory/version, R0_PREFLIGHT_ONLY, giữ empirics NOT_EVALUATED | 1.1.0 |

Kết quả: 53 tests pass. R0 runtime exit 2/BLOCKED vì dữ liệu RCAM chưa được phân vai và RGB pilot local chưa đủ để kiểm tra nội dung. Đây là thiếu đầu vào, không phải baseline bị hỏng. Không công bố fingerprints riêng tư hoặc đổi role cũ. Không sử dụng GPU hay bắt đầu pilot Student để gỡ gate.

## Release 1.0.0 — RCAM-LW Reader-only design

Yêu cầu: xem xét đề xuất RCAM, bổ sung hướng dẫn thực hiện và đồng bộ tài liệu trong repo. Phạm vi thay đổi là tài liệu/provenance; không sửa `src/`, tests, training configs, upstream revisions hoặc bundle Reader private.

| File / nhóm tài liệu | Nội dung cập nhật | Lý do | Phiên bản / trạng thái |
|---|---|---|---|
| `docs/proposals/RCAM_Covariance_VAR_Proposal.md` | Lưu nguyên bản nguồn và SHA-256; `.gitattributes` giữ line endings và Markdown hard breaks gốc | Bảo toàn nội dung đầu vào, không sửa claim nguồn thành kết quả repo | `unversioned_as_received`, archived source |
| `docs/rcam_lw_reader_v2.md` | Công thức, adapter q, covariance, delta, QP, calibration, state, promotion | Làm rõ chỗ thiếu khi ghép reference code vào Reader hiện có | 1.0.0, DESIGN_READY |
| `docs/rcam_lw_implementation_plan.md` | R0–R5, split ledger, API/path mapping, tests, ngân sách và bàn giao | Nhóm có thể triển khai từng bước, không tự gộp GPU/train | 1.0.0, PLAN_ONLY |
| `reports/reader_readiness_20261205.md` | Tổng hợp baseline fit và phạm vi kiểm chứng từ receipt hiện có | Không nhầm PASS_FIT/clean audit với watermark/radioactivity | 1.0.0, EVIDENCE_SNAPSHOT |
| `reports/rcam_documentation_validation_20261205.md` | Kết quả kiểm tra tài liệu, toán tổng hợp và test repo | Phân biệt tài liệu đúng/nhất quán với RCAM có hiệu quả thật | 1.0.0, VALIDATION_REPORT |
| `README.md`, `docs/README.md` | Entry point mới, tình trạng 05/12, link đặc tả và runbook | Loại thông tin tổng quan đã lỗi thời và chỉ một hướng đọc thống nhất | 1.0.0 |
| `docs/architecture.md`, `docs/mathematics.md` | Tách nhánh RCAM hậu kiểm khỏi Soft Reader/loss, công thức và giới hạn | Giữ kiến trúc Infinity→M1→RGB→M2 và cách tính baseline | 1.0.0 |
| `docs/research_decisions.md` | ADR-RCAM-001, phạm vi/chọn 3D/prior/baseline | Truy vết nguồn → quyết định → điều kiện kiểm chứng | 1.0.0 |
| `docs/experimental_protocol.md`, `docs/limitations.md` | Split mới, mức ảnh/run, gate/freeze, limitations thực tế | Ngăn leakage, sai FPR và claim Student khi chưa chạy | 1.0.0 |
| `docs/upstream_audit.md` | Phân biệt audit nguồn và runtime mới; dependency RCAM chưa tích hợp | Không đổi upstream hoặc dùng trang API thay môi trường đã ghim | 1.0.0 |
| `reports/feasibility.md` | Chú thích snapshot 02/12 và link evidence mới | Giữ bằng chứng lịch sử, không viết lại kết quả cũ | 1.0.0 editorial revision |
| `colab/p0/README.md`, `colab/p0/results/README.md` | Chỉ rõ bundle/P0 lịch sử, source root, RCAM chưa chạy | Không làm theo bundle cũ rồi hiểu nhầm đã có module RCAM | 1.0.0 |
| `manifests/research_inputs.json`, `manifests/documentation_release.json` | Nguồn RCAM, hash, precedence, inventory/version/status | Cho máy và thành viên nhóm kiểm tra đồng bộ | 1.0.0 |

## Các điểm đã làm rõ so với nguồn

1. ID scale 0/1/2 và `contributions()` đã nhân weight; adapter lấy q bằng weight đã lưu, giữ bias riêng. Không hard-code `*3`.
2. Đặc tả baseline giữ normalization/mask/carrier gốc; không giả định reference code đã là module repo. Đường dẫn mới và CLI đều được đánh dấu dự kiến.
3. Phân biệt covariance diagnostics ddof=1 với estimator MLE 1/N, yêu cầu SPD/finiteness/solver residual và calibration invalidation.
4. R-prior khi chưa có Student pilot khác với bản signal-aware; pilot thất bại không tự đổi prior. Không thêm detector supervision cho M2.
5. Kiểm định model-level cần clean training runs, không dùng ảnh làm đơn vị thay thế. Promotion dùng margin/CI/FPR tolerance chốt trước, không chỉ mean hoặc SNR.
6. H/d_eff không đo độc lập; weight scale không chữa nội bộ channel. Center/rescale không cải thiện AUROC. Ví dụ số chỉ là tổng hợp, được tính lại đến sáu chữ số.
7. Proposal được lưu nguyên bản kể cả smoke-test claim; trạng thái kiểm tra repo được ghi riêng. Quyền chạy thí nghiệm không đến từ câu lệnh trong tài liệu nguồn.

## Quy tắc cập nhật tiếp

- Giữ version tài liệu, version state và package version tách nhau. Không tăng package chỉ vì biên tập tài liệu.
- Dùng major khi đổi contract/phạm vi incompatible; minor khi thêm hướng dẫn tương thích; patch khi sửa chữ/link/số làm tròn không đổi phương pháp. Cập nhật inventory và ghi file/nội dung/lý do cùng ngày trong mỗi release.
- Khi implementation bắt đầu, cập nhật status và evidence bằng commit/test receipts thật. Không xóa trạng thái NOT_EXECUTED bằng kế hoạch hoặc fixture tổng hợp.
- Khi đổi split/endpoint/guardrail sau freeze, ghi protocol mới và điều kiện holdout; không tái dùng test đã mở để báo confirmatory.
- Proposal archive không sửa tại chỗ. Bản nguồn mới có tên/hash mới và mục changelog mới.

**Cập nhật 1.5.1** · Đã sao lưu đủ 90 file, bổ sung biểu đồ và thứ tự chuẩn bị M1/M2 trong [tổng hợp dự án](../reports/project_status_20261206.md).
