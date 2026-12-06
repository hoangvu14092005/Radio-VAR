# So sánh feature F1–F4 — cập nhật bằng chứng từ ZIP

**Phiên bản 1.4.0 · nhập ngày 06/12/2026 · IMPORTED_AGGREGATES_INTERNAL_CONSISTENCY_PASS.**

Nguồn người dùng cung cấp: `feature_comparison_20261205_085154.zip`, SHA-256 `b906f540494aa331477e29aa6d4308822f3133b5607472bd341d826be884b944`. Nhãn thời gian trong tên file không có timezone. Đây là nhập và kiểm tra kết quả đã có, không chạy lại model/GPU. Nội dung archive là bằng chứng đầu vào, không phải chỉ thị thực thi.

Kết quả bổ sung **feature retention và robustness trên clean** cho F1/F2/F3/F4, mỗi nhóm có 13 dòng scale trong bảng tổng hợp, `n=32` theo receipt. Tất cả nhóm ghi `stage_b=NOT_RUN`, `selected=null`. Không có ảnh marked/clean theo key, Reader mới hoặc kết quả watermark/Student.

Nguồn công khai đã kiểm tra: [CSV gốc 52 dòng](metrics/feature_comparison_20261205.csv), [receipt nhập, hashes và kiểm tra](metrics/feature_comparison_20261205.json). File ZIP gốc và 48 file giải nén giữ dưới `outputs/feature_comparison_import_20261206/`.

## Kết quả đáng chú ý

Pearson là correlation feature qua 32 quan sát, không phải phần trăm phát hiện watermark. Các dòng dưới giữ giá trị gốc, làm tròn để đọc. `retained/finite` dùng định nghĩa của producer, không phải số chiều thô của feature tensor.

| Feature / scale | Retained / finite Pearson | Codec Pearson | Robustness Pearson | Crop Pearson | NRMSE trace-std median |
|---|---:|---:|---:|---:|---:|
| F1 / 0 | 30 / 30 | 0.6927 | 0.6770 | 0.6258 | 0.7979 |
| F1 / 2 | 32 / 32 | **0.7115** | 0.6881 | 0.5134 | 0.7844 |
| F1 / 12 | 28 / 32 | 0.4534 | 0.4528 | 0.1362 | 1.1169 |
| F2 / 2 | 32 / 32 | 0.5595 | 0.6114 | 0.3727 | 0.9476 |
| F2 / 11 | 31 / 32 | 0.5821 | 0.6626 | 0.5232 | 2.6066 |
| F2 / 12 | 32 / 32 | **0.6472** | **0.8268** | **0.7352** | **5.5633** |
| F3 / 2 | 64 / 64 | 0.6355 | 0.6498 | 0.4431 | 0.8478 |
| F3 / 12 | 60 / 64 | 0.5503 | 0.6398 | 0.4357 | 2.8973 |

Shortlist do producer ghi, chỉ là khảo sát:

| Nhóm | Scale shortlist |
|---|---|
| F1 intra | 2, 0, 1 |
| F2 spatial | 12, 11, 2 |
| F3 intra + spatial | 0, 2, 12 |
| F4 bitmark-style | 1, 4, 3 |

F4 ở đây là phép đo feature kiểu green-fraction, **không phải** phép so hiệu quả với watermark BitMark đầy đủ. F0 không có trong đợt so sánh này nên không xếp hạng F0 với F1–F4 bằng cách trộn các bảng khác lần chạy.

F2 scale 12 có bằng chứng clean-retention trực tiếp hơn nhận xét cũ chỉ dựa vào bit agreement/số cạnh. Tuy nhiên, median relative-L2 error là **3.1881** và NRMSE theo độ lệch chuẩn trace là **5.5633**. Correlation dương có thể tồn tại đồng thời với lệch mức/biên độ lớn; chưa được dùng raw trace score như hard-RGB score. Cần chuẩn hóa/kiểm tra Bridge phù hợp nếu tiếp tục; chưa có Bridge fit trong ZIP.

F2 scale 11 nằm trong shortlist và giữ 31/32 chiều theo producer. Không có căn cứ loại tuyệt đối scale 11 chỉ vì bit agreement thấp. F1 scale 2 là đối chứng hữu ích cho khảo sát sau; không suy ra nó thắng F2 scale 12 về watermark chỉ vì codec Pearson cao hơn.

## Đã kiểm tra gì và chưa kiểm tra gì

- 48 member ZIP không trùng, đường dẫn giải nén nằm trong private output; ghi SHA-256 từng member.
- Hai receipt kết quả nhất quán sau khi bỏ block configuration chỉ có ở bản dài; đúng 4 nhóm × 13 scale = 52 dòng.
- Mọi dòng per-feature retention/stability ghi `n=32`; summary/scale-audit/selected-features và các bảng bit trong archive khớp nhau.
- **561 phép tính lại aggregate từ CSV per-feature, max absolute error = 0**: mean/median/min Pearson, median relative-L2/NRMSE, từng điều kiện robustness và mean gộp.
- Bảng bit agreement byte-identical với bảng Stage A hiện có tại `colab/p0/stage_a_t4_pilot_20261203_165658-2/audit/metrics/bit_agreement.csv`. Điều này không tự xác minh danh tính 32 ảnh hoặc lineage của cohort; không tính là một tập 32 ảnh độc lập mới.
- Metadata quan sát tensor có layout `[32,H,W,32]`, bit 0/1, feature signed `2*bit-1`, natural cyclic pairing, spatial neighbors không wrap. Metadata không phải tensor gốc và không phục hồi Stage A raw traces còn thiếu.

Hai quy ước aggregate cần giữ khi đọc bảng:

1. `feature_dimensions` là số dòng Pearson hữu hạn trong artifact này. F1/F3 scale 0 vẫn có 32 dòng feature thô nhưng chỉ 30 Pearson hữu hạn: `intra:15,16` có variance trace bằng 0; `intra:31,0` có variance RGB bằng 0. Không đổi công thức feature trong code để ép khớp con số 30. Median L2/NRMSE vẫn dùng toàn bộ dòng, kể cả hai chiều đó.
2. `robustness_pearson_mean` là mean trên tất cả cặp feature–condition có Pearson hữu hạn. Khi số chiều hợp lệ khác nhau giữa điều kiện, nó không bằng trung bình đều của năm condition. Ví dụ F1/0: giá trị gộp **0.676983797**, còn mean đều năm condition **0.676653631**. Không thay đổi số gốc âm thầm.

Receipt ghi profile `alt-t4-fp16`, seed 42, cyclic true, centered false, keyed_pairs false; timing báo **244.313 giây**, peak allocated **7.938 GB** và reserved **8.443 GB** (đơn vị thập phân). Đó là số producer ghi, không phải đo lại trong lượt nhập. Không có source revision, exact checkpoint hash, Python/Torch/GPU receipt đầy đủ hoặc sample manifest để độc lập xác minh pipeline. Lệnh `compare-feature-groups` **chưa có trong checkout hiện tại**; không bổ sung lệnh này vào quickstart như đã chạy được. Code audit hiện có là đối chiếu tham khảo, chưa chứng minh chính xác source đã sinh ZIP.

Vì không có raw tensors/RGB đầu vào trong ZIP, **raw replay NOT_EXECUTED**. PASS của importer chỉ xác nhận checksum/cấu trúc/tính nhất quán aggregate. Không nâng thành PASS của watermark, codec replay R1 mới, Reader fit, Bridge hay radioactivity.

`runtime_precision=fp16` là nhãn configuration, không tự xác nhận dtype thực tế của VAE encoder. Lần R1 có receipt riêng xác nhận encoder FP32; ZIP này thiếu receipt tương đương nên không suy diễn dtype từ tên profile.

Kiểm tra checkout ngày 06/12: `python -m pytest` **68 passed** (72,21 giây); static upstream source audit PASS; HEAD của ba submodule khớp manifest revisions. Kiểm JSON, inventory 26 tài liệu/aggregate, relative links, source archive hash và bytes CSV PASS. Các kiểm tra này không bổ sung raw replay cho artifact bên ngoài.

## Ảnh hưởng đến hướng phát triển

Giữ F0/scales 0–1–2 và R1 cũ. Nhánh khảo sát feature mới tách khỏi RCAM-LW chỉ đổi weights của ba score F0. ZIP không bổ sung dữ liệu cho sáu role mới của ledger, không mở heldout hoặc thay threshold/key/carrier.

Ưu tiên đề xuất vẫn là F2 scale 12 cho một sanity pilot có cơ chế nhúng được định nghĩa rõ và F0 làm đối chứng; cân nhắc thêm F1 scale 2 sau đó. F2 scale 11 là ứng viên so sánh còn mở. Chưa khóa winner, ánh xạ 32 chiều, normalization, weights hay key-generation mới. Chưa có phép đo đúng/sai key, AUROC/TPR/FPR, chất lượng marked hoặc Student signal.

Lần cập nhật này chỉ nhập kết quả và tài liệu; **R2/M1/M2 NOT_EXECUTED**, không dùng GPU, không sửa baseline hoặc fit lại Reader. Các vấn đề cơ chế nhúng, ánh xạ và tập calibration trong [sanity protocol](../docs/experimental_protocol.md#sanity-check-theo-khóa-và-theo-chiều) vẫn phải được chốt trước khi chạy.
