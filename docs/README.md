# Tài liệu Radio-VAR / KMBC-LoRA V3

**Phiên bản tài liệu 1.5.2 · 10/12/2026.** [Manifest phiên bản](../manifests/documentation_release.json) · [Changelog](documentation_changelog.md).

## Đọc theo vai trò

| Nhu cầu | Tài liệu |
|---|---|
| Thực hiện kế hoạch Minh và Vũ ngày 10–12/12 | [Kế hoạch hai máy](plan_20261210.md), [bằng chứng P2 Recovery](../reports/p2_recovery_20261210.md) |
| Đọc kết quả F1 development trên Colab T4 | [Báo cáo Parity và Bridge](../reports/vu_f1_bridge_20261212.md), [số liệu tổng hợp Reader, CLIP, Parity và Bridge](../reports/metrics/f1_development_20261213.json) |
| Hiểu mục tiêu và tình trạng hiện tại | [README](../README.md), [Reader readiness](../reports/reader_readiness_20261205.md) |
| Hiểu kiến trúc, key/Reader/loss baseline | [Architecture](architecture.md), [Mathematics](mathematics.md), [quyết định V3](research_decisions.md) |
| Hiện thực RCAM-LW | [Đặc tả Reader v2](rcam_lw_reader_v2.md), [hướng dẫn R0–R5](rcam_lw_implementation_plan.md) |
| Kiểm tra đầu vào R0 và điểm còn thiếu | [R0 ban đầu](../reports/rcam_r0_20261205.md), [recovery + R0 rerun hiện hành](../reports/rcam_r0_recovery_20261205.md) |
| Kiểm tra re-encode/parity và diagnostics R1 | [R1 PASS và giới hạn in-sample](../reports/rcam_r1_20261205.md) |
| Đọc feature comparison F1–F4 vừa nhập | [Báo cáo, số liệu và giới hạn provenance](../reports/feature_comparison_import_20261206.md), [CSV 52 dòng](../reports/metrics/feature_comparison_20261205.csv) |
| Sanity nhúng/gradient trước khi cho phép train | [Protocol v1](embedding_sanity_protocol.md), [phân tích và execution report](../reports/embedding_sanity_20261206.md); tách khỏi R2 |
| Nối lại Phase 2 trên Colab mới | [Bàn giao checkpoint và lệnh khôi phục](../colab/p2/README.md), [giao thức nghiệm thu P2](p2_evaluation_protocol.md) |
| Đọc kết quả Phase 2 đã chạy đủ | [Báo cáo P2, 4 cấu hình và 6 điều kiện](../reports/p2_acceptance_20261207.md) |
| Xem nguyên nhân khả dĩ và bước chẩn đoán sau P2 | [Đề xuất Word v1.1](../reports/Radio-VAR_De-xuat-chan-doan-sau-P2_v1.1.docx), chưa thực thi |
| Phân công hai người chẩn đoán, sửa và xác nhận P2 | [Kế hoạch phục hồi P2 v1.2](p2_recovery_implementation_plan.md), gồm các mốc G0–G7 và ngân sách đề xuất |
| Chạy song song và bàn giao kết quả ở G3 | [Hướng dẫn dành cho A và B](p2_g0_g3_parallel_runbook.md), gồm ledger 24 mẫu, điều kiện chạy và báo cáo cuối |
| Thiết kế thí nghiệm, biết khi nào được kết luận | [Protocol](experimental_protocol.md), [limitations](limitations.md) |
| Đối chiếu upstream | [Upstream audit](upstream_audit.md), [revisions](../manifests/upstream_revisions.json) |
| Theo dõi thay đổi và nguồn đầu vào | [Changelog](documentation_changelog.md), [research inputs](../manifests/research_inputs.json) |
| Đọc bằng chứng lịch sử | [Feasibility 02/12](../reports/feasibility.md), [Colab P0](../colab/p0/README.md) |

## Thứ tự áp dụng

V3 chi phối implementation toàn hệ thống; V2 là nguồn gốc thiết kế. Proposal RCAM mới là tài liệu đầu vào. [Bản gốc lưu trữ](proposals/RCAM_Covariance_VAR_Proposal.md) giữ nguyên bytes để truy xuất nguồn; các câu yêu cầu chạy/triển khai và claim test trong đó không phải lệnh thực thi hoặc kết quả repo. Đặc tả và runbook đã đối chiếu code là hướng dẫn áp dụng RCAM cho repo.

Reader v2 là tên **ứng viên thiết kế**. Phiên bản tài liệu không đổi package version 0.1.0 hoặc baseline serialization version 1. Đã có preflight R0 và adapter/diagnostics R1; cache hậu RGB 376 ảnh và replay baseline đã kiểm tra PASS. Estimator/solver RCAM từ R2 vẫn chưa triển khai/chạy. Baseline tiếp tục mặc định; diagnostics hard32 là in-sample, chưa có bằng chứng cải thiện Student thật. Dừng trước R2 và chưa train M1/M2.

**Cập nhật 1.5.1** · Đã sao lưu đủ 90 file, bổ sung biểu đồ và thứ tự chuẩn bị M1/M2 trong [tổng hợp dự án](../reports/project_status_20261206.md).
