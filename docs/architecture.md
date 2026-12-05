# Kiến trúc

**Phiên bản tài liệu 1.0.0 · 05/12/2026.**

```mermaid
flowchart LR
    P[Prompt và seed] --> T[Infinity M1]
    T --> A[A · bit trước giải mã]
    A --> B[B · ảnh RGB được mã hóa lại]
    B --> R[Hard Reader cố định]
    T --> S[Xác suất bit · Soft Reader]
    S --> H[Bridge về thang điểm hard]
    H --> L[Loss tổng hợp và KL]
    L --> T
    B --> D[Ảnh RGB và prompt được trộn]
    D --> C[C · dữ liệu mục tiêu của student]
    C --> M[Infinity M2 · bit cross-entropy]
    M --> E[D · bit sinh bởi M2]
    E --> J[E · ảnh M2 mã hóa lại]
    J --> R
```

CLI là điểm vào chung. `adapters` giữ API upstream và mã chuyển layout. `features` tính thống kê trên từng ảnh. `reader` khóa các feature, normalization, hướng chiếu và ngưỡng. `training` cập nhật adapter theo objective của từng vai trò. `evaluation` cung cấp audit, thống kê, biểu đồ và các gate có cấu hình. `data` quản lý manifest mẫu, trace và phép trộn. Các chạy thật phải qua CUDA preflight và kiểm tra hash checkpoint.

Mỗi scale codec dùng tensor `[B,H,W,D]`, còn sampler dùng `[B,H×W×D,2]` với hai lớp bit. Việc khớp dữ liệu tại ranh giới sampler và codec được xác nhận khi adapter thu được trace thật. Xem [kiểm toán upstream](upstream_audit.md).

## Nhánh RCAM-LW dự kiến

```mermaid
flowchart LR
    X[RGB có sẵn · M1 hoặc M2] --> C[Codec và F0 baseline]
    C --> F[Mask · normalization · carrier đóng băng]
    F --> Q[q0 q1 q2 chưa nhân weight]
    Q --> B[B0 · equal weights · threshold gốc]
    Q --> R[RCAM ứng viên · weights fit riêng]
    R --> CAL[Calibration độc lập · đúng miền và đơn vị kiểm định]
    CAL --> E[Score · p-value · đánh giá heldout]
```

Đây là nhánh đọc/đánh giá bổ sung, chưa có implementation. Nó không thay Soft Reader/bridge trong loss M1 và không truyền key hoặc detector score cho M2. R-prior dùng giả định tín hiệu đều khi chưa có paired Student pilot; bản signal-aware cần paired runs độc lập. Baseline serializer vẫn giữ schema 1; RCAM cần state/loader riêng gắn fingerprint baseline. [Contract đầy đủ](rcam_lw_reader_v2.md) · [Kế hoạch tích hợp](rcam_lw_implementation_plan.md).
