# Kiến trúc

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
