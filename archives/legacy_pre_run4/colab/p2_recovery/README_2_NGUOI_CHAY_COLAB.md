# Hướng dẫn 2 người chạy RADIO-VAR P2 Recovery trên Google Colab (Chia đôi 50/50)

Tài liệu này hướng dẫn **Bạn (Worker A — Shard `0/2` + Coordinator)** và **Bạn của bạn (Worker B — Shard `1/2`)** cùng chạy song song chiến dịch khắc phục P2 (G0 → G7) trên Google Colab.

## 1. Nguyên tắc chia 50/50 không xung đột

- Mỗi người chạy **đúng 1 nửa số nhóm** theo quy tắc xác định (`group_index % 2 == shard_index`):
  - **Worker A (`--shard 0/2 --worker-name worker_A`)**: chạy các nhóm chẵn (`0, 2, 4, ...`) + chạy các bước nhẹ (G1 Replay, Merge, G3 Diagnose, G5 Candidate Lock, G7 Report).
  - **Worker B (`--shard 1/2 --worker-name worker_B`)**: chạy các nhóm lẻ (`1, 3, 5, ...`).
- **Không bao giờ ghi đè file của nhau**: Worker A chỉ ghi vào `runs/<RUN_ID>/shards/worker_A/`, Worker B chỉ ghi vào `runs/<RUN_ID>/shards/worker_B/`.
- **Cùng khóa bí mật & cùng prompt/seed**: chỉ cần 2 người nhập **cùng `RUN_ID`** (ví dụ `p2_recovery_20261208`) và dùng cùng `configs/recovery_full.yaml`, hệ thống sẽ tự sinh khóa, seed và danh sách prompt giống hệt nhau nhưng không trùng nhóm giữa 2 người.
- **Tự động Resume khi Colab ngắt GPU**: sau mỗi nhóm hoàn chỉnh, kết quả được ghi atomic vào `ledger.jsonl`. Nếu Colab hết giờ GPU, chỉ cần mở lại notebook và chạy lại đúng cell đó — các nhóm đã xong sẽ được bỏ qua tự động!

## 2. Bảng phân công khối lượng GPU (50/50)

| Giai đoạn | Tổng khối lượng | Worker A (`0/2` — Bạn) | Worker B (`1/2` — Bạn của bạn) | Đồng bộ? |
|---|---:|---:|---:|---|
| **G0 Preflight & Smoke** | 16 ảnh | 8 ảnh + kiểm tra archive | 8 ảnh | Không cần chờ |
| **G1 Replay P2** | 0 ảnh (CPU/GPU math) | Chạy toàn bộ (96 ô, 384 tổ hợp) | *Không cần chạy* | Không cần chờ |
| **G2a F3 Trace + G2b BitMark** | 72 F3 + 48 BitMark | **36 F3 + 24 BitMark** (12 nhóm) | **36 F3 + 24 BitMark** (12 nhóm) | **SYNC POINT 1** |
| **G3 Diagnose (`route.json`)** | 0 ảnh | Chạy Cell Merge G2 → xuất `route.json` | *Chờ Worker A báo nhánh G4* | Sau Sync 1 |
| **G4 Remediation (mỗi vòng)** | 216 ảnh (6 biến đổi) | **108 ảnh** (12 nhóm) | **108 ảnh** (12 nhóm) | **SYNC POINT 2** |
| **G5 QA & Candidate Lock** | 0 ảnh | Chạy Cell Merge G4 → khóa `candidate.yaml` | *Chờ Worker A xác nhận khóa* | Sau Sync 2 |
| **G6 Independent Validation** | 2.432–2.528 ảnh | **~1.216 ảnh** (~7 GPU-giờ) | **~1.216 ảnh** (~7 GPU-giờ) | **SYNC POINT 3** |
| **G7 Handover Release** | 0 ảnh | Chạy Cell Merge G6 → `release/<RUN_ID>/` | *Hoàn tất!* | Xong |

## 3. Hai cách đồng bộ dữ liệu giữa 2 người

### Cách 1 (Khuyên dùng): Dùng chung 1 thư mục Google Drive
1. Worker A tạo thư mục `Radio-VAR-P2-Recovery` trên Google Drive, rồi **Share (Editor)** cho tài khoản Google của Worker B.
2. Worker B vào Google Drive → mục **Shared with me** → chuột phải thư mục `Radio-VAR-P2-Recovery` → **Organize → Add shortcut to Drive** (đặt ngay trong `My Drive`).
3. Trong Cell 1 của cả 2 notebook, đặt:
   ```python
   RUN_ID = "p2_recovery_20261208"
   DRIVE_ROOT = "/content/drive/MyDrive/Radio-VAR-P2-Recovery"
   ```
4. Lúc này cả 2 tự ghi vào `shards/worker_A/` và `shards/worker_B/` trong cùng thư mục. Khi tới Sync Point, Worker A chỉ cần bấm chạy Cell Merge!

### Cách 2 (Dự phòng): Không share Drive — gửi file ZIP qua Zalo/Telegram/Drive
1. Mỗi người dùng Drive riêng của mình.
2. Sau khi Worker B chạy xong một giai đoạn (G2, G4 hoặc G6), chạy **Cell Export Shard ZIP** ở cuối notebook `02_worker_B_colab.ipynb` để tải file `worker_B_<STAGE>.zip` gửi cho Worker A.
3. Worker A chạy lệnh `import-shard` (đã có sẵn trong Cell Sync Point của `01_worker_A_colab.ipynb`) rồi chạy `merge`.

## 4. Chuẩn bị trước khi chạy ngày mai

1. **Code mới nhất:**
   - Cách dễ nhất: Push toàn bộ repo lên GitHub (hoặc tải file `colab/p2_recovery/radio_var_p2_recovery_bundle.zip` đặt sẵn vào thư mục `Radio-VAR-P2-Recovery` trên Drive — cả 2 notebook đều hỗ trợ tự giải nén bundle này!).
2. **Dữ liệu đầu vào (đặt trong `Radio-VAR-P2-Recovery/inputs/` trên Drive):**
   - `P2-results.private.zip` (hoặc thư mục cache P2 đã giải nén) — cần cho **G1 Replay**.
   - `validation_prompts.jsonl` (tối thiểu 2.528 dòng JSONL có `id`, `group`, `prompt`, `seed`) — chỉ cần trước khi mở **G6 Validation** (G0–G4 đã có prompt pool tích hợp sẵn).
3. **Chọn GPU trên Colab:**
   - Vào **Runtime → Change runtime type → T4 GPU** (hoặc L4/A100 nếu có Colab Pro). Pipeline tự động chọn cấu hình `alt-t4-fp16` cho T4 và `bf16` cho L4/A100.
4. **File notebook cần mở:**
   - **Bạn (Worker A):** mở `colab/p2_recovery/01_worker_A_colab.ipynb`
   - **Bạn của bạn (Worker B):** mở `colab/p2_recovery/02_worker_B_colab.ipynb`
