# BÁO CÁO TỔNG HỢP TIẾN ĐỘ NGHIÊN CỨU RADIO-VAR / KMBC-LoRA V3
**Ngày lập báo cáo:** 10/12/2026 | **Mục tiêu cuộc họp:** Báo cáo kết quả từ P0 → P2 Recovery và xin chốt bước tiếp theo (Fit Reader mới / P3 Bridge / LoRA M1)

> Các phép đo P2 và P2 Recovery dùng Infinity-2B qua profile `alt-t4-fp16` trên T4. Kết quả F1 mới dùng guidance lúc sinh ở mức development, với `open_p3: false`. P0 có smoke LoRA ổn định riêng. P4 huấn luyện M1 chính thức và Student M2 chưa có kết quả thực thi. [Số liệu đã đối chiếu với gói Colab](p2_recovery_20261210.md)

---

## 1. Tóm tắt điều hành (Executive Summary)

Từ 02/12 đến 10/12/2026, nhóm đã hoàn tất kiểm định nền tảng (**P0–P1** + phase bổ sung **Probability Sanity & Soft Prefix Parity**), hoàn tất vòng nghiệm thu **P2**, và thực thi chiến dịch chẩn đoán–khắc phục **P2 Recovery (G0–G4)**:

1. **Dấu hiệu suy giảm sau P2** (Crop AUROC 0,5100, TPR gốc 18%). G2a ghi tín hiệu theo key còn yếu tại bước hard M1 (`I = +0.0154`). Guidance lấy trung bình qua 4.096 token ở s12 là một giả thuyết cho gradient nhỏ. Tương quan của s12 là 0,246 sau codec và −0,009 sau crop. G4 đã thay đổi đồng thời gradient, feature và scale, nên chưa tách được tác động riêng của từng yếu tố.
2. **Ứng viên development từ G4 Round 2.** F1 `[2, 6, 8, 12]`, gradient RMS, `kappa=0.50`.
   - Năm điều kiện đạt TPR 100% và AUROC 1,0000 trong vòng development G4. Lượt hiệu chuẩn bổ sung chỉ chấm gốc và crop, dùng 100 ảnh clean tạo 200 điểm mỗi điều kiện.
   - Crop 10% có AUROC 0,9171 ở `kappa=0.50` và 0,9567 ở `0.65`. Ở ngưỡng danh nghĩa 1%, cả hai đạt TPR 43,75% và FPR quan sát 4,17%. Ở ngưỡng 5%, TPR lần lượt là 62,50% và 70,83%.
   - `kappa=0.50` đạt cổng CLIP trên 12 cặp với chênh lệch trung bình +0,0010 và cận dưới một phía 95% là −0,0032. Hai vòng G4 vẫn `FAIL_NO_WINNER`.

---

## 2. Toàn bộ dòng thời gian các Phase đã chạy (02/12 – 10/12/2026)

| Giai đoạn | Thời gian | Quy mô & Thiết lập | Kết quả chính | Trạng thái / Giới hạn |
|---|---|---|---|---|
| **P0 — Code Audit & Stage 0 Smoke** | 02–03/12 | `alt-t4-fp16` (T4, FP16 + SDPA), Infinity-2B pinned (`9f9fcd1`) | Xác nhận **13 scales (`0..12`)**, `d_b = 32` bits/codeword, VAE 32-bit; sinh ảnh smoke 1024×1024 PASS; 20-step LoRA stability smoke (`rank=4`, `head`, `pn=0.06M`) PASS. | **PASS (`alt-t4-fp16`)** *(chưa chạy primary BF16/FlashAttention)* |
| **Stage A — Clean Scale Audit** | 03–04/12 | 32 mẫu clean × 13 scale (`alt-t4-fp16`) | Shortlist sơ bộ `0, 1, 2`. | **DONE (exploratory)**; `stage_b_status=NOT_RUN` |
| **P0.5 (Bổ sung) — Sanity & Soft Prefix Parity** | 04–05/12 | Synthetic logits + 1 mẫu thật trên scale `0/1/2` | Stage 2 Probability Sanity `PASS` (`SYNTHETIC_MATHEMATICAL_CHECK`, gradient hữu hạn). Soft Prefix Parity max abs prob error `0.000207 / 0.000722 / 0.000839` (tolerance `0.005`). | **PASS** *(chưa nối LoRA, mới kiểm 1 mẫu thật)* |
| **P1 — Staged Reader Fit (Stage 3)** | 05/12 | Baseline Reader A/F0, scale `[0,1,2]`, split 376 group (`32/32/100`) | `tau = 1.9319720268249512` (`alpha=0.01, N=100, order=100`); `heldout_validation_opened=false`. | **PASS_FIT** *(chỉ fit, chưa đo watermark)* |
| **RCAM-LW Reader V2** | 05/12 | Tài liệu đặc tả nhánh hậu kiểm Ledoit–Wolf + QP trên `q` 3D | Khóa đặc tả toán & lộ trình `R0–R5`. | **DESIGN_READY / PLAN_ONLY** (`R3 BLOCKED_NO_STUDENT_PILOT`) |
| **P2 — Nghiệm thu P2 lịch sử** | 07/12 | 632 ảnh sinh, 3.792 re-encode, 4 cấu hình × 6 điều kiện | Cả 4 cấu hình FAIL. Baseline `F3 s2+s12`: gốc `TPR 18%`, `AUROC 0.8444`; crop `TPR/FPR 7%/7%`, `AUROC 0.5100`, wrong `0.6461`. | **FAIL** *(không cập nhật trọng số)* |
| **P2 Recovery — G0 Preflight** | 08/12 | Worker A `dry_run` trên runtime có T4 | **7/7 unit checks PASS**. GPU smoke chưa thực thi theo receipt. | **Worker preflight PASS, campaign PRECHECK PENDING** |
| **P2 Recovery — G1 Replay** | 08/12 | Yêu cầu `P2-results.private.zip` | Chưa có file archive `P2-results.private.zip` trong thư mục `inputs/`. | **NOT_RUN / PENDING** |
| **P2 Recovery — G2a F3 Signal Trace** | 08/12 | 24 nhóm × 3 ảnh (`C, A, B`) = 72 ảnh, M0→M3 + 13-scale survival | `M1 I = +0.0154` (CI95 `[-0.075, +0.127]`). Bảng 13-scale chọn **`[6, 8]`** (`Score 0.162 / 0.156`) và ghi `s12` crop corr `-0.009`. | **DONE (`24/24`, 12.34 phút T4)** |
| **P2 Recovery — G2b BitMark Control** | 08/12 | 24 cặp bật/tắt `third_party/BitMark` | Đã sửa `flash_attn` → SDPA shim & `args.cfg` string; nhưng `BitMark` nạp BF16/FP32 Infinity + T5-XL trực tiếp lên CUDA (> 15 GB) nên OOM trên T4. | **BLOCKED_VRAM_T4** *(cần GPU $\ge 24$ GB L4/A100)* |
| **P2 Recovery — G3 Diagnose** | 08/12 | Rule engine tự động (`route.json`) | Chọn nhánh **`SAMPLER`** + gợi ý `best_mid_scales = [6, 8]`. | **PASS** |
| **P2 Recovery — G4 Round 1** | 09/12 | 24 nhóm × 6 biến thể × 6 điều kiện (RMS-normalized gradient) | 5/6 điều kiện đạt `TPR 100%, AUROC 1.000`. **`f1_only_control`** (`F1 [2,12], k=0.50`): Crop `AUROC 0.8442`, `TPR 58.33%`, `FPR 2.08%`. `f1_mid_survival` (`[6,8]`): Crop `AUROC 0.8459`. `F3 [2,12]` chỉ đạt `0.58–0.67`. | **FAIL_NO_WINNER** *(trượt `crop tpr_drop > 20pp`)* |
| **P2 Recovery — G4 Round 2** | 09/12 | 24 nhóm mới × 6 biến thể | 5/6 điều kiện đạt `TPR 100%, AUROC 1.000`. **`f1_s2_s6_s8_s12_k065`** đạt Crop `AUROC 0.9418` (pooled `0.9512`), **`k050`** đạt `0.9110` (pooled `0.9226`). | **FAIL_NO_WINNER** |
| **Round 2 Candidate Check (Cal 100 + CLIP)** | 09–10/12 | `100` ảnh clean độc lập (`200` scores) + `12` cặp CLIP + lưới ảnh 4×3 | **`k=0.50`:** Original `AUC 1.000, TPR@1% 100%, FPR 0%`; Crop `AUC 0.9171, TPR@5% 62.50%, TPR@1% 43.75%`; **CLIP $\Delta = +0.0010$ (`lower95 = -0.0032`, PASS)**.<br>**`k=0.65`:** Crop `AUC 0.9567, TPR@5% 70.83%, TPR@1% 43.75%`; **CLIP $\Delta = -0.0055$ (`lower95 = -0.0110`)**. | **DONE** *(development check)* |

---

## 3. So sánh trực tiếp các mốc tiến bộ trên điều kiện khó nhất (Crop 10%)

| Phiên bản / Cấu hình | Feature & Scales | Ảnh gốc (`TPR / AUC`) | Crop `AUROC clean` | Crop `TPR` | Chất lượng CLIP $\Delta$ (`lower95`) |
|---|---|---|---:|---:|---|
| P2 Baseline cũ (07/12) | `F3 [2, 12]` (grad chưa chuẩn hóa) | `18%` / `0.8444` | `0.5100` | `7.0%` (`1%` rule) | Chưa đo |
| G4 R1 `f1_only_control` | `F1 [2, 12]`, `k=0.50` (RMS grad) | `100%` / `1.0000` | `0.8442` | `58.33%` (`n=48`) | Chưa đo |
| G4 R2 `f1_s2_s6_s8_s12_k050` + Cal 200 | **`F1 [2, 6, 8, 12]`**, `k=0.50` | **`100%` / `1.0000`** | **`0.9171`** | `62.50%` (@5%) / `43.75%` (@1%) | **`+0.0010` (`-0.0032` PASS)** |
| G4 R2 `f1_s2_s6_s8_s12_k065` + Cal 200 | **`F1 [2, 6, 8, 12]`**, `k=0.65` | **`100%` / `1.0000`** | **`0.9567`** | `70.83%` (@5%) / `43.75%` (@1%) | `-0.0055` (`-0.0110`) |

---

## 4. Hạng mục chưa chạy (`NOT_EXECUTED`) & Hạn chế cần minh bạch với Mentor

1. **Chưa huấn luyện LoRA M1 và Student M2:** Toàn bộ kết quả Round 1–2 là **logit guidance tại inference** trên tập development (`24 nhóm`, `200` điểm hiệu chuẩn), chưa phải full-AR LoRA adapter hay radioactivity M2.
2. **Môi trường phần cứng:** Kết quả chạy trên `alt-t4-fp16` (T4 FP16/SDPA), chưa chạy đối chứng trên BF16/FlashAttention (L4/A100).
3. **BitMark đối chứng (G2b) & G1 Replay:** G2b chưa chạy được trên T4 15 GB (cần L4/A100); G1 chưa có `P2-results.private.zip`.
4. **Cổng Crop ở ngưỡng hiệu chuẩn danh nghĩa 1%.** Trên development, TPR 43,75% dưới mục tiêu 50% và FPR đo được 4,17%. Bộ 200 điểm clean là đầu vào hiệu chuẩn.

---

## 5. Đề xuất xin Mentor chốt trong cuộc họp ngày 10/12/2026

1. **Chọn `F1 [2, 6, 8, 12]` ở `kappa=0.50` làm ứng viên development** cho đợt Reader/P3. Giữ kết quả G4 và cổng chất lượng CLIP có cỡ mẫu 12 cặp trong hồ sơ quyết định. [Kế hoạch hai máy 10–12/12](../docs/plan_20261210.md)
2. **Thứ tự triển khai tiếp theo (đúng kỷ luật V3):**
   - **Bước 1 — Cải thiện phía Reader trước (không làm xấu ảnh):** Fit lại Hard/Soft Reader chính thức cho `F1 [2, 6, 8, 12]` (có thể thử trọng số tối ưu `ridge_covariance` / `RCAM-LW` hoặc đọc vùng trung tâm khi crop để đẩy `Crop TPR@1%` vượt `50–80%`).
   - **Bước 2 — Chạy P3 (Soft–Hard Bridge):** Kiểm tra tương quan soft→hard của `F1 [2, 6, 8, 12]` trên `bridge_val = 100`.
   - **Bước 3 — Mở P4 (Train LoRA M1 no-cycle) & đối chứng G2b BitMark** (xin cấp GPU L4/A100 24–40 GB nếu có).
   - **Bước 4 — G6 Validation quy mô lớn** (chỉ mở sau khi chốt bộ prompt độc lập $\ge 2.528$ câu và qua P3/P4).
