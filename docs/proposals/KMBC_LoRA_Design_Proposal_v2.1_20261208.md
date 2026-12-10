# ĐỀ XUẤT THIẾT KẾ PHƯƠNG PHÁP KMBC-LoRA
## Keyed Multi-scale Bit-feature Fingerprint — Radioactive Watermarking for Bitwise Autoregressive Image Models

**BẢN ĐỀ XUẤT ĐÃ CẬP NHẬT THEO TIẾN ĐỘ THỰC NGHIỆM (V2.1)**
*Đặc tả nghiên cứu, hiện trạng các phase đã chạy và kế hoạch triển khai tiếp theo trên Infinity-2B*
**Phiên bản:** 2.1 *(cập nhật từ bản V2.0 ngày 01/12/2026)* | **Mốc dữ liệu:** 08/12/2026 | **Trạng thái:** Đang thực thi P2 Recovery (G0–G1 đã chạy; đang chạy G2; chưa mở P3/M1/M2)

> **Quy ước phạm vi & phân loại bằng chứng:** Bản V2.0 (01/12/2026) được giữ làm provenance thiết kế gốc; triển khai thực tế tuân theo đặc tả V3 trong repo. Mọi số liệu dưới đây đều tách bạch rõ phạm vi: kiểm tra toán học tổng hợp (`SYNTHETIC_MATHEMATICAL_CHECK`), nhánh thăm dò T4 (`alt-t4-fp16`), fit Reader (`PASS_FIT`), nghiệm thu lịch sử (`P2 FAIL`) và hạng mục chưa chạy (`NOT_EXECUTED`).

---

## Tóm tắt điều hành & Hiện trạng tính đến 08/12/2026

KMBC-LoRA là đề xuất watermark zero-bit được học bằng LoRA cho mô hình sinh ảnh autoregressive dạng bitwise (Infinity-2B). Mục tiêu trọng tâm là kiểm tra liệu một fingerprint thống kê có khóa, đọc được từ ảnh RGB qua tokenizer cố định, có thể được học vào LoRA weights (teacher M1) và tiếp tục xuất hiện trong ảnh do student M2 học từ dữ liệu có chứa ảnh M1-WM hay không.

So với bản V2.0 (01/12/2026) khi toàn bộ pipeline mới ở mức thiết kế, quá trình triển khai từ 02/12 đến 08/12/2026 đã hoàn thành một số phase kiểm định nền tảng, đồng thời bổ sung **Phase Probability Sanity & Soft Prefix Parity**, nhánh thiết kế hậu kiểm Reader **RCAM-LW**, và chiến dịch **P2 Recovery (G0–G7)** sau khi vòng nghiệm thu P2 đầu tiên chưa đạt cổng:

| Giai đoạn / Phase | Trạng thái (08/12/2026) | Kết quả xác nhận được | Giới hạn / Ghi chú phạm vi |
|---|---|---|---|
| **P0 — Code Audit & Stage 0 Smoke** | **PASS (`alt-t4-fp16`)** | Xác nhận 13 scales (`0..12`), `d_b = 32` bits/codeword, VAE 32-bit unpatchified (`infinity_vae_d32reg.pth`); sinh ảnh smoke 1024×1024 PASS; 20-step LoRA stability smoke (`rank=4`, `head`, `pn=0.06M`) PASS. | Nhánh `alt-t4-fp16` (T4/SM75, FP16 + SDPA) mang tính thăm dò, chưa thay thế gate primary BF16/FlashAttention. |
| **Sanity (Bổ sung) — Probability Sanity & Soft Prefix Parity** | **PASS (`SYNTHETIC` + 1 mẫu thật)** | Stage 2 local `PASS` (`SYNTHETIC_MATHEMATICAL_CHECK`): gradient trên soft bit probabilities/logits hữu hạn. Soft prefix parity trên scale `0/1/2` đạt max abs error `0.000207 / 0.000722 / 0.000839` (tolerance `0.005`). | Chưa truyền gradient tới LoRA, chưa nhúng full-AR PNG; parity mới kiểm trên 1 mẫu thật. |
| **P1 — Staged Reader Fit (Stage 3)** | **PASS_FIT** | Fit baseline Reader A/F0 (32 chiều × 3 scale `0/1/2`, weight `1/3`, bias `0`), calibration `hard=32 / soft=32 / threshold=100`, `alpha=0.01`, `order=100`, `tau = 1.9319720268249512`. Chốt split pilot 376 group (`heldout_validation_opened=false`). | Chỉ xác nhận fit/calibration; `N=100` chưa khẳng định FPR thật là 1%; chưa đo watermark efficacy. |
| **P2a — Stage A Clean Scale Audit** | **DONE (exploratory)** | Audit clean trên 32 mẫu × 13 scale (`alt-t4-fp16`), shortlist sơ bộ scale `0, 1, 2`. | Stage B marked selection `NOT_RUN`; chưa phải so sánh watermark 13 scale. |
| **P2b — Nghiệm thu P2 (07/12/2026)** | **FAIL (cả 4 cấu hình)** | 632 lượt sinh, 3.792 lượt re-encode. Baseline `F3 s2+s12` (trọng số đều): ảnh gốc TPR `18%`, AUROC clean `0.8444`; crop TPR/FPR `7%/7%`, AUROC clean `0.5100`, AUROC sai khóa `0.6461`. | Không cập nhật trọng số mô hình ở P2; chưa đủ trace M0–M3 để kết luận M1/M2, Bridge hay LoRA thất bại. |
| **P2 Recovery (G0–G7, 08/12/2026)** | **IN PROGRESS (xong G0–G1, đang chạy G2)** | Đã dựng orchestrator (`src/radio_var/recovery/`), chạy xong **G0 Preflight** & **G1 Replay** trên Colab; đang chạy **G2 (F3 Signal Trace M0–M3 + BitMark đối chứng dương)** theo chế độ solo full (`0/1`). | Chưa mở P3/M1/M2; chỉ xét mở P3 riêng nếu G6 đạt `PASS`. |
| **RCAM-LW Reader V2 (Bổ sung, 05/12/2026)** | **DESIGN_READY / PLAN_ONLY** | Đặc tả nhánh hậu kiểm Reader covariance shrinkage (Ledoit–Wolf + QP tối ưu trọng số scale `w`, lộ trình `R0–R5`), tách khỏi Soft Reader/LoRA training. | `R3` đang `BLOCKED_NO_STUDENT_PILOT`; giữ baseline B0 mặc định cho đến khi qua heldout R5. |
| **P3–P6 — Soft Bridge, LoRA M1, Cycle, M2 Radioactivity** | **NOT_EXECUTED** | Chưa mở huấn luyện LoRA watermark M1 chính thức và chưa chạy paired student M2. | Đang bị chặn bởi gate P2 Recovery. |

> **Kết luận thiết kế cập nhật (V2.1):** Giữ nguyên nguyên tắc V2 (không cố định trước tập scale chưa audit, tối ưu soft surrogate đồng nhất với hard Reader, tách cycle thành ablation, tách bạch M1 detection / codec survival / M2 radioactivity). **Điểm mới trọng tâm:** bổ sung gate **Probability Sanity & Soft Prefix Parity** trước khi nối gradient tới LoRA, tách nhánh hậu kiểm **RCAM-LW** khỏi vòng huấn luyện, và **chỉ mở P3–P6 sau khi chiến dịch P2 Recovery xác định rõ nguyên nhân mất tín hiệu qua RGB–VAE/crop và vượt cổng P2.**

---

## Đóng góp / giả thuyết cần kiểm chứng

1. Một Reader zero-bit cố định có thể trích xuất fingerprint từ các thống kê tương quan trên binary BSQ codes của ảnh RGB và sống sót qua vòng codec + 6 phép biến đổi (đặc biệt là crop).
2. LoRA có thể làm dịch chuyển phân phối thống kê theo secret direction mà không làm suy giảm chất lượng ảnh vượt quá ngân sách đã định.
3. Một soft surrogate trên teacher-forced logits (đã qua Probability Sanity & Soft Prefix Parity) có thể dự đoán đủ tốt hard score của Reader để dùng làm tín hiệu huấn luyện.
4. Dữ liệu ảnh do M1-WM tạo ra có thể truyền một phần fingerprint sang student M2 cùng kiến trúc; mức truyền phải được đo trực tiếp, không suy ra từ detection trên M1.

---

## 1. Bài toán, phạm vi và giả thuyết

### 1.1. Bài toán
Cho teacher bitwise AR image model M1 (Infinity-2B). Ta học một adapter LoRA để ảnh sinh ra bởi M1 mang dấu hiệu thống kê theo secret key $K$. Một Reader cố định nhận ảnh RGB và trả về score $S_K(x)$. Với ngưỡng $\tau$ hiệu chuẩn trên ảnh sạch, Reader đưa ra quyết định zero-bit: phát hiện khi $S_K(x) > \tau$. Sau đó trộn ảnh M1-WM vào tập huấn luyện student M2 và đo độ dịch chuyển score trong ảnh M2-WM.

```text
M1-clean ──(LoRA training)──> M1-WM ──(image dataset)──> M2-WM-p
RGB image ──(Frozen Reader)──> S_K(x) ──(threshold τ)──> watermark / clean
```

### 1.2. Phạm vi V2.1

| Trong phạm vi V2.1 | Ngoài phạm vi V2.1 |
|---|---|
| Infinity-2B; P0–P2 & P2 Recovery (G0–G7); Probability Sanity & Soft Prefix Parity; fixed image Reader (baseline B0 + nhánh hậu kiểm RCAM-LW); codec retention & 6-condition robustness; LoRA watermark learning (sau khi P2 Recovery PASS); same-architecture M1→M2 radioactivity. | Khẳng định bảo mật mật mã; multi-bit payload; cam kết chống mọi tấn công thích nghi; cross-architecture radioactivity; tự động mở P3/M1/M2 trong khi P2 Recovery chưa PASS; gộp kết quả `alt-t4-fp16` vào benchmark BF16 chính. |

### 1.3. Giả thuyết trung tâm
**H:** Một độ lệch có khóa trong phân phối đặc trưng tương quan bit, nếu sống sót qua vòng codec RGB–VAE và biến đổi hình học (được xác minh ở P2 Recovery), khi học bằng LoRA dưới ràng buộc bảo toàn phân phối có thể tạo ra fingerprint đọc được từ ảnh RGB và có khả năng được student cùng kiến trúc học lại.

> **Nguyên tắc diễn giải:** Phải tách 4 lớp bằng chứng: (i) Sanity/Fit cơ học, (ii) Codec & transform survival (P2/P2 Recovery), (iii) M1 full-AR detection & quality, và (iv) M2 radioactivity. Thành công ở một lớp không tự động chứng minh lớp còn lại.

---

## 2. Kiến trúc tổng thể và thứ tự thực thi cập nhật

| Khối | Vai trò | Trạng thái (08/12/2026) | Đầu ra / tiêu chí |
|---|---|---|---|
| **P0 — Code Audit & Stage 0 Smoke** | Xác minh tensor shape, bit semantics, scale loop, CFG, tokenizer, codec API và runtime smoke. | **PASS (`alt-t4-fp16`)** *(BF16 primary còn mở)* | Bảng 13 scale (`d_b=32`), ảnh smoke 1024×1024, 20-step LoRA stability smoke. |
| **P0.5 (Bổ sung) — Probability Sanity & Soft Prefix Parity** | Kiểm chứng toán học gradient soft probabilities/logits và độ khớp causal-prefix/full-forward trước khi nối LoRA. | **PASS** (`SYNTHETIC` + 1 mẫu thật ≤ `0.005`) | Gradient hữu hạn trên synthetic logits; max abs prob error `< 0.005` trên scale `0/1/2`. |
| **P1 — Hard Reader & Staged Fit** | Đọc ảnh RGB qua Frozen Infinity tokenizer; fit Reader deterministic, versioned, phân vai split chống leakage. | **PASS_FIT** (Reader A/F0, 376 group split) | Reader baseline đã khóa (`tau=1.931972`), unit tests pass; chưa đo watermark efficacy. |
| **P2 — Scale/Feature Audit & P2 Recovery (G0–G7)** | Audit retention/robustness; chẩn đoán nguyên nhân P2 FAIL (G1 Replay, G2 Trace M0–M3 + BitMark, G3 Rule Engine), khắc phục có giới hạn (G4), khóa ứng viên (G5) và xác nhận độc lập (G6–G7). | **IN PROGRESS** *(P2 cũ FAIL; P2 Recovery xong G0–G1, đang chạy G2)* | Vượt cổng P2 trên 6 điều kiện (AUROC ≥ 0.80, TPR ≥ 50%, drop ≤ 20pp, FPR ≤ 5%, balance 32D đạt, CLIP Δ lower CI ≥ −0.01) hoặc kết luận `NO_WINNER`. |
| **P3 — Soft Surrogate & Bridge** | Hiệu chuẩn scalar soft score từ teacher-forced logits về hard Reader score trên held-out clean & pilot M1-WM. | **NOT_EXECUTED** *(chờ P2 Recovery PASS)* | Bridge đạt tương quan & RMSE ổn định trên held-out. |
| **P4 — LoRA without Cycle** | Tối ưu watermark objective + KL preservation trên M1. | **NOT_EXECUTED** | M1-WM có hard score shift trên full AR & đạt quality budget. |
| **P5 — Cycle Ablation** | Thử partial rollout qua codec nếu gradient path khả thi. | **NOT_EXECUTED** | So sánh cycle vs no-cycle về hard score, quality và cost. |
| **P6 — Radioactivity (M1→M2)** | Train student M2 trên mixture clean/WM; giữ Reader cố định. | **NOT_EXECUTED** | TPR/FPR & effect size qua ≥ 3 seed student. |
| **Nhánh song song — RCAM-LW Reader (R0–R5)** | Hậu kiểm tối ưu trọng số scale bằng Ledoit–Wolf covariance shrinkage + QP trên `q` 3D (không sửa Soft Reader/loss). | **DESIGN_READY / PLAN_ONLY** (`R3 BLOCKED_NO_STUDENT_PILOT`) | Chỉ promote thay baseline B0 sau khi qua heldout R5. |

---

## 3. P0 & P0.5 — Audit repository, Stage 0 Smoke và Phase Sanity bổ sung

### 3.1. Kết quả đã xác minh ở P0 / Stage 0 (`alt-t4-fp16`)
- **Upstream pinned commits:** Infinity (`9f9fcd1de7ead377ddf1106db1249a35f3a59143`), BitMark (`dd21db32dc86ac70526229e678a027cc06f5c296`), VAR (`78b95394fc5896192e3a003e4b295f8ea743c48f`).
- **Kiến trúc thực tế xác nhận từ runtime:** **13 scale** (`scale_id = 0..12`), `d_b = 32` bits/codeword, VAE 32-bit unpatchified (`infinity_vae_d32reg.pth`, `infinity_2b_reg.pth`, `flan-t5-xl`, tổng ~21.8 GB).
- **Nhánh tương thích T4 (`alt-t4-fp16`):** Dùng FP16 autocast, GradScaler và SDPA thay FlashAttention cho Tesla T4 (SM75). Đã pass runtime smoke 1024×1024 (`stage0_alt_t4_runtime/`) và 20-step ordinary-control LoRA stability smoke (`rank=4`, `head`, `pn=0.06M`, `stage0_alt_t4_training/`). **Lưu ý:** Kết quả `alt-t4-fp16` được gắn tag riêng, không gộp vào benchmark primary BF16/FlashAttention.

### 3.2. Phase bổ sung — Probability Sanity & Soft Prefix Parity (04–05/12/2026)
Trong quá trình triển khai V3, nhóm bổ sung một bước kiểm định sanity tách biệt trước khi mở huấn luyện LoRA nhằm loại trừ lỗi số học ở soft probabilities và sai lệch causal-prefix:
1. **Stage 2 — Probability Sanity (`SYNTHETIC_MATHEMATICAL_CHECK`):**
   - Kiểm tra trực tiếp độ ổn định và tính hữu hạn của gradient từ soft feature/Reader về bit logits trên fixture tổng hợp (`outputs/stage_b_012/staged_fit/stage2_probability_sanity.json`).
   - **Kết quả:** `PASS` — gradient hữu hạn, không NaN/Inf. *Phạm vi:* mới là kiểm chứng toán tổng hợp, chưa truyền gradient tới LoRA và chưa kiểm trên full-AR PNG.
2. **Stage 3 — Soft Prefix Parity:**
   - Đối chiếu xác suất bit giữa đường causal-prefix và full-forward trên 1 mẫu thật (`probability_parity.json`).
   - **Kết quả:** Max absolute probability error lần lượt là `0.000207305` (scale 0), `0.000722080` (scale 1) và `0.000838995` (scale 2) — đều đạt ngưỡng tolerance `0.005`. *Phạm vi:* xác nhận trên 1 mẫu thật, cần kiểm rộng hơn khi mở P3.

---

## 4. Hard Reader & Kết quả Staged Reader Fit (P1)

### 4.1. Định nghĩa feature thực tế trong V3
Với $z_{s,p,k} = 2 b_{s,p,k} - 1 \in \{-1, +1\}$ và $d_b = 32$:
- **F0:** Trung bình bit theo channel (dùng trong baseline Staged Reader Fit).
- **F1 (Intra):** $c_{\text{intra}}[s,k] = \text{mean}_p\{z_{s,p,k} \cdot z_{s,p,(k+1)\bmod 32}\}$ (hoặc theo keyed bit order).
- **F2 (Spatial):** $c_{\text{spatial}}[s,k] = \frac{1}{2}(c_H[s,k] + c_V[s,k])$ trên các cạnh hợp lệ không vượt biên.
- **F3 (Combined):** $[c_{\text{intra}} \parallel c_{\text{spatial}}]$.
- **F4 (BitMark-style):** Tỷ lệ green-list bigram `{01, 10}`.
- **F5 (Cross-scale):** Dùng prefix cứng, tắt mặc định.

### 4.2. Kết quả Staged Reader Fit (Stage 3 — 05/12/2026)
- **Trạng thái:** `PASS_FIT` cho baseline Reader A/F0 (32 chiều × 3 scale `0/1/2`, weight `1/3` mỗi scale, bias `0`).
- **Hiệu chuẩn:** `hard_fit = 32`, `soft_fit = 32`, `threshold = 100`, `alpha = 0.01`, `order = 100`, ngưỡng $\tau = 1.9319720268249512$.
- **Phân vai pilot (376 group, chống leakage):** `hard=32`, `soft=32`, `threshold=100`, `bridge_fit=32`, `bridge_val=100`, `train=16`, `quality_ref=32`, `validation=32`. Receipt xác nhận `heldout_validation_opened=false`, `watermark_training=NOT_EXECUTED`.

---

## 5. P2 — Scale/Feature Audit, Nghiệm thu P2 và Chiến dịch P2 Recovery (G0–G7)

### 5.1. Stage A Clean Audit (03–04/12/2026)
- Đã chạy clean audit trên 32 mẫu × 13 scale (`alt-t4-fp16`), phân nhóm `early=[0..4]`, `middle=[5..8]`, `late=[9..12]`, `all_valid=[0..12]`, shortlist sơ bộ `stage_a_shortlist=[0, 1, 2]`.
- `stage_b_status = NOT_RUN` (`selected = null`): chưa hoàn thành chọn scale bằng mẫu marked M1 thật.

### 5.2. Kết quả nghiệm thu P2 lịch sử (07/12/2026) — Lý do mở P2 Recovery
Vòng nghiệm thu P2 đã chạy **632 lượt sinh** (32 clean chuẩn hóa + 100 clean hiệu chuẩn + 100 nhóm đánh giá × 5 ảnh) và **3.792 lượt re-encode** qua 6 điều kiện (ảnh gốc, JPEG Q75, resize 50%, crop 10% mỗi mép + bicubic antialias, blur Gaussian $\sigma=1$, noise Gaussian $\sigma=5/255$):
- **Kết quả:** Cả 4 cấu hình (`F3 s2+s12`, `hybrid F1 s2 + F2 s12`, `F2 s12`, `F2 s2+s12`) đều **FAIL** cổng P2.
- **Baseline `F3 s2+s12` (trọng số đều):**
  - Ảnh gốc: **TPR = 18%**, **AUROC clean = 0.8444**.
  - Crop 10%: **TPR/FPR = 7% / 7%**, **AUROC clean = 0.5100**, **AUROC sai khóa = 0.6461**.
- **Giới hạn chẩn đoán:** Không có cập nhật trọng số mô hình ở P2; vì thiếu trace bit/logits/cache chi tiết tại từng mốc (M0→M3), chưa đủ bằng chứng quy lỗi cho M1/M2, Bridge hay LoRA.

### 5.3. Chiến dịch P2 Recovery (G0–G7 — đang thực thi từ 08/12/2026)
Để tìm nguyên nhân bằng phép thử cô lập và vượt cổng P2 trước khi xem xét P3, chiến dịch P2 Recovery được triển khai qua orchestrator `src/radio_var/recovery/` (`configs/recovery_full.yaml`, cap 30 GPU-giờ, `open_p3: false`):
- **G0 — Preflight & Smoke (ĐÃ CHẠY):** Xác minh repo/env/CUDA, SHA-256 `P2-results.private.zip`, unit parity (bit pack/unpack, key/sign, conformal rank `k = ceil((n+1)*0.99)` strict `>`, determinism 6 transforms), và GPU smoke.
- **G1 — Replay P2 (ĐÃ CHẠY):** Ma trận 4×4 embedder×detector × 6 biến đổi = 96 ô + 384 tổ hợp chuẩn hóa × ngưỡng, 10.000 cluster bootstrap theo cụm prompt/seed.
- **G2 — Signal Trace & BitMark Đối chứng dương (ĐANG CHẠY):**
  - *G2a (F3 Trace):* 24 nhóm mới × (clean, khóa A, khóa B) = 72 ảnh, 144 re-encode gốc/crop; ghi M0 (logits trước/sau guidance & filter, KL, Δ log-odds), M1 (hard bits), M2 (RGB 8-bit PNG → VAE FP32 re-encode), M3 (crop + center-mask control); đo $\Delta_A, \Delta_B$ và tương tác đổi khóa $I = [S(A,A)-S(A,B)-S(B,A)+S(B,B)]/2$.
  - *G2b (BitMark Control):* 24 cặp bật/tắt ($\delta=2$, context window=2) trên cùng prompt/seed để phân biệt lỗi F3 với lỗi pipeline chung.
- **G3 — Rule Engine (`route.json`):** Phân luồng xác định theo thứ tự ưu tiên: `INTEGRATION_FIX` → `BASELINE_PARITY` → `KEY_INTEGRITY` → mốc suy giảm đầu tiên $\ge 30\%$ có CI dương (`SAMPLER` / `CODEC_SURVIVAL` / `CROP_GEOMETRY` / `SCALE_DOSE`) → `DETECTOR` → `INCONCLUSIVE`.
- **G4 — Remediation có giới hạn:** Tối đa 2 vòng development (24 nhóm/vòng, tối đa 3 biến thể + baseline F3, 6 biến đổi).
- **G5 — QA & Candidate Lock (`candidate.yaml`):** Kiểm tra CLIP cosine Δ (cận dưới 95% $\ge -0.01$), xuất bộ chấm mù 100 cặp, khóa 1 ứng viên duy nhất.
- **G6 — Independent Validation:** 2.432–2.528 ảnh (32/128 norm + 1.000 cal + 400 cặp × 4 khóa + 600 extra clean) trên 6 điều kiện; đánh giá 2 lớp quyết định **P2_GATE** (điểm ước lượng) và **RELEASE_READY** (cận một phía 95% Clopper–Pearson & cluster bootstrap).
- **G7 — Handover (`release/<run_id>/`):** Xuất trạng thái terminal (`PASS` / `FAIL_NO_WINNER` / `INCONCLUSIVE` / `BLOCKED` / `PENDING_REVIEW`).

---

## 6. Keyed Projection, Fingerprint & Nhánh hậu kiểm RCAM-LW (Bổ sung)

### 6.1. Baseline Reader (B0 — giữ nguyên từ V2)
Giữ nguyên cơ chế HKDF-SHA256, QR trực chuẩn $P_{K,s} = Q_s^T$, hướng $a_K$ và score chuẩn hóa $S_K(x) = a_K^T q_K(x)$ như đặc tả V2.0 (mục 6.1–6.4). Mọi thay đổi quy tắc chuẩn hóa/detector đều phải giữ song song metric cân bằng 32 chiều gốc (độ dịch trung bình $>0$, Top2 $\le 20\%$, chiều yếu nhất $\ge -0.25 \times$ độ dịch trung bình).

### 6.2. Nhánh hậu kiểm mới — RCAM-LW Reader V2 (ADR-RCAM-001, 05/12/2026)
- **Mục đích:** Khảo sát tối ưu trọng số scale `w` trên vector `q` 3 chiều chưa nhân weight (từ 3 scale của baseline) bằng ước lượng covariance shrinkage Ledoit–Wolf và bài toán QP có cận guardrail `[1/6, 1/2]`.
- **Ràng buộc thiết kế:** Tách hoàn toàn khỏi Soft Reader và LoRA loss; không thay key/whitening/carrier của baseline; tách `R-prior` ($\delta=(1,1,1)$ giả định) với `R` signal-aware (cần paired Student pilot thật); hiệu chuẩn lại tách biệt ở mức ảnh (`image_calibration`) và mức training run (`run_calibration`).
- **Trạng thái:** `DESIGN_READY / PLAN_ONLY` (`docs/rcam_lw_reader_v2.md`, `docs/rcam_lw_implementation_plan.md`); lộ trình riêng `R0–R5`, hiện `R3` đang `BLOCKED_NO_STUDENT_PILOT`. Baseline B0 vẫn là mặc định.

---

## 7–11. Soft Surrogate (P3), LoRA M1 (P4), Cycle (P5), Calibration & Radioactivity M2 (P6)

Các đặc tả toán học và giao thức ở Mục 7–11 của bản V2.0 **được giữ nguyên làm thiết kế mục tiêu**, với 3 cập nhật ràng buộc từ thực tiễn triển khai V3 & P2 Recovery:
1. **Quy tắc ngưỡng cập nhật:** Áp dụng quy tắc conformal rank chặt $k = \lceil (n+1)(1-\alpha) \rceil$, phát hiện khi $S_K(x) > S_{(k)}$ (với $n=1.000, \alpha=0.01 \Rightarrow k=991$, FPR biên danh nghĩa $10/1001 \approx 0.999\%$). Giữ chế độ lịch sử 99/100 chỉ để replay P2.
2. **Điều kiện mở P3:** Chỉ mở P3 (Soft–Hard Bridge) sau khi P2 Recovery đạt `PASS` và khóa được cấu hình Reader/embedding vượt cổng 6 điều kiện. Khi mở P3, mở rộng kiểm tra Soft Prefix Parity (đã pass trên 1 mẫu ở P0.5) sang toàn bộ tập `bridge_val=100` và kiểm tra trên ảnh M1-WM full AR.
3. **Phân biệt mức ảnh và mức model-run ở M2:** Khi đánh giá radioactivity (P6) hoặc RCAM-LW (R4–R5), kiểm định FPR mức model bắt buộc dùng clean training runs độc lập, không dùng số ảnh từ cùng một run để thay thế đơn vị mẫu.

---

## 12. Baseline, Ablation & Tiêu chuẩn thống kê cập nhật

Giữ nguyên bảng ablation (A–E, F1–F4, S-ablation) và baseline bắt buộc **BitMark** ($\delta=2$, cùng checkpoint/CFG/sampler, tách rõ protocol P2 với protocol bài báo CFG=4 / random crop 70%). Bổ sung tiêu chuẩn đánh giá 2 tầng từ P2 Recovery:
- **P2_GATE (điểm ước lượng):** Cả 3 AUROC (clean, wrong, pooled) $\ge 0.80$; TPR từng điều kiện $\ge 50\%$; độ giảm TPR so với ảnh gốc $\le 20$ điểm phần trăm; FPR quan sát $\le 5\%$; cân bằng 32D đạt.
- **RELEASE_READY:** Đạt `P2_GATE`, chất lượng ảnh đạt (CLIP cosine Δ có cận dưới 95% $\ge -0.01$, tỷ lệ lỗi nghiêm trọng trong chấm mù 100 cặp tăng $\le 5$ điểm phần trăm), tái lập đầy đủ, đồng thời cận dưới một phía 95% của TPR và AUROC clean $\ge$ ngưỡng và cận trên một phía 95% của FPR $\le 5\%$ trên từng điều kiện (Clopper–Pearson cho tỷ lệ, bootstrap 10.000 lần theo cụm prompt/seed cho AUROC).

---

## 13. Bảng Gate & Lộ trình cập nhật (08/12/2026)

| Phase / Gate | Điều kiện đạt | Trạng thái hiện tại | Artifact / Bằng chứng |
|---|---|---|---|
| **P0 (Stage 0)** | Xác nhận 13 scales, 32-bit VAE, smoke 1024×1024 & LoRA stability | **PASS (`alt-t4-fp16`)** *(BF16 primary chưa chạy)* | `colab/p0/results/stage0_alt_t4_{runtime,training}/` |
| **P0.5 (Sanity)** | Probability Sanity gradient hữu hạn & Soft Prefix Parity `< 0.005` | **PASS** (`SYNTHETIC` + 1 mẫu thật) | `reports/reader_readiness_20261205.md` |
| **P1 (Reader Fit)** | Hard Reader deterministic, split 376 group khóa, fit baseline | **PASS_FIT** (chưa đo watermark efficacy) | `locked_reader_fit.json`, `reader_summary.json` |
| **P2 (Audit cũ)** | Chọn scale/feature & đạt cổng detection/robustness 6 điều kiện | **FAIL** (cả 4 cấu hình; crop AUROC clean `0.5100`) | Báo cáo nghiệm thu P2 (07/12/2026) |
| **P2 Recovery (G0–G7)** | Tìm nguyên nhân (G1–G3), khắc phục (G4), khóa & xác nhận độc lập (G5–G7) | **IN PROGRESS** *(xong G0–G1, đang chạy G2 solo Colab)* | `src/radio_var/recovery/`, `colab/p2_recovery/00_solo_full_colab.ipynb` |
| **P3 (Soft Bridge)** | Held-out soft–hard correlation & RMSE đạt ngưỡng chốt | **NOT_EXECUTED** (chờ P2 Recovery PASS) | — |
| **P4 (LoRA M1)** | Hard score shift trên full AR M1 & đạt quality budget | **NOT_EXECUTED** | — |
| **P5 (Cycle)** | Cải thiện hard post-codec score với chi phí hợp lý | **NOT_EXECUTED** (tùy chọn) | — |
| **P6 (M2 Radioactivity)** | M2-WM-p khác M2-clean tại fixed Reader qua $\ge 3$ seed | **NOT_EXECUTED** | — |
| **RCAM-LW (R0–R5)** | Hậu kiểm tối ưu weight scale `w` trên `q` 3D | **PLAN_ONLY** (`R3 BLOCKED_NO_STUDENT_PILOT`) | `docs/rcam_lw_reader_v2.md`, `docs/rcam_lw_implementation_plan.md` |

---

## 14–15. Rủi ro thực tế đã lộ diện & Các câu hỏi cần mentor chốt (Cập nhật)

### Rủi ro mới ghi nhận từ thực nghiệm
1. **Suy giảm mạnh dưới crop 10% (P2 FAIL):** `F3 s2+s12` giảm từ AUROC clean `0.8444` (ảnh gốc) xuống `0.5100` (crop) và TPR từ `18%` xuống `7%`. Đang được cô lập qua G2 (M0→M3 + center-mask + BitMark control).
2. **Hạn chế phần cứng `alt-t4-fp16`:** Colab T4 chạy FP16/SDPA; cần kế hoạch chạy đối chứng trên GPU hỗ trợ BF16/FlashAttention (L4/A100) trước khi công bố kết quả chính thức.
3. **Nguồn prompt độc lập cho G6 Validation:** Bộ sinh 288 tổ hợp cũ không đủ cho 2.432–2.528 ảnh G6; cần chốt nguồn caption hợp lệ (có license, dedup theo nhóm) trước khi mở G6.

### Câu hỏi cần mentor chốt ở mốc 08/12/2026
1. **Tiêu chuẩn chốt P2 Recovery:** Có duyệt dùng cả 2 tầng `P2_GATE` + `RELEASE_READY` (cận một phía 95% CI + CLIP Δ $\ge -0.01$ + chấm mù 100 cặp) làm điều kiện mở P3 không?
2. **Môi trường xác nhận cuối:** G6 Validation có chấp nhận chạy trên `alt-t4-fp16` (T4) hay bắt buộc chuyển sang GPU BF16 (L4/A100) cho lần chạy confirmatory?
3. **Ngưỡng pass/fail cho P3 (Soft–Hard Bridge):** Chốt trước giá trị tối thiểu cho Pearson $r$, Spearman $\rho$ và RMSE trên `bridge_val=100` sau khi P2 Recovery xong.
4. **Ưu tiên nhánh RCAM-LW (R0–R2 CPU):** Có triển khai song song R0–R2 trên CPU trong lúc chạy P2 Recovery hay đợi kết quả G3/G4 trước?
5. **Nguồn dữ liệu prompt cho G6 & M2:** Chốt bộ caption chuẩn dùng chung cho G6 Independent Validation và huấn luyện student M2.

---

## 16. Kết luận

So với bản đề xuất V2.0 ngày 01/12/2026, dự án đã hoàn thành phần kiểm định nền tảng (**P0 Stage 0 `alt-t4-fp16`**, **P0.5 Probability Sanity & Soft Prefix Parity**, **P1 Staged Reader Fit `PASS_FIT`**), bổ sung thiết kế hậu kiểm **RCAM-LW**, và phát hiện sớm nút thắt cốt lõi tại vòng nghiệm thu **P2** (crop AUROC clean `0.5100`, TPR `7%`).

Bước đi đúng và tiết kiệm tài nguyên nhất hiện tại là **hoàn tất chiến dịch P2 Recovery (đang ở G2 sau khi xong G0–G1)** để xác định chính xác mắt xích mất tín hiệu và kiểm chứng giải pháp trên 6 điều kiện trước khi mở P3 (Soft Bridge), P4 (LoRA M1) và P6 (M2 Radioactivity).

---

## Phụ lục A. Đối chiếu thay đổi từ V1 → V2.0 (Giữ nguyên provenance)
Giữ nguyên 10 mục chỉnh sửa từ V1 sang V2.0 (bỏ cố định `S={3,4,5,11,12,13}`, so sánh F1–F4, scalar bridge cuối, aggregate loss, tune $m$ & $\beta$ trên validation, tách cycle thành ablation, đo chất lượng bằng FID/CLIP/LPIPS, tách primary/secondary threshold M2, giới hạn claim same-architecture).

## Phụ lục B. Nhật ký cập nhật từ V2.0 (01/12/2026) → V2.1 (08/12/2026)

| Hạng mục | Bản V2.0 (01/12/2026) | Bản V2.1 (08/12/2026) | Căn cứ trong repo |
|---|---|---|---|
| P0 & Runtime | Giả định làm việc 13 scale / 32 bit chưa chạy | Đã xác nhận 13 scale, 32-bit VAE, smoke 1024×1024 & 20-step LoRA stability trên `alt-t4-fp16` | `colab/p0/results/stage0_alt_t4_{runtime,training}/` |
| Phase Sanity | Chưa tách thành phase riêng | Bổ sung **P0.5 Probability Sanity (`SYNTHETIC_MATHEMATICAL_CHECK` PASS)** & **Soft Prefix Parity** (`< 0.00084` trên scale `0/1/2`) | `reports/reader_readiness_20261205.md` |
| P1 Reader Fit | Thiết kế trên giấy | Đã `PASS_FIT` baseline Reader A/F0 (`tau=1.931972`, `N=100`), chốt split 376 group | `reports/reader_readiness_20261205.md` |
| P2 & Recovery | Kế hoạch scale audit | Stage A clean audit xong (`shortlist=[0,1,2]`), nghiệm thu P2 **FAIL** (632 ảnh), đã dựng và đang chạy **P2 Recovery G0–G7** (xong G0–G1, đang chạy G2) | `src/radio_var/recovery/`, `configs/recovery_full.yaml`, `colab/p2_recovery/00_solo_full_colab.ipynb` |
| Nhánh RCAM-LW | Chưa có | Bổ sung thiết kế hậu kiểm Reader Ledoit–Wolf + QP (`R0–R5`, `DESIGN_READY / PLAN_ONLY`, giữ B0 mặc định) | `docs/rcam_lw_reader_v2.md`, `docs/rcam_lw_implementation_plan.md`, `docs/research_decisions.md` |
| Tiêu chuẩn ngưỡng & cổng | Chỉ nêu empirical quantile 1% | Chuẩn hóa 2 tầng **P2_GATE** & **RELEASE_READY** (conformal rank `k=ceil((n+1)*0.99)` strict `>`, one-sided 95% CI, CLIP Δ & blind review 100 cặp) | `configs/recovery_full.yaml`, `src/radio_var/recovery/stats.py` |
