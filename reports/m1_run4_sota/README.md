# Báo Cáo Nghiệm Thu Teacher M1 SOTA (`Run 4 — 2-Phase Anti-Shortcut`) & Trần Lý Thuyết Student M2

**Phạm vi thực nghiệm (theo `AGENTS.md`):**
- **Upstream ghim cố định:** `FoundationVision/Infinity @ 9f9fcd1de7ead377ddf1106db1249a35f3a59143` (`Infinity-2B`, `infinity_vae_d32reg.pth` FP32, `Flan-T5-XL`).
- **Phân tách dữ liệu (`Zero-overlap` đã kiểm chứng):** `Train = 256` · `Cal600 = 600` (`RDR_A` `key_seed=20261220`, `tau_1%=0.924`; `RDR_B` `key_seed=99991220`) · `Dev16_A = 16` · `Dev16_B = 16` · `EVAL100 = 100` · `COCO = 200`.
- **Ngân sách tài nguyên thực tế:** `1 × NVIDIA L4 24GB` (`BF16`), Peak VRAM **`15.0 GB`**, Phase 1 `56` bước (`103.8` phút) + Phase 2 `24` bước (`44.5` phút) = **`80` bước (~2.47 giờ)**.
- **Checkpoint chính thức:** `exp4_m1_unified_AB_v7_run4_phase2_refine/m1_unified_AB_step020.pt` (được chọn trên tập độc lập `Dev16_B` trước khi chạm `EVAL100`).

---

## 1. Bảng Ablation 4 Bước Tiến Hóa Của Teacher M1

| Phiên bản Teacher M1 | Cấu hình cốt lõi | `none` `z_wm` | `sdedit_t015` `z_wm` | Giữ dấu `A→B` (4 cặp liên tầng) | `PSNR` (dB) | `\|ΔBY\|` (Ám màu) | `ΔCLIP` | Kết quả 6 Cổng (`EVAL100`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v3 step056`** *(Baseline)* | `1/4` Post-VAE sạch, KL gộp | `2.56` | `1.2295` | `17.0%` | `12.22` | — | `-0.0039` | PASS 6/6 *(truyền `A→B` còn thấp)* |
| **`Run 2 step056`** *(+EOT 4/4)* | `4/4` Post-VAE + EOT liên tục, chưa khóa đường tắt | `3.1575` | `1.4907` | `18.4%` | `11.87` *(Dev16: 12.33)* | `4.41` *(Dev16)* | `-0.0067` | **FAIL 5/6** *(ám xanh–vàng & lệch bố cục)* |
| **`Run 3 step064`** *(1-Phase Anti-Shortcut)* | Khóa `s0..s4` + Zero-Mean Cov + siết đồng thời Contrast/Smooth-L1/KL từ bước 0 | `1.4661` *(Dev16)* | — | — | `19.94` *(Dev16)* | `0.44` *(Dev16)* | — | Không đạt biên độ *(bị bóp dấu từ đầu)* |
| **`Run 4 P2 step020`** *(2-Phase Anti-Shortcut SOTA)* | Phase 1 nhả tương phản cấy $\text{Cov}(U,V)$ (56 bước) → Phase 2 gọt Contrast/Smooth-L1 (20 bước) + vá BF16 QKV | **`3.4449`** *(Dev16_B: 3.516)* | **`1.3476`** | **`38.4%`** *(gấp >2×)* | **`15.01`** *(Dev16_B: 18.33)* | **`1.44`** *(Dev16_B: 0.52)* | **`-0.0018`** | **PASS 6/6 ✅** *(thắng 9/9 xuyên tokenizer)* |

---

## 2. Kết Quả Chính Thức Trên `EVAL100` (`N = 100`, `M1_run4_phase2_refine_step020`)

| Attack | `N` | `z_wm` | `Δz` | `AUROC` | `BA_1(%)` | `TPR@1%_k16(%)` | `BA_k16(%)` | `>=24/32_k16(%)` | `Weakest_Bit` | `Neg_Bits` | `KeyB_FPR(%)` |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `none` | 100 | **3.4449** | 3.4065 | **1.0000** | **87.59** | **100.0** | **99.16** | **100.00** | +0.069 | **0/32** | **1.0** |
| `crop_07` | 100 | **1.5299** | 1.4079 | **0.9730** | **72.75** | **100.0** | **94.86** | **100.00** | +0.020 | **0/32** | 3.0 |
| `rotate_15` | 100 | **1.3069** | 1.3647 | **0.9824** | **67.78** | **100.0** | **86.42** | **99.60** | -0.175 | 3/32 | 9.0 |
| `sdedit_t015` *(Gate)* | 100 | **1.3476** | 1.2419 | **0.9766** | **70.66** | **100.0** | **94.77** | **100.00** | +0.064 | **0/32** | **2.0** |
| `sdedit_t030` | 100 | **0.8152** | 0.7140 | **0.8758** | **62.97** | **100.0** | **84.99** | **96.63** | -0.028 | 3/32 | **2.0** |

- **Chất lượng ảnh & Kiểm toán nền:** `PSNR = 15.01 dB` · `ΔCLIP = -0.0018` · `Contrast_Ratio = 0.997` (`|Ct-1| = 0.0207`) · `COCO_FPR (N=200) = 1.0%` · Trùng bit bố cục `s0..s4` với ảnh Clean: **`32/32` (`100.0%`)**.

---

## 3. Độ Bền Xuyên Họ Tokenizer (`N = 32`, `step020` vs `Run 2 step056`)

| Kịch bản / Tokenizer | Run 2 `z_wm` (`4_Cross`) | **Run 4 P2 `z_wm` (`4_Cross`)** | `Run 4 BA_1(%)` | `Run 4 BA_k32(%)` |
| :--- | :---: | :---: | :---: | :---: |
| `none` | 3.1125 (1.23) | **3.4722 (1.68)** | 86.82 | **98.37** |
| `blur_r1.5 + noise_0.02` | 2.3424 (0.87) | **2.5095 (1.27)** | 81.25 | **96.56** |
| `resize_0.5x + jpeg_Q50` | 2.7542 (1.03) | **2.8943 (1.44)** | 83.50 | **99.23** |
| `SD1.5_VAE_512` | 2.2616 (0.84) | **2.5018 (1.10)** | 82.91 | **98.25** |
| `SD2.1_VAE_512` | 2.3341 (0.84) | **2.7191 (1.40)** | 83.79 | **99.92** |
| `SANA_DCAE_32x_512` | 2.0091 (0.62) | **2.1486 (0.94)** | 78.61 | **98.15** |
| `SANA_DCAE_32x_1024` | 2.8035 (1.07) | **3.1887 (1.47)** | 87.40 | **98.85** |
| `Discrete_VQ16x_512` | 1.4459 (0.39) | **1.4916 (0.64)** | 71.88 | **98.28** |
| `Discrete_VQ16x_1024` | 2.2741 (0.77) | **2.6266 (1.26)** | 83.59 | **98.10** |

---

## 4. Đo Trần Lý Thuyết Tokenizer Trước Khi Distill Student M2 (`Notebook 16`, `N = 32` cặp WM vs Clean)

> **Lưu ý phạm vi thực nghiệm:** Bảng dưới đây là phép đo **round-trip qua Tokenizer thật của Student** (trần lý thuyết theo Data Processing Inequality), **chưa phải** kết quả sau khi huấn luyện Student M2. Kết quả Student M2 thực tế sẽ được xuất vào `reports/m2_radioactivity/` sau khi chạy `run_m2_distill.sh`.

| Tokenizer Student | `rec_PSNR (dB)` | `z_wm` | `z_cl` | `Δz` (`Ret%`) | `AUROC` | `TPR@tau_k1(%)` | `TPR@1%_k16(%)` | `BA_k32(%)` | Kết luận cho Distill M2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Resize_256_only` | 28.93 | 2.730 | 0.111 | 2.619 (78.3%) | **1.0000** | 96.9 | **100.0** | **99.65** | Thu nhỏ `256px` không làm mất dấu |
| **`SD21_VAE_512`** | 26.73 | 2.761 | 0.139 | **2.622 (78.4%)** | **1.0000** | **100.0** | **100.0** | **98.04** | **Ưu tiên chạy M2 (`distill_sd21.py`)** |
| **`VAR_VQVAE_512`** (`VAR-d36`) | 22.56 | 1.867 | 0.249 | **1.618 (48.4%)** | **0.9980** | **100.0** | **100.0** | **97.32** | **Ưu tiên chạy M2 (`distill_var.py`)** |
| **`VAR_VQVAE_256`** (`VAR-d16..30`) | 20.74 | 1.020 | 0.242 | **0.778 (23.3%)** | **0.8809** | 62.5 | **100.0** | **89.13** | **Khả thi mạnh ở `k=16..32` (`distill_var.py`)** |
| `RAR_VQGAN_256` (`maskgit-f16`) | **16.63** | 0.325 | 0.190 | 0.135 (4.0%) | 0.6318 | 6.2 | 28.8 | 69.59 | Nghẽn vật lý ở codebook `1024` lưới `16×16` |
