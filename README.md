# Radio-VAR — Keyed Multi-Scale BSQ Spatial Covariance Watermarking & Cross-Architecture Radioactivity

Repository chính thức của dự án **Radio-VAR** (chuẩn hóa theo kiến trúc SOTA **Run 4: 2-Phase Anti-Shortcut Teacher M1** trên `Infinity-2B` và hệ thống **Distill & Chấm điểm Kép Student M2** xuyên kiến trúc).

- **Báo cáo số liệu SOTA Teacher M1 & Ablation:** [`reports/m1_run4_sota/README.md`](reports/m1_run4_sota/README.md)
- **Notebook Teacher M1 chuẩn (Colab L4/A100):** [`colab/m1_unified/15_radio_var_m1_run4_twophase_antishortcut_colab_v2.ipynb`](colab/m1_unified/15_radio_var_m1_run4_twophase_antishortcut_colab_v2.ipynb)
- **Notebook Pre-flight Probe VAR/RAR:** [`colab/m2_student/16_radio_var_m2_preflight_var_rar_probe_colab.ipynb`](colab/m2_student/16_radio_var_m2_preflight_var_rar_probe_colab.ipynb)
- **Notebook Sinh dữ liệu & Distill Student M2:** [`colab/m2_student/17_radio_var_m2_distill_and_eval_colab.ipynb`](colab/m2_student/17_radio_var_m2_distill_and_eval_colab.ipynb)

---

## 1. Điểm Cốt Lõi Của Phương Pháp

1. **Teacher M1 (`Infinity-2B` — 32-bit Keyed Cross-Scale BSQ Spatial Covariance):**
   - **Scale-Gated LoRA (`160` visual modules, `s0..s4` OFF, BF16 `linear_with_bias`):** Khóa cứng 121 token thô đầu tiên (`s0..s4`) cả lúc teacher-forcing lẫn autoregressive inference, bảo toàn **100% khung bố cục & vật thể** so với ảnh Clean (`32/32` ảnh trùng khít từng bit).
   - **Zero-Mean Spatial Covariance + Chroma/Contrast Guard + Per-Scale Active KL (`s5..s12`):** Cắt triệt để đường tắt nhuộm màu DC vàng–xanh và lạm phát phương sai cục bộ, nâng hiệu suất truyền tín hiệu qua VAE `A → B` ở 4 cặp liên tầng lên **`38.4%`** (gấp >2× baseline).
   - **Huấn luyện 2-Phase (`56 + 24 = 80` bước, `~2.47 giờ` trên 1 L4 24GB, Peak VRAM `15.0 GB`) + `4/4` Post-VAE Continuous EOT:** Đạt **PASS 6/6 cổng** trên `EVAL100` (`none`: `z_wm = 3.4449`, `AUROC = 1.0000`, `BA_1 = 87.59%`; `sdedit_t015`: `z_wm = 1.3476`, `BA_k16 = 94.77%`, `0/32` bit âm; `PSNR = 15.01 dB`; `ΔCLIP = -0.0018`; `Contrast_Ratio = 0.997`) và sống khỏe qua cả 4 họ tokenizer (`SD1.5/2.1`, `SANA DC-AE 32×`, `Discrete VQ-16×`).

2. **Hệ thống Distill & Chấm Điểm Kép Student M2 (`src/radio_var/m2/`):**
   - Thiết kế tách tiến trình (`prepare → cache → train → generate → evaluate`), khóa chữ ký SHA-256 toàn chuỗi, tiền mã hóa token/latent (`cache`) và tự động resume nguyên tử theo kiến trúc `tungserver99/Malicious_quantization`.
   - Hỗ trợ **4 họ kiến trúc Student**:
     - `var512` (`VAR-d36`, `512×512`) & `var256` (`VAR-d16`, `256×256`) trên ImageNet-1K (`1.000` ảnh, đối chiếu trực diện Bảng 17 của BitMark).
     - `janus1b` (`Janus-Pro-1B`, `384×384`, lưới `24×24 = 576` token VQ-16× rời rạc trên `coco_disjoint`).
     - `sana600m` (`SANA-600M`, `512×512`, Flow Matching nén sâu `DC-AE 32×` trên `coco_disjoint`).
     - `sd21` (`Stable Diffusion 2.1 Base`, `512×512`, Latent Diffusion UNet trên `coco_disjoint`).
   - Hỗ trợ kịch bản **Tẩy dữ liệu trước khi học (`Dataset Laundering`)**: `jpeg50_resize05`, `blur15_noise002`, `sd21_vae_512`, `sdedit_t015`.
   - **Đánh giá kép** bằng bộ đọc đóng băng `RDR_A / RDR_B` (`cal600`) so với nền `Base / Clean Student` cùng prompt & seed:
     1. Tỷ lệ chấp nhận `>= 24/32 bit` sau khi trung bình hóa 32 tọa độ trên nhóm `k ∈ {1, 16, 32, 64, 128, 256, 512}` (`100` phân hoạch rời nhau, `seed = 20261029`).
     2. Điểm liên tục `z`: `AUROC`, `TPR@1%FPR` (`k = 1, 16, 32`), `BA_k*`, `KeyB_FPR` và chất lượng ảnh ghép cặp (`LPIPS AlexNet` + `PSNR`).

---

## 2. Cấu Trúc Thư Mục

```text
Radio-VAR/
├── AGENTS.md                        # Quy ước nghiên cứu & kỷ luật Git
├── run_m1_teacher.sh                # Entrypoint CLI cho Teacher M1 (2-Phase Anti-Shortcut)
├── run_m2_distill.sh                # Entrypoint CLI cho sinh dữ liệu, tẩy nhiễu & distill Student M2
├── manifests/                       # Ghim commit & SHA-256 của Infinity, VAR, BitMark, SD2.1, SANA, Janus
├── configs/
│   ├── m1_run4_twophase.json        # Cấu hình chuẩn Teacher M1 Run 4
│   └── m2_distill/                  # Cấu hình chuẩn cho var512, var256, janus1b, sana600m, sd21
├── src/
│   ├── radio_var/
│   │   ├── common.py                # Atomic JSON, SHA-256 provenance, flock, isolated stage runner
│   │   ├── protocol.py              # Toán tử Phi, UnifiedPhiReader, đánh giá kép >=24/32 & AUROC/TPR
│   │   ├── m1/                      # ScaleGatedLoRA, Zero-Mean Cov, Chroma/Contrast Guard, EOT, pipeline
│   │   └── m2/                      # Sharded RGB gen, Dataset Laundering, 4 pipeline distill & evaluate
│   └── kmbc/                        # Thư viện nền tảng V3 & bộ kiểm thử tương thích ngược
├── colab/
│   ├── m1_unified/                  # Notebook 15 v2 (M1 SOTA) + Kế hoạch PDF 2 trang
│   └── m2_student/                  # Notebook 16 (Pre-flight VAR/RAR) + Notebook 17 (Distill M2)
├── reports/m1_run4_sota/            # Báo cáo số liệu thực chứng M1 Run 4 & trần tokenizer M2
├── tests/                           # Bộ kiểm thử đơn vị & tích hợp (pytest)
└── archives/legacy_pre_run4/        # Lưu trữ gọn các tài liệu/notebook thử nghiệm trước Run 4
```

---

## 3. Hướng Dẫn Chạy Nhanh (Server CUDA hoặc Colab)

### Cài đặt & Chạy Kiểm Thử (`pytest`)
```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

### Huấn luyện Teacher M1 (2-Phase Anti-Shortcut)
```bash
bash run_m1_teacher.sh all \
  --root runs/m1_run4 \
  --drive-root /path/to/Radio-VAR-F1 \
  --infinity-repo third_party/Infinity
```

### Sinh Tập Ảnh RGB Từ `M1_step020` & Distill Student M2
```bash
# 1. Sinh 1.000 ảnh ImageNet-1K (hỗ trợ chia nhiều GPU với --num-shards / --shard-id)
bash run_m2_distill.sh dataset prepare --dataset-root runs/m2_imagenet1k --suite imagenet1k --train-n 1000
bash run_m2_distill.sh dataset generate --dataset-root runs/m2_imagenet1k --split train --variant wm \
  --m1-ckpt /path/to/m1_unified_AB_step020.pt --drive-root /path/to/Radio-VAR-F1

# 2. (Tùy chọn) Tẩy tập ảnh train trước khi học (Scrubbed-Dataset Radioactivity)
bash run_m2_distill.sh dataset launder --dataset-root runs/m2_imagenet1k --launder-mode jpeg50_resize05

# 3. Distill & Chấm điểm tự động (prepare -> cache -> train -> generate -> evaluate)
# Thay 'var512' bằng: var256 | sd21 | sana600m | janus1b
bash run_m2_distill.sh var512 all \
  --root runs/m2_var512 \
  --dataset-root runs/m2_imagenet1k \
  --rdr-a /path/to/reader_ab_keyA_cal600_raw.json \
  --rdr-b /path/to/reader_ab_keyB_cal600_raw.json \
  --infinity-vae /path/to/infinity_vae_d32reg.pth
```

Kết quả mỗi Student được ghi tự động tại `<root>/results/summary.csv` (`>= 24/32` bit theo `k`), `<root>/results/summary_continuous.csv` (`AUROC`, `TPR@1%FPR`, `KeyB_FPR`) và `<root>/results/summary.json` (kèm `LPIPS` & `PSNR` ghép cặp).
