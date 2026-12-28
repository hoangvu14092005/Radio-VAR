# Hướng Dẫn Submit Job Server (Tối Giản 1 Lệnh) — Radio-VAR Student M2

Toàn bộ phụ thuộc Python, model gốc (`Infinity-2B`, `VAE`, `Flan-T5-XL`, `VAR`, `SD2.1`, `SANA-600M`, `Janus-Pro-1B`), bộ prompt `coco_disjoint.json`, sinh ảnh RGB, distill và đánh giá đều **tự động hoàn toàn và tự resume nếu bị ngắt**.

## Chạy Đúng 1 Lệnh Sau Khi `git clone`

```bash
git clone https://github.com/hoangvu14092005/Radio-VAR.git && cd Radio-VAR

# Dán link Google Drive chia sẻ thư mục chứa 3 file M1 (~40MB) vào biến dưới rồi chạy:
RADIO_VAR_ASSETS_GDRIVE_FOLDER="<LINK_GOOGLE_DRIVE_CHIA_SE_M1_STEP020>" bash run_submit_m2.sh
```

*(Hoặc chạy nền `nohup` / Slurm):*
```bash
# Chạy nền toàn bộ 5 Student (var512 -> var256 -> sd21 -> sana600m -> janus1b):
mkdir -p logs
RADIO_VAR_ASSETS_GDRIVE_FOLDER="<LINK_DRIVE>" nohup bash run_submit_m2.sh > logs/m2_all.log 2>&1 &

# Hoặc chạy từng Student riêng lẻ (ví dụ chỉ VAR-512 trước):
RADIO_VAR_ASSETS_GDRIVE_FOLDER="<LINK_DRIVE>" bash run_submit_m2.sh var512

# Hoặc nộp qua Slurm:
RADIO_VAR_ASSETS_GDRIVE_FOLDER="<LINK_DRIVE>" sbatch jobs/submit_slurm_m2.sbatch var512
```

## Theo dõi & Lấy kết quả
- **Trạng thái trực tiếp:** `cat runs/m2_server/status.json`
- **Kết quả cuối cùng:** `runs/m2_server/submitted_results/<job_tag>/` gồm `summary.csv` (`>=24/32` bit theo `k`), `summary_continuous.csv` (`AUROC`, `TPR@1%FPR`, `KeyB_FPR`) và `summary.json` (`LPIPS` & `PSNR` ghép cặp).
- **Resume:** Chạy lại đúng lệnh cũ, pipeline tự xác minh SHA-256 và nối tiếp.
