# KMBC-LoRA P0 trên Google Colab

**Phiên bản tài liệu 1.0.0 · 05/12/2026.** Đây là hướng dẫn P0 và bundle lịch sử, không phải đường chạy RCAM. Source chính nằm ở gốc repo; không sửa bản source đóng gói rồi coi là đã cập nhật root. [Readiness hiện có](../../reports/reader_readiness_20261205.md) · [Kế hoạch RCAM từng bước](../../docs/rcam_lw_implementation_plan.md). RCAM chưa có CLI; không chạy lại notebook hoặc train để áp dụng một cập nhật tài liệu.

## Tệp cần tải lên

- `01_p0_audit_colab.ipynb` — notebook Colab.
- `02_stage_a_feature_comparison.ipynb` — notebook thí nghiệm riêng để so F1/Intra, F2/Spatial, F3/kết hợp và F4/BitMark-style trên manifest Stage A đã có; không sinh lại ảnh.
- `radio_var_p0_bundle.zip` — gói code/config nhẹ, khoảng 100 KB.

Mở notebook bằng Google Colab, chọn **Runtime → Change runtime type → GPU**, rồi chạy lần lượt các cell. Cell đầu sẽ mở hộp thoại để tải `radio_var_p0_bundle.zip` lên runtime. `/content` là bộ nhớ tạm của phiên Colab; khi runtime bị reset, cần tải ZIP lên lại.

## Thứ tự chạy

1. Notebook kiểm tra Python, dung lượng trống trong `/content`, CUDA và hỗ trợ bfloat16.
2. Notebook fetch đúng commit Infinity từ manifest và chạy audit tĩnh. Kết quả phải có `PASS`, 13 scale, `runtime_shapes: false`.
3. Nếu muốn tiếp tục P0 runtime, sửa hai cờ trong cell runtime: `FETCH_CHECKPOINTS = True` và `RUN_P0_RUNTIME = True`. Notebook chỉ bắt đầu tải khi còn ít nhất 26 GiB trống. Tải weights cần khoảng 21.8 GB và có thể cần dung lượng tạm thêm.
4. Kết quả được đóng gói thành `kmbc_p0_results.zip` để tải về.

Colab thay đổi GPU và dung lượng khả dụng theo phiên. Nếu preflight báo không đủ dung lượng hoặc GPU không hỗ trợ bfloat16, dừng ở P0 tĩnh; notebook sẽ không cố tải checkpoint trong điều kiện đó.

## So sánh feature Stage A

Mở `02_stage_a_feature_comparison.ipynb`, tải bundle mới và chạy lần lượt các cell setup. Cell so sánh tìm manifest Stage A `alt-t4-fp16` có 32 mẫu trong `/content/kmbc_p0_results`; nếu runtime mới, upload ZIP Stage A đã lưu. Nó không chạy `generate`. Một lần gọi CLI nạp model rồi so sánh các nhóm trên cùng trace/PNG và các phép biến đổi. Kết quả nằm trong `feature_group_comparison.csv` và thư mục từng feature group. Các số là exploratory trên 32 mẫu, không phải watermark detection hay benchmark chính.

## Cập nhật bundle

Sau khi thay code trong repo, chạy `python3 kaggle/p0/build_bundle.py`, rồi chép `kaggle/p0/radio_var_p0_bundle.zip` đè lên `colab/p0/radio_var_p0_bundle.zip`.

## T4 alternate branch

The bundle includes `configs/alt_t4_fp16.yaml` and `configs/alt_t4_fp16_train.yaml`. The T4 runtime path installs an import shim for the pinned Infinity code, uses FP16 autocast, and routes its variable-length cross-attention through per-example PyTorch SDPA. This is tagged `alt-t4-fp16`; it is exploratory and does not count as the primary BF16/FlashAttention P0 gate.

In the runtime cell set `RUN_ALT_T4_RUNTIME = True`. If the checkpoint files are already present, leave `FETCH_CHECKPOINTS = False`; the notebook now preserves `/content/Radio-VAR/checkpoints` while refreshing the source bundle. Otherwise set `FETCH_CHECKPOINTS = True` once. The output receipt, runtime shapes, and generated smoke image carry the alternate tag.

For a tiny forward/backward check after the smoke passes, prepare a small JSONL at `configs/alt_t4_train.jsonl` with a few RGB/prompt examples, then run:

```python
p = run_cli('train-m1', '--config', 'configs/alt_t4_fp16_train.yaml',
            '--output', '/content/kmbc_p0_results/alt_t4_fp16_train')
```

The training YAML expects `images: configs/alt_t4_train.jsonl`; keep this a small pilot. Training receipts include the tag, FP16/SDPA settings, GradScaler scale, gradient finiteness, and whether the scaler skipped a step. Do not combine these results with the pinned main benchmark.
