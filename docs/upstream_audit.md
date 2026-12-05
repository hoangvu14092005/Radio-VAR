# Kiểm toán upstream

**Phiên bản tài liệu 1.0.0 · 05/12/2026.** Bảng audit nguồn bên dưới giữ phạm vi revision đã ghim; [readiness](../reports/reader_readiness_20261205.md) bổ sung bằng chứng alternate runtime phát sinh sau báo cáo ban đầu.

RCAM-LW không thay các upstream revisions hoặc tokenizer. Nó là [ứng viên Reader riêng](rcam_lw_reader_v2.md); tham khảo scikit-learn không đồng nghĩa dependency hoặc module đã được tích hợp. Phiên bản dependency thực tế phải được ghi khi triển khai, không lấy trang tài liệu `stable` thay cho lock môi trường.

Các checkout sạch được ghim trong [upstream_revisions.json](../manifests/upstream_revisions.json). Bảng dưới đây dựa trên mã nguồn ở đúng revision. Cột runtime cần một lần chạy thật với checkpoint.

| Hạng mục | Hàm và hành vi đã đối chiếu |
|---|---|
| Load Infinity-2B | `tools/run_infinity.py::load_transformer` chọn 32 block, embedding 2048 và 8 chunk. `load_infinity` xây model và load checkpoint trên CUDA. `load_visual_tokenizer` dựng VAE theo bit width và patchify. |
| Text encoder | `tools/run_infinity.py::load_tokenizer` tải T5 encoder. `encode_prompt` tạo flat token features, độ dài và cumulative offsets. T5 chạy trên CUDA và được đóng băng. |
| BSQ và thứ tự bit | `infinity/models/bsq_vae/multiscale_bsq.py` đăng ký mask theo lũy thừa giảm dần. `indices_to_codes` nhận binary mask theo thứ tự MSB trước hoặc trực tiếp `bit_label`, đổi sang signed code, chuẩn hóa và chiếu. Đường binary tránh giới hạn integer cast của upstream. |
| Residual encoding | `flux_vqgan.py::encode` gọi `encode_for_raw_features` rồi multiscale quantizer để lấy `all_bit_indices`. Mỗi scale lượng tử hóa phần residual sau khi trừ biểu diễn tích lũy. |
| Scale schedule | `infinity/utils/dynamic_resolution.py::dynamic_resolution_h_w` ánh xạ aspect ratio và `pn` tới kích thước pixel và lưới. Bảng cấu hình vuông `1M` được trích xuất bằng chương trình. |
| Forward và teacher forcing | `infinity/models/infinity.py::forward` ghép start token và prefix, mask theo bậc scale, rồi gọi `get_logits`. `trainer.py` dùng `flip_requant`, sau đó reshape thành hai lớp/bit và tính cross-entropy. |
| Head hai lớp | `Infinity.__init__` đặt `V = 2 × codebook_dim` khi dùng bit label. `autoregressive_infer_cfg` reshape thành `[B, H×W×D, 2]` trước khi lấy mẫu. |
| CFG | Với `cfg_insertion_layer=0`, `autoregressive_infer_cfg` kết hợp logits conditional và learned unconditional. Transformer forward chuẩn không tự kết hợp hai nhánh CFG. Surrogate dựng hai nhánh dùng cùng prefix và chia nhiệt độ. |
| Sampler | `sample_with_top_k_top_p_also_inplace_modifying_logits_` giới hạn top-k theo số lớp, lọc top-p với softmax rồi gọi multinomial có generator. Trace giữ logits raw, CFG sau nhiệt độ và sau lọc, cùng sampled bits. |
| Patchify | Model thay đổi chiều dự đoán từ D thành 4D khi patchify. Codec nhân đôi chiều cao/rộng. `pixel_shuffle` và `pixel_unshuffle` giữ thứ tự theo kênh và vị trí con. Profile 2B-reg không bật patchify. |
| Full AR | `autoregressive_infer_cfg` dùng KV cache, duyệt từng scale và lấy residual sau khi giải mã bit để làm đầu vào scale kế tiếp. Ở revision này nhánh BSQ tạo `idx_Bld_list` nhưng trả `idx_Bl_list` của nhánh integer. Instrumentation quan sát sampler và `lfq.indices_to_codes` để thu đúng bit. |
| BSC | `bitwise_self_correction.py::BitwiseSelfCorrection.flip_requant` lượng tử hóa residual, lật bit ở một số scale đầu, có thể requantize để tạo context scale sau và trả label để train. LoRA pilot báo rõ khi bật BSC. |
| Code → latent → RGB | `FluxVQGAN.decode_from_indices` và vòng AR đổi bit sang code, resize về scale cuối và cộng residual. `decode` clamp về `[-1,1]`. Hàm AR upstream trả uint8 theo BGR cho OpenCV, adapter đổi lại RGB trước khi lưu PNG. |
| RGB → code | `tools/run_infinity.py::transform` resize Lanczos, center crop, chuẩn hóa sang `[-1,1]`. `FluxVQGAN.encode` trả bit grid. Re-encode dùng ảnh PNG hiển thị để đo retention. |

## Shape kỳ vọng từ nguồn

Profile vuông có 13 scale với cạnh 1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48 và 64. Đây là schedule từ mã nguồn cho đúng profile. Số bit 32 là cấu hình của VAE ghim. Với batch 1 và không patchify, shape raw head kỳ vọng là `[1,H×W,64]`, sampler logits `[1,H×W×32,2]`, bit codec `[1,1,H,W,32]`. Bảng runtime sẽ cần dtype, device và kích thước quan sát thực tế. [Bảng tĩnh](../reports/metrics/audit/source_shapes.json).

## Candidate LoRA

Theo cấu trúc `named_modules()` của lớp upstream, ứng viên gồm bit head, self-attention `mat_qkv/proj`, cross-attention `mat_q/mat_kv/proj` và FFN `fcg/fc1/fc2`. `mat_qkv` và `mat_kv` được dùng trực tiếp qua `F.linear(weight=...)`, nên wrapper hỗ trợ cả truy cập weight và gọi module. `audit` sẽ xuất tên đầy đủ và shape từ model sau khi CUDA load được checkpoint. Mặc định pilot chọn `head` với rank 4.

## BitMark và VAR

- BitMark thực tế đặt `comprehensive_infer.py`, `robustness_test.py` và `extended_watermark_processor.py` ở root. `detect_watermark.py::detect` ghép scale, trải phẳng codeword theo thứ tự hàng và đếm n-gram có lặp. F4 áp dụng cùng green list `{01,10}` theo một scale và đã so trực tiếp với `WatermarkDetector` trên CPU.
- Ở checkout BitMark, CLI cấp cao có đoạn gọi `get_detector(args, message)` trong khi hàm định nghĩa nhận `args`. Mã cũng tham chiếu `watermarn_gen_image` và README trỏ tới đường dẫn CLI khác. Worker dùng model, logits processor, detector và helper upstream với harness riêng, ghim seed cho từng prompt và lưu cấu hình thực tế. Hiện mới có bằng chứng parity cho detector CPU.
- `Infinity/finetune_for_radioactivity.sh` trong BitMark chọn AdamW, 1 epoch, learning rate khai báo `1e-4`, batch 1, tích lũy 3, reweight loss theo scale và BSC strength 0.3 ở 13 scale đầu. README báo 1.000 ảnh MS-COCO, mọi scale, delta 2. Các chi tiết này dùng làm cấu hình tham chiếu, còn pilot M2 của repo là LoRA.
- VAR `models/vqvae.py::img_to_idxBl` trả index VQ và `models/quant.py::VectorQuantizer2` giữ bảng embedding. Adapter dùng vector codebook và kỳ vọng categorical của tích theo từng embedding. Đã chạy tokenizer VAR với checkpoint chính thức trên một ảnh hình học CPU và thu đủ 10 scale. Transformer VAR chưa được chạy.

## Nguồn chính

- [Infinity](https://arxiv.org/abs/2412.04431) và [mã ghim](https://github.com/FoundationVision/Infinity/tree/9f9fcd1de7ead377ddf1106db1249a35f3a59143)
- [BitMark](https://arxiv.org/abs/2506.21209) và [mã ghim](https://github.com/sprintml/BitMark/tree/dd21db32dc86ac70526229e678a027cc06f5c296)
- [VAR](https://arxiv.org/abs/2404.02905) và [mã ghim](https://github.com/FoundationVision/VAR/tree/78b95394fc5896192e3a003e4b295f8ea743c48f)
- [Radioactive Watermarks in Diffusion and Autoregressive Image Generative Models](https://arxiv.org/abs/2506.23731)
- [Radioactive Data: Tracing Through Training](https://arxiv.org/abs/2002.00937)
