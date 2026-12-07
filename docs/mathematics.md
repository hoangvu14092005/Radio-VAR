# Công thức và cách đọc số liệu

**Phiên bản tài liệu 1.0.0 · 05/12/2026.** Các công thức baseline dưới đây vẫn áp dụng; RCAM là ứng viên hậu kiểm riêng.

- Bit được đổi từ `0/1` sang `-1/+1` bằng `z = 2b - 1`. F0 lấy trung bình theo vị trí. F1 lấy trung bình tích hai kênh theo thứ tự bit đã khóa. Biến thể covariance trừ tích hai trung bình. F2 lấy trung bình chiều ngang và dọc đang hợp lệ với trọng số đều. F3 ghép các feature đó theo cấu hình. F4 tính tỷ lệ cửa sổ nằm trong green list. F5 căn theo nearest-neighbor và so với bit cứng ở scale trước.
- Với hai logits, `p1 = softmax([l0,l1]/T)[1] = sigmoid((l1-l0)/T)`. Nếu hai bit độc lập có điều kiện theo prefix, kỳ vọng tích signed bit là `(2p_i-1)(2p_j-1)`. Quan hệ giữa các scale cần điều kiện hóa prefix. Dữ liệu RGB có thể đổi phân bố qua codec.
- Reader A dùng hướng đơn vị tách miền theo scale. Reader B có ma trận hàng trực chuẩn `P` và hướng `a`. Trong implementation, `P.shape = [d_projected, d_active]`, với `d_active` là số chiều raw còn phương sai sau khi loại feature hằng; `P @ P.T` phải gần `I`. Trọng số hiệu dụng `Pᵀa` khớp kết quả tính `aᵀ(Px)`. Hai nhánh hard/soft dùng normalization riêng nhưng cùng `P` và `a`. `projection_audit.json` ghi shape, sai số trực chuẩn, parity và hash; không ghi các vector detector.
- `audit-features` ghi `metrics/raw_feature_provenance.json` từ tensor quan sát được: code nhị phân `[N,H,W,D]`, tensor `z=2b-1` thực sự đưa vào Intra/Spatial, thứ tự channel được giữ, cách ánh xạ tọa độ lưới và số cặp ngang/dọc. Report có metadata, không có giá trị mẫu.
- Chọn ngưỡng thứ `ceil((N+1)(1-α))`, theo thứ tự tăng dần. Khi hạng vượt N thì trả trạng thái không đủ mẫu. Quyết định phát hiện dùng `score > τ` kể cả khi trùng điểm. FPR thực tế đi kèm khoảng tin cậy. Một ngưỡng hữu hạn ở N=99 chưa đủ để ước lượng chắc FPR là 1%.
- Bridge vô hướng `ŝ_h = a·s_soft+b` fit chỉ trên cặp fit. Gradient transfer so sánh dịch chuyển soft và hard qua các checkpoint với cùng prompt/seed. Bootstrap resample theo prompt group, còn tổng hợp M2 resample theo seed huấn luyện.
- M1 dùng `softplus((τ + margin·σ - ŝ_h)/T_w) + β·KL(base || LoRA)`. KL được cộng trong FP32. M2 dùng cross-entropy theo bit lấy từ mục tiêu RGB. Biến thể BSC dùng logic requantization upstream khi bật.
- Hiệu ứng stage A–E là chênh lệch trung bình score giữa hai arm. Chia tỷ lệ retention chỉ khi mẫu số có khoảng tin cậy loại trừ 0 và hai thang điểm tương thích.

## Công thức RCAM-LW dự kiến

Đặt `q_s=u_s^T z_s` với normalization/mask/carrier baseline đóng băng. `Reader.contributions()` hiện trả `w0_s*q_s`; phải chia đúng weight đã lưu để lấy q, giữ bias riêng. Scale order thực tế là 0/1/2.

Fit clean covariance 3×3 bằng Ledoit–Wolf với mẫu số N, thêm ridge `1e-8*trace(C)/3`; diagnostics 96 chiều dùng ddof=1 và không nghịch đảo. Tối ưu `w^T delta / sqrt(w^T Cr w)` trên `sum(w)=1`, `1/6<=w_s<=1/2`, tín hiệu tổng dương. Delta lấy trung bình chênh lệch q qua các cặp Student pilot độc lập; thiếu pilot chỉ dùng prior có nhãn.

Score mới là `w^T(q-m0)/sqrt(w^T Cr w)`. Calibration độc lập dùng `p=(1+count(cal_score>=test_score))/(n_cal+1)`. Image-level p-value không là model-level p-value; kiểm định Student training run cần clean-run calibration riêng. Center/rescale dương với w cố định không đổi AUROC. H/d_eff đo năng lượng và không chứng minh độc lập hoặc radioactivity. [Công thức, QP, ví dụ và điều kiện hợp lệ](rcam_lw_reader_v2.md).

RCAM không thay loss M1 `softplus + beta*KL`, bridge hay loss M2 trong tài liệu này. Whitening trực tiếp feature và thay key là hướng khác, chưa được chọn cho phiên bản Reader-only.
