# Kiểm tra bản cập nhật tài liệu RCAM

**Phiên bản tài liệu 1.0.0 · 05/12/2026.** Phạm vi là tính nhất quán tài liệu và số học tổng hợp, không đánh giá hiệu quả watermark/RCAM thật.

## Kiểm tra tài liệu và provenance

**PASS.** Đã đối chiếu 19 mục trong release inventory, 80 liên kết local Markdown (kể cả anchor), JSON hợp lệ, version headers và cặp trạng thái `NOT_IMPLEMENTED` trong manifests. Phạm vi diff chỉ gồm tài liệu/manifests và quy tắc giữ nguyên bytes của nguồn; không thay code/config/holdout.

Archive SHA-256 khớp nguồn cung cấp: `b182eb702859f984c2d581ed1c4b072e55dea98a3026a7421eb0fcf4181bc5b3`. `.gitattributes` đặt archive là `-text` để fingerprint không đổi do CRLF/LF khi commit/checkout; hai Markdown hard breaks ở đầu nguồn được giữ nguyên và miễn kiểm tra blank-at-eol chỉ cho archive. `git diff --cached --check` không có lỗi whitespace sau quy tắc này.

## Kiểm tra công thức minh họa

**PASS — SYNTHETIC ONLY.** Python 3.10.11, NumPy 2.1.2, SciPy 1.14.1 trên CPU. Chỉ trích hàm `constrained_weights` từ code block trong nguồn để kiểm tra QP; không cài module RCAM vào repo hoặc chạy toàn bộ reference implementation.

| Kiểm tra riêng | Kết quả |
|---|---|
| QP ví dụ minh họa | w=(0.416666667, 0.416666667, 0.166666667); khớp (5/12,5/12,1/6) |
| Identity covariance / equal signal | w bằng 1/3 trong tolerance 1e-7 |
| Mixed-sign delta khả thi | Đạt sum/cận và tín hiệu tổng dương |
| Delta không có hướng khả thi | Hàm từ chối, không fallback |
| Grid oracle độc lập cho ví dụ | Không có điểm khả thi trên lưới 201×201 cho objective lớn hơn nghiệm QP quá 1e-7 |
| Variance decomposition và covariance projection | Khớp sample variance của score và covariance q trong fixture tổng hợp |
| Energy đều / one-hot / zero | H,d_eff lần lượt (1/96,96), (1,1), undefined |
| Internal-scale invariance | Đổi weight scale dương giữ H/d_eff nội bộ scale |
| P-value ties | Calibration [0,1,1,2], test [1,3] cho p=[0.8,0.2] |

Ví dụ có J_B0=0.814876917, J_R=0.844483377, tăng tương đối 3.633243%. Đây là SNR của ma trận giả định, không phải tăng TPR/AUROC/radioactivity đo được. Các giá trị sáu chữ số trong đặc tả đã sửa theo phép tính này. Không sinh ảnh hoặc sử dụng khóa/directions private.

Receipt và script kiểm tra một lần nằm tại `outputs/rcam_docs_review/documentation_review.json` và `validate_documentation.py`, được giữ local ngoài Git; báo cáo này công bố các kết quả aggregate. Chúng không thay test suite RCAM cần viết khi triển khai R1–R2.

## Kiểm thử repo hiện có

`python -m pytest`: **31 passed**, 19.86 giây, Python 3.10.11 / pytest 9.0.3 / Windows CPU. Đây là bộ test code hiện hữu; chưa có module hoặc test suite RCAM. Không diễn giải test pass thành radioactive detection pass.

## Giới hạn

Không có Kaggle/Colab/GPU run mới; không dùng thêm ngân sách, không mở heldout hoặc fit Reader mới. Proposal gốc chứa reference implementation và smoke-test claims của tác giả nguồn; chỉ kiểm tra nào được báo riêng ở đây mới là kiểm tra tái hiện trong đợt cập nhật này. Chưa xác nhận adapter/serialization RCAM hoặc paired Student signal. B0 tiếp tục là baseline mặc định.
