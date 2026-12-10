# Kế hoạch triển khai phục hồi P2

**Phiên bản 1.2 · 07/12/2026 · Kế hoạch tham chiếu G0–G7.** Đợt 08–10/12 đã có kết quả truy dấu, chẩn đoán và G4 development. Hai vòng G4 đều `FAIL_NO_WINNER`. [Trạng thái theo biên nhận](../reports/p2_recovery_20261210.md) · [Kế hoạch hiện hành 10–12/12](plan_20261210.md).

**Phạm vi bàn giao ban đầu dừng ở G3.** [Hướng dẫn chạy song song G0–G3](p2_g0_g3_parallel_runbook.md) mô tả cách chia pilot và gộp kết quả của đợt đó.

**Thứ tự ưu tiên:** kiểm toán và tái chấm dữ liệu P2 đã lưu → truy dấu tín hiệu trên pilot hai khóa → thử một nhánh sửa có căn cứ → xác nhận một ứng viên trên dữ liệu mới. Giữ F3 trọng số đều ở s2+s12 làm mốc với quyết định lịch sử `NO_WINNER`. Chiến dịch kết thúc ở bàn giao G7. Việc mở P3, fit Bridge và huấn luyện M1/M2 thuộc quyết định riêng. RCAM-LW vẫn ở mốc R1 theo [kế hoạch RCAM](rcam_lw_implementation_plan.md).

## 1. Bằng chứng hiện có và thay đổi so với đề xuất 1.0

- P2 hoàn tất **632 lượt sinh và 3.792 lượt mã hóa lại** trên GPU. Cả 48 dòng dưới TPR 50%. Với F3 trọng số đều, ảnh gốc phát hiện 18/100 và báo nhầm 0/100. Crop phát hiện 7/100 và báo nhầm 7/100, AUROC với ảnh sạch là 0,5100. Đây là hiệu năng của chuỗi nhúng lúc sinh và đầu đọc P2. [Báo cáo nghiệm thu](../reports/p2_acceptance_20261207.md)
- Trong lượt rà tài liệu này, ZIP riêng khớp SHA-256 đã ghi, CRC toàn gói đạt, 632 file feature có đủ và **417/417 bản ghi feature từ checkpoint 417 khớp từng byte** với bản cuối. Hai CSV có 48 dòng mỗi bảng. Biên nhận ghi CUDA, 632/632 và 0 bước optimizer. Kiểm toán tệp chưa xác minh lại điểm trên GPU hoặc nội dung tensor từng ảnh.
- Đầu ra ảnh gốc trong P2 đã qua RGB 8-bit và mã hóa lại. Mã sinh chỉ giữ agreement từ bit lấy mẫu cho tập chuẩn hóa. Vì vậy cần phép đo mới để định vị đoạn suy giảm giữa bộ lấy mẫu, codec và crop. [Mã sinh P2](../scripts/p2_generate.py)

| Thành phần đề xuất 1.0 | Đánh giá khả thi và điều chỉnh 1.1 |
|---|---|
| G0 kiểm đầu vào và chạy smoke cho hai worker | Kiểm tệp và tái chấm từ cache trước, không load Infinity/VAE. Chuyển kiểm hook và hai môi trường GPU sang G2. |
| G1 chấm 96 ô và 384 tổ hợp | Cache có đường dẫn để nạp đủ bốn block. Mã hiện tại dùng cùng `cfg` cho ảnh nhúng và đầu đọc, nên cần bổ sung tham số tách hai vai trò. Tái chấm 48 dòng gốc trước, làm factorial ngưỡng trên crop và ảnh gốc trước khi mở rộng. |
| G2 pilot và BitMark song song | Hai người chạy hai worker trong môi trường ghim riêng sau khi cùng khóa đầu vào. Tái dùng cùng prompt/seed cho hai phương pháp. BitMark bắt đầu với 2 cặp rồi mới mở rộng. |
| G3 tự chọn nhánh sửa | Quy tắc tự động chỉ đề xuất nhánh và bằng chứng. Dùng chênh lệch ghép cặp với thang cố định. Tỷ số suy hao rất nhạy khi điểm ở mốc trước gần 0, nên chỉ báo mô tả khi mẫu số đủ ổn định. |
| G4 tối đa hai vòng × 216 ảnh, sáu điều kiện ngay từ đầu | Sàng lọc tối đa hai ứng viên trên ảnh gốc/crop. Chỉ ứng viên dẫn đầu được kiểm lại trên nhóm development mới đủ sáu điều kiện. Nhánh chỉ sửa cách đọc ưu tiên tái dùng cùng ảnh. |
| G5/G6 cổng chất lượng, cỡ mẫu và ngưỡng | Giữ cổng số P2 và tách quyết định có khoảng bất định. Chốt trước mô hình hiệu chuẩn theo khóa, tiêu chí chấm mù và cách xử lý khi chưa đủ bằng chứng. |
| Một CLI và trần 30 GPU-giờ | Mã điều phối mới chưa có. Dùng entrypoint hiện hữu và biên nhận theo chặng trước. Con số 30 giờ của bản 1.0 là phương án dung lượng, chưa phải ngân sách đã duyệt hoặc quota Colab. |
| Lịch D1–D10 và G7 đóng gói | Mốc mới tính từ lúc duyệt, có thời gian chờ riêng. G7 lưu cả kết quả âm, trạng thái gián đoạn và mốc có thể tiếp tục. |

## 2. Lịch và ngân sách theo mốc

Ngày dưới đây là **ngày làm việc tính từ khi chặng tương ứng được duyệt và có đầu vào**. Thời gian chờ Colab, tải model và chờ chấm mù ghi riêng. Vai trò dùng để phân công, có thể do cùng một người đảm nhiệm. Các giới hạn GPU trong bảng là đề xuất cần khóa theo đợt, gồm cả thời gian runtime được cấp dùng cho khởi động, I/O và sao lưu.

| Chặng | Mục tiêu thời gian | Phụ trách | GPU đề xuất và điểm bàn giao |
|---|---|---|---|
| G0–G1 | D1–D2, khoảng 0,5–1,5 ngày công | ML triển khai, QA đối chiếu | Colab Free tối đa **60 phút được cấp GPU** cho đợt đầu. 0 ảnh mới, 0 re-encode. Bàn giao báo cáo tái chấm và lý do mở hoặc dừng G2. |
| G2–G3 | D3–D4 nếu có GPU, khoảng 1–2 ngày công | A chạy F3, B chạy BitMark | Đề xuất **tối đa 2 giờ GPU cộng dồn** cho hai nhánh. Bàn giao một giả thuyết ưu tiên hoặc trạng thái chưa kết luận, ghi rõ nhánh còn thiếu nếu hết trần. |
| G4–G5 | D5–D7 nếu có nhánh rõ, khoảng 1–3 ngày công | ML thử, QA khóa ứng viên | Xin duyệt theo nhánh dựa trên tốc độ đo G2. Cấp trước phần sàng lọc, phần sáu điều kiện chỉ mở khi có ứng viên. Bàn giao tối đa một config và một bộ dữ liệu xác nhận đã đăng ký. |
| G6–G7 | Từ D8 nếu G5 đạt | QA giữ tập đánh giá, ML chạy, Research ký nhận | Ước khoảng **14 giờ worker** cho thiết kế cơ sở. Lịch hoàn thành phụ thuộc số phiên được cấp và chấm mù. Duyệt tổng trần và lịch chia phiên riêng trước khi mở tập. |

Mọi thí nghiệm, chuẩn hóa và tính metric chạy CUDA qua Colab Free, chi phí tiền **0 đồng**. CPU host phục vụ đọc tệp, hash, ledger, lập báo cáo và điều phối. Nếu thiếu GPU hoặc hết hạn phiên, ghi trạng thái và khôi phục từ checkpoint ở phiên hợp lệ tiếp theo. Google công bố tài nguyên và hạn mức Free có thể thay đổi. [Colab FAQ](https://research.google.com/colaboratory/faq.html)

### Phân công hai người làm song song

| Mốc | Người A · Radio-VAR/F3 | Người B · BitMark và QA | Điểm ghép kết quả |
|---|---|---|---|
| G0–G1 · D1–D2 | Kiểm cache, tái chấm và bổ sung chấm chéo 4×4. **0 ảnh mới, 0 re-encode**. Trần đề xuất 60 phút GPU. | Chuẩn bị fork BitMark, kiểm tham số/codec/crop và schema biên nhận. Chuẩn bị ledger 24 prompt/seed chung với A. | G1 phải tái lập được số P2. Khóa ledger, quy ước ảnh và môi trường trước khi chạy pilot. |
| G2–G3 · D3–D4 | Chạy smoke F3 và pilot hai khóa. **76 lượt sinh, 144 re-encode** gồm 4 lượt smoke. Xuất trace theo mốc và khóa. | Chạy BitMark chính chủ trên cùng 24 prompt/seed. **48 lượt sinh, 96 re-encode** nếu hai cặp smoke dùng được trong pilot. Xuất bảng điểm bật/tắt. | Đối chiếu manifest và nhóm theo ID, prompt/seed, biến đổi. G3 dùng hai báo cáo để chọn phép thử tiếp theo. |
| G4–G5 · D5–D7 | Thực hiện một nhánh sửa được chọn ở G3. | Kiểm controls, chất lượng, quy tắc chấm và chuẩn bị tập xác nhận độc lập trong lúc A chạy development. | Khóa một ứng viên, ledger, tiêu chí và ngân sách trước G6. Hai người cùng xác nhận SHA-256 manifest. |
| G6–G7 · Từ D8 | Chạy nửa A của ledger xác nhận. | Chạy nửa B và đối chiếu biên nhận chéo. | Ghép đầu ra rồi chuẩn hóa, hiệu chuẩn và chấm chung một lần. Chỉ công bố kết quả khi đủ hai nửa. |

**Tài nguyên G2.** Hai người có thể chạy cùng lúc khi mỗi người có một phiên GPU Colab Free được cấp và đã qua kiểm tra môi trường. Trần đề xuất **2 giờ GPU cấp cộng dồn**, mặc định 60 phút mỗi người, gồm cả setup và I/O. Hai phiên 60 phút chồng nhau vẫn tính 120 phút GPU. Nếu chỉ có một GPU, ưu tiên F3 rồi dùng phiên hợp lệ tiếp theo cho BitMark. Ghi rõ nếu đối chứng còn thiếu khi bàn giao G3.

**Chia G6 theo cả nhóm.** Mỗi người nhận **16 clean chuẩn hóa, 500 clean hiệu chuẩn, 200 nhóm cặp và 300 clean bổ sung**. Chia cân bằng theo cả bốn khóa và nguồn prompt. Mỗi người sinh **1.216 ảnh, mã hóa lại 7.296 lượt**, khoảng **7 giờ worker/người** nếu giữ tốc độ P2 lịch sử. Tổng vẫn là khoảng 14 giờ worker, thời gian thực phụ thuộc các phiên được cấp. Mỗi nhóm gồm đủ biến thể, cùng một người phụ trách và có `group_id` duy nhất. Trước khi chạy, kiểm một fixture ngoài ledger trên cả hai runtime và đối chiếu commit, dtype, checkpoint, preprocessing và parity; nếu khác profile, xử lý chênh lệch trước khi đưa dữ liệu vào cùng phép chấm.

**Ghép kết quả.** Dùng cùng manifest bất biến và hai thư mục checkpoint riêng. Không có hai worker ghi cùng nhóm. Sau khi ghép, kiểm schema, hash, đủ nhóm, trùng lặp và phân vai. Fit chuẩn hóa từ toàn bộ 32 clean, lấy ngưỡng từ toàn bộ 1.000 clean theo quy tắc G6 và chạy scorer tập trung trên CUDA. Dựa vào kết quả chung để ra quyết định, tránh lấy trung bình hai AUROC hoặc hai ngưỡng. Chuyển file nhạy cảm qua kho riêng được duyệt theo vai trò. Người B dùng ledger chung và detector BitMark, giữ khóa F3 và cache P2 ở phía A trong G0–G3.

## 3. G0 · Xác nhận đầu vào và bảo toàn dữ liệu

1. Dùng bản ZIP riêng có SHA-256 `8088170d257439894f5b18101f0584e45b8b6ccac92d83eb9e6fe1df45fd6577`. Tạo thư mục làm việc và kết quả mới. Đối chiếu manifest sinh `4d87a8cdda802495ec03d1450bd9e787a60e7c85`, chấm `b3aec96a45e80cb96cd4d33ce4cd71ae54b66f34`, hàm băm config, ledger, worker, giao thức và bản CSV gốc. Có thể đọc lại checkpoint 417 để kiểm tính bất biến sau khôi phục.
2. Kiểm 232 ID nhóm tách vai trò 32/100/100, đủ ảnh clean và bốn biến thể cho mỗi nhóm eval. Khi lên CUDA, kiểm 632 tệp, bốn block F1/F2 ở s2/s12 có shape `[6,32]`, thứ tự sáu điều kiện, dtype và giá trị hữu hạn; kiểm agreement `[32]` ở tập norm, bộ khóa 6 × 32 dấu phân biệt, khóa đúng theo cột lịch sử. Giữ khóa và fingerprint nội bộ trong kho riêng.
3. Ghi manifest về device, CUDA/Torch, cấu hình và hash. Dùng lại [runbook Colab P2](../colab/p2/README.md) để chuẩn bị phiên. Với lượt chỉ chấm, cài phụ thuộc đọc tensor/Parquet và xuất báo cáo, không tải checkpoint sinh ảnh. Thiếu file, tensor sai hoặc khác định danh thì trả `BLOCKED_INTEGRITY` và khôi phục đúng nguồn.

**Đầu ra G0:** inventory và receipt kiểm tra. G0 chỉ đạt khi metadata và tensor đã qua đúng phần kiểm tra tương ứng. Kiểm tệp thành công là bằng chứng đầu vào, chưa phải tái chấm thành công.

## 4. G1 · Tái chấm lịch sử rồi mới so chéo

### G1a · Tái chấm đường chéo

Dùng scorer lịch sử `scripts/p2_metrics.py` trên bản staging riêng với đủ bốn cấu hình và giao thức lịch sử. `--configs` lọc cấu hình, hiện chưa tách cột ảnh nhúng với cột đầu đọc. So 48 dòng phát hiện và 48 dòng cân bằng theo khóa `(cfg_id, weighting, transform)`. Yêu cầu ID, số đếm, quyết định `NO_WINNER` và mọi cờ cổng khớp. So các trường số với CSV độ chính xác đầy đủ, dùng dung sai đã khóa, đề xuất sai số tuyệt đối `1e-8` cho metric thường và `1e-6` cho score/ngưỡng nếu khác runtime. Giá trị không xác định phải khớp về trạng thái. Nếu số làm tròn là nguồn duy nhất, báo mức khớp theo độ chính xác nguồn. Sai số đổi kết luận tại cổng là lỗi tái lập. [Scorer P2](../scripts/p2_metrics.py)

### G1b · So chéo cách nhúng và cách đọc

- Tái dùng loader và thống kê P2, thêm cặp ID `encoder_cfg × reader_cfg` trong phân tích riêng. Mỗi hàng dùng biến thể ảnh sinh cố định, mỗi cột chọn block theo Reader. Chấm **16 × 6 = 96 dòng** trọng số đều. Dùng đúng ba tập đã lưu, một khóa đúng và năm khóa sai như lịch sử. Bốn ô đường chéo còn phải khớp G1a.
- Giữ điều kiện crop và ảnh gốc làm phân tích chính. Với mỗi ô và biến đổi, tách chuẩn hóa gốc/theo biến đổi × ngưỡng gốc/theo biến đổi. Ngưỡng lấy từ nhóm calibration sạch dưới cùng chế độ chuẩn hóa với điểm eval. Ảnh gốc chỉ có một điều kiện phân biệt. Nếu xuất ma trận danh nghĩa 384 dòng, đánh dấu các dòng ảnh gốc lặp. Ưu tiên hoàn tất 96 dòng cơ sở trước, xuất factorial trên cả sáu điều kiện khi còn trong ngân sách.
- Báo AUROC với ảnh sạch, với khóa sai và gộp, điểm nhúng trừ sạch ghép cặp, TPR/FPR kèm số đếm và độ tập trung 32 chiều. Trong P2, AUROC gộp = (5 × AUROC khóa sai + AUROC sạch)/6. Đổi đầu đọc có thể đổi thang điểm, nên so chênh nhúng–sạch bằng thang sạch đã khai báo của từng đầu đọc, báo thêm hiệu ứng chuẩn hóa theo độ phân tán sạch nếu cần so trực tiếp. So AUROC và quyết định phát hiện trên cùng nhóm để có chỉ số đối chiếu chung.
- Lấy lại mẫu theo cả cụm prompt/seed, giữ bốn ảnh nhúng, ảnh clean, khóa sai và sáu biến đổi chung cụm. Đăng ký một đối chiếu chính ở crop; các ô còn lại ưu tiên dùng để tìm giả thuyết. Dùng bootstrap theo lô trên CUDA, đề xuất 2.000 lần cho chẩn đoán, tăng nếu kết luận nhạy Monte Carlo. Ghi rõ cận cho detector đã khóa ngưỡng hay đã lấy lại mẫu riêng từ calibration. Tập P2 từng mở để so sánh, vì vậy các kết quả G1 dùng cho development.

**Đầu ra G1:** `parity_summary.md`, ma trận `replay_matrix`, bảng chuẩn hóa/ngưỡng và danh sách giả thuyết. Ưu tiên nhánh Reader nếu cùng ảnh cho AUROC sạch crop tăng và chênh điểm nhúng–sạch có hỗ trợ, đồng thời không giảm rõ trên ảnh gốc. Khi kết quả chéo chưa phân định, giữ F3 cho G2. Dừng khi parity sai hoặc thiếu cache.

## 5. G2 · Truy dấu trên pilot và thử BitMark

### G2a · F3 với hai khóa

Dùng **24 nhóm prompt/seed mới**, mỗi nhóm một clean và hai ảnh nhúng bằng A/B. Hai khóa mới được chốt trước, cùng prompt, seed, model, lịch codec và sampler. Tổng **72 ảnh, 144 re-encode** cho ảnh gốc và crop. Trước pilot, dùng hai prompt ngoài cohort, mỗi prompt so một lượt tắt hook và một lượt bật hook với κ=0. Tổng smoke là 4 lượt sinh và không cần re-encode; so bit và RGB, kiểm RNG stream, thứ tự bit, vị trí hook, kết quả không NaN và actual config. Nếu parity khác mà chưa giải thích được, dừng G2.

| Mốc ghi nhận | Đo và kiểm |
|---|---|
| L0 · Logits | Trước/sau guidance và trước/sau lọc lấy mẫu; log K/P/temperature thực tế, support còn một lớp, max/RMS log-odds, KL có điều kiện trên cùng prefix và điểm mềm. Tiền lọc và hậu lọc báo riêng, ghi các trường hợp support đổi. |
| B1 · Bit cứng trước giải mã | Bit tại s2/s12, order, shape, điểm hard và vector thô từng thành phần. Worker đếm từ 0, s2/s12 là vị trí thứ 3/13. Ghi H×W thực chạy. |
| B2 · RGB 8-bit → VAE | Chuẩn bị đúng kiểu ảnh và encoder FP32 đã ghim. Đối chiếu bit theo kênh/scale khi hình học trùng. Nếu cần tách lượng tử hóa 8-bit, nhánh chẩn đoán thêm encode RGB float từ cùng decoder, chuẩn bị đầu vào tương đương và tính chi phí riêng. |
| B3 · Crop RGB → resize → VAE | Theo đúng phép crop P2. So điểm global và mask trung tâm trên lưới gốc, F2 chỉ dùng cạnh có cả hai đầu trong mask. Ghi N/A nếu mask không đổi hoặc không còn cạnh. Tránh so Hamming trực tiếp giữa hai lưới chưa căn chỉnh. |

Áp cùng bộ chuẩn sạch độc lập đã khóa cho B1–B3, có thể dùng 32 clean norm của P2 khi schema tương thích. Lưu đặc trưng thô và báo chuẩn riêng theo mốc ở bảng phụ. Điểm mềm L0 phục vụ kiểm sampler. Giữ CFG 3, T=1, top-k 900, top-p 0,97, κ=0,25 cho nhánh F3 lịch sử, ghi thêm tham số thực tế sau hook. Cùng seed giúp ghép cặp. Kiểm soát thêm bộ sinh số ngẫu nhiên theo scale vì thay đổi số lần lấy mẫu có thể làm hai nhánh đi khác luồng.

Với điểm ảnh X theo khóa K là `S(X,K)` và ảnh sạch cùng prompt là C, đo:

```text
ΔA = S(A,A) − S(C,A)
ΔB = S(B,B) − S(C,B)
DA = ΔA − [S(A,B) − S(C,B)]
DB = ΔB − [S(B,A) − S(C,A)]
I  = (DA + DB)/2
```

Đăng ký B2 là endpoint thăm dò chính, B1 và B3 phục vụ định vị suy giảm. Báo `ΔA, ΔB, DA, DB, I` và khoảng 95% theo cụm prompt. Gọi tín hiệu có thể truy dấu khi ΔA, ΔB và I có cận dưới dương ở mốc đang xét và hai `D` cùng hướng dương. Một khoảng chứa 0 là chưa kết luận. Hai khóa cho bằng chứng trong panel này. So sự thay đổi giữa các mốc bằng hiệu ghép cặp và khoảng bất định, tránh diễn giải tỷ số giữa hai chuẩn hóa khác nhau.

### G2b · Đối chứng dương BitMark

Dùng [worker BitMark hiện có](../scripts/bitmark_worker.py) với fork đã ghim, cần bổ sung đường điều phối biến đổi và chấm chung giao thức. Thử 2 cặp bật/tắt trước trên prompt pilot. Nếu config giữ nguyên, tính hai cặp này trong **24 cặp, 48 ảnh và 96 re-encode** gốc/crop. Nếu phải thay đổi config, đưa lượt smoke cũ vào sổ chi phí riêng và dự báo lại. Người B có thể chạy song song với F3 sau khi ledger chung đã khóa. Ghim checkpoint/codec/precision và báo khác biệt giữa fork. Ở revision `dd21db3`, `watermark_scales=2` ánh xạ tất cả scale; biên nhận phải ghi lịch thực tế. δ=2 và cửa sổ ngữ cảnh 2 là tham số BitMark. [Mã ghim](https://github.com/sprintml/BitMark/blob/dd21db32dc86ac70526229e678a027cc06f5c296/helper.py#L230-L241)

Báo điểm z theo cặp bật/tắt, AUROC sạch và ảnh gốc/crop. Chỉ báo TPR/FPR khi có calibration sạch riêng phù hợp. Dùng kết quả mạnh ở ảnh gốc, chẳng hạn AUROC sạch ≥0,80 và cận dưới 95% của chênh lệch điểm ghép cặp dương, làm chỉ báo tích hợp cho pilot. Nếu BitMark cũng yếu, rà pipeline và khác biệt thiết lập. Số công bố trong bài dùng giao thức của tác giả, nên chỉ ghi trong cột tham chiếu. [BitMark, Bảng 2 và 11](https://arxiv.org/html/2506.21209v2)

**Đầu ra G2:** receipt preflight, bảng trace theo khóa/mốc, chất lượng ảnh sơ bộ, báo cáo BitMark hoặc ghi chú chưa chạy/không kết luận trên cùng pipeline.

## 6. G3 · Chọn phép thử theo bằng chứng

| Quan sát | Nhánh ưu tiên và phép thử phản chứng |
|---|---|
| Sai mã/khóa, hook no-op sai, hoặc đối chứng BitMark yếu ngay trên ảnh gốc | Rà khóa/sign, bit order, môi trường và pipeline. Nếu BitMark sai khác fork/checkpoint, ghi đó là giới hạn của đối chứng. |
| B1 yếu, L0 đổi điểm mềm nhưng support bị co hoặc không tạo đáp ứng theo khóa | Giữ đầu đọc, kiểm filter/RNG, sau đó thử một thay đổi liều **hoặc** phân scale. |
| B1 có tín hiệu, B2 suy giảm trên cùng thang điểm | Đối chiếu flip theo kênh và chênh theo feature; dùng nhánh RGB float nếu phép đo có thể tách phần quy đổi 8-bit. |
| B2 tốt, B3 suy giảm | Ưu tiên so mask trung tâm với crop thực và một phép resize-only đã khóa. Nếu dùng đầu đọc vùng mới, hiệu chuẩn phép gộp vùng riêng. |
| Cùng ảnh ở G1, đầu đọc khác cải thiện nhất quán | Giữ nguyên ảnh và động tác nhúng, thử đầu đọc đơn giản nhất có thể lý giải. |
| Khóa A/B thiếu đặc hiệu hoặc kết quả chưa phân định | Kiểm null và từng khóa. Chỉ mở một phép chẩn đoán bổ sung nếu nó phân biệt được hai giả thuyết cụ thể; nếu chưa rõ, bàn giao `INCONCLUSIVE`. |

G3 ghi `route.json` gồm bằng chứng ủng hộ, phản chứng, khoảng bất định, yếu tố giữ cố định, dự báo GPU và điều kiện bác bỏ. Ưu tiên sai lệch tích hợp và đặc hiệu khóa trước. Khi số liệu chỉ định được một đoạn suy giảm, mô tả đoạn đó và giới hạn quy kết. Xin duyệt nhánh và tài nguyên theo mốc lớn. Một phép thử chính chỉ đổi một nhóm yếu tố.

## 7. G4 · Thử sửa trên development

**G4a · Sàng lọc:** 24 nhóm mới, ảnh gốc/crop, tối đa hai biến thể từ một nhánh. Nếu đổi lúc sinh, mỗi nhóm gồm một clean và F3 + hai biến thể, mỗi cấu hình hai khóa. Trần là **168 ảnh/336 re-encode**. Nếu chỉ đổi đầu đọc, dùng cùng ảnh; nếu sử dụng biến đổi vùng, ghi số lượt encode cần thêm. Tiêu chí đề xuất trước khi chạy là tăng AUROC sạch crop ít nhất 0,05 so với F3 trong phép so chẩn đoán, Δ và tương tác khóa cùng hướng cải thiện, đồng thời AUROC sạch ảnh gốc không giảm quá 0,03 và chất lượng không vượt ngưỡng cảnh báo đã chốt. Khi đầu đọc đổi thang điểm, so Δ và I theo đơn vị độ phân tán sạch tham chiếu đã khóa; nếu chưa có thang phù hợp, dùng AUROC để so đầu đọc và đọc dấu, CI của Δ/I trong từng đầu đọc. Các mốc này chỉ dùng chọn hướng. Nếu không có cải thiện nhất quán, dừng hoặc xin duyệt một kiểm tra phản chứng riêng.

**G4b · Kiểm lại một ứng viên:** tối đa **64 nhóm mới × (clean + F3 + ứng viên) = 192 ảnh/1.152 re-encode**. Gán trước hai khóa development cân bằng, một khóa nhúng mỗi nhóm cho cả F3 và ứng viên. Dùng tối đa **32 clean norm + 200 clean calibration** độc lập khi giữ phương pháp chuẩn hóa đơn giản, tổng thêm **232 ảnh/1.392 re-encode**. Thu đủ sáu điều kiện và tiêu chí cổng P2 bằng điểm ước lượng, báo CI, so chất lượng ghép và chi phí. Nếu ranh giới TPR/FPR còn sát do 64 nhóm, ghi mức bất định khi duyệt G5. Nếu ứng viên không qua sàng lọc G4b, kết thúc `FAIL_NO_WINNER` hoặc `INCONCLUSIVE` theo bằng chứng. Tập xác nhận tiếp tục được giữ kín.

| Nhánh | Hướng triển khai và điểm dừng |
|---|---|
| Sampler hoặc scale | Giữ F3 khi đọc. Nếu mục tiêu là số scale, ghép tổng KL trên cùng prefix trước lọc trong dung sai đề xuất ±10%, báo KL/bit và RMS theo scale; kiểm support sau lọc riêng. Nếu không ghép được liều, báo kết quả có chênh liều. Nếu mục tiêu là cường độ, giữ scale và chỉ thay κ; kiểm chất lượng như một đối chứng. |
| Codec | Nếu đo được lợi thế rõ ở một thành phần qua B1→B2, giữ embedding và thử một quy tắc đọc có trọng số cho component đó. Hoặc giữ Reader và đổi một cách phân liều theo độ bền đã đo. Chọn một phép thử. |
| Crop | So global với quy tắc đọc vùng cố định, giữ cố định số vùng và cách gộp. Fit lại ngưỡng trên sạch đi qua đúng phép gộp. Dừng khi tín hiệu tăng nhưng báo nhầm hoặc kết quả ảnh gốc xấu đi quá tiêu chí. |
| Reader | Ưu tiên trọng số chéo 32 chiều có sàn phương sai. Co rút covariance là phương án dự phòng khi có tập fit độc lập, kiểm điều kiện số, λ khóa và đánh giá riêng. 32 clean định tâm cho covariance 32 chiều có hạng tối đa 31. Nếu đổi sang detector 128D, cần giao thức riêng; chấm độ cân bằng 32 chiều lịch sử vẫn là mốc đối chiếu. |

## 8. G5 · Khóa ứng viên và điều kiện xác nhận

- Ghi manifest bất biến gồm một ứng viên, 32 chiều carrier và cách tính đóng góp, baseline, cấu hình sinh/chấm, hash checkpoint, feature/scale/dose, transform và noise seed, khóa theo vai trò, nguồn prompt, số lượng, calibration và bất định. Tách nhóm fit, rescreen development và xác nhận. 288 tổ hợp prompt P2 đã dùng 232, nên cần nguồn caption có quyền sử dụng và đủ độc lập; gom theo nguồn ảnh, loại trùng prompt/nội dung/seed.
- Kiểm hồi quy đường chéo, shape/order/sign, strict `>` có ties, ranh giới cổng, crop/noise fixture, khôi phục idempotent và dừng đúng trần. Nếu có adapter mới, kiểm fixture clean, no-op và khóa đổi chéo. File chấm và kiểm thử phải chạy qua entrypoint thực tế trên CUDA.
- Chốt biên chất lượng trước G6. Đề xuất điểm CLIP cosine nhúng trừ sạch với cận dưới một phía 95% ≥−0,01. Ấn định trước tập chấm mù, đề xuất 100 cặp cân bằng theo khóa, thứ tự ẩn nhãn, rubric lỗi nghiêm trọng và cách xử lý bất đồng. Với chênh lệch tỷ lệ lỗi nghiêm trọng, dùng cận trên một phía 95% ≤+5 điểm phần trăm; khoảng phải xử lý được trường hợp không có cặp bất đồng. Ví dụ dùng cận nhị thức bảo thủ cho xác suất lỗi chỉ ở ảnh nhúng trừ xác suất lỗi chỉ ở ảnh sạch với mức 97,5% cho mỗi cận. Ghi tên vai trò chấm, ưu tiên hai người đánh giá. Mọi ảnh phải đọc được, ảnh lỗi tính vào receipt, không loại hậu nghiệm để cải thiện điểm.
- Xác định trước chính sách cổng và forecasts GPU/disk cho cả G6. Sau khóa, chỉ xem số đã hoàn thành và trạng thái kỹ thuật. Nếu ngân sách không đủ hoặc nguồn prompt chưa đủ, dừng ở G5. Hiệu chỉnh sau khi mở điểm xác nhận cần một lượt xác nhận độc lập khác.

## 9. G6 · Xác nhận độc lập

| Tập mới | Số lượng | Cách dùng |
|---|---:|---|
| Chuẩn hóa | 32 clean | Fit chuẩn hóa đơn giản đã khóa. Nếu yêu cầu fit phức tạp hơn, dự toán mới trước khi mở G6. |
| Hiệu chuẩn | 1.000 clean | Gán 250 nhóm cho mỗi khóa trong bốn khóa mới, role riêng, đặt một ngưỡng theo khóa và biến đổi. |
| Đánh giá cặp | 400 × 2 = 800 ảnh | 100 nhóm mỗi khóa. Mỗi nhóm có một clean và một nhúng, áp sáu biến đổi. |
| Đánh giá sạch thêm | 600 clean | Cộng với 400 clean ghép cặp thành 1.000 nhóm sạch đánh giá, 250 nhóm mỗi khóa. |

Tổng **2.432 ảnh, 14.592 re-encode**. Chấm đúng năm khóa sai đã khóa quy tắc lấy mẫu trên mỗi ảnh nhúng. AUROC gộp giữ tỷ trọng 1:5 giữa 400 sạch ghép và 2.000 score khóa sai; 600 ảnh sạch thêm phục vụ FPR chính và AUROC sạch phụ nếu đã đăng ký. Giữ nhóm prompt/seed là đơn vị thống kê. Báo AUROC mỗi khóa và trung bình theo khóa cạnh AUROC gộp vì nền điểm có thể khác giữa các khóa. Bốn khóa để kiểm lặp, chưa đủ suy rộng sang toàn bộ không gian khóa. Với 400 nhóm độc lập và TPR gần 50%, biên sai số tổng xấp xỉ ±5 điểm phần trăm; với 100 nhóm mỗi khóa, biên gần ±10 điểm. Vì vậy điểm TPR vừa chạm 50% thường chưa qua cổng cận dưới. Chấm mù 100 cặp với hai người tương đương 400 lượt chấm ảnh; phân bổ thời gian sau khi đo tốc độ theo rubric trên development.

### Ngưỡng và hai mức quyết định

- **Ngưỡng mới** dùng `k = ceil((n+1)(1−α))`, phát hiện khi `score > score_sạch_(k)`. Nếu k>n, quy tắc không cho ngưỡng hữu hạn ở mức α đã chọn. Với α=1% và 250 sạch mỗi khóa, k=249, xác suất biên tối đa 2/251≈0,80% nếu điểm sạch hiệu chuẩn và điểm sạch mới hoán đổi được trong cùng khóa. Nếu cấu hình dự phòng dùng 1.000 clean gộp, k=991 và cần nêu giả định của hỗn hợp khóa. Lịch sử k=99/100 giữ riêng khi tái chấm G1. Ngưỡng theo biến đổi là chế độ biết điều kiện; báo thêm chuẩn hóa/ngưỡng cố định từ ảnh gốc để thấy rủi ro khi điều kiện ảnh chưa biết. [Quy tắc thứ hạng](https://arxiv.org/abs/2107.07511)
- **`P2_GATE`** dùng điểm ước lượng với ngưỡng đã đăng ký cho lượt mới. Mỗi biến đổi phải đạt cả ba AUROC ≥0,80; TPR ≥50% và giảm tối đa 20 điểm phần trăm so với ảnh gốc; FPR ≤5%; độ dịch 32 chiều trung bình dương, tỷ trọng hai chiều mạnh nhất ≤20% và chiều yếu nhất ≥−0,25 lần trung bình. Giữ vector tham chiếu 32 chiều và công thức P2, không thay quy ước chiều sau khi xem kết quả.
- **`RELEASE_READY`** đề xuất yêu cầu thêm chất lượng, tái lập và bằng chứng khoảng bất định. Cận dưới một phía 95% của TPR phải ≥50%, AUROC sạch ≥0,80; cận trên FPR ≤5% ở từng điều kiện. Điều kiện giảm TPR và cổng AUROC khóa sai/gộp vẫn dùng điểm ước lượng P2, báo CI phụ. Báo CI có điều kiện trên ngưỡng đã khóa rồi, dùng bootstrap theo cụm phân tầng khóa cho AUROC và hiệu ghép. Với FPR/TPR phân tầng khóa có xác suất khác nhau, có thể lấy tổng có trọng số của cận Clopper–Pearson theo khóa với hiệu chỉnh trong panel khóa. Không áp một khoảng nhị thức gộp cho bốn tầng nếu giả định đồng nhất không hợp lý. Các cận riêng theo điều kiện không phải dải đồng thời 95%. [NIST, khoảng nhị thức](https://itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm)

**Đầu ra G6:** hai bảng nghiệm thu tương thích P2, báo cáo chất lượng, kết quả từng khóa, fixed/matched, khoảng bất định, số đếm và receipt thời gian. Nếu điểm qua nhưng CI chưa đủ, ghi `INCONCLUSIVE`. Nếu còn chấm mù, ghi `PENDING_REVIEW`. Bất kỳ yêu cầu thay đổi ngưỡng sau khi xem kết quả đều được xử lý như một lượt nghiên cứu mới.

## 10. Triển khai vào repo và khôi phục sau ngắt

| Có thể tái dùng | Phần cần bổ sung theo chặng |
|---|---|
| `configs/p2_word.json`, `scripts/p2_metrics.py` | G0–G1: adapter đọc chéo biến thể sinh và feature, factorial cùng chuẩn, bootstrap theo nhóm. Giữ entrypoint lịch sử để kiểm hồi quy. |
| `scripts/p2_generate.py`, `scripts/colab_p2.py`, [Colab handoff](../colab/p2/README.md) | G2: ledger prompt/key mới, thu dấu trung gian theo nhóm, smoke `κ=0`; hiện worker P2 chốt cohort và thiếu trace trên eval. |
| `scripts/bitmark_worker.py`, [upstream audit](upstream_audit.md) | G2: bộ điều phối bật/tắt, crop/resize đồng nhất, ghi parity và đời môi trường. Worker hiện xuất điểm trên ảnh gốc đã lưu. |
| `src/kmbc`, giao thức V3 | G4–G6: cài đúng nhánh đã duyệt, quality và thống kê/ngưỡng mới. Mở rộng package hiện hữu nếu có phần dùng chung. |

Triển khai trước theo các worker riêng. Lệnh điều phối một lần chỉ nên bổ sung khi đã kiểm được luồng trạng thái, resume và giới hạn. Có thể tự động hóa bước trong cùng ngân sách đã duyệt. Chuyển G2, G4 và G6 theo bằng chứng và phạm vi ngân sách. Dùng định danh gồm run/stage/group/config/transform/revision và định danh khóa riêng. Ghi tệp tạm trên volume cùng đích, hash rồi thay thế file; ghi biên nhận cuối khi nhóm hoàn chỉnh. Nếu đích đồng bộ ngoài runtime, kiểm lại hash sau sao chép. Khi resume, đọc receipt, bỏ qua nhóm đã xác minh và khôi phục nhóm thiếu đúng seed. Đưa score final và dữ liệu riêng ra sau cổng hoàn thành đã định.

Trạng thái cần dùng: `READY_FOR_REVIEW` ở điểm bàn giao trung gian, `PAUSED_GPU` khi chờ phiên, `BLOCKED_INTEGRITY` khi có dữ liệu sai, `BLOCKED_BUDGET` khi dự báo vượt trần, `FAIL_NO_WINNER`, `INCONCLUSIVE`, `PENDING_REVIEW` hoặc `PASS` ở kết thúc. Retry lỗi I/O/đứt phiên với cùng manifest theo số lần đã khóa, tối đa hai lần theo đề xuất. OOM chỉ giảm batch khi chứng minh không đổi kết quả hoặc dùng phương án đã đăng ký. Mỗi receipt có nguyên nhân, hash, các nhóm đã xong/thiếu, GPU đã dùng và bước tiếp theo có thể thực hiện.

## 11. Dự toán chi tiết và rủi ro

| Công việc | Lượt sinh | Re-encode cơ bản | Ghi chú |
|---|---:|---:|---|
| G0–G1 | 0 | 0 | Chấm GPU từ cache. Đo thời gian nạp, scoring và bootstrap trước khi mở toàn ma trận. |
| G2 smoke F3 | 4 | 0 | Hai nhóm ngoài pilot để đối chiếu no-op. |
| G2 pilot F3 | 72 | 144 | Gốc/crop. |
| G2 BitMark | 48 | 96 | Tính hai cặp smoke trong 24 cặp nếu giữ config. |
| G4a sàng lọc nhúng | 168 | 336 | Trần cho hai biến thể + F3, hai khóa và clean chung. |
| G4b eval | 192 | 1.152 | Một ứng viên + F3 và clean theo nhóm. |
| G4b norm/cal | 232 | 1.392 | Chuẩn hóa đơn giản và calibration development. |
| G6 cơ sở | 2.432 | 14.592 | Thêm khi G5 đạt và ngân sách được duyệt. |
| Tổng nếu mở đủ các phần trên | **3.148** | **17.712** | Chưa gồm nhánh phụ float, resize-only hoặc smoke bị hủy, setup, quality và I/O. |

P2 lịch sử hoàn tất 215 lượt sau resume trong 74 phút (~20,7 giây/lượt với sáu điều kiện). Theo cùng tốc độ, 2.432 ảnh G6 ≈13,95 giờ worker; tổng 3.148 lượt ≈18,1 giờ worker. Đây là phép quy đổi, vì BitMark, trace, thống kê và số re-encode giữa các chặng khác nhau. Sau vài nhóm đầu đo median và p90 theo loại việc, cộng chi phí load theo phiên, I/O, quality và dung lượng thực. Đặt ngưỡng dừng sớm đủ thời gian lưu và kiểm checkpoint. Mọi phép đo phát sinh hiển thị riêng và trừ vào ngân sách chặng.

| Rủi ro | Phản ứng |
|---|---|
| Không đủ GPU Free hoặc phát sinh OOM | Ghi receipt, sao lưu và tạm dừng; cân nhắc chia nhóm nhỏ có kiểm parity. Dùng ETA từ tốc độ quan sát và ghi thời gian chờ riêng. |
| Phép so có leakage hoặc chọn điểm đẹp từ nhiều ô | Khóa đối chiếu chính, namespace tách role, giữ tập cuối đến khi khóa ứng viên. Bất đồng trên development được báo, không chuyển tập đã mở thành holdout. |
| Đọc nhiều vùng làm tăng báo nhầm | Fit ngưỡng từ sạch qua đúng số vùng/phép gộp. Báo fixed/matched và vùng FPR thấp. |
| Biên CI hoặc chấm mù chưa đủ | Dùng trạng thái chưa kết luận/chờ duyệt. Việc tăng cỡ mẫu phải được đăng ký trước khi mở điểm final theo một thiết kế tuần tự hoặc cohort độc lập. |
| ZIP, biến thể hoặc khóa sai | So manifest/checksum và ID, khóa/hướng detector/ảnh/logits/tensor/candidate state riêng tư giữ ngoài Git. Chỉ công khai protocol, mã và tổng hợp đã rà dữ liệu nhạy cảm. |

## 12. G7 · Bàn giao và nguồn

Gói bàn giao dưới `reports/` dùng các báo cáo tổng hợp phù hợp. Giữ cache chi tiết, khóa và checkpoint trong kho riêng. Biên nhận cuối ghi manifest và trạng thái, số nhóm/lượt dự kiến và thực hiện, các đoạn có bằng chứng suy giảm và phản chứng, kết quả detector/quality/GPU, nhánh đã thử, lý do chọn hoặc dừng. Chỉ kèm một config ứng viên nếu đã có cổng đủ bằng chứng. `PASS` cho phép xem xét P3 riêng. Một kết quả âm có biên nhận đầy đủ vẫn hoàn tất mục tiêu chẩn đoán của lượt chạy.

**Nguồn nội bộ**

- Radio-VAR_P2_Recovery_Implementation_Plan.md bản người dùng cung cấp, v1.0, SHA-256 `7bafb68063bf8f1492acf77a97c897eaa3bf592ab7855e801511b466bd00ea73`. Bản v1.1 giữ các chặng G0–G7 và nhóm cổng chất lượng, hiệu chỉnh thứ tự, chi phí, phân quyền và cách kiểm chứng.
- [Biên bản nghiệm thu P2](../reports/p2_acceptance_20261207.md), [đề xuất Word v1.1](../reports/Radio-VAR_De-xuat-chan-doan-sau-P2_v1.1.docx), tài liệu người dùng cung cấp *Radio-VAR P2 – Phân tích nguyên nhân gốc rễ*, 07/12/2026.
- [Cổng P2 lịch sử](p2_evaluation_protocol.md), [cấu hình P2](../configs/p2_word.json), [khôi phục P2 lịch sử](../colab/p2/README.md), [giao thức thực nghiệm](experimental_protocol.md).
