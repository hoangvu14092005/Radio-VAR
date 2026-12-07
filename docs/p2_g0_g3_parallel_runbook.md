# P2 · Hướng dẫn chạy song song cho hai người

**Phiên bản 1.0 · Phạm vi G0–G3 · Chưa khởi chạy.** A phụ trách dữ liệu P2 và F3. B phụ trách đối chứng BitMark. Cả hai chốt một sổ mẫu chung gồm 24 cặp prompt/seed, chạy trên Colab Free GPU sau khi tái chấm P2 khớp, rồi gộp kết quả để báo cáo G3. G3 chỉ đưa ra kết luận chẩn đoán. G4, P3, fit Bridge và train M1/M2 cần quyết định riêng.

## 1. Ai làm gì và khi nào

| Mốc | A · Radio-VAR/F3 | B · BitMark | Mốc bàn giao |
|---|---|---|---|
| D1–D2 dự kiến · chuẩn bị song song | G0 kiểm kho P2. G1a tái chấm lịch sử, G1b chuẩn bị/chạy so chéo 4×4. | Ghim fork, chuẩn bị notebook, adapter crop/re-encode và bảng điểm. Cùng A rà 24 cặp prompt/seed mới. | A công bố `G1a=PASS` bằng biên nhận. A và B xác nhận cùng phiên bản ledger và cấu hình biến đổi. |
| D3–D4 dự kiến · G2 khi có GPU | Chạy thử tích hợp F3, rồi sinh và đo clean/A/B trên 24 nhóm. | Chạy thử hai cặp đầu, rồi hoàn tất BitMark bật/tắt trên đúng 24 nhóm. | Mỗi người sao lưu biên nhận, số nhóm thực chạy và bảng kết quả. Hai nhánh có thể hoàn thành ở các thời điểm khác nhau. |
| G3 · khi có kết quả hai nhánh hoặc hết tài nguyên | Tổng hợp tái chấm, chấm chéo nếu có, và điểm mất tín hiệu của F3. | Đối chiếu 24 ID, biến đổi và thiết lập thực tế, bổ sung kết quả đối chứng. | Cùng chốt một báo cáo và hướng kiểm chứng tiếp theo hoặc `INCONCLUSIVE`. Dừng ở đây. |

Ngày tính từ lúc có đầu vào và ngân sách được chốt. G0–G1 dự trù tối đa **60 phút GPU cấp**. G2–G3 dự trù **120 phút GPU cấp cộng dồn**, mặc định 60 phút mỗi người, gồm tải môi trường và sao lưu. Hai phiên một giờ chạy cùng lúc vẫn dùng hai GPU-giờ. Đo tốc độ từ các nhóm thử tích hợp và để đủ thời gian lưu trước khi hết hạn. Nếu chỉ được cấp một phiên, ưu tiên F3 rồi tiếp tục BitMark vào phiên hợp lệ tiếp theo. Dùng Colab Free, 0 đồng, tính toán trên CUDA.

## 2. A làm G0–G1, B chuẩn bị BitMark

### A · Xác minh có thể tái lập P2

1. Dùng bản sao của ZIP hoàn chỉnh trong kho riêng. Kiểm SHA-256/CRC, đủ **632 file đặc trưng**, đủ 232 nhóm theo vai trò **32 chuẩn hóa / 100 hiệu chuẩn / 100 đánh giá**. Giữ một bản tham chiếu chỉ đọc gồm hai bảng CSV, config, ledger và quyết định cũ. Chấm trong thư mục staging riêng vì scorer ghi đè các tệp kết quả tại đường dẫn đầu ra.
2. Chạy scorer P2 đã ghim trên CUDA float64 với config gốc, **không sinh ảnh, không tải model sinh ảnh, không re-encode**. Ghép kết quả theo cấu hình, trọng số và biến đổi. Kiểm **48 dòng phát hiện và 48 dòng cân bằng**, số đếm, quyết định `NO_WINNER` và cờ cổng. Dung sai các trường số lấy theo kế hoạch chính và phải được khóa trước khi so.
3. Xuất `parity_summary.md` với hash đầu vào, phiên bản scorer, tổng số hàng khớp, sai khác lớn nhất, `PASS` hoặc lý do `BLOCKED`. Sau phần tái chấm lịch sử, bổ sung chế độ so chéo `4 cách nhúng × 4 cách đọc × 6 điều kiện = 96 dòng`. `--configs` trong scorer hiện tại chỉ lọc cấu hình. Dùng lại loader và quy tắc tính điểm khi đưa `encoder_cfg` và `reader_cfg` thành hai tham số riêng. Kết quả chấm chéo là dữ liệu thăm dò cho G3. Nếu chưa xong, ghi chính xác số ô đã có và tránh dùng để xếp hạng.

### B · Sẵn sàng chạy đối chứng

1. Chuẩn bị notebook Colab riêng và [worker BitMark](../scripts/bitmark_worker.py) theo revision `dd21db3`. Ghim checkpoint, môi trường và tham số. BitMark dùng `δ=2`, cửa sổ ngữ cảnh 2, `watermark_scales=2` ở revision này ánh xạ toàn bộ scale. Ghi scale thực tế sau khi worker khởi động.
2. Chuẩn bị phép crop dùng chung và xuất điểm z chính chủ cho cả ảnh gốc lẫn ảnh crop, với BitMark bật/tắt. Worker hiện xuất điểm cho ảnh gốc. Phần chạy biến đổi và gom bảng theo nhóm cần bổ sung trước khi sinh pilot.
3. Cùng A chuẩn bị ledger mới, đối chiếu tách khỏi các tập cũ. B chỉ cần ledger pilot và thông tin cấu hình dùng chung. Khóa F3 và ZIP P2 giữ ở phía A trong kho riêng.

### Điều kiện cùng bấm chạy G2

- `G1a=PASS` có biên nhận và hai bảng tái chấm khớp. Nếu `BLOCKED` hoặc chưa có biên nhận, cả hai tiếp tục chuẩn bị và chưa sinh pilot.
- Hai người xác nhận cùng SHA-256 ledger. Mỗi dòng có `group_id`, `prompt` nguyên văn và `seed`, 24 ID duy nhất. Dùng ID và seed nguyên trạng ở cả hai nhánh. Khóa hai chế độ ảnh gốc và crop 10% mỗi mép rồi phóng lại như P2. Ghi độ phân giải, quy tắc làm tròn, xử lý RGB và cấu hình resize.
- Chốt giới hạn GPU, phiên hợp lệ, notebook, revision/model/codec, thư mục riêng theo `run_id` và nơi sao lưu. Nếu fork buộc dùng thiết lập khác, ghi cụ thể khác biệt trước khi diễn giải đối chứng. Chỉ một người ghi vào mỗi thư mục kết quả.

## 3. Hai nhánh chạy đồng thời ở G2

| | A · F3 | B · BitMark |
|---|---|---|
| Câu hỏi | Tín hiệu theo khóa xuất hiện ở đâu, rồi yếu đi ở bước nào? | Pipeline có nhận ra watermark đã công bố trong điều kiện ảnh tương ứng không? |
| Kiểm tra nhanh | Hai prompt ngoài ledger, mỗi prompt chạy tắt hook và bật hook với κ=0. So bit/RGB và số lần cập nhật model bằng 0. | Hai cặp bật/tắt đầu ledger, kiểm đúng scale, detector, gốc và crop. Chỉ tính hai cặp vào pilot nếu config sau đó giữ nguyên. |
| Việc chính | 24 nhóm × (1 clean + 1 nhúng khóa A + 1 nhúng khóa B) = **72 ảnh, 144 re-encode**. Tính cả kiểm tra nhanh là 76 lượt sinh. | 24 nhóm × (BitMark tắt + bật) = **48 ảnh, 96 re-encode**, gồm hai cặp kiểm tra nhanh được tái dùng. |
| Đo gì | Logits trước/sau lọc → bit đã lấy mẫu → RGB 8-bit mã hóa lại → crop mã hóa lại. Dùng chung chuẩn sạch cho ba mốc hard. Báo điểm nhúng trừ sạch và lợi thế đọc đúng khóa so với đổi khóa. | Điểm z bật/tắt ghép cặp và AUROC so với ảnh sạch, riêng cho ảnh gốc/crop. Dùng ảnh sạch do chính nhánh BitMark sinh. |
| Bàn giao | `f3_trace_summary.md`, bảng trace riêng tư theo nhóm/khóa/mốc, biên nhận GPU, checkpoint đã xác minh. | `bitmark_control_summary.md`, bảng điểm riêng tư theo nhóm/điều kiện, biên nhận GPU và checkpoint đã xác minh. |

Hai nhánh chia sẻ **prompt, seed và quy tắc ảnh**, mỗi nhánh có đối chứng sạch riêng. Các báo cáo ghi riêng điểm F3 và điểm z BitMark vì hai thang điểm khác nhau. Với 24 nhóm, đây là chẩn đoán cơ chế và tích hợp. Chỉ báo TPR/FPR khi có tập hiệu chuẩn sạch độc lập phù hợp. [Công thức đổi khóa và tiêu chí phân tích ở mục G2 của kế hoạch chính](p2_recovery_implementation_plan.md)

Sau mỗi nhóm hoàn chỉnh, cập nhật tiến độ theo mẫu dưới đây và sao lưu checkpoint có hash. Nếu mất phiên, khôi phục đúng ledger, cấu hình và thư mục của mình. Chỉ bỏ qua nhóm đã kiểm đủ biến thể và điều kiện ảnh. Khi hết ngân sách hoặc chưa có GPU, báo số nhóm thiếu và trạng thái `PAUSED_GPU` hoặc `BLOCKED_BUDGET`.

```text
Người / nhánh | Mốc | Trạng thái | Nhóm hoàn tất / mục tiêu
Lượt sinh và re-encode thực tế | GPU đã dùng | Checkpoint + SHA-256
Sai khác cấu hình / lỗi | Việc còn thiếu | Bước tiếp theo
```

## 4. G3 · Họp ghép kết quả và dừng

1. Đối chiếu ledger/hash, 24 ID, số ảnh, biến đổi, model/codec thực chạy và các nhóm thiếu. Báo riêng phạm vi đầy đủ hoặc một phần của từng nhánh. Khi chấm đối chiếu trên phần giao nhau, ghi số nhóm dùng để so.
2. Đọc F3 theo thứ tự lấy mẫu → RGB–VAE → crop. Nêu mốc đầu tiên có bằng chứng suy giảm trên cùng thang điểm, kèm số nhóm và khoảng bất định. Đọc BitMark như đối chứng tích hợp. Nếu cả hai yếu ngay trên ảnh gốc, rà pipeline trước. Nếu BitMark phân tách được ảnh sạch còn F3 yếu, ưu tiên kiểm cơ chế F3 theo trace. Nếu đối chứng thiếu, báo rõ giới hạn kết luận.
3. Xuất `g3_diagnostic_summary.md` và `route.json`. Ghi trạng thái G1, tiến độ từng người, kết quả F3 gốc/crop và theo khóa, kết quả BitMark gốc/crop, tổng thời gian GPU, bằng chứng ủng hộ và phản chứng, kết luận hoặc `INCONCLUSIVE`. Chọn tối đa một hướng để trình nhóm xem xét. Đưa tổng hợp vào repo, giữ ảnh, điểm từng mẫu, checkpoint và khóa trong kho riêng.

**Mốc kết thúc của nhiệm vụ là báo cáo G3.** Nếu G1a không khớp hoặc thiếu dữ liệu, bàn giao báo cáo chặn tại mốc tương ứng. Việc thay đổi cấu hình, mở G4/P3 hoặc train M1/M2 được xem xét sau khi nhóm đọc kết quả.
