# Giới hạn hiện tại

- CUDA không khả dụng trong phiên làm việc. Inference, codec RGB, bridge và gradient transfer thật, LoRA M1, học lại M2 và chất lượng ảnh còn thiếu bằng chứng chạy thực tế.
- Các cấu hình GPU và pilot là tùy chọn cần xác minh trên môi trường Linux CUDA tương thích. Không có phép đo VRAM, tốc độ GPU hoặc số ảnh sinh thật để suy ra sức chứa phần cứng.
- BitMark detector đã đối chiếu trên bit CPU. Trình sinh baseline gọi API từ fork ghim riêng và cần smoke GPU. Sự tương đương với toàn bộ giao thức công bố cần được xem xét riêng.
- Cycle và post-codec có kiểm tra gradient trước khi tối ưu. Kiểm thử CPU dùng codec giả lập. Cycle Infinity và M2 full FSDP còn cần xác nhận trên CUDA. Huấn luyện chéo kiến trúc nằm ngoài thử nghiệm Infinity mặc định.
- `extract-quality` đọc ảnh bằng Inception, CLIP và LPIPS tùy chọn từ trọng số local. `quality` tổng hợp kết quả. Chạy trên ảnh nghiên cứu cần chuẩn bị cùng nguồn tham chiếu và lưu hash extractor.
- Công cụ kiểm tra trùng prompt chuẩn hóa, group và hash file RGB y hệt. Với corpus thật, group phải được lập từ nguồn/ảnh gốc và gom near-duplicate trước khi lập manifest.
- M2 pilot LoRA chỉ cho phép kết luận trong chính ngân sách LoRA. Cần ít nhất ba seed và nhánh 0% đối chứng ở mỗi mức nhiễm, sau đó mới cân nhắc phép so full fine-tuning theo công bố.
- Key tạo direction cho bộ đọc, giúp đo tính đặc hiệu thực nghiệm. File Reader chứa tham số phát hiện nhạy cảm và nên giữ trong thư mục riêng.
