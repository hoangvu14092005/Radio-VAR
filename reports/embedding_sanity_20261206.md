# Sanity nhúng F1 scale 2 và gradient — phân tích cấu hình

**Tài liệu 1.5.0 · 06/12/2026 · CUDA-v2 COMPLETE, numerical PASS, chưa duyệt cấu hình/train.**

## Kết luận từ lượt chạy mới

**Đã chạy đủ trên Colab T4: 8 clean normalization, 8 nhóm evaluation × 2 dose = 16 cặp. Không có CPU numerical fallback, optimizer step, M1/M2 hoặc R2.** Phép tính và gradient đạt; tín hiệu theo key sau RGB còn yếu và ảnh thay đổi lớn. Giữ nguyên baseline, chưa chốt F1 s2 làm cấu hình train. [Số liệu công khai và provenance](metrics/embedding_sanity_20261206.json).

| Chỉ số trên cùng 8 prompt/seed | Kappa 0,25 | Kappa 0,5 |
|---|---:|---:|
| Soft expectation tăng trước filter | 8/8; trung bình +0,35232 | 8/8; +0,69937 |
| Hard feature trước RGB tăng | 8/8; trung bình +0,39038 | 8/8; +0,78647 |
| Feature sau PNG → VAE tăng | **6/8; trung bình +0,13004** | **5/8; trung bình −0,05629** |
| Median shift hậu RGB | +0,06810 | +0,30160 |
| Min / max shift hậu RGB | −0,70570 / +1,01143 | −1,34732 / +0,69999 |
| Key đúng có shift vượt cả 5 key sai | **1/8 nhóm** | **1/8 nhóm** |
| Shift trung bình của 5 key sai | +0,05342 | −0,05136 |
| Pixel MAE trên thang 0–255 | 25,1930 | 26,5067 |
| Pixel PSNR | 16,0600 dB | 15,6948 dB |
| Số cặp MAE>15 / PSNR<25 dB | 7/8 / 8/8 | 7/8 / 8/8 |
| Thời gian generation trung bình, theo timer runtime | 11,4325 giây | 11,4274 giây |

Score là phép chiếu feature đã chuẩn hóa, không phải xác suất hoặc tỷ lệ bit đọc đúng. Mức 0,25 đạt đúng mốc **exploratory ≥6/8** đã khai báo; nhãn worker `EXPLORATORY_SIGNAL` không có nghĩa detector đã đáng tin hoặc quality đạt. Mức 0,5 có median dương nhưng mean âm vì những group giảm mạnh; phải báo cả hai, không chọn chỉ số đẹp hơn. Hai dose dùng cùng 8 group, không coi là 16 group độc lập.

### Phát hiện bất thường và ý nghĩa

1. **Gradient hướng đúng trước RGB, nhưng không bảo đảm tín hiệu sau RGB.** Hard pre-RGB tăng ở cả 8/8 group mỗi dose; sau round-trip có 2/8 và 3/8 group đổi sang shift không dương. Đây là bằng chứng quan sát về khoảng cách trace/codec round-trip; chưa tách được nguyên nhân nhân quả giữa VAE, lượng tử hóa PNG và đường AR. Soft expectation đang có điều kiện trên prefix ở scale 2, không phải expectation của toàn rollout.
2. **Tăng dose không tăng hiệu quả cuối.** Trung bình pre-RGB gần gấp đôi khi tăng kappa, nhưng hậu RGB chuyển từ +0,13004 sang −0,05629. Không tự tăng kappa hoặc chọn lại key. 8 group và một key đúng chưa đủ đánh giá độ ổn định qua key/prompt.
3. **Chưa có bằng chứng specificity mạnh.** Cả hai dose chỉ 1/8 group có true-key shift vượt mọi wrong-key shift. Khoảng cách trung bình true shift trừ wrong-key lớn nhất là −0,85640 và −0,84303. Đây là mô tả trên nhóm nhỏ, không phải kiểm định chấp nhận/bác bỏ watermark, TPR/FPR hoặc clean rejection đã calibrate.
4. **Pixel distortion vượt watch flags rõ rệt.** Mọi cặp đều PSNR<25 dB; 7/8 mỗi dose có MAE>15. Thay bit ở scale sớm có thể làm đường sinh ảnh phía sau khác nhiều. Chưa đo CLIP/LPIPS hoặc review ngữ nghĩa nên chỉ kết luận ảnh khác lớn theo pixel, không khẳng định ảnh xấu về ngữ nghĩa.
5. **Gradient không bị đứt tại logits/head trong phạm vi đã thử.** Gradient L2 qua 16 records nằm 0,30886–0,39332; không stationary. Khoảng 37,17% xác suất sau filter nằm sát 0/1; đây là mô tả support/saturation, không chứng minh riêng top-p gây lỗi. Không đổi filter sau khi nhìn kết quả.
6. **Z-score không làm mọi chiều đóng góp bằng nhau.** Hai chiều có absolute shift lớn nhất chiếm trung bình 20,78% và 18,70%; chỉ 37,89% và 35,94% chiều có signed contribution dương. Đây là diagnostic của một carrier và pilot, chưa là căn cứ fit key thích nghi/whitening bằng eval.

### Gate tính toán và gradient

- CUDA preflight tổng hợp PASS; **12 targeted tests chạy CUDA PASS trong 2,25 giây**, gồm closed-form F1, FP64 gradcheck F0–F3, identity, stationary/saturation/support và regression calibration. Full repo 80 tests là lịch sử CPU trước yêu cầu GPU-only; chưa chạy lại full suite v2 và không gộp hai phạm vi.
- Original sampler so custom kappa0: **0 bit mismatch, 0 RGB mismatch** trên một evaluation prompt/seed; không tuyên bố parity mọi prompt.
- 5 real-logit probes F0/F1/F2/F3/F1-normalized đều finite-difference PASS và Monte Carlo 8192 draws PASS. Sai số đạo hàm tuyệt đối lớn nhất **1,52672e−11**. F2 probe dùng cùng lưới logits scale 2; đây **không** phải chạy thử F2 s12 trên RGB.
- Shadow head FP32 dùng activation thật: B=0 có grad A=0, grad B norm **0,397150** đúng kỳ vọng; B nhỏ khác0 có grad A norm **0,022185**, grad B **0,397036**. Directional finite difference relative error **2,28189e−5** (~0,002282%). Shadow được restore; head thực và parameter version/scalar markers không đổi. Marker không thay hash toàn bộ weights; mọi tham số model đã freeze và worker không optimizer.
- CUDA replay độc lập từ PNG hashes + vectors: **16/16**, max score discrepancy **3,16393e−7**, PASS. Checker dùng FP64 trên GPU; khác precision với điểm worker FP32 được giữ trong tolerance 1e−5.

### Hiệu suất, provenance và lưu trữ

Worker thực thi commit `b095677d7cc872d3f31538f620c9dc73b420e8ec`, kết thúc exit0 khoảng **14:29 ngày 06/12/2026 (Bangkok)**. Tổng worker **720,161 giây (~12 phút)**, trong đó load model **228,328 giây**. Peak allocated **14.046.093.824 bytes (~13,08 GiB)**, reserved **15.453.913.088 bytes (~14,39 GiB)**. Timer generation không bao gồm toàn bộ load, encode lại, lưu file hoặc probes; không dùng 11,43 giây làm thời gian end-to-end mỗi cặp.

GPU được cấp từ khoảng **13:25**, nên allocation đến lúc worker hoàn tất đã khoảng **64 phút**, gồm tải/checkpoints, v1 lỗi/dừng, idle và chuyển backend. Mục tiêu 1 giờ của lượt đầu đã vượt; không trình bày config `max_device_gpu_hours=1` như cơ chế cưỡng chế hoặc số đo thực. Trần người dùng trước đó 4 GPU-giờ/0 đồng vẫn là giới hạn ngoài; không mở thêm GPU hoặc trả phí. Thời điểm kết thúc allocation phải cập nhật sau sao lưu/ngắt runtime.

Đã kiểm lại **8 hash input baseline/ledger/heldout local không đổi** bằng file I/O; không tính score CPU. Checkpoint/source kiểm bởi runtime pinned manifest. Public metrics là bản chép các aggregate đọc từ Colab UI; raw JSON có SHA trong metrics. ZIP private tại `/content/Sanity_GPU_v2_results.private.zip`, **53.789.784 bytes**, SHA-256 `ffd0f3886120ee5083b25d4e701fde38f999322c0ef13867b63bbf0239dbae70`, chứa cả hai lượt trước và source/config thực thi. Đã nhận và xác minh bản sao local, lưu trọn ZIP dưới dạng mã hóa trong Git. Không commit RGB/key/carrier/vectors.

### Đề xuất bước kế tiếp

**Chưa duyệt cấu hình và chưa train M1/M2.** Ưu tiên chốt phân tích round-trip trên chính artifacts này, kiểm chất lượng ngữ nghĩa và định nghĩa lại gate specificity/quality trên development độc lập trước đề xuất pilot mới. Nếu thử cấu hình khác, đăng ký version/ledger/key policy/budget riêng trước chạy, không trộn với 16 cặp hiện tại. F2 s12 hoặc coupled sampling chỉ là hướng tiếp theo để xem xét, chưa tự mở job. RCAM vẫn R1 PASS, dừng trước R2.

**Backend hiện hành: GPU-only v2 theo yêu cầu mới nhất.** Toàn bộ numerical workload phải chạy Colab T4/CUDA, không fallback CPU. Kết quả CPU bên dưới là lịch sử trước yêu cầu mới, không phải kết quả v2. GPU preflight thực tế đã PASS trên Tesla T4, Torch2.11.0+cu130, phần tính toán **0,898694 giây**; đây là toán tổng hợp trên CUDA, chưa là kết quả PNG embedding. [Protocol v2 và phạm vi host I/O](../docs/embedding_sanity_protocol.md).

## Cấu hình nào đáng tin và còn thiếu gì

Phân biệt ba mức: (1) contract/source/checkpoint hợp lệ, (2) phép tính/gradient đúng, (3) tín hiệu hậu RGB và chất lượng có ích. Đạt mức trước không tự đạt mức sau. [Protocol và các họ triển khai](../docs/embedding_sanity_protocol.md) đã ghi các thông số/cutoff trước khi xem pilot.

Baseline Reader A/F0/0–1–2 đã có replay R1 thật; mean/std và threshold được tái hiện. Nhánh mới F1 s2 là candidate riêng, không dùng threshold hoặc normalization F0 để báo detection. Các role cũ, 376 ảnh và Stage A không được lấy làm normalization/eval mới. Kiểm local không thấy exact prompt overlap của 16 prompt mới với 408 metadata cũ; chưa phải kiểm độc lập ngữ nghĩa của corpus.

| Thành phần | Đánh giá hiện tại | Giới hạn |
|---|---|---|
| Upstream/checkpoint baseline | Có revisions/SHA trong manifest, runtime yêu cầu kiểm lại | Đúng nguồn không chứng minh hợp lệ khoa học của mọi tham số |
| T4 FP16/SDPA, VAE FP32 | Alternate profile đã chạy R1 | Không gọi tương đương primary BF16/FlashAttention |
| F1 s2 | Clean retention 0.7115, NRMSE .7844, 32 chiều; hợp lý để chẩn đoán cơ chế trước | Chưa có marked evidence khi chốt cấu hình |
| F2 s12 | Clean robustness .8268; NRMSE5.5633 chủ yếu mean shift trên clean32 | Challenger tiếp theo, không auto thay khi F1 thất bại |
| Kappa .25/.5 | Hai mức log-odds bound nhỏ khai báo trước | Không tối ưu/khẳng định quality budget; không nhầm với delta bias F0 .25 cũ |
| Std từ 8 clean mới | Giữ riêng calibration/eval trong pilot | N nhỏ, phụ thuộc prompt, không đủ threshold low-FPR hoặc covariance estimator |
| Top-k900/top-p.97 | Giữ baseline sampling; top-k clamp2 với hai class | Top-p có thể làm gradient surrogate không dự báo hard response; đo riêng |
| Rank4/margin.5 | Chỉ diagnostic shadow head và loss, không learning rate hoặc training config đã duyệt | Không chọn rank/M1 loss bằng probe này |
| 5 key sai/8 eval groups | Có kiểm specificity sơ bộ, fixed keys per run | Không thành 40 group độc lập; không đủ claim false alarm1% |

## Phương pháp và các lựa chọn

Nhúng chính dùng gradient của expectation F1 theo log-odds từng bit, chuẩn hóa gradient theo max và chặn độ dịch mỗi bit bởi kappa. Không nhân dấu F0 rồi giả định tích kênh cũng dịch đúng dấu. Can thiệp sau CFG/temperature, trước top-p, đúng một scale; prefix sau đó tiếp tục đi qua frozen full-AR Infinity bình thường.

Các hướng còn lại được tách rõ trong [bảng phương án](../docs/embedding_sanity_protocol.md#các-hướng-triển-khai-khả-thi): F0 unary-bias; F2 logit-guidance; coupled intra sampling; spatial Gibbs; hybrid/multi-scale; channel weights/whitening/adaptive key; LoRA training; RGB/latent editing. Chưa benchmark hướng chưa triển khai; bảng nêu kỳ vọng chi phí và rủi ro, không xếp hạng bằng số giả định. LoRA training bị khóa, post-RGB editing không thuộc nhánh V3 mặc định.

Không có gradient chính xác xuyên qua sampling bit cứng hoặc PNG8-bit trong bài này. Dùng finite difference/closed-form cho surrogate differentiable; dùng can thiệp ghép cặp để đo hard response. VAE round-trip là phép đo thực, không straight-through estimator được coi như đạo hàm thật.

## Kết quả CPU local lịch sử trước yêu cầu GPU-only

`python -m pytest`: **80 passed**, 15,78 giây. Trong đó 11 tests mới có oracle F1 closed-form, gradcheck FP64 F0–F3, zero-gain identity, direction/key-specificity, stationary neutral p=.5, finite-difference, gradient lặp lại/saturation/support và rejection invalid contract. Test missing-module đã thất bại trước implementation, sau đó mới xanh.

Một phép kiểm tổng hợp riêng trên CPU Torch2.10.0+cpu, 2 threads, không model Infinity, thời gian đo phần phép tính **0,0711 giây** (không gồm import):

| Feature | Autograd vs finite-difference abs error | Relative error | Soft score tăng với kappa .01 |
|---|---:|---:|---:|
| F0 | 5.901e-12 | 2.359e-9 | +0.018858 |
| F1 | 1.475e-12 | 5.090e-10 | +0.006165 |
| F2 | 1.530e-12 | 6.076e-10 | +0.006142 |
| F3 | 2.055e-12 | 1.947e-9 | +0.008315 |

LoRALinear tổng hợp với B=0: gradient A norm **0**, B norm **0.090411**. Đây là đúng công thức: dL/dA phụ thuộc B. Không coi A=0 lúc khởi tạo là đứt gradient. Phải đo thêm B khác0 để đánh giá đường A; artifact local chỉ có fixture, không thay real-head probe Colab. Không có optimizer step.

## Colab execution

Notebook: [RadioVAR Sanity Embedding Gradient](https://colab.research.google.com/drive/1vPkYzT73eLBbZSD4Kf9tF4oQmGCE7owl). Worker/config gốc ở commit `40a147fa8bdfd1daa27562de6429f9857d357544`; bootstrap pin Torch2.11.0+cu130 và checkpoint/source manifest. Kết quả GPU-v2 đã đọc receipt và ghi ở đầu báo cáo; ô notebook còn lưu traceback lịch sử của cell bootstrap, trong khi v2 chạy bằng Terminal. Không lấy trạng thái cell cũ làm kết luận v2.

Lượt đầu dừng vì lỗi code `UnboundLocalError` của collector `cal` trong `main`, sau khi model load và lưu PNG clean đầu tiên, trước mọi marked/eval pair. Receipt worker ghi elapsed **409,890 giây**, completed_pairs=0, optimizer_steps=0. Giữ nguyên outputs lượt lỗi trong thư mục attempt1, không ghi đè hoặc gọi đó là thất bại của cơ chế nhúng. Sửa tại commit `35bb2dc` bằng khởi tạo collector local và thêm regression test chạy đủ 8 vòng calibration bằng fake runtime; test PASS. Không đổi feature/dose/split/gates sau xem test. Key diagnostic được sinh mỗi execution, không chọn theo hiệu quả (lượt lỗi chưa có eval).

Lượt hai dùng checkpoint đã cache và timeout ngoài **1800 giây** nghiêm hơn cutoff config, để tính cả thời gian GPU đã cấp cho bootstrap/lượt lỗi trong trần 1 giờ. Không tải lại hoặc khởi động GPU thứ hai. Không có trainer/optimizer steps trong cả hai lượt.

Sau khi người dùng yêu cầu không dùng CPU nữa, lượt hai được dừng, exit143, receipt đổi thành `INTERRUPTED_USER_REQUEST_GPU_ONLY`. Có **5 normalization PNG**, completed_pairs=0; không tính chúng là kết quả GPU-v2. V2 tại commit `b095677` thêm T5 forward GPU với storage offload, CUDA trace capture/feature extraction/metrics/probes và boundary tắt autocast bên trong guidance. Giữ nguyên F1 s2/dose/prompt roles, không chọn key dựa trên eval. V2 không có CPU numerical fallback và khởi chạy với external timeout1500s. Tổng allocation phải tính cả thời gian tải/idle/lượt lỗi/chuyển backend, khác tổng worker elapsed.

## Những điều không được suy ra

Không có quyền train M1/M2 từ numerical PASS. Sanity can thiệp trực tiếp vào logits không chứng minh một LoRA sẽ học và giữ được hiệu ứng đó. Shadow-head probe không xác nhận full Transformer/G3. Pixel MAE/PSNR không thay semantic quality hoặc LPIPS/CLIP. Clean covariance/retention/gradient không chứng minh watermark/radioactivity. RCAM R2 và sáu role dữ liệu mới vẫn chưa hoàn tất.

**Cập nhật 1.5.1** · Đã sao lưu đủ 90 file, bổ sung biểu đồ và thứ tự chuẩn bị M1/M2 trong [tổng hợp dự án](project_status_20261206.md).
