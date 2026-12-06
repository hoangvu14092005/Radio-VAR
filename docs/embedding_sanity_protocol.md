# Sanity cơ chế nhúng và gradient — GPU protocol v2

**Ngày 06/12/2026 · protocol hiện hành `embedding-sanity-f1-s2-gpu-v2-20261206` · không train M1/M2.**

**Cập nhật theo yêu cầu GPU-only:** v1 là lịch sử. Bản thực thi hiện hành là [`embedding-sanity-f1-s2-gpu-v2-20261206`](../configs/sanity_embedding_gpu_v2.json), dùng `--gpu-only`. Không chạy tiếp numerical tests/inference/probes trên CPU. T5 forward, Transformer, VAE, feature/normalization, Monte Carlo, finite difference, shadow-head gradient và metrics đều trên CUDA. CPU host chỉ tokenization, điều phối, tải/lưu checkpoint, I/O và RAM storage offload. Không có CPU fallback khi thiếu VRAM.

CUDA preflight ở [script riêng](../scripts/gpu_sanity_preflight.py) thay cho việc chạy lại suite CPU sau yêu cầu mới. [CUDA receipt checker](../scripts/check_embedding_sanity_cuda.py) kiểm điểm từ vectors trên GPU. Lịch sử 80 CPU tests trước yêu cầu này không được dùng để nói v2 đã qua full pytest. V2 giữ feature/scale/dose/prompt roles và acceptance; đổi backend được ghi version, không gộp số liệu chưa hoàn tất của v1 vào v2.

V1 attempt1 lỗi collector trước eval; attempt2 dừng theo yêu cầu GPU-only sau 5 normalization images và chưa marked/eval. V2 có worker cutoff1200s, external timeout1500s; một T4 miễn phí đang dùng, không GPU thứ hai. Báo riêng tổng allocation gồm tải/load/idle/lượt lỗi và worker elapsed; không lặp claim tổng allocation≤1h nếu thực tế vượt vì chuyển backend. Chi phí giới hạn0đồng; không mở full research/train hoặc tự nâng profile khi thất bại.

## Phạm vi và tính hợp lệ tham số

Baseline F0/scales 0–1–2, key/carrier/normalization/threshold và split ledger giữ nguyên. RCAM R1 đã PASS replay; R2 chưa chạy. Sanity này là nhánh can thiệp lúc suy luận để kiểm chứng cơ chế mới, không thay loss M1/M2, không fit RCAM và không thay baseline.

| Tham số | Căn cứ / trạng thái |
|---|---|
| Infinity 2B-reg / VAE d32reg / 13 scale | Source và checkpoint được ghim bởi manifests; phải kiểm hash trước chạy |
| Alternate T4, Transformer FP16/SDPA, VAE encoder FP32 | Profile có bằng chứng R1; không tương đương primary BF16/FlashAttention |
| CFG=3, temperature=1, top-k=900, top-p=.97, batch=1 | Giữ cấu hình baseline; với sampler hai class, top-k 900 thực tế bị clamp về 2 |
| F1 s2, cyclic=true, centered=false | Ưu tiên thử cơ chế vì clean retention 0.7115, NRMSE 0.7844, đủ 32 chiều theo producer; chưa xác nhận watermark |
| Z-score từ 8 prompt clean mới | Chỉ dùng pilot này; 8 ảnh không đủ để kết luận calibration thống kê ổn định. Std <1e-6 thì dừng, không chọn chiều khác sau xem test |
| Can thiệp kappa .25/.5 | Giới hạn dịch log-odds mỗi bit, không phải loss margin, learning rate hoặc cường độ LoRA. Hai dose khai báo trước, chưa tối ưu chất lượng |
| Key đúng và 5 key sai | Sinh mới trong runtime, giữ cố định trên 8 group eval; private, không dùng detector baseline key |
| Rank 4 | Chỉ probe gradient shadow output head, không chọn rank cho train |

Nguồn feature comparison là aggregate clean32, thiếu raw/source revision và marked data. Không coi shortlist là winner. Prompt mới có ID/group/seed riêng; kiểm exact prompt overlap với 408 metadata cũ trên local trước khi chạy. Exact disjoint không chứng minh độc lập ngữ nghĩa.

`centered=false` là công thức F1 chưa trừ tích mean từng ảnh; khác với z-score theo từng tọa độ trên tập clean. Không thay hai phép này cho nhau. Carrier diagnostic dùng helper HKDF/projection Reader A hiện có nhưng secret mới; không xuất hoặc sửa secret/carrier của baseline. Key khác có thể có score nền/variance khác nhau: paired shift theo từng key là so sánh chính, không chỉ lấy marked-true mean lớn hơn marked-wrong mean để tuyên bố specificity.

## Các hướng triển khai khả thi

| Hướng | Độ đúng cơ chế / ổn định | Hiệu suất dự kiến và giới hạn | Quyết định trong pilot |
|---|---|---|---|
| Bias log-odds theo dấu F0 | Rõ cho first moment; không bảo đảm F1/F2 đổi đúng dấu | Rất rẻ, sampler factorized giữ nguyên | Đối chứng toán, không thay thế nhúng F1 |
| Gradient của F1 đối với log-odds | Tăng expectation bậc nhất khi gradient khác 0; stationary tại p=.5 đều là hợp lệ | Rẻ trên scale 4×4; filtering/roundoff có thể triệt hoặc đảo gain | Can thiệp chính thực thi |
| Gradient F2 s12 | Có mục tiêu spatial rõ; cùng stationary/saturation risks | Lưới 64×64 lớn hơn; high clean robustness nhưng trace/RGB bias lớn | Probe toán; full RGB pilot sau nếu được giao |
| Coupled channel sampling F1 (Ising/cyclic pairs) | Nhúng vào tương quan trực tiếp, có thể hoạt động khi mean bằng 0 | Cần sampler/phân phối mới, xử lý vòng cyclic và ghép RNG; không có parity tự động với Infinity | Chỉ phân tích, chưa triển khai |
| Coupled spatial F2 / checkerboard Gibbs | Nhắm đúng cạnh lân cận; phụ thuộc mixing/convergence | Nhiều lượt cập nhật, biên lưới và tác động codec cần đánh giá riêng | Chưa triển khai |
| Hybrid/F3/multi-scale | Có thể bổ sung tín hiệu; thêm chiều, covariance, normalization và cách ghép | Tăng số lựa chọn/chi phí và khó định nguyên nhân lỗi | Hoãn đến sau single-feature gate |
| Channel weights, whitening hoặc key thích nghi | Có thể điều hòa nhiễu nhưng làm đổi detector/không gian key | Covariance clean32 rank thấp; adaptive fitting cần split mới; không tạo tín hiệu từ không có | Chưa fit; không nằm trong RCAM 3-score hiện hành |
| LoRA học loss feature | Có gradient surrogate rõ, cần bridge/quality/gradient-transfer thực | Cần training và phép đo full Transformer/AR; không suy từ head-only probe | Cấm train trong lượt này |
| Score-function/REINFORCE cho rollout rời rạc | Có estimator theo phân phối sampling nếu định nghĩa reward/probability đúng | Variance cao, cần nhiều rollout/control variates và budget riêng | Phân tích phương án gradient; không thực thi |
| Gumbel-softmax/straight-through/cycle differentiable | Có đường gradient xấp xỉ xuyên lựa chọn bit/codec | Gradient có bias so với hard sample; cần kiểm finite-difference đúng phạm vi và gradient-transfer độc lập | Không gọi surrogate là đạo hàm thật của PNG; chưa mở nhánh cycle |
| Tối ưu RGB/latent hậu sinh | Có thể tối đa hóa detector trực tiếp | Đổi vị trí nhúng và đường dữ liệu, không chứng minh LoRA/AR embedding | Ngoài nhánh V3 chính; không thực thi |

Không có danh sách hữu hạn cho mọi thuật toán có thể nghĩ ra; bảng bao phủ các họ thiết kế trực tiếp liên quan cấu hình repo. Đánh giá hiệu suất ở hàng chưa chạy là dự kiến, không phải benchmark.

Với coupled F1 cyclic, tích của 32 edge-products trên một vòng luôn bằng +1; không thể coi 32 mục tiêu dấu cạnh tùy ý đều được thỏa tuyệt đối nếu tích dấu bằng -1. Một sampler mới phải xử lý tính tương thích hoặc frustration này. Đây là lý do không thay factorized sampler bằng nhúng tương quan trực tiếp mà bỏ qua contract. Gradient guidance hiện vẫn đổi các xác suất unary có điều kiện; nó không tạo ra phép lấy mẫu joint-coupled mới.

## Công thức can thiệp và gradient

Gọi h=l1-l0, p=sigmoid(h), m=2p-1. Với các bit lấy mẫu độc lập có điều kiện trên prefix, F1 mềm là trung bình m_c*m_(c+1), F2 mềm là trung bình m_(p,c)*m_(q,c) trên cạnh hợp lệ. Đây là expectation có điều kiện, không phải expectation của toàn bộ autoregressive rollout.

Với S=u^T((F1-mu)/sigma), u_c=±1/sqrt(32), đặt g=dS/dh:

```text
delta_h = kappa * g / max(abs(g))     nếu max(abs(g)) > 1e-12
delta_h = 0 và stationary=true        nếu gradient quá nhỏ
l0_new = l0 - delta_h/2
l1_new = l1 + delta_h/2
```

Can thiệp một lần ở scale 2, sau CFG/temperature và trước top-p. Với kappa=0 giữ tensor/dtype/RNG gốc hoàn toàn. Top-p là phép thay support rời rạc; gradient ở đây không được tuyên bố đi qua quyết định filter hoặc hard sample/RGB. Đo expectation trước/sau filter riêng. Hard RGB score đo bằng PNG 8-bit rồi encode đúng VAE; không giả gradient xuyên qua hard sampling/PNG.

Loss probe `softplus(.5-S)`; không optimizer hoặc parameter update. Shadow head dùng activations thực từ model, CFG cond/uncond thực và LoRALinear FP32 copy. B=0 thì grad A=0 là đúng theo deltaW=BA; kiểm B gradient khác 0 và thêm B nhỏ khác 0 để kiểm cả A/B. Restore shadow, so head thực trước/sau; không giữ checkpoint học được. Probe này không bao phủ full Transformer backprop hoặc G3.

## Thứ tự và acceptance trước khi chạy

1. CUDA: closed-form F1 gradient, gradcheck FP64 cho F0–F3, finite difference, zero-kappa identity, ascent/key-specificity, contract rejection, stationary case. Tests dùng fixture tổng hợp và ghi đúng nhãn; CPU results chỉ là lịch sử v1.
2. Colab: kiểm GPU/runtime/checkpoint/source pins. Tạo 8 clean normalization và 8 eval prompts khác, không mở heldout baseline. Một T4 miễn phí; v2 worker cutoff 1200 giây, external timeout 1500 giây. Mốc ≤1 giờ tổng allocation của v1 không được dùng làm số đo v2; phải ghi allocation thực gồm cả các lượt trước và chuyển backend, trong ngân sách người dùng tối đa 4 GPU-giờ/0 đồng. Không bật trả phí hoặc tự đổi GPU/profile.
3. Eval đầu tiên: original sampler so với custom sampler kappa0, yêu cầu 0 mismatch bit và RGB. Không đạt thì dừng trước dose.
4. Trên logits thật: finite difference (abs≤1e-8 hoặc relative≤1e-4), Monte Carlo 8192 samples (sai số≤6 SE+1e-6), probe FP32 shadow LoRA head (finite, kỳ vọng grad A ban đầu đúng, B khác 0, finite-difference relative<.05). Phạm vi này không phải full G3.
5. Tạo paired base/dose .25/.5 trên cùng 8 prompt/seed. Ghi score đúng/sai key, shift pre-/post-RGB, dấu từng chiều/top2 absolute shift, generation time/peak VRAM và pixel MAE/PSNR. Coi ≥6/8 post-RGB shift dương ở một dose là exploratory signal, không phải hypothesis test hoặc cấu hình cuối. Báo cả hai dose/kết quả thất bại, không chọn rồi giấu nhánh còn lại.
6. Pixel MAE>15 hoặc PSNR<25dB chỉ là watch flags; không thay CLIP/LPIPS/semantic-quality/visual review. Không có tập threshold độc lập nên không báo TPR/FPR ở alpha1%. 8 group ×5 key sai vẫn là 8 group, không phải 40 ảnh độc lập.
7. Receipt riêng từng gate và partial results khi lỗi/timeout. Kết luận numerical PASS khác embedding exploratory signal. Dừng và báo người dùng; chỉ xác nhận chính thức sau này mới được xem xét M1/M2 training.

Một dose đồng thời làm mean soft score tăng nhưng hard-RGB shift không tăng là một kết quả cần báo, không tự tăng kappa hoặc chọn key khác cho đến khi xanh. Nếu quality watch vượt ngưỡng, vẫn ghi toàn bộ số liệu và đánh dấu chưa đủ quality gate. Các điều kiện calibration ổn định/semantic-quality/full G3 chưa được thử không được gộp vào numerical PASS.

## Công cụ và bàn giao

[Config hiện hành](../configs/sanity_embedding_gpu_v2.json), [math module](../src/kmbc/evaluation/embedding_sanity.py), [tests](../tests/unit/test_embedding_sanity.py), [worker](../scripts/run_embedding_sanity.py), [Colab bootstrap](../scripts/colab_sanity_bootstrap.py).

Notebook [Colab sanity riêng](https://colab.research.google.com/drive/1vPkYzT73eLBbZSD4Kf9tF4oQmGCE7owl). Không có code/tài liệu nào tự cấp quyền train. RGB, diagnostic keys/carriers, normalization và detailed vectors giữ private `outputs/embedding_sanity_gpu_v2` (v1 giữ riêng trong attempt1/attempt2). Public chỉ aggregate/fingerprints/scope. R0–R5 vẫn theo [RCAM plan](rcam_lw_implementation_plan.md), không đổi số stage theo sanity này.

Nguồn kỹ thuật đối chiếu ngày 06/12/2026: [`torch.autograd.grad` PyTorch 2.11](https://docs.pytorch.org/docs/2.11/generated/torch.autograd.grad.html) trả đạo hàm theo inputs được chỉ định; không phải thao tác optimizer. [LoRA, Hu et al.](https://arxiv.org/abs/2106.09685) là nguồn cấu trúc low-rank; việc grad A bằng 0 khi B=0 được suy trực tiếp từ deltaW=BA và kiểm bằng test repo. Những nguồn này không xác nhận efficacy của pilot này.
