# RCAM-LW — Phương án chốt xử lý covariance cho Radioactive Watermark trên VAR

**Trạng thái:** Đề xuất kỹ thuật cho Reader v2, chưa xác nhận hiệu quả trên bundle thực tế.  
**Phạm vi:** Giữ nguyên watermark đã nhúng, Teacher, tokenizer, feature extractor và carrier; cải thiện Reader và quy trình kiểm định radioactive.  
**Quyết định:** Sử dụng **Radioactivity-aware, Constrained Adaptive Multi-scale weighting với Ledoit–Wolf shrinkage (RCAM-LW)** trong không gian score 3 chiều. Kết hợp các phép đo mức tập trung đóng góp `H`, `d_eff` và phân tích covariance từ mục 1.4 trong ảnh. Đây là tên làm việc cho module, không phải tên một phương pháp đã công bố.

## 1. Kết luận thiết kế

Chọn **một** phương pháp: covariance-aware weighting có regularization, hướng theo độ bền tín hiệu trên pilot Student, với ràng buộc giữ cân bằng giữa các scale. Không thay đổi carrier hay whitening trực tiếp 32/96 chiều ở phiên bản này.

Lý do:

- Bundle được mô tả có 3 scale, 32 chiều/scale, mỗi scale có trọng số `1/3`. Tập fit trong ảnh chỉ có 32 ảnh. Covariance mẫu 32 × 32 có hạng tối đa 31; covariance 96 × 96 cũng có hạng tối đa 31 (sau centering). Nghịch đảo trực tiếp không khả thi, và dù shrinkage làm ma trận khả nghịch, các hướng ước lượng vẫn có thể không ổn định.
- Mục tiêu là phát hiện watermark **đã tồn tại** và dấu vết truyền sang Student, không phải chỉ làm covariance gần ma trận đơn vị. Whitening feature trước khi chiếu lên carrier cũ sẽ thay đổi hướng detector hiệu dụng và có thể mất tín hiệu đã học.
- Chiếu từng scale lên carrier gốc trước, rồi xử lý covariance 3 × 3: chỉ cần 6 tham số covariance đối xứng, bao gồm nhiễu tổng hợp trong mỗi scale và quan hệ giữa các scale.
- Tín hiệu còn lại sau Student training được dùng để tránh tăng trọng số một scale ít nhiễu nhưng mất watermark. Khi chưa có pilot Student, dùng giả định tín hiệu bằng nhau để chạy thử cùng thuật toán, không gọi kết quả đó là đã tối ưu radioactivity.
- Ràng buộc trọng số dương và có giới hạn nhằm tránh một scale chi phối hoàn toàn. Giữ nguyên Reader baseline, đóng băng Reader mới trước calibration/test.

**Tiêu chí chốt:** triển khai RCAM-LW trước; chỉ thay Reader baseline nếu dữ liệu độc lập xác nhận detection/radioactivity tốt hơn với cùng FPR. Nếu thất bại hoặc thiếu dữ liệu, tiếp tục dùng baseline. Không tự động chuyển sang phương pháp khác.

## 2. Hiện trạng và vấn đề cần giải quyết

Ký hiệu `s` là scale trong bundle (không nhất thiết là toàn bộ scale của VAR), `c` là channel còn lại sau mask, `d_s = 32`, `K = 3`, `D = 96`. Với một ảnh `x`:

$$
z_{s,c}(x)=\frac{x_{s,c}-\mu_{s,c}}{\sigma_{s,c}},\qquad
q_s(x)=u_s^\top z_s(x).
$$

Ở đây `x_{s,c}` là đặc trưng gốc; `mu`, `sigma`, mask và carrier `u_s` lấy từ bundle baseline đã đóng băng. Nếu carrier có thành phần dấu bằng nhau về độ lớn, thì

$$
u_{s,c}\in\{-1/\sqrt{d_s},+1/\sqrt{d_s}\},\quad \|u_s\|_2=1.
$$

Reader gốc:

$$
S_0(x)=\sum_{s=1}^{3}\frac13q_s(x),\qquad
a_{s,c}(x)=\frac13 u_{s,c}z_{s,c}(x).
$$

Trên tập fit, nếu từng feature đã được chuẩn hóa phương sai xấp xỉ 1 và carrier có độ lớn đều, thì

$$
\widehat{\operatorname{Var}}(a_{s,c})\approx\frac{1}{9\times32}=\frac1{288},\qquad
\left|\frac13u_{s,c}\right|\approx 0.058926.
$$

Đây chỉ là cân bằng phương sai **biên** (marginal variance), không bảo đảm mỗi ảnh riêng lẻ cân bằng, các channel độc lập hay scale độc lập. Trọng số hiệu dụng trên feature gốc là `(w_s u_{s,c}) / sigma_{s,c}`; sigma rất nhỏ có thể khuếch đại nhiễu. Reader v2 phải kế thừa chính xác quy tắc mask/variance floor của baseline; không tự thêm clipping hoặc loại channel khi chưa version hóa và đánh giá lại.

Đặt `z = concat(z_1,z_2,z_3)`, `b = concat(w_1 u_1,w_2 u_2,w_3 u_3)`, `Sigma = Cov(z)`. Khi đó:

$$
\operatorname{Var}(S)=b^\top\Sigma b
=\sum_j b_j^2\Sigma_{jj}+2\sum_{j<k} b_j b_k\Sigma_{jk}.
$$

Nếu mọi chiều không tương quan và có phương sai 1, phương sai baseline là `96/288 = 1/3`. Trong thực tế, covariance có thể làm score nhiễu hơn hoặc ít nhiễu hơn tùy hướng carrier. Không thể kết luận chỉ từ kiến trúc next-scale của VAR rằng covariance thực tế lớn hoặc có hại.

## 3. Kết hợp đề xuất trong ảnh: đo mức chi phối trước khi thay Reader

Ảnh mục 1.4 đề xuất ba đại lượng năng lượng đóng góp `E_j`, tỷ trọng lớn nhất `H`, số chiều hiệu dụng `d_eff`, cùng shrinkage-whitening và yêu cầu giữ bundle baseline. RCAM-LW giữ nguyên bước phân tích này.

### 3.1. Feature-level contribution energy

Trên `M` ảnh development độc lập, ký hiệu `j=(s,c)` và `a_{i,j}=w_s u_{s,c} z_{i,s,c}` (ban đầu dùng trọng số baseline):

$$
E_j=\frac1M\sum_{i=1}^M a_{i,j}^2,\quad
H=\frac{\max_j E_j}{\sum_j E_j},\quad
 d_{\mathrm{eff}}=\frac{(\sum_j E_j)^2}{\sum_j E_j^2}.
$$

Với tổng năng lượng dương, đặt `p_j = E_j / sum(E)`: `H = max(p_j)` và `d_eff = 1 / sum(p_j^2)`.

| Trường hợp lý tưởng | H | d_eff |
|---|---:|---:|
| 96 chiều có năng lượng bằng nhau | 1/96 ≈ 0.01042 | 96 |
| 32 chiều trong một scale có năng lượng bằng nhau | 1/32 = 0.03125 | 32 |
| 10 chiều mang toàn bộ năng lượng, chia đều | 0.1 | 10 |
| Một chiều mang toàn bộ năng lượng | 1 | 1 |

Đây là mốc tham chiếu lý thuyết, không phải kết quả đo từ bundle.

Tính cả trên từng ảnh `i` bằng cách thay `E_j` bằng `a_{i,j}^2`:

$$
H_i=\frac{\max_j a_{i,j}^2}{\sum_j a_{i,j}^2},\qquad
 d_{\mathrm{eff},i}=\frac{(\sum_j a_{i,j}^2)^2}{\sum_j a_{i,j}^4}.
$$

Báo cáo median/P95/P99 của `H_i`, median/P05/P01 của `d_eff,i`; tính riêng từng scale và toàn bộ 96 chiều. Nếu năng lượng bằng 0 thì ghi `undefined`, không gán kết quả giả. Báo cáo trên clean, marked Teacher, ảnh sau tokenizer round-trip và pilot Student theo từng nhóm.

**Lưu ý quan trọng:** `E_j = Var(a_j) + E[a_j]^2` (với quy ước moment quần thể). Nó đo năng lượng, không phải đóng góp độc lập vào phương sai tổng hay thông tin watermark. Nên báo cáo thêm năng lượng centered để phân biệt mean shift watermark với noise. Nếu tất cả 96 chiều biến động giống hệt nhau và có năng lượng bằng nhau, `H=1/96` và `d_eff=96` vẫn có thể xảy ra trong khi covariance chỉ có hạng 1. Vì vậy không dùng hai chỉ số này để kết luận đã giải quyết covariance.

### 3.2. Covariance diagnostics

Từ clean development, tính `Sigma_hat` của vector 96 chiều đã chuẩn hóa, với covariance mẫu `ddof=1`. Chỉ dùng ma trận này để **phân tích**, không nghịch đảo.

$$
V_{\mathrm{diag}}=\sum_j b_j^2\widehat\Sigma_{jj},\quad
V_{\mathrm{intra}}=2\sum_s\sum_{c<k}b_{s,c}b_{s,k}\widehat\Sigma_{(s,c),(s,k)},
$$

$$
V_{\mathrm{inter}}=2\sum_{s<t}w_sw_t u_s^\top\widehat\Sigma_{s,t}u_t,\qquad
V_{\mathrm{total}}=V_{\mathrm{diag}}+V_{\mathrm{intra}}+V_{\mathrm{inter}}.
$$

$$
R_{\mathrm{cov}}=V_{\mathrm{total}}/V_{\mathrm{diag}}.
$$

- `R_cov > 1`: covariance tổng hợp làm tăng phương sai theo hướng detector này.
- `R_cov < 1`: covariance tổng hợp làm giảm phương sai.
- `R_cov ≈ 1`: ảnh hưởng tổng hợp nhỏ hoặc các thành phần triệt tiêu; không có nghĩa feature độc lập.
- Nếu `V_diag=0`, đánh dấu undefined; nếu xuất hiện số âm rất nhỏ của `V_total` do làm tròn, kiểm tra sai số số học.

Ghi heatmap 96 × 96 và 3 × 3, eigenvalue, rank, condition number, `V_intra`, `V_inter`, `R_cov`, cùng CI bootstrap trên đơn vị ảnh độc lập (hoặc theo nhóm nguồn nếu ảnh liên quan). So sánh cả baseline và Reader mới. Với ít dữ liệu, heatmap 96 chiều chỉ là tín hiệu khám phá.

### 3.3. Vì sao không dùng trực tiếp shrinkage-whitening trong ảnh?

Ảnh đề xuất:

$$
C_\lambda=(1-\lambda)\widehat C+\lambda\frac{\operatorname{tr}(\widehat C)}{d}I,
\qquad y=(C_\lambda+\epsilon I)^{-1/2}z,
\qquad S=w u^\top y.
$$

Shrinkage giúp ổn định phép biến đổi. Nhưng nếu `u` là carrier của watermark cũ, thì

$$
u^\top Wz=(W^\top u)^\top z.
$$

Nghĩa là detector đã đổi hướng carrier hiệu dụng. Ngoài ra, với covariance regularized, `Cov(y)` trên dữ liệu thật không nhất thiết bằng `I`. Với 32 ảnh fit, không có đủ bằng chứng để thay thế feature-space projection của baseline.

**Cách kết hợp:** giữ nguyên ý tưởng Ledoit–Wolf shrinkage và whitening, nhưng áp dụng trên không gian 3 score sau projection; đồng thời chọn hướng đọc theo tín hiệu Student thay vì cố định một carrier mới trong không gian whitening. Đây là nội dung duy nhất được triển khai trong Reader v2.

## 4. Phương pháp RCAM-LW

### 4.1. Projection cố định theo từng scale

```mermaid
flowchart TD
    X[Image / frozen VAR feature extractor] --> Z[Baseline mask and Z-score]
    Z --> P[Original keyed carrier projection]
    P --> Q[3-dimensional score vector q]
    Q --> FIT[Clean fit: Ledoit-Wolf covariance]
    PILOT[Independent paired pilot Students] --> DELTA[Radioactive mean shift delta]
    FIT --> OPT[Constrained signal-aware weights]
    DELTA --> OPT
    Q --> R[Versioned Reader v2]
    OPT --> R
    R --> CAL[Independent clean calibration]
    CAL --> TEST[Held-out Teacher / Student verification]
    Z --> DIAG[H, d_eff, intra/inter covariance diagnostics]
    OPT --> DIAG
```

Với mỗi ảnh, tạo

$$
q(x)=[u_1^\top z_1(x),u_2^\top z_2(x),u_3^\top z_3(x)]^\top.
$$

Gọi `P` là ma trận projection kích thước 3 × 96, mỗi hàng chứa carrier của đúng một scale, các vị trí còn lại bằng 0. `q=Pz`. Khi đó covariance score là:

$$
C=P\Sigma P^\top,\qquad C_{st}=u_s^\top\Sigma_{s,t}u_t.
$$

Vì vậy `C_ss` chứa cả phương sai biên lẫn intra-scale covariance theo hướng carrier; `C_st` chứa inter-scale covariance sau projection. Không cần ước lượng nghịch đảo 96 × 96. Tuy nhiên, phương pháp **không** decorrelate các channel gốc hay điều chỉnh tương đối các channel bên trong cùng scale; nó chỉ xử lý phần covariance mà ba carrier score quan sát được.

### 4.2. Ước lượng noise bằng Ledoit–Wolf

Dùng clean covariance-fit với cùng key, mask, scale ordering và normalization baseline. Ước lượng mean `m0` và covariance regularized:

$$
\widehat C=\frac1N\sum_{i=1}^N(q_i-m_0)(q_i-m_0)^\top,
$$

$$
C_\lambda=(1-\lambda)\widehat C+\lambda\tau I,\quad
\tau=\operatorname{tr}(\widehat C)/3,\quad
C_r=C_\lambda+\epsilon I.
$$

Dùng `sklearn.covariance.LedoitWolf(assume_centered=False)`; thư viện dùng quy ước covariance MLE `1/N`. `lambda` được ước lượng tự động. Chọn `epsilon = 1e-8 * tau` khi `tau > 0`; nếu không có biến thiên, từ chối fit. Không tính inverse trực tiếp. Báo cáo `lambda`, eigenvalue và condition number trước/sau regularization.

Với 32 ảnh, 3 × 3 là một lựa chọn ít tham số hơn; không có bảo đảm covariance đã hội tụ hoặc đại diện được Student distribution. Nên tăng tập fit độc lập trước khi đưa vào đánh giá chính thức.

### 4.3. Đo signal radioactive từ pilot Student

Tạo các cặp pilot Student có cùng kiến trúc, dữ liệu nền, tỷ lệ trộn, lịch train, class/prompt và seed được kiểm soát; chỉ khác yếu tố dữ liệu marked hoặc clean. Student pilot **không** nhận watermark loss, secret key hoặc teacher-side score. Dùng ảnh sinh từ Student để tính:

$$
\delta_s=\mathbb E[q_s\mid Student_{marked}]-\mathbb E[q_s\mid Student_{clean}].
$$

Ước lượng bằng chênh lệch score trung bình theo cặp run, sau đó lấy trung bình đều giữa các cặp, không để run có nhiều ảnh chi phối. Với nhiều tỷ lệ marked `rho`, đặt trước mục tiêu (ví dụ `rho=0.1` và `0.25`, trung bình đều) và nhóm pilot độc lập. Không lấy `delta` từ Student/checkpoint đang cần kiểm định.

Nếu chưa có pilot đủ tin cậy, dùng `delta=(1,1,1)` như **prior giả định tín hiệu bằng nhau**, gắn nhãn `equal_signal_prior`. Đây vẫn là cùng thuật toán, chỉ thiếu thông tin radioactive để ước lượng hướng tối ưu. Nếu pilot đã có nhưng không cho bất kỳ hướng signal dương khả thi nào hoặc rất bất ổn, dừng nâng cấp Reader và báo cáo thiếu bằng chứng; không thay bằng prior để che kết quả âm.

### 4.4. Tối ưu trọng số với ràng buộc cân bằng

Chọn trọng số `w` để tăng separation theo hướng watermark dương:

$$
J(w)=\frac{w^\top\delta}{\sqrt{w^\top C_r w}},\qquad w^\top\delta>0.
$$

Ràng buộc đề xuất cho 3 scale:

$$
\sum_s w_s=1,\quad \ell\le w_s\le h,\quad \ell=1/6,\quad h=1/2.
$$

Các giới hạn `1/6` và `1/2` là guardrail kỹ thuật được chọn để mỗi scale duy trì từ 0.5 đến 1.5 lần trọng số baseline; không phải ngưỡng đã được thực nghiệm chứng minh. Chốt trước khi xem final test. Nếu muốn đổi giới hạn phải tạo development experiment riêng và version hóa.

Đặt `v=w/(w^T delta)` (khi tín hiệu dương), chuyển thành bài toán lồi:

$$
\min_v\ v^\top C_r v,
\quad v^\top\delta=1,
\quad \ell\mathbf1^\top v\le v_s\le h\mathbf1^\top v,
\quad v_s\ge0.
$$

Sau khi giải QP:

$$
w^*=v^*/(\mathbf1^\top v^*).
$$

Ràng buộc đảm bảo giữ hướng dương và hạn chế collapse vào một scale. Có thể giải bằng `scipy.optimize.minimize(method="SLSQP")` với gradient tường minh; kiểm tra tính khả thi và kết quả trước khi lưu. Khi không có ràng buộc, nghiệm định hướng tối ưu là `C_r^{-1} delta` (không dùng phép inverse tường minh trong code).

### 4.5. Liên hệ chính xác với whitening trong ảnh

Xét phiên bản không ràng buộc để giải thích toán học. Trong không gian score, đặt:

$$
y=C_r^{-1/2}(q-m_0),\qquad g=C_r^{-1/2}\delta.
$$

Chiếu `y` lên hướng signal đã whitening `g`:

$$
g^\top y=\delta^\top C_r^{-1}(q-m_0).
$$

Đây là matched filter sau shrinkage-whitening, tương đương với hướng trọng số không ràng buộc. RCAM-LW giữ ý tưởng này nhưng giải QP có ràng buộc để tránh trọng số âm/cực đoan. Code chỉ cần tính `w` một lần trong fit và dot product ở inference; không cần tạo ma trận căn nghịch đảo hay đổi carrier. Không gọi phiên bản có ràng buộc là full feature whitening.

### 4.6. Score cuối cùng và calibration

$$
\boxed{S_{\mathrm{RCAM}}(x)=\frac{w^{*\top}(q(x)-m_0)}{\sqrt{w^{*\top} C_r w^*}}.}
$$

Mẫu số dương cố định cho mỗi Reader/key, dùng để chuẩn hóa theo covariance mô hình hóa. Không giả định `S_RCAM ~ N(0,1)` hoặc phương sai test đúng bằng 1. Chỉ chia score baseline cho một hằng số dương cũng không cải thiện AUROC; lợi ích phân biệt (nếu có) đến từ thay đổi hướng tổng hợp `w`, không phải phép rescale.

Dùng tập clean calibration độc lập để tính p-value one-sided theo thứ hạng:

$$
p(x)=\frac{1+\#\{i:S_{cal,i}\ge S_{\mathrm{RCAM}}(x)\}}{N_{cal}+1}.
$$

Báo marked nếu `p(x) <= alpha` (điểm cao theo hướng watermark). Với calibration và ảnh clean mới exchangeable, Reader đã cố định và một lần kiểm định, quy tắc này kiểm soát FPR biên ở mức `alpha` (bảo thủ khi có ties). Không dùng khi calibration/test bị distribution shift mà chưa xác minh lại. Mỗi key/Reader/miền kiểm định cần calibration tương ứng; nếu thử nhiều key, checkpoint hay nhóm mẫu thì định trước primary test hoặc hiệu chỉnh multiple testing.

Với 32 ảnh calibration (nếu có riêng), p nhỏ nhất là `1/33 ≈ 0.0303`, không thể kết luận ở mức 1%. Tối thiểu 99 mẫu calibration cho độ phân giải 1% và 999 cho 0.1%; cần nhiều hơn để ước lượng ổn định. Không tái sử dụng 32 ảnh fit làm calibration độc lập.

## 5. Ví dụ minh họa (không phải kết quả bundle)

Giả sử covariance score clean đã regularized và tín hiệu pilot là:

$$
C_r=\begin{bmatrix}1&0.8&0\\0.8&1&0\\0&0&0.5\end{bmatrix},\quad
\delta=(0.8,0.8,0.05)^\top.
$$

Scale 1–2 có tương quan noise mạnh; scale 3 ít nhiễu nhưng tín hiệu Student gần mất. Nếu chỉ giảm variance thì scale 3 có thể được ưu tiên quá mức. RCAM-LW có ràng buộc chọn `w=(5/12,5/12,1/6)` trong ví dụ này.

| Phương pháp | Scale 1 | Scale 2 | Scale 3 | Signal | Noise variance | Signal / Std |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.3333 | 0.3333 | 0.3333 | 0.5500 | 0.4556 | 0.8149 |
| RCAM-LW | 0.4167 | 0.4167 | 0.1667 | 0.6750 | 0.6389 | 0.8445 |

Ở đây phương sai **tăng** nhưng tỷ số signal/std cũng tăng khoảng 3.6%, vì giữ được tín hiệu radioactive tốt hơn. Đây chính là lý do tối ưu signal-to-noise thay vì yêu cầu covariance hay variance luôn giảm. Kết quả này không suy ra AUROC hay radioactivity thật của Student.

## 6. Reference implementation (Python)

Dependencies: `numpy`, `scipy`, `scikit-learn`. Đầu vào `z` phải là feature sau đúng normalization/mask của Reader baseline; module không tự fit lại feature normalization. Code dưới đây là implementation độc lập, cần adapter tương ứng với schema thực tế của repo.

```python
import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf


def as_scores(q):
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 3 or len(q) == 0:
        raise ValueError("Expected nonempty [N, 3] scores")
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite scores")
    return q


def project(z, u):
    z, u = np.asarray(z, dtype=np.float64), np.asarray(u, dtype=np.float64)
    if z.ndim != 3 or z.shape[1:] != (3, 32) or u.shape != (3, 32):
        raise ValueError("Expected z [N,3,32], u [3,32]")
    if not np.isfinite(z).all() or not np.isfinite(u).all():
        raise ValueError("Nonfinite z/carrier")
    return as_scores(np.einsum("nsc,sc->ns", z, u))


def energy_metrics(e):
    e = np.asarray(e, dtype=np.float64)
    total = e.sum(axis=-1, keepdims=True)
    p = np.divide(e, total, out=np.zeros_like(e), where=total > 0)
    h = np.where(total[..., 0] > 0, p.max(axis=-1), np.nan)
    sumsq = (p * p).sum(axis=-1)
    d_eff = np.divide(1.0, sumsq, out=np.full_like(sumsq, np.nan),
                      where=sumsq > 0)
    return h, d_eff


def diagnose(z, u, w):
    project(z, u)  # validates the frozen feature shape
    z, u, w = map(lambda x: np.asarray(x, dtype=np.float64), (z, u, w))
    if len(z) < 2 or w.shape != (3,) or not np.isfinite(w).all():
        raise ValueError("Need >=2 rows and finite [3] weights")
    a = z * (w[:, None] * u)[None, :, :]
    e = (a ** 2).mean(axis=0)
    h, de = energy_metrics(e.ravel())
    h_i, de_i = energy_metrics((a ** 2).reshape(len(z), -1))
    h_s, de_s = energy_metrics(e)
    h_si, de_si = energy_metrics(a ** 2)
    cov = np.cov(z.reshape(len(z), -1), rowvar=False, ddof=1)
    b = (w[:, None] * u).ravel()
    v_diag = float((b ** 2) @ np.diag(cov))
    v_total = float(b @ cov @ b)
    v_blocks = 0.0
    for s in range(3):
        sl = slice(32 * s, 32 * (s + 1))
        v_blocks += float(b[sl] @ cov[sl, sl] @ b[sl])
    return {
        "H": h, "d_eff": de, "H_image": h_i, "d_eff_image": de_i,
        "H_scale": h_s, "d_eff_scale": de_s,
        "H_image_scale": h_si, "d_eff_image_scale": de_si,
        "E": e, "E_centered": ((a - a.mean(axis=0)) ** 2).mean(axis=0),
        "cov96": cov, "cov3": np.cov(project(z, u), rowvar=False),
        "V_diag": v_diag, "V_intra": v_blocks - v_diag,
        "V_inter": v_total - v_blocks, "V_total": v_total,
        "R_cov": v_total / v_diag if v_diag > 0 else np.nan,
    }


def constrained_weights(cov, delta, lo=1/6, hi=1/2):
    delta = np.asarray(delta, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError("Expected finite [3] signal vector")
    if cov.shape != (3, 3) or not np.isfinite(cov).all():
        raise ValueError("Expected finite 3x3 covariance")
    if not (0 <= lo <= 1/3 <= hi <= 1):
        raise ValueError("Infeasible scale limits")
    # Construct feasible maximum-signal weight by greedy allocation.
    start = np.full(3, lo)
    remaining = 1 - start.sum()
    for k in np.argsort(-delta):
        take = min(remaining, hi - lo)
        start[k] += take
        remaining -= take
    signal = float(start @ delta)
    if signal <= 0:
        raise ValueError("No feasible positive watermark signal")
    # Rescale delta for numerical stability; optimal w is invariant.
    delta = delta / np.max(np.abs(delta))
    v0 = start / (start @ delta)
    ones = np.ones((3, 3))
    low_mat = np.eye(3) - lo * ones
    high_mat = hi * ones - np.eye(3)
    A = np.vstack([low_mat, high_mat])
    cov = cov / (np.trace(cov) / 3)
    res = minimize(
        lambda v: float(v @ cov @ v), v0,
        jac=lambda v: 2 * cov @ v,
        method="SLSQP", bounds=[(0, None)] * 3,
        constraints=[
            {"type": "eq", "fun": lambda v: v @ delta - 1,
             "jac": lambda v: delta},
            {"type": "ineq", "fun": lambda v: A @ v,
             "jac": lambda v: A},
        ], options={"ftol": 1e-12, "maxiter": 500},
    )
    v = res.x
    if (not res.success or not np.isfinite(v).all() or v.sum() <= 0
            or abs(v @ delta - 1) > 1e-6 or np.min(A @ v) < -1e-6):
        raise RuntimeError(f"Weight optimization failed: {res.message}")
    w = v / v.sum()
    if (np.min(w) < lo - 1e-6 or np.max(w) > hi + 1e-6
            or abs(w.sum() - 1) > 1e-6 or w @ delta <= 0):
        raise RuntimeError("Invalid normalized weights")
    return w


class RCAMLWReader:
    def fit(self, q_fit, delta=None):
        q = as_scores(q_fit)
        if len(q) < 4:
            raise ValueError("Insufficient covariance-fit rows")
        lw = LedoitWolf(assume_centered=False, store_precision=False).fit(q)
        tau = float(np.trace(lw.covariance_) / 3)
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError("Degenerate clean covariance")
        self.mean = lw.location_.copy()
        self.shrinkage = float(lw.shrinkage_)
        self.cov = lw.covariance_ + 1e-8 * tau * np.eye(3)
        self.signal_source = "equal_signal_prior" if delta is None else "pilot_student"
        self.delta = np.ones(3) if delta is None else np.asarray(delta, float).copy()
        self.weights = constrained_weights(self.cov, self.delta)
        self.std_model = float(np.sqrt(self.weights @ self.cov @ self.weights))
        self.cal_scores = None  # prevent reusing calibration after refit
        return self

    def score(self, q):
        return (as_scores(q) - self.mean) @ self.weights / self.std_model

    def calibrate(self, q_cal):
        self.cal_scores = np.sort(self.score(q_cal))
        return self

    def pvalue(self, q):
        if self.cal_scores is None:
            raise RuntimeError("Independent calibration required")
        scores = self.score(q)
        n = len(self.cal_scores)
        # Number of clean calibration scores >= test score, including ties.
        count = n - np.searchsorted(self.cal_scores, scores, side="left")
        return (1 + count) / (n + 1)

    def detect(self, q, alpha=0.01):
        if not 0 < alpha < 1:
            raise ValueError("Invalid alpha")
        if self.cal_scores is None or 1/(len(self.cal_scores) + 1) > alpha:
            raise ValueError("Insufficient independent calibration for alpha")
        return self.pvalue(q) <= alpha
```

Ví dụ tích hợp (các biến dưới đây được cung cấp từ pipeline thực tế):

```python
# Separate splits; each contains baseline-normalized z [N,3,32].
# carriers [3,32] is read from the original frozen bundle.
q_fit = project(z_cov_fit, carriers)
q_cal = project(z_clean_calibration, carriers)
q_test = project(z_heldout_test, carriers)

# For pilot pairs, first obtain one mean-difference vector per paired run.
# delta_by_pair is [n_independent_pairs, 3], not image-level pooled means.
delta = delta_by_pair.mean(axis=0) if delta_by_pair is not None else None
reader = RCAMLWReader().fit(q_fit, delta).calibrate(q_cal)

base_diag = diagnose(z_clean_development, carriers, np.full(3, 1/3))
new_diag = diagnose(z_clean_development, carriers, reader.weights)
raw_scores = reader.score(q_test)
p_values = reader.pvalue(q_test)
predictions = reader.detect(q_test, alpha=0.01)
```

Không truyền final Student scores vào `fit`, `calibrate` hoặc bước tính `delta`. Không sử dụng các biến chưa có trong repo như dữ liệu thật; đoạn tích hợp mô tả contract cần hiện thực hóa.

## 7. Reader versioning và tích hợp repo

Giữ nguyên bundle gốc ở chế độ chỉ đọc. Không ghi đè `mu`, `sigma`, mask, carrier, key derivation, threshold hay config baseline. Tạo Reader version mới và gắn fingerprint bundle gốc.

Cấu trúc file dưới đây là đề xuất, không khẳng định repo hiện có các đường dẫn này:

```text
reader/
  baseline.py                     # existing reader; unchanged
  rcam_lw.py                      # projection, fit, score, p-value
  diagnostics.py                  # H, d_eff, covariance decomposition
configs/
  reader_rcam_lw_v1.yaml
scripts/
  fit_rcam_reader.py
  evaluate_rcam_reader.py
tests/
  test_rcam_lw.py
artifacts/
  reader_rcam_lw_v1/
    manifest.json
    reader_state.npz
    calibration_scores.npy
    diagnostics.json
    evaluation.json
```

Manifest phải lưu: `reader_version`, `baseline_bundle_hash`, `feature_schema_hash`, scale order, key identifier (không lưu master key), mask/normalization/carrier fingerprints, seed, fit/pilot/calibration split fingerprints, dependency versions, `signal_source`, `delta`, `weights`, `m0`, `C_r`, `lambda`, `epsilon`, guardrails, `std_model`, alpha và calibration fingerprint. Tách secret key khỏi log/manifest. Với nhiều key, mỗi state và calibration phải khớp đúng key; không tái sử dụng weights tùy tiện sang key khác.

Pipeline chạy: export baseline features → diagnose → fit covariance và pilot signal → solve weights → freeze manifest/state → calibrate → evaluate. Đánh giá baseline trên cùng holdout nhưng có calibration phù hợp riêng. Không tune sau khi xem final test rồi tiếp tục báo kết quả trên chính test đó.

## 8. Thiết kế thực nghiệm và tiêu chí nghiệm thu

### 8.1. Data split

| Split | Vai trò | Quy tắc |
|---|---|---|
| Baseline fit | Normalization/mask đã có | 32 ảnh theo ảnh nguồn; giữ nguyên |
| Clean cov-fit | Ước lượng `m0`, `C_r` | Có thể tận dụng fit cũ để prototype nếu đúng miền; ưu tiên tập mới độc lập (mốc đề xuất 256+ ảnh) |
| Pilot Students | Ước lượng `delta` | Cặp run độc lập; cùng kiến trúc/điều kiện, không phải target Student |
| Development | H, d_eff, covariance, kiểm tra ổn định | Không trùng cov-fit, pilot hoặc test; dùng để quyết định freeze |
| Clean calibration | Ngưỡng theo p-value | Độc lập; phân phối phù hợp H0; đề xuất hàng nghìn ảnh cho low FPR |
| Final test | Đánh giá cuối | Clean/marked Teacher, round-trip, Student clean/marked, wrong-key; không fit lại |

Các cỡ mẫu ngoài 32 là mốc kế hoạch, không phải số lượng thực tế. Tách theo source image, prompt/seed hoặc nhóm liên quan để tránh leakage. Đối với kiểm định Student, ưu tiên nhiều cặp run/seed độc lập; số ảnh sinh lớn không thay thế số lần training độc lập. Một Student có thể sinh hàng nghìn ảnh nhưng vẫn chỉ là một lần training.

### 8.2. So sánh cần thiết (chỉ một phương pháp mới)

- **B0:** Reader baseline, equal weights `1/3`, calibration riêng.
- **B1:** Baseline center/rescale theo clean score, không đổi hướng; sanity control (AUROC phải giữ nguyên nếu phép biến đổi affine dương).
- **R:** RCAM-LW có pilot signal, cùng bundle và ảnh test. Nếu chưa có pilot, đánh dấu `R-prior` là prototype, không xem là bằng chứng về signal-aware radioactivity.

Không triển khai thêm full whitening/matched filter 96 chiều hoặc đổi watermark loss trong phạm vi này. Mục đích là cô lập hiệu quả của module Reader mới, tránh thay đổi Teacher hoặc tokenizer gây nhiễu kết luận.

### 8.3. Metrics và quyết định

**Primary endpoint đề xuất:** model-level radioactive detection power tại mức false-positive rate đã định trước trên các Student clean đối chứng (ví dụ alpha=1%), ở tỷ lệ marked mục tiêu đã chốt trước. Đây là endpoint chính vì bài toán là phát hiện dấu vết training, không chỉ phân loại từng ảnh.

- Định nghĩa trước model-level statistic, ví dụ `T = mean(S_reader)` trên cùng số ảnh/class/prompt/seed cho mỗi run. Calibration model-level cần các **clean Student runs** độc lập, dùng thứ hạng hoặc kiểm định permutation theo cặp run nếu phù hợp. Không dùng ngưỡng p-value ảnh cho p-value model. Với ít run, báo effect size và CI theo cặp run, ghi rõ chưa đủ độ phân giải để xác nhận FPR 1% ở model-level.
- Secondary: AUROC, TPR@FPR=1%/0.1% (nếu đủ dữ liệu), effect size, mean shifts và CI trên held-out Student outputs, false positives trên clean và wrong-key. Báo riêng true-key vs wrong-key.
- Diagnostics: `H`, `d_eff` toàn bộ/từng scale, percentile theo ảnh, `R_cov`, `V_intra`, `V_inter`, `C` eigenvalues, `lambda`, scale weights, bootstrap stability và distribution shift. Vì phương pháp không đổi channel weights tương đối trong một scale, `H_scale`, `d_eff_scale` không đổi về mặt đại số nếu cùng ảnh/carrier và trọng số scale dương; đây là kiểm tra sanity.
- Image quality: Reader-only không thay đổi ảnh; không tuyên bố cải thiện FID/LPIPS. Có thể kiểm tra hash ảnh đầu vào giống hệt giữa các Reader để đảm bảo so sánh công bằng.

**Gate nghiệm thu:** freeze Reader và tiêu chí trước final test; chỉ chấp nhận RCAM-LW nếu (i) FPR đáp ứng mức mục tiêu theo dữ liệu và độ bất định phù hợp; (ii) primary endpoint radioactive không suy giảm và có cải thiện đáng tin cậy theo margin/CI định trước; (iii) không có deterioration lớn về key specificity, ổn định trọng số, hoặc mức chi phối feature trên development; (iv) kết quả nhất quán giữa các seed/runs. Nếu chưa đủ power hoặc dữ liệu clean runs cho endpoint chính, chỉ báo kết quả thăm dò và giữ baseline. Không đặt H/d_eff threshold tùy tiện rồi coi đó là chứng minh radioactivity.

Ví dụ guardrail kiểm tra trước khi freeze: báo động nếu `H` tăng hoặc `d_eff` giảm mạnh so với baseline, xem các percentile và CI; nếu phát hiện collapse ở từng channel mà không được giải quyết bởi trọng số scale, ghi nhận đó là hạn chế của Reader v2. Không tự động đổi mask/clip feature để làm đẹp chỉ số.

### 8.4. Unit tests bắt buộc

1. `project` khớp từng `q_s` của baseline và `q.mean(axis=1)` khớp baseline raw score (theo quy ước baseline thực tế).
2. Carrier/normalization/mask/key schema giữ nguyên; shape mismatch và nonfinite data bị từ chối.
3. Với covariance tỷ lệ ma trận đơn vị và `delta=(1,1,1)`, `weights≈(1/3,1/3,1/3)`.
4. Với covariance singular, Ledoit–Wolf + ridge cho state hữu hạn khi có noise variation; all-zero covariance phải fail.
5. Weights tổng bằng 1, nằm trong `[1/6,1/2]`, `w^T delta>0`; không có hướng khả thi thì fail, không âm thầm fallback.
6. Ví dụ minh họa mục 5 cho trọng số và objective đúng; diag/intra/inter cộng lại khớp variance của raw score.
7. `H=1/96`, `d_eff=96` với năng lượng đều; case one-hot cho `H=d_eff=1`; case zero energy trả undefined.
8. P-value xử lý ties đúng, không cho detection ở alpha nhỏ hơn độ phân giải calibration; refit vô hiệu hóa calibration.
9. Serialization round-trip tái tạo score/p-value; mismatch key/bundle/calibration phải fail ở adapter.
10. Kiểm tra split leakage và đảm bảo Student target không tham gia pilot/fit. Điều này cần dataset manifest từ repo thực tế.

**Trạng thái kiểm tra reference implementation:** đã chạy smoke tests trên dữ liệu tổng hợp cho nghiệm trọng số minh họa, covariance đơn vị, covariance suy biến, covariance bằng 0, signal không khả thi, H/d_eff (đều, one-hot, zero), phân rã variance, tính bất biến H trong từng scale, p-value có ties và reset calibration khi refit. Các kiểm tra này đều đạt. Chưa kiểm tra adapter, serialization, dataset leakage hoặc hiệu quả trên repo/bundle và Student thật.

## 9. Điều phương pháp giải quyết và không giải quyết

| Vấn đề | RCAM-LW |
|---|---|
| Cân bằng nominal giữa các scale | Giữ ràng buộc, điều chỉnh có kiểm soát |
| Intra-scale covariance theo carrier | Đưa vào phương sai từng score scale |
| Inter-scale covariance theo carrier | Đưa vào các phần tử ngoài đường chéo của C |
| Nghịch đảo covariance high-dimensional với N=32 | Tránh bằng projection 3D và shrinkage |
| Feature-level dominance | Đo H/d_eff; giới hạn scale weights; không tái cân bằng trong từng scale |
| Watermark cũ | Giữ carrier, tokenizer, embedding; chỉ đổi cách đọc |
| Tokenization làm mất tín hiệu | Không khôi phục được tín hiệu đã mất |
| Teacher–Student transfer | Dùng pilot signal để ưu tiên dấu vết đã truyền; không làm Student học nhiều watermark hơn |
| Covariance distribution shift | Không đảm bảo; cần kiểm tra và calibration miền phù hợp |
| Radioactivity thực sự | Chỉ xác nhận được bằng held-out Student experiments |

## 10. Tài liệu và nguồn gốc đề xuất

- Nguồn nội bộ được người dùng cung cấp: ảnh chụp mục **1.4. Phương án nên bổ sung** (`image.webp`), gồm E_j, H, d_eff, shrinkage-whitening, N=32/d=32 và yêu cầu version hóa Reader; công thức baseline từ phần 1.3 trong trao đổi trước. Không có repo, feature dump, covariance đo được hay pilot Student results trong yêu cầu này.
- Ledoit, O. & Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices.* Journal of Multivariate Analysis 88(2), 365–411. https://doi.org/10.1016/S0047-259X(03)00096-4 — cơ sở shrinkage covariance, không phải nghiên cứu watermark VAR.
- scikit-learn, [LedoitWolf API](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html) và [Covariance estimation](https://scikit-learn.org/stable/modules/covariance.html) — công thức và implementation covariance shrinkage.
- Meintz et al. (2025). [Radioactive Watermarks in Diffusion and Autoregressive Image Generative Models](https://arxiv.org/abs/2506.23731) — bối cảnh phân biệt watermark thông thường với watermark tồn tại qua training. Không phải nguồn khẳng định RCAM-LW đã được kiểm chứng.

**Quyết định cuối:** sử dụng RCAM-LW trong không gian 3 score, giữ nguyên carrier và bundle, đo H/d_eff cùng covariance trước/sau, regularize bằng Ledoit–Wolf, tối ưu trọng số có ràng buộc dựa trên tín hiệu pilot Student, rồi calibrate độc lập. Đây là phương án ưu tiên theo giới hạn 32 ảnh fit và yêu cầu bảo toàn watermark hiện hữu, không phải kết luận thực nghiệm rằng nó tốt nhất trong mọi trường hợp. Tính mới nghiên cứu (nếu có) nằm ở tích hợp signal retention của Student với covariance-aware reading trên VAR, không nằm ở Ledoit–Wolf hay matched filtering vốn là kỹ thuật đã có.
