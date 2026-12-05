# RCAM-LW — đặc tả Reader v2

**Phiên bản tài liệu 1.3.0 · 05/12/2026 · DESIGN_READY, R1_PROJECTION_DIAGNOSTICS_PASS.**

Tài liệu này chuyển đề xuất được cung cấp thành contract triển khai cho repo KMBC-LoRA V3. Nó quy định cách xây dựng một Reader ứng viên; adapter/diagnostics R1 đã có, estimator RCAM vẫn chưa được cài đặt và chưa có bằng chứng hiệu quả hơn baseline. Xem [kế hoạch từng bước](rcam_lw_implementation_plan.md), [bằng chứng hiện có](../reports/reader_readiness_20261205.md) và [lịch sử thay đổi](documentation_changelog.md).

[R0 đã được thực hiện](../reports/rcam_r0_20261205.md) bằng công cụ preflight riêng; đây không phải implementation của score/estimator RCAM. Baseline đạt kiểm tra nhưng sáu role dữ liệu RCAM mới chưa sẵn sàng. Theo yêu cầu riêng của người dùng, [R1](../reports/rcam_r1_20261205.md) đã re-encode 376 RGB đúng codec và replay PASS; chỉ diagnostics hard32 cũ, không fit estimator hoặc trọng số mới. Dừng trước R2.

[Lần khôi phục R0](../reports/rcam_r0_recovery_20261205.md) bổ sung registry local có hash và ledger prospective. Path overlay không đổi baseline; planned metadata không phải generated samples hoặc Student runs. Raw asset readiness khác numerical Hard Reader replay: trace AR là pre-decode, cần codec re-encode hoặc cache post-RGB để làm R1 đúng baseline. Không nới gate thống kê.

## 1. Ý tưởng và phạm vi

Baseline lấy ba điểm từ scale 0, 1, 2 rồi cộng đều. RCAM-LW vẫn đọc đúng ba điểm đó, nhưng điều chỉnh phần đóng góp của mỗi scale dựa trên nhiễu clean và tín hiệu còn lại ở Student pilot. Có thể hình dung ba cảm biến: ưu tiên cảm biến còn tín hiệu hữu ích, đồng thời tính đến việc hai cảm biến có thể cùng nhiễu.

Giữ nguyên Infinity → M1 LoRA → ảnh RGB → M2. Không đổi tokenizer, cách nhúng, feature F0, mask, normalization, key derivation, carrier, bridge hoặc loss M1/M2. M2 tiếp tục chỉ nhận RGB/prompt và loss sinh ảnh thông thường. Trong thí nghiệm Reader-only, các Reader đọc cùng ảnh có cùng hash.

RCAM-LW là tên làm việc của phép kết hợp weighting có ràng buộc và shrinkage Ledoit–Wolf. Không coi tên này là phương pháp đã công bố, hoặc coi nguồn tham khảo là bằng chứng về tính mới/hiệu quả của chính tổ hợp này.

Chỉ xử lý covariance trong không gian **ba score**, không whitening trực tiếp 32/96 feature và không sinh lại key. Normalization hiện có cân bằng phương sai biên trên tập fit; nó không loại tương quan. Trọng số scale không thể sửa một channel đang chi phối các channel khác trong cùng scale.

## 2. Baseline thực tế và adapter điểm

Phạm vi phiên bản này là Reader A, hard branch, F0, scale order `[0,1,2]`, mỗi scale giữ 32 chiều. Không tự mở rộng sang Reader B, feature khác hoặc soft branch. Những mở rộng đó cần protocol mới. F0 của bit cứng là trung bình không gian của `2b-1`.

Với `f_s` sau chọn feature bằng mask baseline,

\[
z_s=(f_s-\mu_s)/\sigma_s,\qquad q_s=u_s^\top z_s,
\quad S_0=b_0+\sum_{s=0}^2 w_s^{(0)}q_s.
\]

Baseline hiện có `b0=0`, `w0=(1/3,1/3,1/3)` và `u_sc=±1/sqrt(32)`. Mean/std hard và soft được fit riêng; không dùng nhầm normalization soft cho ảnh RGB. Baseline tính std mẫu, bỏ chiều có `std < 1e-6`; không có phép floor/clipping bổ sung trên chiều đã giữ.

Điểm tích hợp quan trọng trong [hard_reader.py](../src/kmbc/reader/hard_reader.py): `Reader.contributions()` đã trả `w0_s*q_s`. Đặc tả adapter mới là

```text
weighted = frozen_hard_reader.contributions(features)   # [N,3]
q[:,s] = weighted[:,s] / saved_scale[s].weight          # [N,3], chưa có bias
baseline_replay = frozen_hard_reader.bias + sum(weighted, axis=1)
```

Không nhân ba cố định và không nhân trọng số hai lần. Kiểm tra weight baseline hữu hạn, dương, đúng scale order và feature schema trước khi chia. Bias là thành phần riêng; RCAM dùng q chưa có bias. Kiểm thử đối chiếu `baseline_replay` với `Reader.score()`, kể cả fixture có bias khác 0 hoặc trọng số không đều. Mismatch codec/profile/bundle/key/schema phải dừng, không sắp xếp âm thầm.

Adapter phải giữ phép tính feature/normalization như baseline để replay số học. Baseline hiện chuyển feature sang float32 khi chấm điểm; chỉ đổi q sang float64 ở ranh giới covariance/solver. Nếu tính lại z bằng float64, so với baseline bằng tolerance đã ghi, không đòi bitwise equality. Đề xuất `atol=rtol=1e-6` cho replay cùng backend, version hóa tolerance nếu cần thay.

## 3. Đo vấn đề trước khi fit

Với `a_ij = w_s u_sc z_isc`, `j=(s,c)`, tính

\[
E_j=M^{-1}\sum_i a_{ij}^2,\qquad
H=\max_j E_j/\sum_j E_j,\qquad
d_{eff}=(\sum_j E_j)^2/\sum_j E_j^2.
\]

Tính trên toàn bộ 96 chiều, trong mỗi scale và từng ảnh. Báo median/P95/P99 của H từng ảnh, median/P05/P01 của d_eff; lưu cả năng lượng centered. Năng lượng bằng 0 trả `null` kèm lý do, không xuất JSON NaN. Năng lượng là variance cộng bình phương mean, không phải đóng góp phương sai độc lập hay lượng thông tin watermark.

H=1/96 và d_eff=96 là mốc năng lượng đều, không chứng minh 96 chiều độc lập. Ví dụ 96 chiều giống hệt nhau có thể cho đúng các giá trị này nhưng covariance hạng 1. Với cùng dữ liệu và carrier, nhân mọi channel trong một scale bởi cùng weight dương **không đổi** H/d_eff nội bộ scale. Đây là invariant bắt buộc kiểm tra.

Trên clean development, đặt `Sigma=Cov(z_concat)` với **ddof=1**, `b=concat(w_s*u_s)`:

\[
V_{diag}=\sum_j b_j^2\Sigma_{jj},\quad
V_{intra}=2\sum_s\sum_{c<k}b_{sc}b_{sk}\Sigma_{(s,c),(s,k)},
\]
\[
V_{inter}=2\sum_{s<t}w_sw_tu_s^\top\Sigma_{st}u_t,\qquad
V_{total}=V_{diag}+V_{intra}+V_{inter}=b^\top\Sigma b.
\]

`R_cov=V_total/V_diag`, undefined nếu mẫu số bằng 0. R_cov<1 có thể là giảm nhiễu nhờ covariance; R_cov gần 1 không chứng minh độc lập. Ma trận 96×96 chỉ để phân tích. Không nghịch đảo nó. Covariance sau centering với 32 mẫu có rank tối đa 31.

Đặt P là ma trận block chiếu carrier từ 96 xuống 3 chiều. `C=P Sigma P^T` chứa covariance giữa các scale và ảnh hưởng của covariance nội bộ qua `C_ss`. Báo rank/eigenvalues/condition number trước và sau regularization; condition number ma trận suy biến ghi vô hạn bằng trạng thái có nghĩa, không JSON Infinity.

## 4. Fit covariance và tín hiệu

### 4.1. Clean covariance

Đầu vào `q_cov_fit` là float64 `[N,3]`, hữu hạn, từ các group clean độc lập. `N>=4` chỉ là điều kiện kỹ thuật, không là bảo đảm thống kê. Mốc 256+ group mới là đề xuất lập ngân sách, chưa được cấp dữ liệu hay thực thi.

\[
m_0=N^{-1}\sum_iq_i,\quad
\widehat C=N^{-1}\sum_i(q_i-m_0)(q_i-m_0)^\top,
\]
\[
C_\lambda=(1-\lambda)\widehat C+\lambda\tau I_3,
\quad\tau=\operatorname{tr}(\widehat C)/3,
\quad C_r=C_\lambda+10^{-8}\tau I_3.
\]

Dùng `LedoitWolf(assume_centered=False, store_precision=False)`; lambda lấy từ estimator, không tune trên test. Đây là covariance MLE **1/N**, khác ddof=1 của diagnostics. Shrinkage bảo toàn trace nên có thể tính tau từ `covariance_`. Theo [API chính thức](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html), estimator tự center và ước lượng hệ số shrinkage.

Yêu cầu finite/symmetry, `lambda in [0,1]`, tau>0, Cholesky(Cr) thành công, std_model>0. Nếu toàn bộ q không biến thiên, dừng. Không cộng epsilon tuyệt đối để che một tập fit hỏng. Không tính inverse tường minh. Ghi phiên bản NumPy/SciPy/scikit-learn thực tế; `pyproject.toml` hiện chưa khai báo scikit-learn. Thêm dependency/lock và kiểm thử là việc của bước triển khai, không phải kết quả của bản tài liệu này.

### 4.2. Tín hiệu radioactive

Với mỗi cặp Student pilot độc lập r, dùng cùng kiến trúc, dữ liệu nền, lịch train, mức nhiễm rho, seed train và bộ prompt/seed sinh đánh giá. Khác biệt có chủ đích là dữ liệu ảnh marked so với clean.

\[
\delta^{(r)}=\frac1{n_r}\sum_i
\left[q(x^{marked}_{ri})-q(x^{clean}_{ri})\right],
\qquad\delta=R^{-1}\sum_{r=1}^R\delta^{(r)}.
\]

Mỗi cặp run có trọng số bằng nhau, không để run sinh nhiều ảnh lấn át. Run pilot độc lập với clean-run calibration và final target Students, không chỉ tách prompt. Chốt rho, số run, phương pháp CI và tiêu chí ổn định trước khi fit. Giá trị delta âm ở một số scale được phép nếu vẫn có hướng khả thi với tín hiệu tổng dương.

**Hiện chưa có dữ liệu này trong chuỗi bằng chứng của repo.** Khi không có pilot, có thể làm prototype cùng thuật toán với delta=(1,1,1), `signal_source=equal_signal_prior`, nhãn **R-prior**. Nó tối thiểu hóa nhiễu dưới giả định tín hiệu đều, không chứng minh tối ưu radioactive. Khi pilot đã có nhưng tín hiệu không khả thi/không ổn định, trả FAIL hoặc INCONCLUSIVE; không âm thầm đổi sang prior.

## 5. Tối ưu trọng số có ràng buộc

\[
\max_w J(w)=\frac{w^\top\delta}{\sqrt{w^\top C_rw}},\quad
\mathbf1^\top w=1,\quad 1/6\leq w_s\leq1/2,\quad w^\top\delta>0.
\]

Các cận 1/6 và 1/2 là guardrail nghiên cứu đã chọn cho ứng viên đầu tiên, chưa là nghiệm tối ưu thực nghiệm. Ràng buộc này giới hạn tỷ số weight lớn nhất/nhỏ nhất ở 3. Không suy ra giới hạn tương tự cho năng lượng đóng góp vì q_s còn có variance/covariance khác nhau.

Đặt `v=w/(w^T delta)`. Bài toán tương đương QP lồi

\[
\min_v v^\top C_rv,\quad
v^\top\delta=1,\quad v\geq0,\quad
\ell\mathbf1^\top v\leq v_s\leq h\mathbf1^\top v,
\qquad w=v/(\mathbf1^\top v).
\]

Contract solver dự kiến:

1. Kiểm tra `3*ell<=1<=3*h`, `0<=ell<=h<=1`, Cr SPD và delta hữu hạn.
2. Tìm maximum-signal point: bắt đầu w=ell, phân bổ `1-3ell` theo delta giảm dần, mỗi chiều tối đa h. Đây là nghiệm của bài toán tuyến tính khả thi trên simplex có cận. Nếu maximum signal không dương thì dừng. Các trường hợp sát 0 cần báo không ổn định số, không ép đổi dấu key.
3. Chia delta cho `max(abs(delta))` và Cr cho `trace(Cr)/3` để điều hòa số; các hệ số chia dương không đổi w tối ưu. Lưu delta/Cr nguyên gốc trong state.
4. Dùng điểm khả thi ở bước 2 tạo v0. Dùng SciPy SLSQP, Jacobian objective `2*Cr_scaled*v`, ràng buộc tuyến tính có Jacobian tường minh; đề xuất `ftol=1e-12`, `maxiter=500`.
5. Không tin riêng cờ success. Kiểm tra finite, equality residual <=1e-6, inequality residual >=-1e-6, sum(w) và cận sai số <=1e-6, w^T delta>0, objective hữu hạn. Ghi solver version/status/iterations/residuals và reason nếu fail. Tolerance tính trên bài toán đã scale.
6. Oracle tổng hợp độc lập kiểm tra nghiệm 3D và objective trong test. Không dùng grid search để tune trọng số sau khi xem test thật.

Ví dụ **tổng hợp**, không phải covariance đo từ repo:

\[
C_r=\begin{bmatrix}1&0.8&0\\0.8&1&0\\0&0&0.5\end{bmatrix},
\quad\delta=(0.8,0.8,0.05).
\]

| Reader | w | Signal | Variance | J |
|---|---|---:|---:|---:|
| B0 | (1/3,1/3,1/3) | 0.5500 | 0.455556 | 0.814877 |
| RCAM | (5/12,5/12,1/6) | 0.6750 | 0.638889 | 0.844483 |

Scale 2 ít nhiễu nhưng cũng ít tín hiệu nên giảm weight. Variance tăng, song tỷ lệ signal/noise tăng khoảng 3.63%. Ví dụ này cho thấy chỉ giảm variance chưa đủ; không phải bằng chứng cải thiện TPR thật.

## 6. Score, calibration và mức kết luận

\[
S_R(x)=\frac{w^\top(q(x)-m_0)}{\sqrt{w^\top C_rw}}.
\]

Mẫu số là độ lệch chuẩn theo mô hình fit, không bảo đảm score test có variance 1 hoặc phân phối Gaussian. Với w giữ nguyên, center/rescale dương chỉ đổi thang điểm và giữ AUROC; cải thiện thứ hạng phải đến từ đổi hướng weight.

Freeze baseline fingerprint, m0, Cr, delta và w trước calibration. Trên clean calibration **độc lập**, dùng p-value một phía

\[
p(x)=\frac{1+\#\{i:S_R(x_i^{cal})\geq S_R(x)\}}{n_{cal}+1},
\qquad detect\iff p(x)\leq\alpha.
\]

Ties dùng `>=`; với sorted scores dùng `searchsorted(side='left')`. N=99 mới có độ phân giải 1%, N=999 mới có 0.1%; đây không phải cỡ mẫu chứng minh FPR chính xác. Under H0, calibration và test cần exchangeable (cùng cơ chế lấy mẫu/phân phối); kết quả hợp lệ theo nghĩa marginal, không bảo đảm mọi subgroup hay mỗi calibration set đều đạt đúng alpha. Xem [conformal outlier detection, mục 4.4](https://arxiv.org/html/2107.07511v6#S4.SS4).

Baseline hiện dùng `score > tau`; RCAM lưu p-value/tie policy riêng. Không đổi threshold baseline, không giả định luôn tương đương ở biên hạng/ties. Mỗi key, domain, profile hoặc Reader version thay đổi cần state và calibration đúng provenance. Chốt một primary test hoặc multiple-testing correction trước khi thử nhiều key/domain/Reader.

**Image-level khác model-level.** Để kiểm định Student có học từ dữ liệu marked, chốt `T_run=mean_i S_R(x_run,i)` với cùng số ảnh/prompt/class/seed. Model-level p-value dùng cùng công thức hạng nhưng calibration units là **các clean Student training runs độc lập** với pilot/final runs. Một Student sinh 1.000 ảnh vẫn chỉ là một run. 99 clean calibration runs mới có độ phân giải 1% cho cách kiểm định này; chưa kể final clean runs dùng ước lượng FPR. Không dùng 99 ảnh hoặc 99 checkpoint của cùng một training trajectory thay thế.

Với ít run, chỉ báo delta, effect size và CI theo cặp run ở mức thăm dò. Không tuyên bố model FPR=1%. Cluster bootstrap image-level theo source/group; run-level theo cặp training run, không coi các ảnh trong run là các lần train độc lập.

## 7. State riêng tư và contract tích hợp

Mã mới dự kiến đặt tại `src/kmbc/reader/rcam_lw.py`, `src/kmbc/evaluation/reader_diagnostics.py` và `src/kmbc/evaluation/rcam_cli.py`. Đây là **đường dẫn dự kiến, chưa tồn tại**. CLI mới cần adapter riêng; không đưa state này vào `load_reader()` hiện có vốn chỉ nhận baseline schema version 1. Không sửa baseline frozen manifest hoặc đổi ý nghĩa `fit-reader`.

| API dự kiến | Contract |
|---|---|
| `export_scale_scores(baseline, features)` | q float64 [N,3], ordered metadata và baseline score replay |
| `diagnose(features, baseline, weights)` | Energy/covariance diagnostics; giữ nguyên normalization/mask |
| `fit(q_cov_fit, pilot_delta, provenance)` | State chưa calibration; explicit prior mode khi thiếu pilot |
| `calibrate(state, q_cal, split_receipt)` | State calibration mới, đã xác minh split/provenance |
| `score / pvalue / detect` | Không mutate state; thiếu calibration thì pvalue/detect trả BLOCKED |
| `save / load` | Atomic write, hash kiểm tra, reload tái tạo score và p-value |

State v2 ứng viên có `method=rcam_lw`, `state_schema_version=1`, `reader_candidate_version`, `document_release` ghi phiên bản hướng dẫn được áp dụng và implementation git revision. Đây là schema mới **dự kiến**, khác version tài liệu và baseline serializer version 1.

Manifest/state phải ghi codec/profile/branch, scale order, feature names/schema, key identifier, baseline bundle hash, mask/normalization/carrier fingerprints, split hashes và group ledger, signal_source, per-run pilot provenance, m0, Cr, lambda, tau, epsilon, delta, w, std_model, guardrails, solver settings/residuals, seeds/dependency versions, alpha/ties policy, calibration domain/count/hash và evaluation-unit `image` hoặc `student_run`.

Giữ toàn bộ state, q dumps và calibration arrays ở `outputs/` riêng tư. Key/directions không vào Git hoặc log; key ID không phải master key. Commit schema, fixture tổng hợp và báo cáo aggregate đã kiểm tra. Không copy `private_stage3` vào repo. Hash input JSON có quy tắc rõ: byte hash để xác minh file chuyển giao; canonical JSON UTF-8/sorted keys/compact separators khi muốn fingerprint nội dung bất biến CRLF/LF. Không trộn hai loại hash.

Refit, đổi key/bundle/mask/profile/domain hoặc trọng số phải vô hiệu hóa calibration. Loader từ chối mismatch, state không finite/SPD, thiếu field bắt buộc, sai checksum. Không tự chuyển sang baseline trong cùng receipt: lỗi RCAM được ghi rõ, baseline tiếp tục là arm riêng.

## 8. Nghiệm thu và quyết định sử dụng

B0 là baseline cố định; B1 là B0 center/rescale dương để kiểm tra bất biến AUROC; R là RCAM có pilot Student; R-prior là prototype chưa có pilot. B0/B1/R dùng cùng holdout, nhưng calibration riêng hợp lệ cho từng score và cùng H0. Không lấy ngưỡng raw 1.931972 của B0 áp thẳng lên score đã chuẩn hóa của R.

Primary đề xuất là power phát hiện **Student run** ở rho đã đăng ký, với FPR model-level và số ảnh/run đã khóa. Giữ endpoint V3 hiện có làm baseline; báo RCAM trong một nhánh so sánh riêng, không ghi đè báo cáo dùng ngưỡng M1 gốc.

Trước khi mở test cần đăng ký alpha, rho, số độc lập clean/marked runs, statistic, margin cải thiện, multiplicity, CI method và FPR tolerance theo ngân sách. Đề xuất promotion cần lower bound CI95% của chênh lệch power `(R-B0)` > margin (margin>=0, chốt trước), upper one-sided CI95% của FPR_R <= mức tolerance đã đăng ký, cùng kiểm tra key specificity và độ ổn định qua runs. Không đổi tolerance sau khi xem test để tuyên bố đạt alpha. Tiêu chí nghiêm ở low FPR có thể cần rất nhiều clean runs; thiếu dữ liệu trả INCONCLUSIVE và giữ B0.

Secondary là image AUROC, TPR/FPR kèm số mẫu và CI, matched score shifts, true-key/wrong-key, Teacher/round-trip/Student tách riêng; không gộp mức ảnh và mức run. H/d_eff/covariance là diagnostics, không thay endpoint radioactive. Reader-only không đổi ảnh nên không tuyên bố cải thiện FID/LPIPS. Tokenizer xóa tín hiệu thì RCAM không khôi phục được.

## 9. Nguồn và mức tin cậy

- [Đề xuất nguyên bản](proposals/RCAM_Covariance_VAR_Proposal.md), SHA-256 trong [research_inputs.json](../manifests/research_inputs.json). Bản gốc giữ nguyên bytes; code và tuyên bố smoke-test trong đó là nội dung của nguồn, chưa là kết quả kiểm thử repo. Nếu contract khác nhau, dùng bản đặc tả repo này trong phạm vi Reader-only và giữ quy định V3 cho toàn hệ thống.
- [Ledoit–Wolf 2004](https://doi.org/10.1016/S0047-259X(03)00096-4), [API LedoitWolf](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html), [MLE covariance API](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.empirical_covariance.html): cơ sở estimator, không bảo đảm hiệu quả watermark.
- [Angelopoulos & Bates, conformal prediction](https://arxiv.org/abs/2107.07511): cơ sở calibration dưới exchangeability; không bảo đảm khi đổi miền hoặc tune bằng test.
- [Meintz et al., radioactive watermarks](https://arxiv.org/abs/2506.23731): bối cảnh dấu vết qua student training, không xác nhận RCAM-LW.

Nguồn web được đối chiếu ngày 05/12/2026. Kết quả thực nghiệm repo chỉ lấy từ receipt được liệt kê trong báo cáo readiness; mọi cỡ mẫu, solver setting và gate mới ở đây là kế hoạch triển khai/đăng ký trước.
