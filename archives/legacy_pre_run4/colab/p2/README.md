# Bàn giao P2 cho Colab mới

**Bản 1.0 · 07/12/2026 · Đang dừng ở P2.** Chỉ bắt đầu lại khi có lệnh chạy tiếp. Dùng một notebook mới và một runtime Colab Free T4 mới, ngân sách 0 đồng. Phần tính toán chạy trên CUDA. Dừng sau hai bảng nghiệm thu P2, trước P3 và huấn luyện M1/M2.

**Kết quả sau khi khôi phục.** P2 đã chạy đủ 632 lượt, xuất hai bảng và ghi quyết định `NO_WINNER`. Các mốc 417 và hướng dẫn bên dưới ghi lại trạng thái bàn giao trước lần chạy tiếp. [Báo cáo P2 đầy đủ](../../reports/p2_acceptance_20261207.md)

[Kế hoạch phục hồi P2 v1.2](../../docs/p2_recovery_implementation_plan.md) phân công một người kiểm cache và chạy F3, người còn lại chuẩn bị và chạy đối chứng BitMark. Các lệnh bên dưới phục vụ lượt P2 lịch sử, dùng làm tham chiếu khi xác minh và lập phiên mới.

Đọc [hướng dẫn dành cho hai người](../../docs/p2_g0_g3_parallel_runbook.md) để chuẩn bị và chạy cùng ledger 24 prompt/seed, rồi dừng ở G3.

## Tiến độ đã xác minh

| Phần | Đã lưu | Tổng dự kiến |
|---|---:|---:|
| Ảnh clean lấy thống kê chuẩn hóa | 32 | 32 |
| Ảnh clean hiệu chuẩn ngưỡng | 100 | 100 |
| Nhóm prompt/seed đánh giá đủ 5 biến thể | 57 | 100 |
| Lượt trích đặc trưng đã lưu | 417 | 632 |

Mỗi nhóm đánh giá gồm một ảnh clean và bốn ảnh có nhúng. Mỗi lượt lưu đặc trưng cho sáu điều kiện ảnh clean, JPEG, resize, crop, blur và noise. Còn `eval-057` đến `eval-099`, tương ứng **215 lượt**. Lượt cuối đã lưu là `eval-056 / F3_s2_s12_norm`. Lần kết nối lại gần nhất, Colab báo từ chối cấp GPU do giới hạn sử dụng. Chưa tính hai bảng nghiệm thu và chưa chốt feature/scale.

## Tệp khôi phục

- Bản ZIP `P2-checkpoint-417.private.zip` nằm trong kho riêng ngoài repo, dung lượng **1.027.944 byte**.
- SHA-256 `f4cf469d865ff7131470b170ce691e41533c894531f1499fbcd4cf900fb23149`. Đã kiểm tra CRC và đủ **421 mục** gồm 417 feature tensors, `identity.json`, `ledger.json`, `execution.json` và `keys.private.pt`.
- Cùng thư mục có bản mã hóa `checkpoint-417.encrypted.txt` và công cụ `verify_snapshot.py`. Dùng bản ZIP để khôi phục. Bản mã hóa chỉ là dự phòng cục bộ, cần khóa giải mã cùng thư mục. Giữ ZIP, khóa và dữ liệu từng ảnh ngoài Git và notebook chia sẻ.
- `RUNNING` trong `execution.json` là trạng thái lúc chụp checkpoint. Biên nhận lưu `Tesla T4`, `torch 2.11.0+cu130`, CUDA 13.0 và 0 bước optimizer. Các hash cấu hình, worker, profile, module và manifest trong `identity.json` đã đối chiếu khớp mã nguồn.

## Khôi phục khi được yêu cầu

1. Tạo notebook Colab trống, chọn **T4 GPU** và kết nối. Nếu Colab từ chối cấp GPU, dừng tại đây và giữ bản lưu. Sau khi T4 sẵn sàng, upload ZIP từ máy vào `/content` bằng bảng **Files** của notebook mới. Quy trình này dùng file cục bộ nên có thể khôi phục độc lập với notebook, runtime và Drive của phiên trước.
2. Chạy ô khôi phục dưới đây. Ô xác thực toàn bộ ZIP trước khi giải nén và yêu cầu một thư mục trạng thái mới.

```python
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

root = Path('/content/Radio-VAR')
state = Path('/content/p2_state_private')
archive = Path('/content/P2-checkpoint-417.private.zip')
generation_rev = '4d87a8cdda802495ec03d1450bd9e787a60e7c85'
metrics_rev = 'b3aec96a45e80cb96cd4d33ce4cd71ae54b66f34'
expected_sha = 'f4cf469d865ff7131470b170ce691e41533c894531f1499fbcd4cf900fb23149'

gpu = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True
).strip()
assert gpu == 'Tesla T4', gpu
assert hashlib.sha256(archive.read_bytes()).hexdigest() == expected_sha
with ZipFile(archive) as bundle:
    assert len(bundle.namelist()) == 421 and bundle.testzip() is None
    receipt = json.loads(bundle.read('execution.json'))
    assert receipt['completed_variants'] == 417 and receipt['total_variants'] == 632
    assert receipt['source_revision'] == generation_rev and receipt['optimizer_steps'] == 0
    assert {'identity.json', 'ledger.json', 'keys.private.pt'} <= set(bundle.namelist())
    state.mkdir(mode=0o700, exist_ok=False)
    bundle.extractall(state)
assert len(list((state / 'features').glob('*/*.pt'))) == 417
print('P2 checkpoint 417/632 đã khôi phục')
```

3. Nạp môi trường và checkpoint mô hình đúng phiên bản. Chốt thời gian phiên theo GPU miễn phí thực tế. Ví dụ dưới đây đặt trần 20 phút cho riêng bước cài đặt, tính từ khi bắt đầu ô. Lệnh provision xác thực trọng số Infinity, VAE và T5 theo manifest.

```python
subprocess.run([
    'git', 'clone', '--branch', 'codex/sanity-embedding-gradient',
    'https://github.com/hoangvu14092005/Radio-VAR.git', str(root)
], check=True)
subprocess.run(['git', '-C', str(root), 'checkout', '--detach', generation_rev], check=True)
launcher = [sys.executable, '-u', str(root / 'scripts/colab_p2.py'), '--root', str(root)]
subprocess.run([*launcher, '--provision-only', '--deadline', str(time.time() + 1200)], check=True)
```

4. Chạy sinh phần còn thiếu với `--generate`. Worker kiểm tra ledger, khóa và cấu hình gốc, đếm lại các file trên đĩa và bỏ qua lượt đã có. Mốc xác nhận chạy tiếp là `P2_FEATURE 418 / 632 eval-057 clean`. Có thể chạy nhiều phiên Colab Free nối tiếp bằng checkpoint mới nhất đã kiểm tra.

```python
# Ví dụ để dành 75 phút cho phiên sinh ảnh. Điều chỉnh theo ngân sách đã duyệt.
deadline = time.time() + 75 * 60
assert len(list((state / 'features').glob('*/*.pt'))) >= 417
assert (state / 'keys.private.pt').is_file()
assert 'p2_job' not in globals() or p2_job.poll() is not None
with (state / 'run.log').open('a', encoding='utf-8') as log:
    p2_job = subprocess.Popen([
        *launcher, '--generate', '--persistent-dir', str(state), '--deadline', str(deadline)
    ], stdout=log, stderr=subprocess.STDOUT)
print('P2 worker PID', p2_job.pid)
```

Theo dõi `run.log` và `execution.json`. Sao lưu định kỳ `identity.json`, `ledger.json`, `execution.json`, `keys.private.pt` và toàn bộ `features/*/*.pt` vào ZIP riêng ngay trong phiên. Đọc biên nhận trước khi lấy danh sách feature nếu worker còn đang ghi. Sau khi tải về máy, kiểm tra CRC, hash, mốc lượt và số file thực tế. Giữ checkpoint 417 đến khi bản mới qua kiểm tra. Nếu sang phiên thứ ba, cập nhật tên, hash và số lượt trong ô khôi phục theo bản mới nhất đã xác minh.

## Nghiệm thu P2

Chờ worker kết thúc với `COMPLETE`, `632/632`, CUDA và 0 bước optimizer. Chuyển sang commit chấm điểm `b3aec96a45e80cb96cd4d33ce4cd71ae54b66f34`. Giữ nguyên đường dẫn dữ liệu khôi phục và chạy cả bốn cấu hình theo [giao thức nghiệm thu](../../docs/p2_evaluation_protocol.md).

```python
receipt = json.loads((state / 'execution.json').read_text())
assert receipt['status'] == 'COMPLETE'
assert receipt['completed_variants'] == receipt['total_variants'] == 632
assert receipt['compute_device'] == 'cuda' and receipt['optimizer_steps'] == 0
subprocess.run(['git', '-C', str(root), 'checkout', '--detach', metrics_rev], check=True)
subprocess.run([
    *launcher, '--metrics', '--persistent-dir', str(state), '--deadline', str(time.time() + 900)
], check=True)
```

Tải về `acceptance_tables.docx`, `metrics_summary.csv`, `dim_balance_summary.csv`, `decision.json`, các biểu đồ và bản riêng `per_image_scores.parquet`. Kiểm tra mỗi CSV đủ **48 tổ hợp** (4 cấu hình × 6 điều kiện × 2 cách tính trọng số) và Parquet đủ **33.600 hàng**. Đề xuất feature/scale theo `decision.json` và số liệu thực thi, kể cả trường hợp mọi cấu hình đều rớt ngưỡng. Dừng trước P3.
