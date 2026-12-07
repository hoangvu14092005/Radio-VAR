# Bản lưu đầy đủ · 06/12/2026

`results.zip.aesgcm` chứa nguyên byte ZIP Colab, gồm 90 file của cả ba lượt. Đã đọc CRC toàn bộ, đối chiếu SHA-256 ZIP và public JSON với Colab, xác minh mọi file sau giải nén, toàn bộ hash ảnh trong 16 cặp, tập ID/dose, 5 file nguồn/manifest với commit thực thi và bảng kết quả hai dose. Đã giải mã thử bản mã từ đĩa và khớp hash ZIP gốc. Kiểm tra local chỉ dùng I/O, không chạy lại tính toán mô hình. [Hash và biên bản](../../reports/metrics/embedding_sanity_20261206.json).

Khóa phục hồi AES-256 nằm ngoài Git ở `~/.config/Radio-VAR/recovery/sanity_gpu_v2_20261206.key`. Chủ repo cần sao lưu khóa vào nơi quản lý khóa riêng để có thể phục hồi trên máy khác. Bản rõ và cây thư mục đã giải nén nằm dưới `outputs/sanity_embedding_20261206/archive/` trên máy thực hiện.

Phục hồi từ root repo với Python và cryptography, chọn thư mục đích riêng. 12 byte đầu là nonce, phần còn lại gồm ciphertext và tag GCM, không có AAD.

```python
from pathlib import Path
from hashlib import sha256
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
key = (Path.home()/'.config/Radio-VAR/recovery/sanity_gpu_v2_20261206.key').read_bytes()
blob = Path('archives/sanity_gpu_v2_20261206/results.zip.aesgcm').read_bytes()
data = AESGCM(key).decrypt(blob[:12], blob[12:], None)
assert sha256(data).hexdigest() == 'ffd0f3886120ee5083b25d4e701fde38f999322c0ef13867b63bbf0239dbae70'
with Path('Sanity_GPU_v2_results.private.zip').open('xb') as target:
    target.write(data)
```
