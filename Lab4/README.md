# Lab 4 — Dịch máy Anh–Việt với LSTM

Đã triển khai ba lựa chọn tương ứng với Bài 1–3: `baseline` (không attention), `bahdanau` và `luong`. Cả ba dùng encoder LSTM hai chiều 3 lớp, decoder LSTM 3 lớp, hidden size 256 mỗi chiều encoder, Adam, teacher forcing, gradient clipping và dừng sớm theo ROUGE-L trên dev.

## Các mô hình và kết quả

| Tên chạy (`--model`) | Bài | Mô tả | Epoch tốt nhất | Dev ROUGE-L | Test ROUGE-L |
|---|---|---|---|---|---|
| `baseline` | Bài 1 | Không attention | 7 | 0.3357 | 0.3426 |
| `bahdanau` | Bài 2 | Additive attention (Bahdanau et al., 2014) | 17 | 0.4086 | 0.4237 |
| `luong` | Bài 3 | Multiplicative attention (Luong et al., 2015) | 16 | 0.3867 | 0.4003 |

Nhận xét: cả hai mô hình có attention đều vượt baseline (Bahdanau +8.1, Luong +5.8 điểm ROUGE-L test), vì decoder không còn phải nén cả câu nguồn vào một vector cố định. Bahdanau nhỉnh hơn Luong trong thiết lập này. Số liệu chi tiết nằm trong `results/` (`summary.csv` và `metrics.json` của từng mô hình). File checkpoint `.pth` không đưa vào repo vì dung lượng lớn.

Dữ liệu: thư mục `data/` không được đưa lên git (bị `.gitignore` của repo bỏ qua). Tải bộ [PhoMT nhỏ](https://drive.google.com/drive/folders/186OAOuSEYEDVcry7WP5UBdqECXo26QAb?usp=drive_link) và đặt `small-train.json`, `small-dev.json`, `small-test.json` vào `Lab4/data/` trước khi chạy.

Cấu trúc: `model.py` (kiến trúc, gồm cả ba biến thể), `dataset.py`, `vocab.py`, `main.py` (huấn luyện/đánh giá), `modal_app.py` (chạy trên Modal), `data/` (PhoMT nhỏ).

## 1. Tạo môi trường và cài thư viện

Mở PowerShell tại thư mục `Lab4`:

```powershell
cd D:\DeepLearning\Lab4
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Cài PyTorch theo hướng dẫn chính thức phù hợp với máy của bạn nếu lệnh cài đặt mặc định không chọn đúng bản CUDA. Nếu không có GPU, chương trình tự chạy bằng CPU.

## 2. Chạy từng bài

Thư mục dữ liệu mặc định là bộ PhoMT nhỏ đã tải trong `Lab4\small-PhoMT-20261203T082955Z-1-001\small-PhoMT`, và chương trình tự tìm `small-train.json`, `small-dev.json`, `small-test.json` bên trong.

```powershell
python main.py --model baseline
python main.py --model bahdanau
python main.py --model luong
```

Chạy thử ít epoch hoặc đổi batch size:

```powershell
python main.py --model bahdanau --epochs 2 --batch-size 16 --eval-batch-size 32
```

Mặc định batch size train/eval là 32. Nếu gặp lỗi thiếu VRAM, giảm `--batch-size` xuống 16 hoặc 8; có thể giảm riêng `--eval-batch-size` nếu cần.

Nếu bạn đặt dữ liệu ở nơi khác, truyền thư mục chứa ba file JSON:

```powershell
python main.py --model bahdanau --data-dir "D:\duong-dan\PhoMT"
```

Có thể xem thêm tùy chọn bằng `python main.py --help`.

## 3. Kết quả

Mỗi mô hình lưu checkpoint tốt nhất theo ROUGE-L dev và chỉ số test ở:

```text
checkpoints\baseline\best_model.pth
checkpoints\baseline\metrics.json
checkpoints\bahdanau\best_model.pth
checkpoints\bahdanau\metrics.json
checkpoints\luong\best_model.pth
checkpoints\luong\metrics.json
```

ROUGE-L test được tính sau khi chọn checkpoint tốt nhất bằng dev. Không dùng test để chọn mô hình.

## 4. Chạy trên Modal A100

Modal cần tài khoản có phương thức thanh toán hợp lệ để cấp GPU. A100 được yêu cầu trong `modal_app.py`; dataset và checkpoint lưu trong Volume bền vững `lab4-phomt`.

### Cài CLI và đăng nhập

Trong PowerShell, tại thư mục `Lab4`:

```powershell
python -m pip install modal
modal setup
```

`modal setup` mở trang đăng nhập/ủy quyền. Hoàn tất bước đó trước khi tiếp tục.

### Tạo Volume và tải dữ liệu lên

```powershell
modal volume create lab4-phomt --version 2
modal volume put lab4-phomt ".\small-PhoMT-20261203T082955Z-1-001\small-PhoMT" /phomt/
modal volume ls lab4-phomt /phomt
```

Lệnh tải lên chỉ cần chạy một lần, trừ khi thay dữ liệu.

### Khởi chạy một mô hình

```powershell
modal run modal_app.py --model baseline
modal run modal_app.py --model bahdanau
modal run modal_app.py --model luong
```

Nếu một Modal client bị ngắt nhưng checkpoint còn trong Volume, tiếp tục từ checkpoint tốt nhất bằng `--resume`; thêm `--detach` để job không bị dừng khi client mất kết nối:

```powershell
modal run --detach modal_app.py --model luong --resume
```

Mặc định Modal cấp A100, batch size 64 và tối đa 20 epoch. Có thể giảm batch size nếu gặp lỗi bộ nhớ:

```powershell
modal run modal_app.py --model bahdanau --epochs 20 --batch-size 32 --eval-batch-size 32
```

### Tải kết quả về máy

Ví dụ tải checkpoint và metrics của baseline:

```powershell
New-Item -ItemType Directory -Force .\results\baseline | Out-Null
modal volume get lab4-phomt /checkpoints/baseline/best_model.pth .\results\baseline\best_model.pth
modal volume get lab4-phomt /checkpoints/baseline/metrics.json .\results\baseline\metrics.json
```

Đổi `baseline` thành `bahdanau` hoặc `luong` để tải kết quả của mô hình khác.
