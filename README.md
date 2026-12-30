# Nhuộm H&E ảo sinh thiết tiêu hóa: CycleGAN

Gói này train mô hình CycleGAN, một trong bốn mô hình của đề tài (Virtual H&E GI). Mỗi mô hình có một repo riêng.

## Mô hình

CycleGAN chuyển ảnh chưa nhuộm (`tho`) thành ảnh H&E ảo (`he`) mà không cần ảnh ghép cặp. Mã gốc là của tác giả CycleGAN, xem [THIRD_PARTY.md](THIRD_PARTY.md).

Cần train 5 fold, chia theo bệnh nhân. Mỗi fold train từ đầu 41.000 bước, batch 4, ảnh 384 × 384, float32. Mọi thiết lập đã khóa. Xin đừng đổi, kể cả khi thiếu bộ nhớ, vì bốn mô hình phải được so sánh công bằng.

Mỗi fold cho 8 tệp mạng sinh: ở các bước 10.250, 20.500, 30.750 và 41.000, mỗi bước một bản `ema` và một bản `raw`.

## Máy cần có

- Mac Studio chip Apple, macOS 14 trở lên, Python 3.12 bản arm64. Máy Linux có GPU NVIDIA cũng chạy được.
- Đĩa trống khoảng 150 GB cho dữ liệu 5 fold, tính cả tệp tải về (bốn gói dùng chung), cộng 10 GB cho kết quả của gói này.
- Bộ nhớ: trên GPU A100, mô hình này dùng cao nhất gần 28 GB. Trên Mac chưa đo; `kiem_tra.py` sẽ đo.

| Bộ nhớ của Mac | Chạy được gì |
|---|---|
| 32 GB | Không đủ: macOS chỉ cho GPU dùng một phần bộ nhớ |
| 64 GB | Riêng mô hình này |
| 96 GB | Riêng mô hình này, còn dư; không đủ cho cả bốn mô hình cùng lúc |
| 256 GB | Cả bốn mô hình cùng lúc (tổng khoảng 125 GB khi đo trên A100) |

**Thời gian:** trên A100, mỗi fold mất 4,8 giờ khi chạy một mình. Chưa có số đo trên Mac. Bốn mô hình chạy cùng lúc phải chia nhau GPU, nên mỗi mô hình sẽ chậm hơn khi chạy riêng.

Máy Mac ít bộ nhớ (16 đến 24 GB) chỉ dùng để thử mã: làm theo [THU_TREN_MAC_IT_BO_NHO.md](THU_TREN_MAC_IT_BO_NHO.md), không theo các bước dưới đây.

## Cài đặt

Đặt bốn repo cạnh nhau trong cùng một thư mục. Mở Terminal trong thư mục `vhe-cyclegan`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
```

Nếu chưa có Python 3.12: `brew install python@3.12`. Mỗi lần mở Terminal mới, chạy lại `source .venv/bin/activate`.

## Kiểm tra máy

Chạy được ngay, chưa cần dữ liệu:

```bash
python kiem_tra.py --gia-lap
```

Lệnh này kiểm tra thư viện, so kết quả GPU với CPU, train thử vài bước, lưu, chạy tiếp, rồi ước tính thời gian. Chỉ train khi thấy `KẾT LUẬN: ĐẠT`. Nếu chưa đạt, gửi lại tệp `logs/kiem_tra.json`.

Muốn biết thời gian khi chạy cả bốn mô hình, chạy lệnh này ở bốn cửa sổ cùng lúc.

## Tải dữ liệu

Tải toàn bộ tệp (gồm cả `SHA256SUMS.txt`) từ đường dẫn được gửi riêng, để trong thư mục `Downloads` hoặc `../vhe-data`, không cần giải nén. Rồi chạy:

```bash
python tai_du_lieu.py
python kiem_tra.py
```

Nếu để dữ liệu ở chỗ khác, chỉ rõ thư mục: `python tai_du_lieu.py --tu /đường/dẫn/thư-mục`.

Dữ liệu sau khi kiểm tra và giải nén nằm ở `../vhe-data`. Bốn gói dùng chung thư mục này, nên chỉ cần tải và chạy `tai_du_lieu.py` một lần, ở một gói bất kỳ.

Dữ liệu chỉ có phần train và val. Ảnh test không được gửi kèm. Xin không chia sẻ dữ liệu.

## Train

Train cả 5 fold, lần lượt từng fold:

```bash
python chay_tat_ca.py
```

Hoặc chỉ một fold (0 đến 4):

```bash
python train.py --fold 0
```

Để train bốn mô hình cùng lúc, mở bốn cửa sổ Terminal, mỗi cửa sổ một gói, và chạy `python chay_tat_ca.py` trong từng cửa sổ.

Kết quả nằm trong `runs/fold_0` đến `runs/fold_4`. Tiến độ in ra mỗi 500 bước và ghi vào `log.jsonl` mỗi 50 bước.

## Chạy tiếp khi bị ngắt

Chạy lại đúng lệnh cũ. Fold đã xong được bỏ qua, fold dở chạy tiếp từ lần lưu gần nhất.

Chương trình lưu sau mỗi 500 bước hoặc 15 phút, tùy cái nào đến trước. Muốn dừng, nhấn `Ctrl+C` một lần và chờ dòng báo đã lưu.

Khi đang train dở, xin đừng sửa mã, cập nhật repo, đổi dữ liệu hoặc xóa `latest.pt` và `latest_previous.pt`.

## Gửi kết quả về

Sau khi một fold xong:

```bash
python dong_goi_ket_qua.py --fold 0
```

Làm tương tự với fold 1, 2, 3, 4. Gửi lại các tệp trong thư mục `results`, gồm cả tệp `.sha256`. Gói kết quả không chứa ảnh bệnh nhân.

## Lỗi thường gặp

| Thông báo | Cách xử lý |
|---|---|
| Python chạy qua Rosetta, hoặc không tìm thấy GPU | Cài Python 3.12 bản arm64, xóa `.venv`, cài lại |
| Sai phiên bản thư viện | Chạy lại `python -m pip install -r requirements.lock` |
| `PYTORCH_ENABLE_MPS_FALLBACK` đang bật | `unset PYTORCH_ENABLE_MPS_FALLBACK` |
| Phép tính không đạt | Cập nhật macOS, chạy lại `kiem_tra.py`; nếu vẫn lỗi, gửi `logs/kiem_tra.json` |
| Hết bộ nhớ (`out of memory`) | Đóng bớt ứng dụng hoặc chạy ít mô hình cùng lúc hơn, rồi chạy lại lệnh cũ. Không giảm batch |
| Sai SHA-256, hoặc thiếu dữ liệu một fold | Tải lại tệp của fold đó rồi chạy lại `python tai_du_lieu.py`; nếu vẫn sai, báo cho nhóm |
| `DỪNG: loss hoặc trọng số không còn hữu hạn` | Không đổi thiết lập. Gửi `log.jsonl` và `non_finite.json` trong thư mục của fold |
| Từ chối vì thiết lập, dữ liệu hoặc mã đã thay đổi | Khôi phục đúng bản ban đầu, rồi chạy lại |
| Mọi checkpoint đều hỏng | Giữ nguyên thư mục fold và báo cho nhóm |
