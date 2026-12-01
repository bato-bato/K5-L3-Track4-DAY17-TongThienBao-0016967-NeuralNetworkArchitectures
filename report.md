# Day 17 · Kiến trúc mạng nơ-ron trên MNIST

Các lượt phân loại dùng 55.000 ảnh train mỗi seed, 5.000 ảnh validation, 10.000 ảnh test và CPU. Accuracy trong báo cáo tính theo phần trăm. Chênh lệch accuracy tính theo điểm phần trăm (đpt).

## 1. So sánh MLP và CNN

MLP duỗi ảnh thành vector, qua một lớp ẩn ReLU rồi sinh 10 logits. Cross-entropy lấy logsumexp trừ logit của nhãn đúng và lấy trung bình theo batch. `backward()` tính gradient cho các trọng số và bias, sau đó SGD trừ gradient nhân learning rate và xóa gradient để bắt đầu batch kế tiếp.

CNN dùng `unfold` để đưa mỗi vùng ảnh vào một cột. Cùng một bộ kernel nhân với mọi cột, nên bộ dò nét có thể học từ nhiều vị trí mà số trọng số tích chập không tăng theo số vị trí. Hai lần pooling giảm kích thước bản đồ đặc trưng trước lớp phân loại.

Ở seed 0, CNN đạt **98.18%** validation với **9.098** tham số, so với **94.88%** và **50.890** tham số của MLP. CNN dùng ít tham số hơn khoảng 5.59 lần và đạt thêm 3.30 đpt. Khi dịch ảnh validation sang phải 4 pixel, CNN gốc giảm từ 98.18% xuống 61.40%, tương đương 36.78 đpt. Lớp phân loại dùng flatten vẫn phụ thuộc vào vị trí đặc trưng.

Qua ba seed, validation của CNN đạt **98.09 ± 0.12%**, còn MLP đạt **95.25 ± 0.38%**.

## 2. Xáo pixel ở seed 0

| Model | Validation gốc → xáo | Thay đổi validation | Test gốc → xáo |
|---|---:|---:|---:|
| MLP | 94.88% → 95.28% | +0.40 đpt | 95.52% → 95.86% |
| CNN | 98.18% → 94.56% | −3.62 đpt | 98.48% → 94.92% |

Cùng một hoán vị cố định được áp dụng cho train, validation và test. MLP có trọng số theo từng vị trí đầu vào nên có thể học lại ánh xạ sau khi xáo. Hoán vị phá quan hệ lân cận giữa các pixel, làm các vùng nhỏ CNN quan sát ít chứa nét liền nhau hơn.

## 3. Thử từng thay đổi ở seed 0

| Model / cấu hình | `val_acc` | `val_shift4` | Tham số | p95 (ms) | Train (s) |
|---|---:|---:|---:|---:|---:|
| CNN `w8-flatten` | 98.18% | 61.40% | 9.098 | 0.638 | 29.7 |
| CNN `w8-flatten-aug2` | 97.96% | 90.64% | 9.098 | 0.487 | 30.6 |
| CNN `w8-flatten-bn` | 98.16% | 64.16% | 9.146 | 0.691 | 34.0 |
| LSTM `default` | 96.98% | 49.82% | 24.714 | 0.533 | 11.0 |
| Mamba `default` | 96.26% | 39.96% | 18.474 | 8.697 | 206.8 |

Với augmentation, mỗi ảnh trong batch lấy riêng một cặp độ dịch ngang và dọc để mô hình gặp chữ số ở các vị trí khác nhau. Phần lộ ra nhận giá trị nền đã chuẩn hóa `-0.1307 / 0.3081` tương ứng pixel đen. Augmentation chỉ áp dụng trong lúc train.

LSTM đọc lần lượt 28 hàng ảnh và phân loại từ đầu ra ở hàng cuối. So với CNN gốc, LSTM có khoảng 2.72 lần số tham số, train nhanh hơn trên CPU này, nhưng giảm 1.20 đpt trên validation gốc và 11.58 đpt trên validation dịch.

## 4. Cấu hình chọn và kết quả trên test

Ngưỡng `val_acc` ở seed 0 là **97.68%** (98.18% trừ 0.50 đpt). BatchNorm và augmentation đạt ngưỡng. Chọn **CNN `w8-flatten-aug2`** vì có `val_shift4` cao nhất trong hai cấu hình, **90.64%** so với 64.16% của BatchNorm. So với CNN gốc, cấu hình chọn tăng 29.24 đpt trên validation dịch và giảm 0.22 đpt trên validation gốc. Số tham số vẫn là 9.098 và thời gian train seed 0 tăng 0.9 giây.

| Test (%) | CNN gốc seed 0 / 1 / 2 | Gốc, TB ± ĐLC | CNN chọn seed 0 / 1 / 2 | Chọn, TB ± ĐLC |
|---|---:|---:|---:|---:|
| Ảnh gốc | 98.48 / 98.36 / 98.57 | 98.47 ± 0.11 | 98.49 / 98.48 / 98.56 | 98.51 ± 0.04 |
| Dịch phải 2 px | 95.36 / 94.59 / 95.91 | 95.29 ± 0.66 | 97.91 / 97.65 / 97.74 | 97.77 ± 0.13 |
| Dịch phải 4 px | 62.90 / 61.34 / 64.23 | 62.82 ± 1.45 | 92.39 / 91.47 / 89.65 | 91.17 ± 1.39 |

Trên validation qua ba seed, CNN gốc đạt **98.09 ± 0.12%** trên ảnh gốc và **60.33 ± 1.40%** trên ảnh dịch 4 px. CNN chọn đạt lần lượt **97.98 ± 0.07%** và **89.75 ± 1.38%**. Trên test, mức tăng trung bình khi dịch 4 px là **28.35 đpt**, với cải thiện ở cả ba seed. Chênh lệch 0.04 đpt trên test gốc nhỏ so với độ lệch chuẩn giữa các seed. Trung vị p95 của baseline và cấu hình chọn lần lượt là 0.638 và 0.487 ms, với thời gian train trung bình tương ứng 30.0 và 29.0 giây trên máy này. Hai cấu hình dùng cùng kiến trúc khi suy luận.

Rủi ro thực tế là chữ số có thể lệch xa đến mức nét bị cắt khỏi khung. Augmentation đã thử chỉ dịch tối đa 2 pixel mỗi chiều, còn phép đo test dịch sang phải tối đa 4 pixel.

## Bonus · Diffusion

Tiny U-Net dùng self-attention ở độ phân giải 7×7. Trong lúc train, mỗi ảnh lấy ngẫu nhiên một bước nhiễu. Mô hình nhận ảnh có nhiễu và bước tương ứng rồi học dự đoán nhiễu bằng MSE. Lượt bonus dùng 20.000 ảnh train, 3 epoch, seed 0 và CPU. Cả ba lần lấy mẫu dùng cùng checkpoint, cùng seed và DDIM với `eta=1`.

| Lần gọi mạng | Thời gian cho 64 ảnh | Quan sát |
|---:|---:|---|
| 200 | 31.64 s | Nền sạch, nhiều nét liền. Một số hình vẫn khó đọc. |
| 20 | 4.56 s | Nhiều chữ số vẫn nhận ra được, nhưng có thêm nét gãy hoặc méo. |
| 5 | 0.99 s | Nhiễu hạt rõ hơn và nhiều nét bị nhòe hoặc đứt. |

Giảm từ 200 xuống 20 lần gọi rút thời gian khoảng 6.94 lần. Giảm còn 5 lần gọi rút khoảng 31.96 lần, với chất lượng ảnh giảm rõ hơn.
