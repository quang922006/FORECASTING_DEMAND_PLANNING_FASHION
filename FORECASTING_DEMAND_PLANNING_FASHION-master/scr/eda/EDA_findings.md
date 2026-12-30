# Tóm tắt EDA

**Bài toán:** Tối ưu quyết định nhập hàng theo từng SKU dựa trên dự báo nhu cầu, nhằm giảm tồn kho dư thừa cho doanh nghiệp thời trang online.

Phân tích đầy đủ kèm biểu đồ: `EDA.ipynb` (bản script: `EDA.py`). Số liệu chi tiết: `eda_output.txt`. Dữ liệu từ 07/2012 đến 12/2022.

## Ba kết luận chính

1. **Doanh nghiệp đang thừa hàng rất nhiều.** Khoảng 91% giá trị tồn kho là hàng thừa (810 trên 887 triệu theo giá vốn).
2. **Nguyên nhân trực tiếp là nhập luôn nhiều hơn bán.** Mỗi năm nhập nhiều hơn bán 15–18%, kể cả khi kho đã đầy.
3. **Nhu cầu có quy luật nên dự báo được.** Lượng bán theo mùa rõ rệt và gắn chặt với lịch sử bán gần đây.

> **Hướng giải quyết:** ngừng nhập SKU còn thừa. Chỉ nhập khi tồn xuống dưới điểm đặt hàng lại, với số lượng dựa trên dự báo.

![Nhập, bán và tồn kho](eda_figures/5_flows.png)

## 1. Tồn kho đang ở mức nào?

| Tình trạng SKU | Nghĩa là | Số SKU | Giá trị tồn (triệu) |
|---|---|---:|---:|
| Tồn thừa | Tồn đủ bán hơn 3 tháng | 691 | 588 |
| Hàng chết | 12 tháng không bán được cái nào | 852 | 291 |
| Bình thường | Còn lại | 81 | 8 |

- Tổng tồn tăng liên tục, từ khoảng 33.000 sản phẩm (cuối 2012) lên 198.000 (cuối 2022).
- Streetwear chứa khoảng 81% giá trị hàng thừa.

![Hàng thừa](eda_figures/5_excess.png)

## 2. Nhu cầu có quy luật gì?

| Phát hiện | Số liệu |
|---|---|
| Mùa cao điểm | Tháng 4–6, cao hơn trung bình 34–45% |
| Mùa thấp điểm | Tháng 1, thấp hơn trung bình 44% |
| Sụt giảm lớn | Năm 2019 bán ít hơn 2018 khoảng 40%, đến 2022 chưa hồi phục |
| Bán tập trung | 20% SKU chiếm 82% lượng bán |
| Bán không đều | Chỉ 299 trên 1.624 SKU có nhu cầu đều đặn |

Dữ liệu không cho biết vì sao lượng bán giảm từ 2019.

## 3. Thông tin nào giúp dự báo?

| Hữu ích | Gần như không hữu ích |
|---|---|
| Lượng bán 1–3 tháng gần nhất | Giá, biên lợi nhuận |
| Lượng bán cùng tháng năm ngoái | Khuyến mãi |
| | Đánh giá, lượt truy cập web, số ngày hết hàng |

**Về khuyến mãi:** tháng có khuyến mãi bán ít hơn tháng không có, nhưng lịch khuyến mãi gần như cố định mỗi năm nên có thể chỉ do mùa vụ. Hiện chưa có bằng chứng rằng giảm giá giúp xả hàng tồn.

## 4. Dữ liệu có tin được không?

- **Dùng được:** `units_sold`, `units_received`, `stock_on_hand`. Ba cột này khớp nhau 100%.
- **Không nên dùng:** `stockout_days`, `stockout_flag`, `fill_rate` (hơn nửa số dòng vừa báo hết hàng vừa báo tồn dư) và `reorder_flag` (luôn bằng 0).
- **Cần biết:** `units_sold` chỉ bằng khoảng 31% số lượng trong đơn hàng, ổn định qua mọi năm. Dữ liệu không giải thích lý do, nên không quy đổi ra doanh thu toàn công ty.

## 5. Từ phát hiện đến cách làm

| Phát hiện | Project xử lý thế nào |
|---|---|
| Nhiều tháng SKU không bán | Thêm tháng thiếu với lượng bán 0 |
| SKU ngừng quá 12 tháng khó bán lại | Không dự báo các SKU này |
| Mùa vụ mạnh | Dùng tháng và lượng bán cùng tháng năm ngoái |
| Lượng bán giảm từ 2019 | Thêm biến `post_2019` và `year` |
| Nhiều SKU ít lịch sử | Một mô hình học chung từ mọi SKU |
| Nhu cầu thất thường | Cộng tồn kho an toàn |
| Nhập không nhìn vào tồn hiện có | Chỉ đặt hàng khi tồn xuống tới điểm đặt hàng lại |

## 6. Giới hạn

- Dữ liệu có dấu hiệu là **dữ liệu mô phỏng**, nên kết luận chỉ đúng trong phạm vi bộ dữ liệu này.
- Không có mã cửa hàng, thời gian chờ hàng, chi phí đặt hàng, chi phí lưu kho và đơn vị tiền tệ. Các con số này trong `config.yaml` là giả định.
- Ngưỡng 3 tháng (hàng thừa) và 12 tháng (hàng chết) là quy ước. Đổi ngưỡng thì tỷ lệ 91% cũng đổi.
