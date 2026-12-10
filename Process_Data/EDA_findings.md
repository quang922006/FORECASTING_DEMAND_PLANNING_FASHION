# EDA – Tóm tắt phát hiện và quyết định

Nguồn: `raw_data/Data`. Biến mục tiêu: `inventory.units_sold`, grain (`product_id`, tháng).
Code: `EDA.ipynb` (bản script: `EDA.py`). Hình: `eda_figures/`. Log đầy đủ: `eda_output.txt`.

## 1. Đối soát nguồn

- `units_sold` bằng khoảng **31%** số lượng đặt trong `order_items` (không tính đơn hủy). Tỷ lệ này ổn định theo mọi category (trung vị 0,310–0,314) và theo mọi năm 2012–2022 (0,310–0,319). Tương quan giữa hai nguồn là 0,988.
- Vì vậy `units_sold` là một phiên bản thu nhỏ có hệ số gần như cố định của số lượng đặt hàng, không phải một nguồn mâu thuẫn. Chọn nó làm biến mục tiêu là an toàn. Các đặc trưng lấy từ `order_items` vẫn dùng được, vì có cùng hình dạng.
- Công thức `tồn[t] = tồn[t-1] + nhập − bán` khớp 100% (58.623 dòng).
- `sales.Revenue` bằng 1,154 lần doanh thu thuần của `order_items` và 1,048 lần `payments` (tương quan 0,99). Không dùng `sales.csv` cho bài toán này.

## 2. Chất lượng dữ liệu

- Không có dòng trùng. Giá trị thiếu chỉ có ở `promo_id` (61,3%, nghĩa là không có khuyến mãi), `promo_id_2` (chỉ 206 dòng có giá trị) và `applicable_category` (80%, nghĩa là áp dụng toàn sàn).
- `days_of_supply` được tính đúng bằng `stock / (sold/30)` (khớp 100%). Đây là cột dẫn xuất. Chỉ được dùng giá trị của tháng trước.
- `stockout_flag` trùng hoàn toàn với `stockout_days > 0`. `reorder_flag` luôn bằng 0, nên bỏ.
- `stockout_days` **không liên quan đến mức tồn kho**: tỷ lệ hết hàng là 69% ở nhóm tồn thấp nhất và 66% ở nhóm tồn cao nhất, trong khi tồn kho không bao giờ dưới 3. 50,6% dòng vừa bị gắn cờ hết hàng vừa bị gắn cờ tồn dư. Cột này trông giống nhiễu ngẫu nhiên.
- `fill_rate` chỉ khớp với `1 − stockout_days/số ngày` ở 55,5% số dòng.

## 3. Vòng đời SKU

- Có 2.412 SKU trong `products`. Chỉ 1.624 SKU có dữ liệu tồn kho. 788 SKU còn lại chưa từng bán.
- Số tháng có dữ liệu mỗi SKU: trung vị 27, ít nhất 1, nhiều nhất 126. 24,8% SKU có dưới 12 tháng, 45,8% có dưới 24 tháng.
- Có 7.099 khoảng khuyết, tổng cộng 25.456 tháng. 80,2% SKU có ít nhất một khoảng khuyết. Độ dài khoảng khuyết: trung vị 2 tháng, p95 là 12, dài nhất 97. Tháng khuyết đúng là tháng không bán: chỉ 1,1% tháng có đơn hàng mà không có dòng tồn kho.
- 73,9% SKU kết thúc trước 2022-12. Vì vậy lưới tháng chạy từ tháng đầu đến **tháng cuối của từng SKU**, không kéo đến 2022-12. Lưới có 85.703 dòng, 29,7% trong đó là tháng bán bằng 0.

## 4. Mẫu hình nhu cầu

- **Mùa vụ mạnh:** đỉnh từ tháng 4 đến tháng 6 (chỉ số 1,34–1,45), đáy tháng 1 (0,56). Tự tương quan ở độ trễ 12 tháng là 0,92.
- **Gãy cấu trúc 2018–2019:** tổng doanh số giảm khoảng một nửa, trong khi số SKU đang bán lại tăng. Nghĩa là doanh số trung bình mỗi SKU giảm mạnh. Mô hình huấn luyện trên toàn bộ lịch sử sẽ dự báo quá cao.
- Outdoor có đỉnh đơn lẻ vào tháng 12 hằng năm.
- Phân loại ADI/CV²: intermittent 449, erratic 407, lumpy 359, smooth 299, quá ít dữ liệu 110. Đa số SKU có nhu cầu không đều.
- Phân tích ABC: 20% SKU hàng đầu chiếm 82,1% doanh số. Nhóm A có 297 SKU, B có 366, C có 961.

## 5. Động thái tồn kho

- Tỷ lệ `units_received / units_sold` luôn nằm trong khoảng **1,00 đến 1,30** (trung vị 1,08). Tương quan cùng tháng là 0,998, và tháng nào có dữ liệu cũng có hàng nhập. Lượng nhập được sinh ra từ lượng bán của chính tháng đó, không phải đơn đặt hàng có lead time.
- Do nhập luôn lớn hơn hoặc bằng bán, **tồn kho không bao giờ giảm**. Vòng quay tồn kho dưới 1 lần mỗi năm ở mọi category (0,72–1,09).
- Hệ quả: tồn kho dự báo xấp xỉ `tồn[t-1] + (hệ số nhập − 1) × bán_dự_báo[t]`, với hệ số nhập khoảng 1,09. Độ khó của bài toán nằm hoàn toàn ở việc dự báo `units_sold`.

## 6. Khuyến mãi và giá

- 50 chương trình: 40 áp dụng toàn sàn, 5 cho Streetwear, 5 cho Outdoor. 38,7% dòng đơn có giảm giá. Tỷ lệ giảm đúng (`discount_amount / (unit_price × quantity)`) có trung vị 15%, tối đa 20%.
- Tháng có khuyến mãi lại có doanh số **thấp hơn** tháng không có, từ −9% đến −20%. Trong cùng một SKU, tỷ lệ là 0,76. Có thể khuyến mãi hay rơi vào mùa thấp điểm. Đây là giả thuyết, chưa kiểm chứng.
- Độ co giãn theo giá trong cùng SKU là −0,03, gần bằng 0. Giá gần như không ảnh hưởng đến doanh số.

## 7. Bảng phụ

- Tỷ lệ hoàn trả là 3,6–3,9%, gần như bằng nhau ở mọi category. Hàng trả về sau 5 đến 31 ngày, trung vị 18. Lý do chính là sai size (35%).
- Rating: 72% là 4–5 sao. Không có tương quan với doanh số tháng sau (−0,07).
- `web_traffic` tương quan yếu với doanh số (0,24 cùng tháng). Không đáng đưa vào mô hình.

## 8. Đặc trưng

- Mạnh nhất: `rolling_mean_3` (0,874), `lag_1` (0,864), `lag_2` (0,840), `lag_12` (0,766). Lag 12 có ý nghĩa nhờ mùa vụ.
- `received_prev` trùng với `lag_1` (tương quan 1,0), nên bỏ.
- Gần như không có tác dụng: `promo_days`, `price`, `margin`, `sessions_prev`, `rating_prev`, `stockout_prev` (|ρ| < 0,11).
- Các lag và rolling đa cộng tuyến với nhau (ρ > 0,9). Mô hình cây xử lý được, nhưng hồi quy tuyến tính thì cần chọn bớt.

## 9. Quyết định cho Bước 1–3

| Bước | Quyết định |
|---|---|
| 1 | Lưới từ tháng đầu đến tháng cuối của từng SKU. Tỷ lệ giảm giá tính theo giá trị dòng. Giá lấy từ giá thực tế trung bình tháng. |
| 2 | **Bỏ hiệu chỉnh nhu cầu.** `stockout_days` và `fill_rate` không đáng tin, nên dùng `units_sold` gốc. |
| 3 | Bỏ `received_prev`, `reorder_flag`, `days_of_supply` cùng tháng. Thêm biến xử lý gãy cấu trúc (năm, hoặc chỉ train từ 2019). Cân nhắc biến đổi `log1p` cho biến mục tiêu. Cân nhắc mô hình riêng cho nhóm SKU nhu cầu không đều và nhóm có ít lịch sử. |
| Đánh giá | Train đến 2021-12, test 2022-01 → 2022-12 (7.018 dòng, 772 SKU). Thước đo: WAPE và bias. |

**Giả định và giới hạn:** dữ liệu có dấu hiệu là dữ liệu tổng hợp: tỷ lệ cố định 31%, nhập bằng bán nhân hệ số 1,0–1,3, cờ hết hàng như nhiễu. Không có lead time nhà cung cấp. Kết quả chỉ đúng trong phạm vi cách bộ dữ liệu này được tạo ra.
