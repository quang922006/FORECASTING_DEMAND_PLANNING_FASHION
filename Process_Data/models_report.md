# Báo cáo mô hình – dự báo `units_sold` và tồn kho

Code: `models.ipynb` (bản script: `models.py`). Kết quả: `model_outputs/`. Log đầy đủ: `model_outputs/run_log.txt`.

## Các bước đã làm

1. **Dựng lưới tháng.** Mỗi SKU chạy từ tháng đầu tiên đến 2022-12, tổng 135.972 dòng. Tháng không có dòng tồn kho được điền bán = nhập = 0, tồn giữ nguyên.
2. **Quy tắc chọn dòng để dự báo, không dùng thông tin tương lai.** Một dòng chỉ được dự báo nếu SKU đã bán trong 12 tháng trước đó. Có 90.706 dòng đủ điều kiện.
   - Bỏ ra: tháng ra mắt (1.624 dòng, chiếm 1,44% lượng bán) và các lần bán sau hơn 12 tháng im lặng (405 dòng, 0,07%).
3. **Đặc trưng (28 biến).**
   - Lag 1, 2, 3, 6, 12; trung bình trượt 3, 6, 12 tháng; độ lệch chuẩn trượt 6 tháng; trung bình trượt mũ (EWM).
   - Tỷ lệ tháng bán = 0 trong 6 tháng gần nhất; số tháng kể từ lần bán cuối.
   - Tháng, năm, cờ sau 2019, tuổi SKU, cờ SKU mới.
   - Thuộc tính sản phẩm; tín hiệu của cả category (lag 1, lag 12, trung bình 3 tháng).
   - Nhóm ABC và nhóm ADI/CV², chỉ tính trên dữ liệu trước 2021 (trước tập validation).
4. **Baseline:** naive (lấy tháng trước), trung bình 3 tháng (MA3), seasonal naive (lấy cùng tháng năm trước), SBA (Croston hiệu chỉnh, α = 0,1).
5. **Gradient boosting toàn cục:** `HistGradientBoostingRegressor(loss="poisson")` của sklearn. Hai biến thể: huấn luyện trên toàn bộ lịch sử, và chỉ từ 2019. Ngoài ra thử mô hình kết hợp (hybrid) và trung bình với SBA.
6. **Kiểm định rolling-origin, chia 3 phần:** mỗi tháng huấn luyện lại một lần trên mọi dữ liệu trước tháng đó, rồi dự báo trước 1 tháng.
   - **Validation 2021** (10.001 dòng, 977 SKU): dùng để chọn mô hình và hiệu chỉnh khoảng dự báo.
   - **Test 2022** (9.261 dòng, 934 SKU, tổng lượng bán 48.820): chỉ chấm điểm mô hình đã chọn, không dùng để chọn gì.
7. **Dự báo tồn kho:** `tồn[t] = tồn[t-1] + (k − 1) × bán_dự_báo[t]`, với k = 1,1715 (tổng nhập / tổng bán trên tập train).

## Kết quả

| Mô hình | WAPE validation 2021 | WAPE test 2022 | Bias test |
|---|---|---|---|
| **HGB full** (chọn trên validation) | **0,419** | **0,368** | −0,032 |
| HGB from 2019 | 0,431 | 0,380 | −0,030 |
| Hybrid (HGB / SBA) | 0,459 | 0,388 | −0,018 |
| naive (lag_1) | 0,504 | 0,476 | +0,008 |
| Avg (HGB + SBA) | 0,529 | 0,491 | +0,025 |
| MA3 | 0,565 | 0,512 | +0,016 |
| seasonal naive | 0,660 | 0,680 | +0,122 |
| SBA | 0,733 | 0,710 | +0,082 |

- HGB full được chọn trên validation. Trên test, nó vẫn đứng đầu và thứ hạng các mô hình giữ nguyên, nên lựa chọn này không phải do may mắn trên tập test.
- Khoảng dự báo P10–P90 được hiệu chỉnh trên validation 2021. Trên test 2022 nó phủ 82,6% số trường hợp, so với mục tiêu 80%.

- HGB full thắng baseline tốt nhất (naive) 23%, tính theo WAPE: 0,368 so với 0,476.
- Theo nhóm ABC (tính trên dữ liệu trước 2021), WAPE test của HGB full: A 0,32; B 0,35; C 0,52; SKU mới 0,38.
- Nhóm intermittent và lumpy có WAPE khoảng 0,86–0,92 với mọi mô hình. Hai nhóm này chỉ chiếm 4% lượng bán.
- SBA thua mọi mô hình khác, kể cả trên nhóm intermittent. SBA nhớ mức nhu cầu cao trước 2019 nên dự báo quá cao. Vì vậy hybrid không giúp ích.
- Đặc trưng quan trọng nhất (permutation importance): `lag_1`, `rolling_mean_3`, `ewm_03`, `price`, `lag_12`. Biến `price` quan trọng là do nó đóng vai trò nhận diện SKU, không phải do giá tác động đến doanh số (EDA đo được độ co giãn khoảng 0).

**Tồn kho:** WAPE trên tổng tồn kho chỉ 0,28%. Con số này dễ gây hiểu lầm, vì kể cả khi giả định "tồn không đổi" cũng chỉ sai 0,45%: tồn kho lớn hơn nhiều so với biến động hằng tháng. Thước đo đúng là WAPE trên **mức thay đổi tồn kho** (Δtồn):
- Tồn không đổi: 1,00.
- HGB full: 0,62.
- Oracle (biết lượng bán thật): 0,44.

Nghĩa là kể cả dự báo bán hoàn hảo vẫn còn sai số 44% trên Δtồn, do hệ số nhập/bán dao động ngẫu nhiên trong khoảng 1,0–1,3.

## Rủi ro

| # | Bước | Rủi ro | Mức | Đánh giá / xử lý |
|---|---|---|---|---|
| 1 | Biến mục tiêu | `units_sold` chỉ bằng 31% số lượng đặt hàng. Nếu nghiệp vụ thật cần dự báo số lượng đặt hàng, mọi con số cần nhân thêm hệ số khoảng 3,2. | Trung bình | Tỷ lệ ổn định theo mọi category và năm, nên quy đổi được. Cần xác nhận định nghĩa với nghiệp vụ. |
| 2 | Quy tắc 12 tháng | Chọn sai cửa sổ thì sẽ bỏ sót lượng bán, hoặc dự báo cho SKU đã chết. | Thấp | Chỉ bỏ sót 0,07% lượng bán. SKU mới (1,44% lượng bán) chưa có mô hình cold-start. |
| 3 | Gãy cấu trúc 2019 | Mô hình huấn luyện trên lịch sử dài có thể dự báo quá cao. | Thấp (đã kiểm) | HGB full vẫn tốt hơn HGB from 2019 (0,368 so với 0,382). Các đặc trưng lag và category đã tự điều chỉnh theo mức mới. Bias −4%, tức hơi dự báo thấp. |
| 4 | Thiết kế kiểm định | Chỉ có 1 năm test, dự báo trước 1 tháng. Kết quả không áp dụng cho tầm dự báo 2–3 tháng. | **Cao** | Nếu việc đặt hàng cần biết trước hơn 1 tháng, phải đánh giá lại với tầm dự báo dài hơn. Nên thêm backtest cho năm 2021. |
| 5 | Chọn mô hình | ~~Chọn trên chính tập test.~~ **Đã xử lý:** chọn trên validation 2021, rồi chấm điểm trên test 2022. | Thấp | Thứ hạng các mô hình giữ nguyên giữa validation và test. Vẫn chỉ có 1 năm test. |
| 6 | Hệ số k cố định | k thật dao động trong khoảng 1,0–1,3. Ngay cả oracle cũng sai 44% trên Δtồn. | **Cao** cho tồn kho | Đây là giới hạn của dữ liệu, không phải của mô hình. Nên báo tồn kho dưới dạng khoảng (k từ 1,0 đến 1,3) thay vì một con số. |
| 7 | Thước đo tồn kho | WAPE trên tổng tồn (0,28%) tạo ảo giác mô hình rất chính xác. | **Cao** nếu báo cáo sai | Luôn báo WAPE trên Δtồn, kèm hai mốc so sánh "tồn không đổi" và oracle. |
| 8 | Nhóm intermittent/lumpy và SKU ít dữ liệu | WAPE khoảng 0,9 hoặc cao hơn. | Thấp về lượng, cao về số SKU | Chỉ 4% lượng bán, nhưng chiếm khoảng 60% số SKU. Nếu cần quản lý từng SKU, dùng dự báo dạng khoảng hoặc quy tắc tồn tối thiểu thay vì dự báo điểm. |
| 9 | Thư viện | Không có LightGBM, nên dùng sklearn HGB loss Poisson thay cho Tweedie. | Thấp | Cùng họ thuật toán. Có thể thử LightGBM Tweedie nếu cài được. |
| 10 | Dữ liệu tổng hợp | Các quy luật có vẻ được sinh ngẫu nhiên. | Trung bình | Kết quả chỉ đúng trong phạm vi bộ dữ liệu này, không suy rộng ra kho thật. |
