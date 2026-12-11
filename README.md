# Dự báo lượng bán và tồn kho – cửa hàng thời trang

Dự án này trả lời một câu hỏi đơn giản:

> **Tháng tới, mỗi sản phẩm sẽ bán được bao nhiêu, và cuối tháng trong kho còn bao nhiêu hàng?**

Biết trước điều này giúp cửa hàng nhập hàng vừa đủ: không để hết hàng (mất khách), cũng không nhập quá nhiều (đọng vốn, chật kho).

---

## Kết quả chính (đọc phần này nếu không có thời gian)

- Đã có **dự báo cho tháng 1/2023** cho **772 sản phẩm** đang bán, nằm trong file [`Process_Data/model_outputs/forecast_2023_01.csv`](Process_Data/model_outputs/forecast_2023_01.csv) (mở bằng Excel).
- Tổng dự báo tháng 1/2023: khoảng **2.207 sản phẩm**. Con số này thấp hơn tháng 12/2022 (3.565) vì tháng 1 luôn là tháng bán chậm nhất năm, và gần bằng tháng 1/2022 (2.305).
- **Độ chính xác:** khi thử dự báo lại cả năm 2022 (đã biết đáp án), mô hình sai trung bình khoảng **37%**. Cách đơn giản nhất ("tháng tới bán bằng tháng trước") sai khoảng **48%**. Mô hình tốt hơn cách đơn giản khoảng **1/4**.
- Mỗi dự báo đi kèm **mức thấp** và **mức cao**. Khi thử trên năm 2022, lượng bán thật nằm trong khoảng này ở **83%** số trường hợp.
- Sản phẩm bán chạy (nhóm A) dự báo khá tốt (sai ~32%). Sản phẩm lâu lâu mới bán một lần thì rất khó dự báo (sai 60–85%), nhưng nhóm này chỉ chiếm khoảng 4% tổng lượng bán.

---

## Dự án làm những gì?

Gồm 3 bước, giống như khám bệnh:

```
 1. KHÁM (EDA)            2. CHẨN ĐOÁN & THỬ THUỐC (Models)     3. KÊ ĐƠN (Dự báo)
 Xem dữ liệu có gì,  ──►  Thử nhiều cách dự báo, chấm điểm  ──►  Dùng cách tốt nhất
 có lỗi gì, quy luật      trên dữ liệu quá khứ, chọn cách       dự báo tháng 1/2023
 bán hàng ra sao          tốt nhất
```

### Bước 1 – Khám phá dữ liệu (EDA)

Đọc 13 bảng dữ liệu (đơn hàng, sản phẩm, tồn kho, khuyến mãi, đánh giá, lượt truy cập web…) từ 2012 đến 2022 để hiểu chuyện gì đang xảy ra. Những điều quan trọng tìm được:

| Phát hiện | Nói dễ hiểu |
|---|---|
| **Bán theo mùa rất rõ** | Tháng 4–6 bán nhiều nhất; tháng 1 bán ít nhất (chỉ bằng khoảng một nửa mức trung bình). Năm nào cũng lặp lại. |
| **Từ 2019 bán chậm hẳn** | Mỗi sản phẩm bán ít đi khoảng một nửa so với trước 2019. |
| **20% sản phẩm tạo ra 82% doanh số** | Chỉ một số ít sản phẩm "gánh" cả cửa hàng. |
| **Đa số sản phẩm bán không đều** | Tháng có, tháng không, lúc nhiều lúc ít. Chỉ khoảng 1/5 sản phẩm bán đều đặn. |
| **Hàng nhập luôn nhiều hơn hàng bán một chút** | Bán 100 thì nhập khoảng 100–130. Vì vậy tồn kho chỉ tăng, không bao giờ giảm. |
| **Khuyến mãi, giá, lượt truy cập web, số sao đánh giá gần như không ảnh hưởng** | Không giúp đoán được tháng tới bán bao nhiêu. |
| **Một số cột dữ liệu không đáng tin** | Ví dụ cột "số ngày hết hàng" trông như số ngẫu nhiên, nên bị bỏ. |

👉 Chi tiết: [`Process_Data/README_EDA.md`](Process_Data/README_EDA.md) và [`Process_Data/EDA_findings.md`](Process_Data/EDA_findings.md)

### Bước 2 – Xây và chấm điểm mô hình

**Ý tưởng chính:** lượng bán tháng tới phụ thuộc nhiều nhất vào **lượng bán mấy tháng gần đây** và **lượng bán cùng tháng năm ngoái** (do mùa vụ).

Đã thử 8 cách dự báo, từ đơn giản đến phức tạp:

| Cách dự báo | Nói dễ hiểu | Sai bao nhiêu (năm 2022) |
|---|---|---|
| **Mô hình máy học (được chọn)** | Máy tự học từ lịch sử bán, mùa vụ, loại sản phẩm… của hàng nghìn sản phẩm | **37%** |
| Mô hình máy học, chỉ học từ 2019 | Như trên nhưng bỏ dữ liệu cũ | 38% |
| Kết hợp máy học + công thức riêng cho hàng bán thưa | | 39% |
| "Bằng tháng trước" | Tháng tới bán bằng tháng vừa rồi | 48% |
| Trung bình máy học + công thức hàng bán thưa | | 49% |
| "Trung bình 3 tháng" | Tháng tới bán bằng trung bình 3 tháng gần nhất | 51% |
| "Bằng cùng kỳ năm ngoái" | Tháng 1/2023 bán bằng tháng 1/2022 | 68% |
| Công thức cho hàng bán thưa (Croston/SBA) | Công thức chuyên cho sản phẩm lâu lâu mới bán | 71% |

**Cách chấm điểm công bằng:** giả vờ đang đứng ở đầu mỗi tháng của năm 2022, chỉ cho mô hình xem dữ liệu **trước** tháng đó, bắt nó dự báo, rồi so với thực tế. Mô hình được chọn dựa trên năm 2021, còn năm 2022 chỉ dùng để chấm điểm, giống như ôn bằng đề cũ rồi thi bằng đề mới.

👉 Chi tiết: [`Process_Data/README_models.md`](Process_Data/README_models.md) và [`Process_Data/models_report.md`](Process_Data/models_report.md)

### Bước 3 – Dự báo tồn kho và tháng tới

- **Tồn kho cuối tháng** = tồn đầu tháng + hàng nhập − hàng bán. Vì hàng nhập ≈ 1,17 × hàng bán, chỉ cần dự báo đúng lượng bán là tính được tồn kho.
- Mô hình được học lại trên toàn bộ dữ liệu đến hết 2022, rồi dự báo cho tháng 1/2023.

---

## Mô hình dựa vào những gì để dự báo?

Xếp theo mức độ quan trọng:

1. **Bán tháng trước** – quan trọng nhất.
2. **Trung bình bán 3 tháng gần đây** – bớt bị ảnh hưởng bởi một tháng bất thường.
3. **Trung bình có trọng số** – tháng càng gần càng được tính nặng hơn.
4. **Đặc điểm riêng của sản phẩm** (giá, nhóm bán chạy hay bán chậm) – giúp máy "nhận ra" từng sản phẩm và mức bán quen thuộc của nó.
5. **Bán cùng tháng năm ngoái** – để bắt mùa vụ.
6. Các yếu tố phụ: xu hướng của cả nhóm hàng (Streetwear, Outdoor…), bao lâu rồi chưa bán được, sản phẩm mới hay cũ.

Size và màu sắc gần như không giúp gì.

---

## Cách đọc file dự báo

Mở [`forecast_2023_01.csv`](Process_Data/model_outputs/forecast_2023_01.csv) bằng Excel. Mỗi dòng là một sản phẩm, sắp xếp từ bán nhiều đến bán ít:

| Cột | Ý nghĩa |
|---|---|
| `product_id`, `product_name` | Mã và tên sản phẩm |
| `category`, `segment`, `size`, `color` | Nhóm hàng, phân khúc, size, màu |
| `nhóm ABC` | A = bán chạy nhất, B = trung bình, C = bán chậm, new = sản phẩm chưa có lịch sử bán trước 2021 |
| `bán 2022-12 (tháng trước)` | Lượng bán tháng 12/2022 |
| `bán 2022-01 (cùng kỳ)` | Lượng bán tháng 1 năm trước, để so sánh |
| **`DỰ BÁO bán 2023-01`** | **Con số dự báo chính** |
| `dự báo thấp (P10)` | Mức thấp: chỉ khoảng 10% khả năng bán ít hơn mức này |
| `dự báo cao (P90)` | Mức cao: chỉ khoảng 10% khả năng bán nhiều hơn mức này |
| `tồn cuối 2022-12` | Hàng còn trong kho cuối tháng 12/2022 |
| `tồn dự kiến cuối 2023-01` | Hàng dự kiến còn cuối tháng 1/2023 |
| `số tháng tồn đủ bán` | Hàng hiện có đủ bán thêm bao nhiêu tháng. **Dưới 1–2 tháng thì nên xem xét nhập thêm.** |

**Ví dụ:** sản phẩm *SaigonFlex UM-54* dự báo bán **110** cái (thấp 99, cao 123), trong kho đang có 1.115 cái, đủ bán khoảng **10 tháng**, nên chưa cần nhập. Ngược lại, *MekongFit UE-13* dự báo bán 45 cái nhưng kho chỉ còn 41 cái (**0,9 tháng**), nên cần nhập sớm.

---

## Cấu trúc thư mục

```
├── README.md                  ← file này
├── raw_data/Data/             ← 13 file dữ liệu gốc (.csv)
└── Process_Data/
    ├── EDA.py / EDA.ipynb     ← code bước 1: khám phá dữ liệu
    ├── README_EDA.md          ← giải thích bước 1
    ├── EDA_findings.md        ← các phát hiện của bước 1
    ├── eda_output.txt         ← toàn bộ số liệu in ra của bước 1
    ├── eda_figures/           ← biểu đồ của bước 1
    ├── models.py / .ipynb     ← code bước 2 và 3: mô hình và dự báo
    ├── README_models.md       ← giải thích bước 2 và 3
    ├── models_report.md       ← báo cáo đầy đủ: kết quả và rủi ro
    └── model_outputs/         ← kết quả: file dự báo, điểm số, biểu đồ
```

## Cách chạy lại

Cần Python 3.9 trở lên.

```bash
pip install "pandas>=2.2" numpy matplotlib scikit-learn

python Process_Data/EDA.py      # bước 1
python Process_Data/models.py   # bước 2 + 3, khoảng 1–2 phút
```

Hoặc mở file `.ipynb` / `.py` trong VS Code và chạy từng ô (cell).

---

## Những điều cần lưu ý

- **Chỉ dự báo trước 1 tháng.** Nếu nhà cung cấp cần đặt hàng trước 2–3 tháng, phải kiểm tra lại độ chính xác cho khoảng thời gian dài hơn.
- **Sản phẩm vừa ra mắt chưa được dự báo** ở tháng đầu tiên, vì chưa có lịch sử bán.
- **Tồn kho dự kiến chỉ là ước lượng:** lượng hàng nhập mỗi tháng dao động ngẫu nhiên (100–130% lượng bán), nên dù dự báo bán đúng 100% thì tồn kho vẫn có thể lệch.
- **"Lượng bán" trong kho chỉ bằng khoảng 31% số lượng khách đặt hàng.** Nếu cần dự báo **số lượng khách đặt** thì nhân kết quả với khoảng 3,2. Nên xác nhận với bộ phận nghiệp vụ con số nào mới là con số cần dùng.
- **Dữ liệu có dấu hiệu là dữ liệu mô phỏng** (nhiều tỷ lệ cố định bất thường). Kết quả đúng với bộ dữ liệu này, chưa chắc đúng khi áp dụng cho cửa hàng thật.

---

## Giải thích một số từ

| Từ | Nghĩa |
|---|---|
| **SKU** | Một mã sản phẩm cụ thể (ví dụ: áo X, size M, màu đen) |
| **EDA** | Phân tích khám phá dữ liệu: xem dữ liệu trước khi làm mô hình |
| **Mô hình** | Công thức hoặc chương trình máy tính học từ dữ liệu cũ để đoán tương lai |
| **Mùa vụ** | Quy luật lặp lại hằng năm (ví dụ tháng 4–6 luôn bán chạy) |
| **WAPE** | Thước đo sai số: tổng phần dự báo lệch chia cho tổng lượng bán thật. 0,37 = sai 37% |
| **Bias** | Mô hình có hay đoán cao hơn (+) hay thấp hơn (−) thực tế không |
| **P10 / P90** | Mức thấp / mức cao của dự báo; khoảng 80% trường hợp bán thật nằm giữa hai mức này |
| **Nhóm ABC** | Chia sản phẩm theo doanh số: A bán chạy nhất (chiếm 80% doanh số), B tiếp theo (15%), C còn lại (5%) |
| **Hàng bán thưa** | Sản phẩm nhiều tháng không bán được cái nào, rồi đột nhiên bán vài cái |
| **Gradient boosting (HGB)** | Loại mô hình máy học ghép nhiều "cây quyết định" nhỏ lại, mỗi cây sửa lỗi cho cây trước |
| **Rò rỉ dữ liệu** | Lỗi khi mô hình vô tình được "nhìn trước đáp án", làm điểm số đẹp giả tạo |
