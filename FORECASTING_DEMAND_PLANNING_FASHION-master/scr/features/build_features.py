"""BƯỚC 2: Tạo 28 biến đặc trưng (feature) cho mô hình dự báo units_sold.

Chạy: python scr/features/build_features.py   (sau scr/data/build_panel.py)
Đọc:  processed_data/panel.csv
Ghi:  processed_data/features.csv = product_id, ym, eligible, units_sold (mục tiêu) + 28 đặc trưng

ĐẶC TRƯNG LÀ GÌ?
    Mô hình không nhìn được cả chuỗi bán hàng. Nó chỉ nhìn một dòng = một SKU trong một tháng.
    Vì vậy ta phải "tóm tắt" lịch sử vào các cột, ví dụ: tháng trước bán bao nhiêu (lag_1),
    trung bình 3 tháng gần nhất (rolling_mean_3), cùng tháng năm ngoái (lag_12)...

QUY TẮC VÀNG: CHỈ DÙNG QUÁ KHỨ
    Dòng của tháng m chỉ được dùng dữ liệu TRƯỚC tháng m.
    Nếu lỡ dùng units_sold của chính tháng m, mô hình "nhìn trộm đáp án":
    điểm lúc kiểm tra rất đẹp, nhưng đem ra dự báo thật thì sai.
    Hàm check_no_leakage() ở cuối file tự kiểm tra quy tắc này.

28 ĐẶC TRƯNG, CHIA 5 NHÓM
    1. Lượng bán quá khứ của SKU (12): lag_1, lag_2, lag_3, lag_6, lag_12,
       rolling_mean_3/6/12, rolling_std_6, ewm_03, zero_share_6, months_since_sale
    2. Thời gian và tuổi SKU (5):      month, year, post_2019, age_months, is_new
    3. Thuộc tính sản phẩm (6):        price, margin, category, segment, size, color
    4. Nhu cầu chung của category (3): cat_lag_1, cat_lag_12, cat_rm_3
    5. Nhóm SKU (2):                   adi_class, abc
"""
from pathlib import Path

import pandas as pd
import yaml

# ── Đường dẫn và cấu hình ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]            # thư mục gốc dự án
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
PANEL = ROOT / "processed_data" / "panel.csv"         # đầu vào: kết quả bước 1
OUT = ROOT / "processed_data" / "features.csv"        # đầu ra

# Tháng đầu tiên của năm validation (2021-01). Nhóm ABC/ADI chỉ tính từ dữ liệu TRƯỚC mốc này,
# để lúc chấm điểm năm 2021 và 2022 mô hình không được biết trước SKU nào sẽ bán chạy.
VAL_START = pd.Period(f"{CONFIG['split']['validation_year']}-01", "M")

# Tháng doanh số bắt đầu giảm mạnh (2019-01, rút ra từ EDA). Dùng cho biến post_2019.
BREAK = pd.Period(CONFIG["data"]["structural_break"], "M")

# 4 cột đi kèm, không phải đặc trưng: khóa (product_id, ym), cờ eligible và biến mục tiêu units_sold
KEYS = ["product_id", "ym", "eligible", "units_sold"]


def demand_class(x):
    """Phân loại kiểu nhu cầu của 1 SKU theo ADI và CV² (phương pháp Syntetos–Boylan).

    x: chuỗi lượng bán theo tháng của 1 SKU.

    ADI = số tháng / số tháng có bán  → bán THƯA hay ĐỀU (ADI = 1: tháng nào cũng bán)
    CV² = (độ lệch chuẩn / trung bình)² của các tháng có bán → lượng bán mỗi lần ỔN ĐỊNH hay THẤT THƯỜNG

                        CV² < 0,49 (ổn định)    CV² ≥ 0,49 (thất thường)
        ADI < 1,32       smooth                  erratic
        ADI ≥ 1,32       intermittent            lumpy
    """
    nz = x[x > 0]                                   # chỉ các tháng có bán
    if len(nz) < 2:
        return "few_data"                           # quá ít tháng có bán để tính
    adi = len(x) / len(nz)
    cv2 = (nz.std() / nz.mean()) ** 2
    if adi < 1.32:
        return "smooth" if cv2 < .49 else "erratic"
    return "intermittent" if cv2 < .49 else "lumpy"


def build_features(panel):
    """Tạo bảng đặc trưng từ panel.

    panel phải xếp theo product_id, ym và không khuyết tháng (đúng như build_panel tạo ra).
    Trả về: bảng F, mỗi dòng ứng với 1 dòng của panel.
    """
    pid = panel.product_id

    # sold: lượng bán, nhóm theo từng SKU (mọi phép shift/rolling bên dưới làm riêng trong từng SKU)
    sold = panel.groupby("product_id").units_sold

    # past: lượng bán của THÁNG TRƯỚC, đặt vào dòng tháng này (shift(1) = lùi xuống 1 dòng).
    #   ym:        01   02   03   04
    #   sold:       5    0    2    7
    #   past:     NaN    5    0    2      ← dòng 04 chỉ thấy đến tháng 03
    # Mọi phép tính trung bình bên dưới đều làm trên past, nên không bao giờ dính tháng hiện tại.
    past = sold.shift(1)
    past_by_sku = past.groupby(pid)

    def roll(window, stat, min_periods=1):
        """Thống kê trượt (trung bình, độ lệch chuẩn...) trên `window` tháng gần nhất của past.

        min_periods: cần ít nhất bấy nhiêu tháng có dữ liệu mới tính, chưa đủ thì để NaN.
        reset_index: bỏ cột product_id mà groupby().rolling() thêm vào, để khớp lại dòng của panel.
        """
        return past_by_sku.rolling(window, min_periods=min_periods).agg(stat).reset_index(level=0, drop=True)

    F = panel[KEYS].copy()

    # ── Nhóm 1: lượng bán quá khứ của chính SKU (12 đặc trưng) ─────────────────────────
    # lag_k = lượng bán của k tháng trước. lag_12 = cùng tháng năm ngoái, bắt được mùa vụ.
    for k in [1, 2, 3, 6, 12]:
        F[f"lag_{k}"] = sold.shift(k)

    # Trung bình 3, 6, 12 tháng gần nhất: mức bán "bình thường", ít nhiễu hơn 1 tháng lẻ.
    for w in [3, 6, 12]:
        F[f"rolling_mean_{w}"] = roll(w, "mean")

    # Độ lệch chuẩn 6 tháng: SKU bán đều hay lên xuống thất thường (cần ít nhất 2 tháng để tính).
    F["rolling_std_6"] = roll(6, "std", 2)

    # Trung bình có trọng số giảm dần (EWM): tháng càng gần càng được tính nặng.
    # alpha = 0,3 → mỗi tháng lùi về quá khứ, trọng số nhân thêm 0,7 (1; 0,7; 0,49; ...).
    # Khi đủ dài lịch sử, tháng gần nhất chiếm khoảng 30% giá trị.
    F["ewm_03"] = past_by_sku.transform(lambda x: x.ewm(alpha=.3).mean())

    # Tỷ lệ tháng không bán trong 6 tháng gần nhất: 0 = tháng nào cũng bán, 1 = cả 6 tháng đều 0.
    is_zero = (past == 0).astype(float).where(past.notna())   # 1 = bán 0, 0 = có bán, NaN = chưa có dữ liệu
    F["zero_share_6"] = is_zero.groupby(pid).rolling(6, min_periods=1).mean().reset_index(level=0, drop=True)

    # Số tháng kể từ lần bán gần nhất (đã tính ở bước 1).
    F["months_since_sale"] = panel.months_since_sale

    # ── Nhóm 2: thời gian và tuổi SKU (5 đặc trưng) ────────────────────────────────────
    F["month"] = panel.ym.dt.month                         # tháng trong năm (1–12): mùa vụ
    F["year"] = panel.ym.dt.year                           # năm: xu hướng dài hạn
    F["post_2019"] = (panel.ym >= BREAK).astype(int)       # 1 nếu sau mốc gãy cấu trúc 2019-01
    F["age_months"] = panel.groupby("product_id").cumcount()   # tuổi SKU: 0 ở tháng đầu tiên, rồi 1, 2, ...
    F["is_new"] = (F.age_months < 6).astype(int)           # 1 nếu SKU mới ra dưới 6 tháng

    # ── Nhóm 3: thuộc tính sản phẩm (6 đặc trưng) ──────────────────────────────────────
    F["price"] = panel.price
    F["margin"] = (panel.price - panel.cogs) / panel.price   # biên lợi nhuận: (giá bán − giá vốn) / giá bán
    for c in ["category", "segment", "size", "color"]:
        F[c] = panel[c]

    # ── Nhóm 4: nhu cầu chung của category (3 đặc trưng) ───────────────────────────────
    # Lượng bán trung bình trên mỗi SKU đang hoạt động (eligible), theo tháng và category.
    # Giúp dự báo SKU ít lịch sử: SKU mới chưa có lag, nhưng category của nó thì có.
    # Kết quả là bảng: dòng = tháng, cột = category.
    cat = panel[panel.eligible].groupby(["ym", "category"]).units_sold.mean().unstack()
    # Kéo bảng đến tháng cuối của panel, để tháng dự báo cũng có dòng (sẽ nhận giá trị nhờ shift).
    cat = cat.reindex(pd.period_range(cat.index.min(), panel.ym.max(), freq="M", name="ym"))

    category_features = {
        "cat_lag_1": cat.shift(1),                                    # category bán bao nhiêu tháng trước
        "cat_lag_12": cat.shift(12),                                  # cùng tháng năm ngoái
        "cat_rm_3": cat.shift(1).rolling(3, min_periods=1).mean(),    # trung bình 3 tháng gần nhất
    }
    for name, table in category_features.items():
        # stack: đổi bảng (tháng × category) thành dạng dài (ym, category, giá trị) để ghép vào F
        long_table = table.stack().rename(name).reset_index()
        F = F.merge(long_table, on=["ym", "category"], how="left", validate="many_to_one")

    # ── Nhóm 5: nhóm SKU (2 đặc trưng) ─────────────────────────────────────────────────
    # Chỉ dùng lịch sử TRƯỚC năm validation, và chỉ các tháng SKU đã bắt đầu bán.
    hist = panel[(panel.ym < VAL_START) & (panel.months_since_sale.notna() | (panel.units_sold > 0))]
    by_sku = hist.groupby("product_id").units_sold

    # ABC: xếp SKU theo tổng lượng bán, từ cao xuống thấp, rồi cộng dồn tỷ trọng.
    #   A = nhóm đầu chiếm 80% tổng bán, B = 15% tiếp theo, C = 5% cuối.
    total = by_sku.sum().sort_values(ascending=False)
    cumulative_share = total.cumsum() / total.sum()
    abc = pd.cut(cumulative_share, [-1, .8, .95, 1.01], labels=list("ABC")).astype(str)

    # SKU chưa có lịch sử trước năm validation thì gán "new".
    F["adi_class"] = pid.map(by_sku.apply(demand_class)).fillna("new")
    F["abc"] = pid.map(abc).fillna("new")
    return F


def check_no_leakage(panel, features):
    """Kiểm tra quy tắc "chỉ dùng quá khứ".

    Cách làm: cộng thêm 1000 vào lượng bán từ VAL_START trở đi, rồi tạo lại đặc trưng.
    Đặc trưng của các tháng đến hết VAL_START phải KHÔNG đổi. Nếu đổi, nghĩa là có đặc trưng
    đang dùng lượng bán của chính tháng đó hoặc tương lai, và chương trình dừng lại báo lỗi.
    """
    changed = panel.copy()
    changed.loc[changed.ym >= VAL_START, "units_sold"] += 1000
    upto = panel.ym <= VAL_START
    cols = features.columns.drop("units_sold")      # bỏ cột mục tiêu, vì nó đổi là đương nhiên
    if not build_features(changed).loc[upto, cols].equals(features.loc[upto, cols]):
        raise ValueError("leakage: features depend on current or future units_sold")


def main():
    panel = pd.read_csv(PANEL)
    panel["ym"] = pd.PeriodIndex(panel.ym, freq="M")      # chữ "2022-10" → kiểu tháng để cộng trừ được

    features = build_features(panel)
    check_no_leakage(panel, features)                     # kiểm tra trước khi ghi file

    features.to_csv(OUT, index=False)
    print(f"{OUT.relative_to(ROOT)}: {len(features):,} rows, {features.shape[1] - len(KEYS)} features")


if __name__ == "__main__":
    main()
